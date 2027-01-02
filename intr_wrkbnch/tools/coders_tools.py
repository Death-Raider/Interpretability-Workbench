"""Coder tools: train transcoders (MLP in -> MLP out) and crosscoders (one dictionary over several
(layer, site, condition) sources = model diffing), and browse crosscoder features.

  train_transcoder  : collect (mlp_in, mlp_out) -> train -> 'transcoder' artifact; reports val explained variance,
                      replacement KL (MLP replaced by the transcoder) vs the zero-ablated MLP as reference scale
  train_crosscoder  : sources 'layer site condition' per line -> 'crosscoder' artifact; for 2 sources a model-diffing
                      summary (rel_norm histogram, B-only / A-only features with contexts, cosine with the stack vector)
  crosscoder_features: browse a saved crosscoder (b_only | a_only | shared | explicit feature ids)

Both trainers estimate time + GPU memory unless confirm=True. Core code: intr_wrkbnch/core/coders.py.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

from typing import Literal

import torch
from pydantic import BaseModel, Field
from safetensors.torch import load_file, save_file

from ..core import coders as C
from ..core import visacts as VA
from ..core import datasets as D
from ..core import db
from ..core import picture_acts as PA
from ..core import plots as P
from ..core.conditions import condition, parse as parse_condition
from ..core.hooks import SITE_ORDER, STACK, Intervention, site_order
from ..core.registry import tool
from ..core.session import SESSION
from .sae_tools import KINDS, LM, PICTURE, _clean, _dev, _new_artifact_dir, _picture, picture_feature
from .stack import parse_steps

GROUP = "Coders"
N_HELD = 30


# ---------------------------------------------------------------- helpers
def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_cuda(dev) -> bool:
    return str(dev).startswith("cuda") and torch.cuda.is_available()


def _split_texts(dataset: str, n_texts: int, n_held: int = N_HELD) -> tuple[list[str], list[str]]:
    """Training texts first, held-out texts right after them (fewer if the dataset is short)."""
    allt = [t for t in D.texts(dataset, n_texts + n_held) if t and t.strip()]
    if len(allt) < 2 * n_held:
        raise ValueError(f"dataset {dataset!r} has only {len(allt)} usable texts")
    if len(allt) >= n_texts + n_held:
        return allt[:n_texts], allt[n_texts:n_texts + n_held]
    held = allt[-n_held:]
    return allt[:-n_held], held


def _split_images(dataset: str, n_images: int) -> tuple[list, list]:
    """Training pictures first, held-out pictures right after (about a tenth, 2..N_HELD). Each item is (name, path)."""
    allf = D.image_files(dataset, n_images + N_HELD)
    if len(allf) < 4:
        raise ValueError(f"image dataset {dataset!r} has only {len(allf)} pictures: need at least 4 (a few dozen is better)")
    n_held = max(2, min(N_HELD, len(allf) // 10))
    if len(allf) >= n_images + n_held:
        return allf[:n_images], allf[n_images:n_images + n_held]
    return allf[:-n_held], allf[-n_held:]


def _check_layer(layer: int):
    if not 0 <= layer < SESSION.n_layers:
        raise ValueError(f"layer {layer} out of range 0..{SESSION.n_layers - 1}")


def _gb(x: float) -> str:
    return f"{x / 2 ** 30:.2f} GB"


def _estimate_text(what: str, n_expected: int, t_collect: float, t_step: float, steps: int, mem: dict, dev, extra: str = "") -> str:
    t_train = t_step * steps
    lines = [f"ESTIMATE for {what} (nothing trained; tick confirm to run):",
             f"  tokens expected ~{n_expected}; collection ~{t_collect / 60:.1f} min; training {steps} steps at "
             f"{t_step * 1000:.0f} ms/step ~{t_train / 60:.1f} min; total ~{(t_collect + t_train) / 60:.1f} min (+ evaluation)."]
    if mem.get("peak_delta") is not None:
        lines.append(f"  GPU memory: measured peak delta {_gb(mem['peak_delta'])} on the sample, extrapolated to the full "
                     f"token count ~{_gb(mem['extrapolated'])} (on top of the {_gb(mem['resident'])} already resident).")
    else:
        lines.append(f"  device {dev} (no GPU): data on device ~{_gb(mem['data_bytes'])} of RAM at full size.")
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def _estimate_run(train_texts, srcs, inp, dev, n_vec: int, train_steps, vision: bool = False, sample=None):
    """Collect a small sample, time 50 training steps (train_steps(Xs, batch)), extrapolate memory + time to the full run.
    Returns (Xs, n_expected, collect_sec, sec_per_step, mem). vision: train_texts are (name, path) pictures, srcs (layer, site, cond).
    sample(texts) -> Xs: how an image model collects (srcs is then unused)."""
    n_s = min(2 if sample else 8 if vision else 40, len(train_texts))
    t0 = time.time()
    if sample:
        Xs = sample(train_texts[:n_s])
    elif vision:
        Xs = VA.collect(train_texts[:n_s], [(L_, s_) for L_, s_, _ in srcs], outlier_x=8.0)[0]
    else:
        Xs, _, _ = C.collect_aligned(train_texts[:n_s], srcs, 10 ** 9, inp.max_length)
    per_tok = (time.time() - t0) / max(1, len(Xs))
    n_exp = int(min(inp.max_tokens, len(Xs) / n_s * len(train_texts)))
    cuda = _is_cuda(dev)
    if cuda:
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train_steps(Xs, min(inp.batch, len(Xs)))
    if cuda:
        torch.cuda.synchronize()
    t_step = (time.time() - t0) / 50
    row_bytes = n_vec * Xs.shape[-1] * 4
    mem = {"data_bytes": n_exp * row_bytes}
    if cuda:
        peak = torch.cuda.max_memory_allocated() - base_mem
        mem.update(peak_delta=peak, extrapolated=peak + max(0, n_exp - len(Xs)) * row_bytes, resident=base_mem)
    _free()
    return Xs, n_exp, per_tok * n_exp, t_step, mem


def _estimate_result(txt: str, Xs, n_exp: int, collect_sec: float, t_step: float, mem: dict) -> dict:
    return {"text": txt, "data": {"estimate": True, "sample_tokens": len(Xs), "expected_tokens": n_exp,
                                  "sec_per_step": t_step, "collect_sec": collect_sec, "memory": mem}}


def _kl_rows(a: torch.Tensor, b: torch.Tensor) -> float:
    """mean over tokens of KL(softmax(a) || softmax(b)); logits (T, V)."""
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


class _PictureTrain(BaseModel):
    """How the pictures a dictionary learns from are made, on an image model (`steps` is the training steps here)."""
    denoise_steps: int = Field(0, ge=0, description="denoising steps of each picture (0 = the model's own)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = the model's own; image transformers: 256)",
                      json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)
    record: str = Field("", description="denoising steps to learn from, e.g. 5,10 or 4-8 (blank = 4 spread over the run)",
                        json_schema_extra=PICTURE)


def _gen(inp) -> dict:
    return {"steps": inp.denoise_steps or None, "size": inp.size or None,
            "guidance": None if inp.guidance < 0 else inp.guidance, "seed": inp.seed, "record": parse_steps(inp.record)}


def _picture_data(inp) -> tuple[list[str], list[str], dict, int]:
    """(training prompts, held-out prompts, generation settings, places kept per picture and step). n_texts = pictures (64 unless set)."""
    n = inp.n_texts if "n_texts" in inp.model_fields_set else 64
    train, held = C.picture_prompts(inp.dataset, n)
    gen = _gen(inp)
    per = max(1, 4 * inp.max_tokens // (len(train) * len(gen["record"] or range(PA.RECORDED))))
    return train, held, gen, per


# =====================================================================================
# 1. train_transcoder
# =====================================================================================
# a transcoder reads / writes one of these points; the vis_* ones (vision-encoder blocks) are hidden by the form for text-only models
TCSite = Literal["resid_pre", "attn_out", "mlp_in", "mlp_out", "resid_post",
                 "block_in", "res_out", "ff_in", "ff_out", "block_out",          # image UNets
                 "vis_resid_pre", "vis_attn_out", "vis_mlp_in", "vis_mlp_out", "vis_resid_post"]


_UNET_TC = ["mlp_in", "mlp_out", "ff_in", "ff_out", "block_in", "res_out", "attn_out", "block_out"]
_LM_TC = [s for s in TCSite.__args__ if s not in ("block_in", "res_out", "ff_in", "ff_out", "block_out")]


class TCIn(_PictureTrain):
    layer: int = Field(14, description="input layer: the transcoder reads (layer, in_site); default = that MLP's input (after the norm). "
                                       "For vision sites (vis_*): the vision-encoder block")
    in_site: TCSite = Field("mlp_in", json_schema_extra={"enum": _LM_TC, "unet_enum": _UNET_TC}, description="where it reads: resid_pre | attn_out | mlp_in | mlp_out | resid_post; with a vision-language "
                                                  "model also vis_mlp_in (an image-encoder block's MLP input) and the other vis_* sites")
    more_layers: str = Field("", description="extra layers, e.g. 5,7: one separate transcoder per layer, all with these settings. The "
                                             "activations of every layer are collected in ONE pass, then the transcoders train one by one")
    out_layer: int = Field(-1, description="layer it predicts at; -1 = same as layer. A later layer makes a SPAN transcoder "
                                           "(e.g. L4 mlp_in -> L6 mlp_out); the layers between are skipped over")
    out_site: TCSite = Field("mlp_out", json_schema_extra={"enum": _LM_TC, "unet_enum": _UNET_TC}, description="what it predicts: resid_pre | attn_out | mlp_in | mlp_out | resid_post "
                                                    "(must come later than the input point); vision: vis_mlp_out etc., the same block family as in_site")
    skip: bool = Field(False, description="add a dense linear skip term (y_hat = decoder(z) + x_in @ W_skip, 'skip transcoder'); "
                                          "reports how much variance the skip term alone explains vs the sparse part")
    dataset: str = Field("corpus_mix", description="a text dataset, or an image dataset when the sites are vision sites (vis_*)",
                         json_schema_extra={"choices": "datasets", "picture_default": "picture_prompts"})
    n_texts: int = Field(1500, description="texts (or images, for vision sites)", json_schema_extra={"picture_default": 64})
    max_tokens: int = Field(60000, description="tokens (or image patches, for vision sites) to train on")
    max_length: int = Field(64, json_schema_extra=LM)
    expansion: int = Field(4, description="n_features = d_model * expansion")
    k: int = 32
    steps: int = 3000
    lr: float = 1e-3
    batch: int = 1024
    seed: int = Field(0, description="same seed and data = same result")
    condition: str = Field("base", description="base | current | stack:<id> | lora:<id> (combine with +): the model version to learn")
    confirm: bool = Field(False, description="False = only ESTIMATE time + GPU memory (sample + 50 steps). Tick to train.")
    name: str = ""


@torch.no_grad()
def _eval_transcoder(tc, out_layer: int, out_site: str, cond: str, held: list[str], max_length: int, dev) -> dict:
    tc = tc.to(dev).eval().requires_grad_(False)
    rep = Intervention("tc_replace", out_layer, out_site, "all", {"tc": tc})
    zero = Intervention("zero", out_layer, out_site, "all", {})
    kr, kz = [], []
    for t in held:
        enc = SESSION.encode(t, max_length=max_length)
        if enc["input_ids"].shape[1] < 3:
            continue
        with condition(cond):
            outs = []
            for extra in ([], [rep], [zero]):
                with STACK.run(use_stack=True, extra=extra):
                    outs.append(SESSION.model(**enc).logits[0, 1:].float().cpu())      # drop position 0
        kr.append(_kl_rows(outs[0], outs[1]))
        kz.append(_kl_rows(outs[0], outs[2]))
    return {"kl_replace": sum(kr) / max(1, len(kr)), "kl_zero_mlp": sum(kz) / max(1, len(kz)), "n_texts": len(kr)}


@torch.no_grad()
def _heldout_ev(tc, X, dev) -> float:
    """X (N, 2, d), or [inputs, outputs] of different widths."""
    tc = tc.to(dev)
    x, y = (X[:, 0], X[:, 1]) if torch.is_tensor(X) else X
    x, y = x.to(dev).float(), y.to(dev).float()
    yh = tc(x)[0].to(dev)
    return float(1 - (yh - y).pow(2).sum() / (y - y.mean(0)).pow(2).sum())


@tool("train_transcoder", GROUP, "Train transcoder",
      "Train a TopK transcoder for one MLP (input -> output) and test it as a replacement: next-token KL vs deleting the MLP. "
      "Run with confirm off first for a time + memory estimate.", TCIn, long=True, kinds=KINDS)
def train_transcoder_tool(inp: TCIn, ctx):
    SESSION.require()
    if _picture():
        return _train_picture_transcoder(inp, ctx)
    vision = inp.in_site in VA.TC_SITES or inp.out_site in VA.TC_SITES or D.is_images(inp.dataset)
    if vision:
        return _train_vision_transcoder(inp, ctx)
    layers = list(dict.fromkeys([inp.layer] + [int(x) for x in inp.more_layers.replace(" ", "").split(",") if x]))
    for L_ in layers:
        _check_layer(L_)
    if len(layers) > 1 and inp.out_layer >= 0:
        raise ValueError("more_layers trains one transcoder inside each layer: leave out_layer at -1")
    _check_layer(inp.layer)
    lo = inp.layer if inp.out_layer < 0 else inp.out_layer
    _check_layer(lo)
    for s_ in (inp.in_site, inp.out_site):
        if s_ not in SITE_ORDER:
            raise ValueError(f"site {s_!r}: choose one of {list(SITE_ORDER)}")
    if site_order(lo, inp.out_site) <= site_order(inp.layer, inp.in_site):
        raise ValueError(f"output (L{lo} {inp.out_site}) must be at a later layer, or the same layer and a later site, than "
                         f"the input (L{inp.layer} {inp.in_site})")
    span = (lo, inp.in_site, inp.out_site) != (inp.layer, "mlp_in", "mlp_out")
    parse_condition(inp.condition)
    dev = _dev()
    d = SESSION.d_model
    n_feat = d * inp.expansion
    srcs = [(inp.layer, inp.in_site, inp.condition), (lo, inp.out_site, inp.condition)]
    what = (f"L{inp.layer} {inp.in_site} -> L{lo} {inp.out_site}" if span else f"L{inp.layer}") + (" + skip" if inp.skip else "")
    train_texts, held = _split_texts(inp.dataset, inp.n_texts)

    if not inp.confirm:                                                   # ---- estimate
        Xs, n_exp, collect_sec, t_step, mem = _estimate_run(
            train_texts, srcs, inp, dev, 2,
            lambda Xs, bs: C.train_transcoder(Xs[:, 0], Xs[:, 1], n_feat, inp.k, 50, inp.lr, bs, dev, skip=inp.skip, seed=inp.seed))
        txt = _estimate_text(f"transcoder {what} ({n_feat} features, k={inp.k}, condition {inp.condition})",
                             n_exp, collect_sec, t_step, inp.steps, mem, dev)
        if len(layers) > 1:
            txt += f"\n(estimate for one layer; {len(layers)} layers share the collection pass, then train one by one)"
        return _estimate_result(txt, Xs, n_exp, collect_sec, t_step, mem)

    # ---- collect every layer in one pass, then train one transcoder at a time
    all_srcs = [(L_, s_, inp.condition) for L_ in layers for s_ in (inp.in_site, inp.out_site)] if len(layers) > 1 else srcs
    all_srcs = list(dict.fromkeys(all_srcs))
    X_all, _, _ = C.collect_aligned(train_texts, all_srcs, inp.max_tokens, inp.max_length, outlier_x=float("inf"), ctx=ctx)
    H_all, _, _ = C.collect_aligned(held, all_srcs, 10 ** 9, inp.max_length, outlier_x=float("inf"))
    results = []
    for n, L_ in enumerate(layers):
        lo_ = L_ if inp.out_layer < 0 else inp.out_layer
        cols = [all_srcs.index((L_, inp.in_site, inp.condition)), all_srcs.index((lo_, inp.out_site, inp.condition))]
        if len(layers) > 1:
            ctx.log(f"transcoder {n + 1} of {len(layers)}: layer {L_}")
        one = inp.model_copy(update={"layer": L_, "name": f"{inp.name}_L{L_}" if inp.name and len(layers) > 1 else inp.name})
        results.append(_train_one_transcoder(one, ctx, lo_, _drop_outliers(X_all[:, cols]), _drop_outliers(H_all[:, cols]), held, span, dev))
    if len(results) == 1:
        return results[0]
    return {"text": "\n\n".join(r["text"] for r in results), "plots": [pl for r in results for pl in r["plots"]],
            "data": {f"L{L_}": r["data"] for L_, r in zip(layers, results)}, "artifacts": [a for r in results for a in r["artifacts"]],
            "table": P.table(["metric"] + [f"L{L_}" for L_ in layers],
                             [[row[0]] + [r["table"]["rows"][i][1] for r in results] for i, row in enumerate(results[0]["table"]["rows"])])}


def _train_picture_transcoder(inp: TCIn, ctx):
    """train_transcoder on an image UNet or image transformer: a token is one place at one denoising step."""
    PA.require()
    layers = list(dict.fromkeys([inp.layer] + [int(x) for x in inp.more_layers.replace(" ", "").split(",") if x]))
    if len(layers) > 1 and inp.out_layer >= 0:
        raise ValueError("more_layers trains one transcoder inside each layer: leave out_layer at -1")
    parse_condition(inp.condition)
    points = []
    for L_ in layers:
        _check_layer(L_)
        lo = L_ if inp.out_layer < 0 else inp.out_layer
        _check_layer(lo)
        si, so = inp.in_site, inp.out_site
        if (si, so) == ("mlp_in", "mlp_out"):
            si, so = C.mlp_pair(L_)[0], C.mlp_pair(lo)[1]
        si, so = PA.check_point(L_, si)[1], PA.check_point(lo, so)[1]
        if (lo, C.SITE_ORDER_IN_UNIT.get(so, 5)) <= (L_, C.SITE_ORDER_IN_UNIT.get(si, 5)):
            raise ValueError(f"output (layer {lo} {so}) must be at a later layer, or the same layer and a later site, than "
                             f"the input (layer {L_} {si})")
        points.append((L_, si, lo, so))
    train, held, gen, per = _picture_data(inp)
    dev = _dev()
    widths = lambda pt: (SESSION.site_dim(pt[1], pt[0]), SESSION.site_dim(pt[3], pt[2]))
    pairs = lambda pt: [(pt[0], pt[1], inp.condition), (pt[2], pt[3], inp.condition)]
    if not inp.confirm:
        d_in = widths(points[0])[0]
        sample = lambda ps: torch.cat(C.collect_pictures(ps, pairs(points[0]), **gen)[0], 1)
        Xs, n_exp, collect_sec, t_step, mem = _estimate_run(
            train, [], inp, dev, 1,
            lambda Xs, bs: C.train_transcoder(Xs[:, :d_in], Xs[:, d_in:], d_in * inp.expansion, inp.k, 50, inp.lr, bs, dev,
                                              skip=inp.skip, seed=inp.seed), sample=sample)
        txt = _estimate_text(f"transcoder layer {points[0][0]} {points[0][1]} -> layer {points[0][2]} {points[0][3]} "
                             f"({d_in * inp.expansion} features, k={inp.k}, {len(train)} pictures)", n_exp, collect_sec, t_step,
                             inp.steps, mem, dev)
        return _estimate_result(txt, Xs, n_exp, collect_sec, t_step, mem)

    results = []
    for L_, si, lo, so in points:
        cols = C.collect_pictures(train, pairs((L_, si, lo, so)), per, ctx=ctx, **gen)[0]
        keep = C.sample_rows(len(cols[0]), inp.max_tokens, inp.seed)
        x, y = cols[0][keep], cols[1][keep]
        Xh = C.collect_pictures(held, pairs((L_, si, lo, so)), per, **{**gen, "seed": inp.seed + len(train)})[0]
        ctx.log(f"layer {L_}: {len(x)} places from {len(train)} pictures")
        tc, hist, met = C.train_transcoder(x, y, x.shape[1] * inp.expansion, inp.k, inp.steps, inp.lr, inp.batch, dev, ctx,
                                           skip=inp.skip, seed=inp.seed)
        name = (f"{inp.name}_L{L_}" if len(layers) > 1 else inp.name) if inp.name else f"tc_L{L_}{si}-L{lo}{so}_{inp.dataset}"
        cfg = {"layer": L_, "out_layer": lo, "in_site": si, "out_site": so, "skip": inp.skip, "model": SESSION.source,
               "dataset": inp.dataset, "condition": inp.condition, "n_tokens": len(x), "expansion": inp.expansion,
               "seed": inp.seed, "modality": "picture", "name": name}
        tc.cfg.update(cfg)
        tc.cfg["site"] = si
        aid, folder = _new_artifact_dir("transcoder", name, {**cfg, "k": inp.k, "d_sae": tc.cfg["d_sae"], **met}, SESSION.source)
        tc.save(folder)
        ev_held = _heldout_ev(tc, Xh, dev)
        ctx.log("pictures with the transcoder in the model, and with that point zeroed")
        tc = tc.to(dev).eval().requires_grad_(False)
        where = "image" if SESSION.kind == "dit" else "all"             # it learned picture tokens only
        change = C.picture_damage(held, {**gen, "seed": inp.seed + len(train)}, inp.condition,
                                  {"replace": [Intervention("tc_replace", lo, so, where, {"tc": tc})],
                                   "zero": [Intervention("zero", lo, so, where, {})]})
        ratio = change["replace"] / max(change["zero"], 1e-12)
        res = {"artifact": aid, "val_explained_variance": met["val_explained_variance"], "heldout_explained_variance": ev_held,
               "picture_change_replace": change["replace"], "picture_change_zero": change["zero"], "change_ratio": ratio,
               "n_tokens": len(x), "n_heldout_texts": len(held), "never_fired": met["never_fired_last_window"]}
        res.update({k: met[k] for k in ("skip_only_explained_variance", "sparse_only_explained_variance") if k in met})
        db.q("UPDATE artifacts SET meta=? WHERE id=?", (json.dumps({**cfg, "k": inp.k, "d_sae": tc.cfg["d_sae"], **res}), aid))
        steps_x = [round((i + 1) * inp.steps / len(hist["fvu"])) for i in range(len(hist["fvu"]))]
        txt = (f"transcoder artifact {aid}: layer {L_} {si} -> layer {lo} {so}, {tc.cfg['d_sae']} features, k={inp.k}, {len(x)} places, "
               f"condition {inp.condition}.\nexplained variance of {so}: val {met['val_explained_variance']:.3f}, held-out pictures {ev_held:.3f}\n"
               f"change of {len(held)} held-out pictures (0-1): that point replaced by the transcoder {change['replace']:.4f}  vs  "
               f"zeroed {change['zero']:.4f}  (transcoder = {ratio:.1%} of the damage of zeroing it)\n"
               f"never-fired features in the last window: {met['never_fired_last_window']:.1%}")
        rows = [["val explained variance", round(met["val_explained_variance"], 4)], ["held-out explained variance", round(ev_held, 4)],
                ["picture change, replaced", round(change["replace"], 5)], ["picture change, zeroed", round(change["zero"], 5)]]
        results.append({"text": txt, "data": res, "artifacts": [aid], "table": P.table(["metric", "value"], rows),
                        "plots": [P.lines({"val FVU (1 - explained variance)": hist["fvu"], "never-fired fraction": hist["dead_frac"]},
                                          x=steps_x, title="transcoder training", xlabel="step")]})
        del tc
        _free()
    if len(results) == 1:
        return results[0]
    return {"text": "\n\n".join(r["text"] for r in results), "plots": [pl for r in results for pl in r["plots"]],
            "data": {f"L{L_}": r["data"] for L_, r in zip(layers, results)}, "artifacts": [a for r in results for a in r["artifacts"]],
            "table": P.table(["metric"] + [f"L{L_}" for L_ in layers],
                             [[row[0]] + [r["table"]["rows"][i][1] for r in results] for i, row in enumerate(results[0]["table"]["rows"])])}


def _train_vision_transcoder(inp: TCIn, ctx):
    """train_transcoder on vision-encoder sites: patches of an image dataset, both sites in the same vision tower."""
    if not SESSION.is_vlm:
        raise ValueError("vision sites need a vision-language model (e.g. LLaVA): load one first")
    for s_ in (inp.in_site, inp.out_site):
        if s_ not in VA.TC_SITES:
            raise ValueError(f"vision transcoder: site {s_!r} is not a vision-block site; use both of {list(VA.TC_SITES)} "
                             f"(e.g. vis_mlp_in -> vis_mlp_out), or text sites with a text dataset")
    if not D.is_images(inp.dataset):
        raise ValueError(f"vision sites need an image dataset, but {inp.dataset!r} holds text (Data > Add image dataset)")
    if inp.condition.strip() != "base":
        raise ValueError("condition must stay 'base' for vision transcoders")
    layers = list(dict.fromkeys([inp.layer] + [int(x) for x in inp.more_layers.replace(" ", "").split(",") if x]))
    if len(layers) > 1 and inp.out_layer >= 0:
        raise ValueError("more_layers trains one transcoder inside each block: leave out_layer at -1")
    lo = inp.layer if inp.out_layer < 0 else inp.out_layer
    for L_ in [*layers, lo]:
        VA.check_layer(inp.in_site, L_)
    if VA.site_order(lo, inp.out_site) <= VA.site_order(inp.layer, inp.in_site):
        raise ValueError(f"output (block {lo} {inp.out_site}) must be at a later block, or the same block and a later site, than "
                         f"the input (block {inp.layer} {inp.in_site})")
    span = (lo, inp.in_site, inp.out_site) != (inp.layer, "vis_mlp_in", "vis_mlp_out")
    dev = _dev()
    d_in, d_out = SESSION.site_dim(inp.in_site), SESSION.site_dim(inp.out_site)
    n_feat = d_in * inp.expansion
    srcs = [(inp.layer, inp.in_site, "base"), (lo, inp.out_site, "base")]
    what = (f"block {inp.layer} {inp.in_site} -> block {lo} {inp.out_site}" if span else f"vision block {inp.layer}") + (" + skip" if inp.skip else "")
    train_files, held = _split_images(inp.dataset, inp.n_texts)

    if not inp.confirm:
        Xs, n_exp, collect_sec, t_step, mem = _estimate_run(
            train_files, srcs, inp, dev, 2,
            lambda Xs, bs: C.train_transcoder(Xs[:, 0], Xs[:, 1], n_feat, inp.k, 50, inp.lr, bs, dev, skip=inp.skip, seed=inp.seed), vision=True)
        txt = _estimate_text(f"vision transcoder {what} ({n_feat} features, k={inp.k}, {len(train_files)} pictures)",
                             n_exp, collect_sec, t_step, inp.steps, mem, dev)
        return _estimate_result(txt, Xs, n_exp, collect_sec, t_step, mem)

    all_srcs = list(dict.fromkeys([(L_, s_, "base") for L_ in layers for s_ in (inp.in_site, inp.out_site)] if len(layers) > 1 else srcs))
    pairs = [(L_, s_) for L_, s_, _ in all_srcs]
    X_all, _, info = VA.collect(train_files, pairs, max_patches=inp.max_tokens, ctx=ctx)
    H_all, _, _ = VA.collect(held, pairs)
    ctx.log(f"collected {len(X_all)} patches from {info['n_images']} pictures ({VA.grid_text(info)}), {len(H_all)} held-out patches")
    results = []
    for n, L_ in enumerate(layers):
        lo_ = L_ if inp.out_layer < 0 else inp.out_layer
        cols = [all_srcs.index((L_, inp.in_site, "base")), all_srcs.index((lo_, inp.out_site, "base"))]
        if len(layers) > 1:
            ctx.log(f"transcoder {n + 1} of {len(layers)}: vision block {L_}")
        one = inp.model_copy(update={"layer": L_, "name": f"{inp.name}_B{L_}" if inp.name and len(layers) > 1 else inp.name})
        results.append(_train_one_transcoder(one, ctx, lo_, _drop_outliers(X_all[:, cols]), _drop_outliers(H_all[:, cols]), held, span, dev,
                                             vision=True))
    if len(results) == 1:
        return results[0]
    return {"text": "\n\n".join(r["text"] for r in results), "plots": [pl for r in results for pl in r["plots"]],
            "data": {f"B{L_}": r["data"] for L_, r in zip(layers, results)}, "artifacts": [a for r in results for a in r["artifacts"]],
            "table": P.table(["metric"] + [f"B{L_}" for L_ in layers],
                             [[row[0]] + [r["table"]["rows"][i][1] for r in results] for i, row in enumerate(results[0]["table"]["rows"])])}


@torch.no_grad()
def _eval_vision_transcoder(tc, out_layer: int, out_site: str, held: list, dev) -> dict:
    """What the language model would see: the projector's output on held-out pictures, with the vision block's MLP replaced by the
    transcoder vs zeroed. Reported as relative L2 error per patch against the unedited run."""
    tc = tc.to(dev).eval().requires_grad_(False)
    rep = Intervention("tc_replace", out_layer, out_site, "all", {"tc": tc})
    zero = Intervention("zero", out_layer, out_site, "all", {})
    key = [(0, "proj_out")]
    er, ez, n = [], [], 0
    for enc in VA.encoded_batches(held, 4):
        # one row per real projector token of the batch (no padding)
        base, a, z = (torch.cat(list(VA.capture(enc, key, extra=e)[key[0]])) for e in ([], [rep], [zero]))
        den = base.norm(dim=-1).clamp(min=1e-6)
        er.append(((a - base).norm(dim=-1) / den).flatten())
        ez.append(((z - base).norm(dim=-1) / den).flatten())
    er, ez = torch.cat(er), torch.cat(ez)
    return {"rel_err_replace": float(er.mean()), "rel_err_zero_mlp": float(ez.mean()), "n_texts": len(held)}


def _drop_outliers(X: torch.Tensor, outlier_x: float = 8.0) -> torch.Tensor:
    """The norm filter of collect_aligned, applied per layer pair so a joint run trains on the same tokens as a single run."""
    norms = X.float().norm(dim=-1)
    return X[(norms <= outlier_x * norms.median(0).values).all(1)]


def _train_one_transcoder(inp: TCIn, ctx, lo: int, X: torch.Tensor, Xh: torch.Tensor, held: list, span: bool, dev, vision: bool = False) -> dict:
    d = X.shape[-1]
    n_feat = d * inp.expansion
    unit = "patches" if vision else "tokens"
    blk = "vision block " if vision else "L"
    what = (f"{blk}{inp.layer} {inp.in_site} -> {blk}{lo} {inp.out_site}" if span else f"{blk}{inp.layer}") + (" + skip" if inp.skip else "")
    ctx.log(f"collected {len(X)} {unit}")
    tc, hist, met = C.train_transcoder(X[:, 0], X[:, 1], n_feat, inp.k, inp.steps, inp.lr, inp.batch, dev, ctx, skip=inp.skip, seed=inp.seed)
    n_tok = int(len(X))
    del X
    sname = (f"tc_B{inp.layer}" if vision else f"tc_L{inp.layer}")
    cfg = {"layer": inp.layer, "out_layer": lo, "in_site": inp.in_site, "out_site": inp.out_site, "skip": inp.skip,
           "model": SESSION.source, "dataset": inp.dataset, "condition": inp.condition, "n_tokens": n_tok,
           "expansion": inp.expansion, "seed": inp.seed, **({"modality": "vision"} if vision else {}),
           "name": inp.name or (sname + (f"{inp.in_site}-{'B' if vision else 'L'}{lo}{inp.out_site}" if span else "") + ("_skip" if inp.skip else "")
                                + f"_{inp.condition.replace(':', '').replace('+', '_')}_{inp.dataset}")}
    tc.cfg.update(cfg)
    tc.cfg["site"] = inp.in_site
    aid, folder = _new_artifact_dir("transcoder", cfg["name"], {**cfg, "k": inp.k, "d_sae": n_feat, **met}, SESSION.source)
    tc.save(folder)

    ctx.log("evaluating on held-out pictures" if vision else "evaluating on held-out texts")
    ev_held = _heldout_ev(tc, Xh, dev)
    if vision:
        ev = _eval_vision_transcoder(tc, lo, inp.out_site, held, dev)
        ratio = ev["rel_err_replace"] / max(ev["rel_err_zero_mlp"], 1e-12)
        ev.update(kl_replace=ev["rel_err_replace"], kl_zero_mlp=ev["rel_err_zero_mlp"])     # same keys as the text run, so UI readers keep working
    else:
        ev = _eval_transcoder(tc, lo, inp.out_site, inp.condition, held, inp.max_length, dev)
        ratio = ev["kl_replace"] / max(ev["kl_zero_mlp"], 1e-12)
    steps_x = [round((i + 1) * inp.steps / len(hist["fvu"])) for i in range(len(hist["fvu"]))]
    plot = P.lines({"val FVU (1 - explained variance)": hist["fvu"], "never-fired fraction": hist["dead_frac"]},
                   x=steps_x, title="transcoder training", xlabel="step")
    res = {"artifact": aid, "val_explained_variance": met["val_explained_variance"], "heldout_explained_variance": ev_held,
           "kl_replace": ev["kl_replace"], "kl_zero_mlp": ev["kl_zero_mlp"], "kl_ratio": ratio, "n_tokens": n_tok,
           "n_heldout_texts": ev["n_texts"], "never_fired": met["never_fired_last_window"]}
    if vision:
        res.update(rel_err_replace=ev["rel_err_replace"], rel_err_zero_mlp=ev["rel_err_zero_mlp"], n_heldout_images=ev["n_texts"])
    res.update({k: met[k] for k in ("skip_only_explained_variance", "sparse_only_explained_variance") if k in met})
    db.q("UPDATE artifacts SET meta=? WHERE id=?", (json.dumps({**cfg, "k": inp.k, "d_sae": n_feat, **res}), aid))
    skip_txt = (f"\nskip term: alone it explains {met['skip_only_explained_variance']:.3f} of the variance, the sparse "
                f"features alone (without the skip) {met['sparse_only_explained_variance']:.3f}, both together "
                f"{met['val_explained_variance']:.3f} (the sparse features add {met['val_explained_variance'] - met['skip_only_explained_variance']:+.3f} "
                f"on top of the skip term)"
                if inp.skip else "")
    if vision:
        txt = (f"vision transcoder artifact {aid}: {what}, {n_feat} features, k={inp.k}, {n_tok} patches.\n"
               f"explained variance of {inp.out_site}: val {met['val_explained_variance']:.3f}, held-out pictures {ev_held:.3f}\n"
               f"what the language model would see (projector output, {ev['n_texts']} held-out pictures, mean relative error per patch): "
               f"MLP replaced by transcoder {ev['rel_err_replace']:.4f}  vs  MLP zero-ablated {ev['rel_err_zero_mlp']:.4f}  "
               f"(transcoder = {ratio:.1%} of the damage of deleting the MLP)\n"
               f"never-fired features in the last window: {met['never_fired_last_window']:.1%}" + skip_txt)
        rows = [["val explained variance", round(met["val_explained_variance"], 4)], ["held-out explained variance", round(ev_held, 4)],
                ["projector rel. error, MLP replaced", round(ev["rel_err_replace"], 5)],
                ["projector rel. error, MLP zeroed", round(ev["rel_err_zero_mlp"], 5)]]
    else:
        txt = (f"transcoder artifact {aid}: {what}, {n_feat} features, k={inp.k}, {n_tok} tokens, "
               f"condition {inp.condition}.\n"
               f"explained variance of mlp_out: val {met['val_explained_variance']:.3f}, held-out texts {ev_held:.3f}\n"
               f"next-token KL on {ev['n_texts']} held-out texts (mean/token): MLP replaced by transcoder {ev['kl_replace']:.4f}  vs  "
               f"MLP zero-ablated {ev['kl_zero_mlp']:.4f}  (transcoder = {ratio:.1%} of the damage of deleting the MLP)\n"
               f"never-fired features in the last window: {met['never_fired_last_window']:.1%}" + skip_txt)
        rows = [["val explained variance", round(met["val_explained_variance"], 4)], ["held-out explained variance", round(ev_held, 4)],
                ["KL replace", round(ev["kl_replace"], 5)], ["KL zero-ablate MLP", round(ev["kl_zero_mlp"], 5)]]
    del tc
    _free()
    return {"text": txt, "plots": [plot], "data": res, "artifacts": [aid], "table": P.table(["metric", "value"], rows)}


# =====================================================================================
# crosscoder feature browsing (shared helpers)
# =====================================================================================
TOPN = 3
PICTURED = 8                    # features whose pictures the browsers draw


@torch.no_grad()
def _feature_stats(cc, X: torch.Tensor, dev, bs: int = 2048, layer: int | None = None) -> dict:
    """Per feature: firing frequency, mean activation when firing, top-3 token indices (into the toks list).
    layer: CLT source layer (X is then (N, d) MLP inputs of that layer)."""
    n = cc.cfg["d_sae"]
    cc = cc.to(dev)
    enc = cc.encode if layer is None else (lambda x: cc.encode(layer, x))
    cnt = torch.zeros(n, device=dev)
    tot = torch.zeros(n, device=dev)
    tv = torch.full((TOPN, n), -1.0, device=dev)
    ti = torch.zeros((TOPN, n), dtype=torch.long, device=dev)
    for i in range(0, len(X), bs):
        z = enc(X[i:i + bs].to(dev).float())
        cnt += (z > 0).sum(0)
        tot += z.sum(0)
        v, ix = z.topk(min(TOPN, len(z)), dim=0)
        cv = torch.cat([tv, v])
        ci = torch.cat([ti, ix + i])
        tv, sel = cv.topk(TOPN, dim=0)
        ti = ci.gather(0, sel)
    return {"freq": (cnt / len(X)).cpu(), "mean_act": (tot / cnt.clamp(min=1)).cpu(),
            "top_val": tv.cpu(), "top_idx": ti.cpu().to(torch.int64)}


def _save_browse(folder: Path, stats: dict, texts: list[str], toks: list, max_length: int):
    save_file({k: v.contiguous() for k, v in stats.items()}, str(folder / "feat_stats.safetensors"))
    n_used = max((t[0] for t in toks), default=-1) + 1
    (folder / "texts.json").write_text(json.dumps({"texts": texts[:n_used], "max_length": max_length,
                                                    "toks": [list(t) for t in toks]}))


def _stack_vectors(sources) -> list[tuple[str, torch.Tensor]]:
    """Vectors of the stacks referenced by the source conditions (add / set_proj / ablate_dir ... with a 'vector')."""
    from .train import _load_stack_ivs
    out, seen = [], set()
    for _, _, c in sources:
        for sid in parse_condition(c)["stacks"]:
            if sid in seen:
                continue
            seen.add(sid)
            for iv in _load_stack_ivs(sid):
                v = iv.params.get("vector")
                if isinstance(v, torch.Tensor):
                    tag = iv.params.get("direction") or iv.label or iv.kind
                    out.append((f"cos {tag} (stack {sid} {iv.kind}@L{iv.layer})", v.detach().float().cpu().flatten()))
    return out


def _cosines(cc, A: int, B: int, vecs) -> list[torch.Tensor]:
    """(n_feat,) cosine of (decoder_B - decoder_A) in model space with each vector."""
    sc = cc.cfg["scales"]
    Wd = cc.W_dec.detach().cpu()
    diff = Wd[:, B] / sc[B] - Wd[:, A] / sc[A]
    diff = diff / diff.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return [diff @ (v / v.norm().clamp(min=1e-12)) for _, v in vecs]


class _Contexts:
    """Token contexts: a token row -> text with the token marked [[like this]]."""

    def __init__(self, texts: list[str], max_length: int, toks: list):
        self.texts, self.max_length, self.toks = texts, max_length, toks
        self._ids: dict[int, list[int]] = {}

    def _text_ids(self, ti: int) -> list[int]:
        if ti not in self._ids:
            self._ids[ti] = SESSION.encode(self.texts[ti], max_length=self.max_length)["input_ids"][0].tolist()
        return self._ids[ti]

    pic = None              # core.coders.PictureData of a dictionary trained on an image model

    def context(self, tok_row: int, left: int = 5, right: int = 2) -> str:
        if self.pic:
            return self.pic.where(tok_row)
        ti, pos, _ = self.toks[tok_row]
        ids = self._text_ids(ti)
        parts = []
        for p in range(max(0, pos - left), min(len(ids), pos + right + 1)):
            s = _clean(SESSION.tok.decode([ids[p]]))
            parts.append(f"[[{s}]]" if p == pos else s)
        return "".join(parts)


class _Browse(_Contexts):
    """Saved crosscoder + its browse data (feature stats, texts, tokens)."""

    def __init__(self, aid: int):
        a = db.get_artifact(aid)
        if a["type"] != "crosscoder":
            raise ValueError(f"artifact {aid} is type {a['type']!r}, not 'crosscoder'")
        self.aid, self.folder = aid, Path(a["path"])
        self.cc = C.load_crosscoder(aid, "cpu")
        self.stats = load_file(str(self.folder / "feat_stats.safetensors"))
        self.sources = [tuple(s) for s in self.cc.cfg["sources"]]
        if (self.folder / "pictures.json").exists():
            self.pic = C.PictureData(self.folder)
            return super().__init__([], 0, [])
        if _picture():
            raise ValueError(f"crosscoder {aid} was trained on a language model: load that model to browse it")
        j = json.loads((self.folder / "texts.json").read_text())
        super().__init__(j["texts"], j["max_length"], j["toks"])

    def select(self, mode: str, n: int, A: int = 0, B: int = 1) -> tuple[list[int], str]:
        freq = self.stats["freq"]
        rn = self.cc.rel_norms()
        alive = freq > 0
        m = mode.strip().lower()
        if m == "aligned":
            vecs = _stack_vectors(self.sources)
            if not vecs or rn.shape[1] != 2:
                raise ValueError("aligned needs a 2-source crosscoder whose conditions reference a stack with a vector")
            c = _cosines(self.cc, A, B, vecs)[0]
            score = torch.where(alive, c, torch.full_like(c, -2.0))
            return score.topk(min(n, int(alive.sum()))).indices.tolist(), m
        if m in ("b_only", "a_only", "shared"):
            if rn.shape[1] != 2:
                raise ValueError("b_only / a_only / shared need a 2-source crosscoder; give feature ids instead")
            rb = rn[:, B]
            norm_own = self.cc.W_dec.detach().norm(dim=-1)
            if m == "b_only":
                mask, score = rb > 0.9, norm_own[:, B] * freq
            elif m == "a_only":
                mask, score = rb < 0.1, norm_own[:, A] * freq
            else:
                mask, score = (rb > 0.3) & (rb < 0.7), freq.clone()
            mask = mask & alive
            if m in ("b_only", "a_only") and not int(mask.sum()):
                # nothing passes the hard threshold: still show the features that lean furthest that way, and say so
                lean = torch.where(alive, rb if m == "b_only" else 1 - rb, torch.full_like(rb, -1.0))
                side, thr = ("B", "> 0.9") if m == "b_only" else ("A", "< 0.1")
                return lean.topk(min(n, int(alive.sum()))).indices.tolist(), \
                    (f"{m}: NO feature has rel_norm B {thr} (max {float(rb[alive].max()):.2f}, min {float(rb[alive].min()):.2f}); "
                     f"showing the {n} that lean most toward {side} instead")
            score = torch.where(mask, score, torch.full_like(score, -1.0))
            k = min(n, int(mask.sum()))
            return score.topk(k).indices.tolist() if k else [], m
        try:
            ids = [int(x) for x in mode.replace(",", " ").split()]
        except ValueError:
            raise ValueError("mode must be b_only | a_only | shared | aligned | a list of feature ids like '3, 17, 25'")
        bad = [i for i in ids if not 0 <= i < self.cc.cfg["d_sae"]]
        if bad:
            raise ValueError(f"feature ids out of range: {bad}")
        return ids, "ids"

    def table(self, feats: list[int], A: int = 0, B: int = 1):
        vecs = _stack_vectors(self.sources)
        cos = _cosines(self.cc, A, B, vecs) if self.cc.cfg["n_sources"] == 2 else []
        rn = self.cc.rel_norms()
        cols = ["feature", "rel_norm" + (" (B)" if rn.shape[1] == 2 else "s"), "freq", "mean act"] + [l for l, _ in vecs] + \
               ["top ctx 1", "top ctx 2", "top ctx 3"]
        rows = []
        for f in feats:
            relv = round(float(rn[f, B]), 3) if rn.shape[1] == 2 else [round(float(x), 2) for x in rn[f]]
            ctxs = [self.context(int(self.stats["top_idx"][j, f])) if float(self.stats["top_val"][j, f]) > 0 else ""
                    for j in range(TOPN)]
            rows.append([f, relv, round(float(self.stats["freq"][f]), 5), round(float(self.stats["mean_act"][f]), 3)] +
                        [round(float(c[f]), 3) for c in cos] + ctxs)
        return P.table(cols, rows), [(l, c) for (l, _), c in zip(vecs, cos)]


def _diff_summary(br: _Browse, n: int = 15) -> tuple[str, list, dict]:
    """Model-diffing summary for a 2-source crosscoder: histogram, counts, B-only / A-only tables."""
    rn = br.cc.rel_norms()
    alive = br.stats["freq"] > 0
    rb = rn[:, 1][alive]
    counts = {"alive": int(alive.sum()), "a_only(<0.1)": int((rb < 0.1).sum()), "shared(0.3-0.7)": int(((rb > 0.3) & (rb < 0.7)).sum()),
              "b_only(>0.9)": int((rb > 0.9).sum())}
    plot = P.hist(rb.tolist(), "rel_norm of source B per alive feature (0 = A only, 0.5 = shared, 1 = B only)", "rel_norm B", 50)
    out = {"counts": counts, "plots": [plot], "tables": []}
    lines = [f"features alive on the training tokens: {counts['alive']} of {br.cc.cfg['d_sae']}; "
             f"A-only (<0.1) {counts['a_only(<0.1)']}, shared (0.3-0.7) {counts['shared(0.3-0.7)']}, B-only (>0.9) {counts['b_only(>0.9)']}"]
    cos_summary = {}
    sc = br.cc.cfg["scales"]
    bd = (br.cc.b_dec[1] / sc[1] - br.cc.b_dec[0] / sc[0]).detach().cpu()
    out["bias_shift"] = {"norm": float(bd.norm())}
    lines.append(f"bias shift (b_dec B - b_dec A, model space): norm {float(bd.norm()):.3f}"
                 + (" (bias frozen shared, so ~0 by construction)" if br.cc.cfg.get("shared_bias") else ""))
    for lab, v in _stack_vectors(br.sources):
        c = float(bd @ v / bd.norm().clamp(min=1e-12) / v.norm().clamp(min=1e-12))
        out["bias_shift"][lab] = c
        lines.append(f"  {lab} with the bias shift: {c:.3f}")
    for mode in ("b_only", "a_only"):
        feats, _ = br.select(mode, n)
        tab, cs = br.table(feats)
        out["tables"].append(tab)
        for lab, c in cs:
            if feats:
                vals = [float(c[f]) for f in feats]
                cos_summary[f"{mode}: {lab}"] = {"top_mean": sum(vals) / len(vals), "top_max": max(vals), "top_min": min(vals)}
        lines.append(f"top {len(feats)} {mode} features (by own-source decoder norm x frequency) in table "
                     f"{'1' if mode == 'b_only' else '2'}")
    # how many of ALL B-only features point along the stack vector?
    vecs = _stack_vectors(br.sources)
    if vecs:
        cs = _cosines(br.cc, 0, 1, vecs)
        bmask = (rn[:, 1] > 0.9) & (br.stats["freq"] > 0)
        for (lab, _), c in zip(vecs, cs):
            if bmask.any():
                cb = c[bmask]
                cos_summary[f"all B-only: {lab}"] = {"mean": float(cb.mean()), "frac_cos_gt_0.3": float((cb > 0.3).float().mean()),
                                                   "n": int(bmask.sum())}
                lines.append(f"{lab}: over all {int(bmask.sum())} B-only features, mean cosine {float(cb.mean()):.3f}, "
                             f"{float((cb > 0.3).float().mean()):.0%} above 0.3")
    if vecs:
        feats, _ = br.select("aligned", n)
        tab, _ = br.table(feats)
        out["tables"].append(tab)
        lines.append(f"table 3: the {len(feats)} features whose decoder difference (B - A) is most aligned with '{vecs[0][0]}' "
                     f"(a dense shift often shows up here rather than as B-only features)")
    out["cos"] = cos_summary
    return "\n".join(lines), out, counts


# =====================================================================================
# 2. train_crosscoder
# =====================================================================================
class CCIn(_PictureTrain):
    sources: str = Field("14 resid_post base\n20 resid_post base",
                         description="one per line: '<layer> <site> <condition>'; two sources = model diffing (A, B)",
                         json_schema_extra={"multiline": True})
    dataset: str = Field("corpus_mix", json_schema_extra={"choices": "datasets", "picture_default": "picture_prompts"})
    n_texts: int = Field(1500, json_schema_extra={"picture_default": 64})
    max_tokens: int = 60000
    max_length: int = Field(64, json_schema_extra=LM)
    expansion: int = 4
    k: int = 32
    steps: int = 3000
    lr: float = 1e-3
    batch: int = 1024
    shared_bias: bool = Field(True, description="one frozen bias for all sources, so a constant shift between them (a steering "
                                                "'add') must be carried by B-only features. Off: per-source biases absorb it "
                                                "and the shift shows up only in the 'bias shift' line.")
    seed: int = Field(0, description="same seed and data = same result")
    confirm: bool = Field(False, description="False = only ESTIMATE time + GPU memory (sample + 50 steps). Tick to train.")
    name: str = ""


@tool("train_crosscoder", GROUP, "Train crosscoder",
      "One sparse dictionary over several (layer, site, condition) sources. With 2 sources it is model diffing: which "
      "features exist only in the edited model, and do they align with the steering vector? Estimate first (confirm off).",
      CCIn, long=True, kinds=KINDS)
def train_crosscoder_tool(inp: CCIn, ctx):
    SESSION.require()
    sources = C.parse_sources(inp.sources)
    if len(sources) < 2:
        raise ValueError("need at least two sources (one per line: '<layer> <site> <condition>')")
    for L, s, c in sources:
        _check_layer(L)
        parse_condition(c)
    dev = _dev()
    S, picture, sample = len(sources), _picture(), None
    if picture:
        PA.require()
        sources = [(*PA.check_point(L, s), c) for L, s, c in sources]
        train_texts, _, gen, per = _picture_data(inp)
        names = [f"layer {L} {s}" for L, s, _ in sources]
        n_feat = SESSION.site_dim(sources[0][1], sources[0][0]) * inp.expansion

        def sample(ps):
            cols = C.collect_pictures(ps, sources, **gen)[0]
            C.same_width(cols, names)
            return torch.stack(cols, 1)
    else:
        n_feat = SESSION.d_model * inp.expansion
        train_texts, _ = _split_texts(inp.dataset, inp.n_texts)

    if not inp.confirm:                                                   # ---- estimate
        Xs, n_exp, collect_sec, t_step, mem = _estimate_run(
            train_texts, sources, inp, dev, S,
            lambda Xs, bs: C.train_crosscoder(Xs, n_feat, inp.k, 50, inp.lr, bs, dev, shared_bias=inp.shared_bias, seed=inp.seed),
            sample=sample)
        txt = _estimate_text(f"crosscoder over {S} sources ({n_feat} features, k={inp.k})", n_exp, collect_sec, t_step,
                             inp.steps, mem, dev, "  (collection runs the model once per distinct condition per text)")
        return _estimate_result(txt, Xs, n_exp, collect_sec, t_step, mem)

    if picture:
        cols, refs, info, pictures = C.collect_pictures(train_texts, sources, per, ctx=ctx, **gen)
        C.same_width(cols, names)
        everything = torch.stack(cols, 1)
        X = everything[C.sample_rows(len(everything), inp.max_tokens, inp.seed)]
        toks = []
        ctx.log(f"collected {len(everything)} places x {S} sources, training on {len(X)}")
    else:
        X, toks, st = C.collect_aligned(train_texts, sources, inp.max_tokens, inp.max_length, ctx=ctx)
        ctx.log(f"collected {st['n_tokens']} tokens x {S} sources ({st['dropped_outliers']} outliers dropped)")
    cc, hist, met = C.train_crosscoder(X, n_feat, inp.k, inp.steps, inp.lr, inp.batch, dev, ctx, shared_bias=inp.shared_bias, seed=inp.seed)
    cc.cfg.update({"name": inp.name or "cc_" + "_".join(f"L{L}{s.split('_')[0]}{'' if c == 'base' else '-' + c.replace(':', '')}"
                                                         for L, s, c in sources),
                   "sources": [list(s) for s in sources], "model": SESSION.source, "dataset": inp.dataset,
                   "n_tokens": int(len(X)), "expansion": inp.expansion, "seed": inp.seed,
                   **({"modality": "picture", "picture": gen} if picture else {})})
    stats = _feature_stats(cc, everything if picture else X, dev)
    n_tok = int(len(X))
    mean_shift = None
    if S == 2:                                  # data-based shift B - A (model space), independent of the crosscoder
        sh = (X[:, 1].float() - X[:, 0].float()).mean(0)
        mean_shift = {"norm": float(sh.norm()), "mean_norm_A": float(X[:, 0].float().norm(dim=-1).mean())}
        for lab, v in _stack_vectors(sources):
            mean_shift[lab] = float(sh @ v / sh.norm().clamp(min=1e-12) / v.norm().clamp(min=1e-12))
    aid, folder = _new_artifact_dir("crosscoder", cc.cfg["name"],
                                    {k: cc.cfg[k] for k in ("sources", "k", "model", "dataset", "n_tokens", "d_sae", "seed")}, SESSION.source)
    cc.save(folder)
    if picture:
        save_file({k: v.contiguous() for k, v in stats.items()}, str(folder / "feat_stats.safetensors"))
        C.save_codes(folder, {"": (cc.encode, everything)}, inp.k, refs, info, pictures)
        del everything
    else:
        _save_browse(folder, stats, train_texts, toks, inp.max_length)
    del X
    ev = met["val_explained_variance_per_source"]
    steps_x = [round((i + 1) * inp.steps / len(hist["fvu_mean"])) for i in range(len(hist["fvu_mean"]))]
    plots = [P.lines({"val FVU (mean over sources)": hist["fvu_mean"], "never-fired fraction": hist["dead_frac"]},
                     x=steps_x, title="crosscoder training", xlabel="step")]
    lines = [f"crosscoder artifact {aid}: {S} sources, {n_feat} features, k={inp.k}, {n_tok} tokens."]
    lines += [f"  source {i} (L{L} {s} {c}): explained variance {ev[i]:.3f}" for i, (L, s, c) in enumerate(sources)]
    res = {"artifact": aid, "explained_variance": ev, "n_tokens": n_tok, "never_fired": met["never_fired_last_window"]}
    out = {"artifacts": [aid], "data": res}
    del cc
    if S == 2:
        br = _Browse(aid)
        txt, d_out, counts = _diff_summary(br)
        lines.append(txt)
        lines.append("mean activation shift B - A over the tokens: " + ", ".join(f"{k} {v:.3f}" for k, v in mean_shift.items()))
        res["mean_shift"] = mean_shift
        plots += d_out["plots"]
        res.update(counts=counts, cosines=d_out["cos"], bias_shift=d_out["bias_shift"])
        out["table"] = d_out["tables"][0]
        out["table2"] = d_out["tables"][1]
        if len(d_out["tables"]) > 2:
            out["tables"] = [d_out["tables"][2]]
    _free()
    out.update(text="\n".join(lines), plots=plots)
    return out


# =====================================================================================
# 3. crosscoder_features
# =====================================================================================
class CFIn(BaseModel):
    crosscoder: int = Field(..., description="crosscoder artifact", json_schema_extra={"choices": "artifacts:crosscoder"})
    mode: str = Field("b_only", description="b_only | a_only | shared | aligned (decoder difference closest to the stack "
                      "vector) | contrast (fires most on dataset_a vs dataset_b) | feature ids ('3, 17, 25')")
    n: int = 20
    dataset_a: str = Field("", description="optional: compare each feature's mean activation on these texts ...",
                           json_schema_extra={"optional": True, "choices": "datasets"})
    dataset_b: str = Field("", description="... vs these texts (e.g. harmful vs harmless prompts)",
                           json_schema_extra={"optional": True, "choices": "datasets"})
    last_n: int = Field(8, json_schema_extra=LM, description="contrast: only the last N tokens of each text (0 = all); for chat prompts the "
                        "last tokens are the template after the instruction, where e.g. refusal is decided")
    max_texts: int = 120
    direction: str = Field("", description="optional: cosine of each feature's decoder (per source) with this direction, "
                           "e.g. vector:<id>", json_schema_extra={"optional": True, "choices": "directions"})


def _dataset_acts(br: "_Browse", name: str, last_n: int, max_texts: int, ctx) -> torch.Tensor:
    """Mean crosscoder feature activation over the last `last_n` tokens of each text in `name` -> (n_feat,)"""
    texts = D.texts(name, max_texts)
    if br.pic:                                      # prompts: every place of their pictures
        if not _picture():
            raise ValueError("load the image model this crosscoder was trained on to compare two datasets")
        cols = C.collect_pictures([t for t in texts if t and t.strip()], list(br.sources), ctx=ctx, **br.cc.cfg["picture"])[0]
        Xk = torch.stack(cols, 1)
    else:
        X, toks, _ = C.collect_aligned(texts, list(br.sources), max_tokens=10 ** 9, max_length=br.max_length,
                                       outlier_x=1e9, ctx=ctx)
        last = {}
        for ti, pos, _ in toks:
            last[ti] = max(last.get(ti, 0), pos)
        Xk = X[torch.tensor([last_n <= 0 or pos > last[ti] - last_n for ti, pos, _ in toks])]
    cc = br.cc.to(SESSION.device)
    tot = torch.zeros(cc.cfg["d_sae"])
    for i in range(0, len(Xk), 2048):
        tot += cc.encode(Xk[i:i + 2048].to(SESSION.device)).float().sum(0).cpu()
    br.cc.to("cpu")
    return tot / max(len(Xk), 1)


@tool("crosscoder_features", GROUP, "Crosscoder features",
      "Browse a crosscoder: B-only / A-only / shared features (2 sources) or explicit ids, with top contexts and "
      "cosine with the stack vectors of its conditions.", CFIn, needs_model=True, long=True, kinds=KINDS)
def crosscoder_features(inp: CFIn, ctx):
    SESSION.require()
    br = _Browse(inp.crosscoder)
    m_ = inp.mode.strip().lower()
    acts = {}
    if inp.dataset_a and inp.dataset_b:
        acts = {"a": _dataset_acts(br, inp.dataset_a, inp.last_n, inp.max_texts, ctx),
                "b": _dataset_acts(br, inp.dataset_b, inp.last_n, inp.max_texts, ctx)}
    if m_ == "contrast":
        if not acts:
            raise ValueError("mode contrast needs dataset_a and dataset_b")
        score = acts["a"] - acts["b"]
        feats, m = score.topk(inp.n).indices.tolist(), "contrast"
    else:
        feats, m = br.select(inp.mode, inp.n)
    tab, cs = br.table(feats)
    txt = f"crosscoder {inp.crosscoder}: {len(feats)} features ({m})"
    if acts and inp.dataset_a == inp.dataset_b:
        txt += (f"\nnote: dataset_a and dataset_b are both '{inp.dataset_a}', so every contrast difference is 0 by "
                "construction; pick two different sets (e.g. harmful vs harmless prompts)")
    extra_cols, extra = [], {f: [] for f in feats}
    if acts:
        extra_cols += [f"mean act on {inp.dataset_a}", f"mean act on {inp.dataset_b}"]
        for f in feats:
            extra[f] += [round(float(acts["a"][f]), 3), round(float(acts["b"][f]), 3)]
        d = acts["a"] - acts["b"]
        rn = br.cc.rel_norms()
        if rn.shape[1] == 2:
            alive = br.stats["freq"] > 0
            rb = rn[:, 1]
            groups = {"A-only-ish (rel_norm<0.3)": (rb < 0.3) & alive, "shared (0.3-0.7)": (rb >= 0.3) & (rb <= 0.7) & alive,
                      "B-only-ish (>0.7)": (rb > 0.7) & alive}
            over = "every place" if br.pic else f"last {inp.last_n} tokens"
            txt += f"\ncontrast {inp.dataset_a} - {inp.dataset_b} ({over}), by group:"
            for g, mk in groups.items():
                if int(mk.sum()):
                    top = d[mk].topk(min(5, int(mk.sum()))).values
                    txt += (f"\n  {g}: {int(mk.sum())} features; largest differences {[round(float(x), 3) for x in top]}")
    if inp.direction:
        from ..core.vectors import resolve_direction
        u = resolve_direction(inp.direction)
        u = u / u.norm()
        for s in range(br.cc.cfg["n_sources"]):
            extra_cols.append(f"cos {inp.direction} (source {s})")
            for f in feats:
                dv = br.cc.decoder_dir(f, s).float()
                extra[f].append(round(float(dv @ u / dv.norm().clamp(min=1e-9)), 3))
        Wd = torch.stack([br.cc.W_dec.detach()[:, s] / br.cc.cfg["scales"][s] for s in range(br.cc.cfg["n_sources"])], 1)
        cos_all = (Wd @ u) / Wd.norm(dim=-1).clamp(min=1e-9)                # (n_feat, S)
        best = cos_all.abs().max(1).values.topk(5)
        txt += (f"\nfeatures whose decoder is most aligned with {inp.direction}: "
                + ", ".join(f"#{int(i)} (|cos| {float(v):.2f}, rel_norm B {float(br.cc.rel_norms()[int(i), -1]):.2f})"
                            for v, i in zip(best.values, best.indices)))
    if extra_cols:
        tab = {"columns": tab["columns"][:4] + extra_cols + tab["columns"][4:],
               "rows": [r[:4] + extra[r[0]] + r[4:] for r in tab["rows"]]}
    for lab, c in cs:
        if feats:
            vals = [float(c[f]) for f in feats]
            txt += f"\n{lab}: mean {sum(vals) / len(vals):.3f}, max {max(vals):.3f}"
    res = {"text": txt, "table": tab, "data": {"features": feats,
                                               "acts": {k: v.tolist() for k, v in acts.items()} if acts else None}}
    if br.pic:
        # each feature over the pictures of the condition where its decoder is largest
        conds = list(dict.fromkeys(c for _, _, c in br.sources))
        rn, plots, examples = br.cc.rel_norms(), [], {}
        for f in feats[:PICTURED]:
            c = conds.index(br.sources[int(rn[f].argmax())][2])
            got, examples[f] = picture_feature(br.pic.acts(c), br.pic.z(f), f, 5)
            plots += got
        res["plots"] = plots
        res["data"]["pictures"] = examples
        if len(feats) > PICTURED:
            res["text"] += f"\npictures are drawn for the first {PICTURED} features; give ids in mode to see others"
    return res
