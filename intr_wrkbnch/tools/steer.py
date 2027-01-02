"""Steering tools: build directions, steer with calibrated per-layer curves, sweep
coefficients, and inspect what the stack did.

Directions are saved as 'vector' artifacts (core.vectors) and pushed to the shared
intervention stack as 'add' / 'set_proj' interventions. On image UNets and text-to-image
transformers the four tools run tools/steer_pictures.py instead.
"""
from __future__ import annotations

import json
import math
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core import datasets as D
from ..core import db
from ..core import plots as P
from ..core.conditions import condition
from ..core.gen import forward, format_prompt, generate, target_logprob
from ..core.hooks import STACK, Intervention
from ..core.persist import pack_item, unpack_item
from ..core.registry import tool
from ..core.session import SESSION
from ..core.vectors import load_vector, resolve_direction, save_vector
from .stack import AddIn, parse_curve, parse_layers, parse_positions, scale_params, expert_item

SITE = "resid_post"
Pos = Field("last", description="all | last | prompt | gen | 3,4,-1")


PICTURE = ("unet", "dit")
KINDS = ("lm", "unet", "dit")
_LM = {"on": "lm"}                      # form fields for one side only
_PIC = {"on": "picture"}
_SEED = Field(0, ge=0, le=2**63 - 1, description="pictures: seed of the starting noise", json_schema_extra=_PIC)
_STEPS = Field(0, ge=0, le=1000, description="pictures: denoising steps, 0 = the model's own", json_schema_extra=_PIC)
_SIZE = Field(0, ge=0, description="pictures: side of the picture in pixels, 0 = the model's own", json_schema_extra=_PIC)
_GUIDANCE = Field(-1.0, ge=-1, le=20, description="pictures: how strongly the prompt steers, -1 = the model's own",
                  json_schema_extra=_PIC)


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp(min=1e-8)


def _site(s: str) -> str:
    return s if s in ("resid_post", "resid_pre", "attn_out", "mlp_out") else SITE


def _pos_idx(spec, T: int) -> list[int]:
    """Prompt token indices that a positions spec touches (used for calibration/measurement).
    'gen' touches no prompt token, so the last prompt token stands in as a proxy."""
    if spec in ("all", "prompt"):
        return list(range(T))
    if spec in ("last", "gen"):
        return [T - 1]
    return sorted({(p if p >= 0 else T + p) for p in spec if -T <= p < T}) or [T - 1]


def _acts(text: str, layers: list[int], site: str = SITE, extra=None, chat=False):
    """{layer: (T, d)} captured after any edits (stack OFF)."""
    _, cap, _ = forward(text, use_stack=False, extra=extra, capture=[(l, site) for l in layers], chat=chat)
    return {l: cap[(l, site)] for l in layers}


def _proj_mean(h: torch.Tensor, u: torch.Tensor, idx: list[int]) -> float:
    return float((h[idx] @ u).mean())


# =====================================================================
# 1. make_direction
# =====================================================================
def _vec_for(text: str, layer: int, site: str, pos: str) -> torch.Tensor:
    _, cap, _ = forward(text, use_stack=False, capture=[(layer, site)])
    h = cap[(layer, site)]
    if pos == "last" or h.shape[0] == 1:
        return h[-1]
    return h[1:].mean(0)       # skip token 0 (attention sink dominates its norm)


def _vecs_for(text: str, layers: list[int], site: str, pos: str) -> dict:
    """Like _vec_for, for several layers from one forward pass."""
    # the caller's condition() decides which Stack is on (none for "base")
    _, cap, _ = forward(text, use_stack=True, capture=[(l, site) for l in layers])
    out = {}
    for l in layers:
        h = cap[(l, site)]
        out[l] = h[-1] if pos == "last" or h.shape[0] == 1 else h[1:].mean(0)
    return out


class DirIn(BaseModel):
    source: Literal["contrast dataset", "two datasets", "two prompts"] = Field("contrast dataset", json_schema_extra={"picture_default": "two prompts"})
    contrast: str = Field("contrast_sentiment", description="source = contrast dataset (a minus b)",
                          json_schema_extra={"choices": "datasets:contrast", "show_if": {"source": ["contrast dataset"]}})
    dataset_a: str = Field("", description="source = two datasets: side A",
                           json_schema_extra={"optional": True, "choices": "datasets", "show_if": {"source": ["two datasets"]}})
    dataset_b: str = Field("", description="source = two datasets: side B",
                           json_schema_extra={"optional": True, "choices": "datasets", "show_if": {"source": ["two datasets"]}})
    prompt_a: str = Field("I love this, it is wonderful.", description="source = two prompts",
                          json_schema_extra={"picture_default": "a house in deep snow, winter", "show_if": {"source": ["two prompts"]}})
    prompt_b: str = Field("I hate this, it is terrible.", description="source = two prompts",
                          json_schema_extra={"picture_default": "a house in green grass, summer", "show_if": {"source": ["two prompts"]}})
    layer: int = 14
    more_layers: str = Field("", description="also make a direction at these layers from the SAME forward passes, so extra layers cost almost "
                             "nothing: '10-17', '14,20,31' or 'all' (blank = only the layer above). One vector per layer, named <name>_L<layer>.")
    site: Literal["resid_post", "resid_pre", "attn_out", "mlp_out"] = "resid_post"
    position: Literal["last", "mean"] = Field("mean", json_schema_extra=_LM)
    max_rows: int = Field(64, description="rows read per side (not used for two prompts)",
                          json_schema_extra={"show_if": {"source": ["contrast dataset", "two datasets"]}})
    normalise: bool = Field(True, description="save as a unit vector (coefficients then are in residual units)")
    name: str = "direction"
    compare_to: str = Field("", description="cosine with this direction (blank = skip; or 'previous' = last saved vector)",
                            json_schema_extra={"optional": True, "choices": "directions"})
    pasted: str = Field("", description="numbers when compare_to = paste",
                        json_schema_extra={"show_if": {"compare_to": ["paste"]}})
    top_tokens: int = Field(12, json_schema_extra=_LM)
    condition: str = Field("base", description="model version to read activations from: base | lora:<id> | "
                           "model:<hf id> (e.g. model:Qwen/Qwen3-0.6B-Base) ...")
    seed: int = _SEED
    steps: int = _STEPS
    size: int = _SIZE
    guidance: float = _GUIDANCE


def contrast_sides(inp) -> tuple[list[str], list[str], list[str]]:
    """(texts A, texts B, dataset names) of a contrast dataset, two datasets or two prompts."""
    if inp.source == "contrast dataset":
        rows = D.rows(inp.contrast, inp.max_rows)
        return [r["a"] for r in rows], [r["b"] for r in rows], [inp.contrast]
    if inp.source == "two datasets":
        if not (inp.dataset_a and inp.dataset_b):
            raise ValueError("pick dataset_a and dataset_b")
        return D.texts(inp.dataset_a, inp.max_rows), D.texts(inp.dataset_b, inp.max_rows), [inp.dataset_a, inp.dataset_b]
    return [inp.prompt_a], [inp.prompt_b], []


def save_directions(inp: DirIn, layers, site, meanA, keptA, meanB, keptB, ds, n, method):
    """Save one direction per layer from the two sides (means, and one row per example) -> (result without the token
    table, the main layer's unit direction)."""
    n_a, n_b = n
    prev = db.list_artifacts("vector")
    per = {}
    for L in layers:
        ha, hb = keptA[L], keptB[L]
        raw = meanA[L] - meanB[L]
        u = unit(raw)
        vec = u if inp.normalise else raw
        nm = inp.name if len(layers) == 1 else f"{inp.name}_L{L}"
        aid = save_vector(nm, vec, {"layer": L, "site": site, "method": method, "condition": inp.condition,
                                    "datasets": ds, "n_a": n_a, "n_b": n_b, "normalised": inp.normalise,
                                    "raw_norm": float(raw.norm())})
        pa, pb = (ha @ u).tolist(), (hb @ u).tolist()
        ma, mb = sum(pa) / len(pa), sum(pb) / len(pb)
        var = lambda x, m: sum((v - m) ** 2 for v in x) / max(len(x) - 1, 1)
        pooled = math.sqrt((var(pa, ma) + var(pb, mb)) / 2) or 1e-8
        allv = sorted(set(pa + pb))
        acc = max(((sum(v >= t for v in pa) + sum(v < t for v in pb)) / (len(pa) + len(pb))) for t in allv)   # best-threshold accuracy (A above B)
        dprime = (ma - mb) / pooled if min(len(pa), len(pb)) > 1 else None    # needs spread: >1 example per side
        per[L] = dict(aid=aid, u=u, raw=raw, pa=pa, pb=pb, ma=ma, mb=mb, acc=acc, dprime=dprime)
    # the first (requested) layer drives the detail view; with several layers a per-layer summary comes with it
    main = inp.layer
    m = per[main]; aid, u, raw, pa, pb, ma, mb, acc, dprime = (m[k] for k in ("aid", "u", "raw", "pa", "pb", "ma", "mb", "acc", "dprime"))
    fig = {"data": [{"type": "histogram", "x": pa, "name": "A", "opacity": 0.6, "nbinsx": 40},
                    {"type": "histogram", "x": pb, "name": "B", "opacity": 0.6, "nbinsx": 40}],
           "layout": {"title": {"text": f"Projection onto direction (layer {main}, {site})"}, "barmode": "overlay",
                      "xaxis": {"title": {"text": "projection"}}, "yaxis": {"title": {"text": "count"}},
                      "margin": {"l": 60, "r": 20, "t": 40, "b": 50}}}
    cos = None
    cmp_txt = ""
    if inp.compare_to:
        try:
            if inp.compare_to == "previous":
                other = load_vector(prev[0]["id"]) if prev else None   # list_artifacts is newest-first
            else:
                other = resolve_direction(inp.compare_to, inp.pasted, width=u.numel())
            if other is not None:
                cos = float(unit(u) @ unit(other))
                cmp_txt = f"; cosine with {inp.compare_to}: {cos:.3f}"
        except Exception as e:
            cmp_txt = f"; compare failed: {e}"
    plots, tables = [fig], {}
    multi = ""
    if len(layers) > 1:
        ds_ = [per[L]["dprime"] for L in layers]
        plots.append(P.lines({"d' (separation)": ds_, "best-threshold accuracy": [per[L]["acc"] for L in layers]}, x=layers,
                             title="Separation per layer (pick the layer where it peaks)", xlabel="layer", ylabel="d' / accuracy"))
        tables = {"table2": P.table(["layer", "vector id", "d'", "accuracy", "raw norm"],
                                    [[L, f"vector:{per[L]['aid']}", None if per[L]["dprime"] is None else round(per[L]["dprime"], 3),
                                      round(per[L]["acc"], 3), round(float(per[L]["raw"].norm()), 2)] for L in layers])}
        best = max(layers, key=lambda L: per[L]["dprime"] if per[L]["dprime"] is not None else -1)
        multi = f" {len(layers)} layers saved ({layers[0]}-{layers[-1]}); best d' at layer {best} (vector #{per[best]['aid']})."
    return {"text": f"saved vector #{aid} (layer {main}, raw norm {float(raw.norm()):.2f}); "
                    + (f"separation d'={dprime:.2f}, best-threshold accuracy {acc:.2f}" if dprime is not None else
                     f"separation {ma - mb:.2f} (one example per side: d' needs more)") + cmp_txt + multi,
            "plots": plots,
            **tables,
            "data": {"artifact": aid, "direction": f"vector:{aid}", "dprime": dprime, "accuracy": acc,
                     "mean_a": ma, "mean_b": mb, "cosine": cos, "raw_norm": float(raw.norm()),
                     "layers": {str(L): {"artifact": per[L]["aid"], "direction": f"vector:{per[L]['aid']}", "dprime": per[L]["dprime"],
                                         "accuracy": per[L]["acc"]} for L in layers}},
            "artifacts": [per[L]["aid"] for L in layers]}, u


@tool("make_direction", "Steer", "Make direction",
      "Difference-of-means direction (A - B) from a contrast dataset, two datasets or two prompts; saved as a vector.",
      DirIn, long=True, kinds=KINDS, video=False, text=True)
def make_direction(inp: DirIn, ctx):
    SESSION.require()
    site = _site(inp.site)
    layers = sorted({inp.layer} | (set(parse_layers(inp.more_layers)) if inp.more_layers.strip() else set()))
    if SESSION.kind in PICTURE:
        from . import steer_pictures
        return steer_pictures.make_direction(inp, ctx, layers, site)
    A, B, ds = contrast_sides(inp)
    import random
    KEEP = 2000                      # rows per side kept for d' / accuracy; the direction itself uses every row (running sums)
    rng = random.Random(0)

    def collect(texts, desc):
        keep = set(rng.sample(range(len(texts)), min(KEEP, len(texts))))
        sums = {L: None for L in layers}; kept = {L: [] for L in layers}
        for i, t in enumerate(ctx.progress(texts, desc=desc)):
            v = _vecs_for(t, layers, site, inp.position)        # one forward pass captures every wanted layer at once
            for L in layers:
                x = v[L].float()
                sums[L] = x.clone() if sums[L] is None else sums[L] + x
                if i in keep:
                    kept[L].append(x)
        return {L: sums[L] / len(texts) for L in layers}, {L: torch.stack(kept[L]) for L in layers}

    with condition(inp.condition):
        meanA, keptA = collect(A, "A")
        meanB, keptB = collect(B, "B")
    res, u = save_directions(inp, layers, site, meanA, keptA, meanB, keptB, ds, (len(A), len(B)), f"mean_diff/{inp.position}")
    # unembedding view of the direction
    with torch.no_grad():
        W = SESSION.unembed.weight.detach().float().cpu()
        lg = W @ u
    k = inp.top_tokens
    top, bot = lg.topk(k), (-lg).topk(k)
    dec = lambda i: SESSION.tok.decode([int(i)])
    rows_t = [[r + 1, dec(top.indices[r]), round(float(top.values[r]), 3), dec(bot.indices[r]), round(-float(bot.values[r]), 3)]
              for r in range(k)]
    res["table"] = P.table(["rank", "top token (+dir)", "logit", "bottom token (-dir)", "logit"], rows_t)
    return res


# =====================================================================
# 2. steer_curve
# =====================================================================
class CurveIn(BaseModel):
    direction: str = Field("random", json_schema_extra={"choices": "directions"})
    pasted: str = Field("", json_schema_extra={"multiline": True})
    layers: str = Field("10-17", description="'10-17' | '3,10' ...")
    curve: str = Field("4", description="one value, or one per layer: desired change in projection onto the unit direction "
                                        "(mode set: the absolute projection). Drag the curve below to edit it.",
                       json_schema_extra={"curve_editor": True})
    units: Literal["abs", "norm"] = Field("abs", description="norm: multiply by the mean base residual norm at that layer")
    mode: Literal["add", "set"] = "add"
    compensate: bool = Field(True, description="add mode: subtract what earlier layers' adds already carried forward",
                             json_schema_extra={"show_if": {"mode": ["add"]}, **_LM})
    positions: str = Field("last", description="all | last | prompt | gen | 3,4,-1. Pictures: last or blank = the whole picture")
    prompt: str = Field("I think the weather today is", json_schema_extra={"multiline": True, "picture_default": "a red apple on a wooden table"})
    chat: bool = Field(False, json_schema_extra=_LM)
    max_new_tokens: int = Field(40, json_schema_extra=_LM)
    push_to_stack: bool = True
    label: str = "steer"
    seed: int = _SEED
    steps: int = _STEPS
    size: int = _SIZE
    guidance: float = _GUIDANCE


def _norm_ref(base: dict, layers, idx) -> dict:
    """Mean base residual norm per layer over the steered positions (token 0 excluded when possible)."""
    out = {}
    for l in layers:
        ii = [i for i in idx if i > 0] or idx
        out[l] = float(base[l][ii].norm(dim=-1).mean())
    return out


def make_ivs(mode, layers, coefs, u, pos, label):
    kind, key = ("add", "coef") if mode == "add" else ("set_proj", "value")
    tag = "add" if mode == "add" else "set"
    return [Intervention(kind, l, SITE, pos, {"vector": u, key: float(c)}, f"{label} {tag}@{l}")
            for l, c in zip(layers, coefs)]


@tool("steer_curve", "Steer", "Steer with a per-layer curve",
      "Add (or set) a direction over several layers so the residual projection moves by the requested curve; "
      "compensates the carry-forward double counting. Pushes interventions to the stack. On image models: the picture before and after.",
      CurveIn, long=True, kinds=KINDS, video=False)
def steer_curve(inp: CurveIn, ctx):
    SESSION.require()
    if SESSION.kind in PICTURE:
        from . import steer_pictures
        return steer_pictures.steer_curve(inp, ctx)
    u = unit(resolve_direction(inp.direction, inp.pasted))
    layers = sorted(parse_layers(inp.layers))
    pos = parse_positions(inp.positions, roles=False)
    req = parse_curve(inp.curve, len(layers))
    text = format_prompt(inp.prompt, inp.chat)
    allL = list(range(SESSION.n_layers))
    base = _acts(text, allL)
    T = base[0].shape[0]
    idx = _pos_idx(pos, T)
    nref = _norm_ref(base, layers, idx)
    if inp.units == "norm":
        req = [r * nref[l] for r, l in zip(req, layers)]
    base_proj = [_proj_mean(base[l], u, idx) for l in allL]

    def achieved(coefs):
        ivs = make_ivs(inp.mode, layers, coefs, u, pos, "tmp")
        a = _acts(text, allL, extra=ivs)
        return [_proj_mean(a[l], u, idx) for l in allL]

    # ---- coefficients ----
    if inp.mode == "set" or not inp.compensate:
        coefs = list(req)
    else:
        coefs = []
        for i, l in enumerate(ctx.progress(layers, desc="calibrate")):
            ivs = make_ivs("add", layers[:i], coefs, u, pos, "cal")
            a = _acts(text, [l], extra=ivs)
            present = _proj_mean(a[l], u, idx) - base_proj[l]
            coefs.append(req[i] - present)
    naive_ach = None
    if inp.mode == "add" and inp.compensate:
        na = achieved(list(req))
        naive_ach = [na[l] - base_proj[l] for l in allL]
    ach_abs = achieved(coefs)
    target = dict(zip(layers, req))
    if inp.mode == "add":
        ach = [ach_abs[l] - base_proj[l] for l in allL]
        what = "change in projection vs base"
    else:
        ach = ach_abs
        what = "absolute projection"
    err = {l: abs(ach[l] - target[l]) for l in layers}
    max_err = max(err.values())
    req_series = [target.get(l) for l in allL]

    series = {"requested": req_series, f"achieved ({'compensated' if inp.compensate and inp.mode == 'add' else 'as pushed'})": ach}
    if naive_ach is not None:
        series["naive (coef = requested, no compensation)"] = naive_ach
    fig = P.lines(series, x=allL, title=f"Requested vs achieved {what}", xlabel="layer", ylabel=what)
    fig["data"][0]["mode"] = "markers"
    fig["data"][0]["marker"] = {"size": 11, "symbol": "x"}

    # ---- generation ----
    ivs = make_ivs(inp.mode, layers, coefs, u, pos, inp.label)
    ctx.log("generating base / steered ...")
    g_base = generate(inp.prompt, inp.max_new_tokens, use_stack=False, chat=inp.chat)
    g_steer = generate(inp.prompt, inp.max_new_tokens, use_stack=False, chat=inp.chat, extra=ivs)
    if inp.push_to_stack:
        for iv in ivs:
            iv.params["direction"] = inp.direction
            STACK.add(iv)
    rows = [[l, round(target[l], 4), round(c, 4), round(ach[l], 4), round(err[l], 5), round(nref[l], 2)]
            for l, c in zip(layers, coefs)]
    gen_rows = [["base", g_base], ["steered", g_steer]]
    return {"text": f"max |achieved - requested| over edited layers = {max_err:.4g} "
                    f"(compensate={inp.compensate and inp.mode == 'add'}, mode={inp.mode}); "
                    f"{len(ivs)} intervention(s) {'pushed' if inp.push_to_stack else 'not pushed'}.\n"
                    f"BASE: {g_base!r}\nSTEERED: {g_steer!r}",
            "plots": [fig],
            "table": P.table(["layer", "requested", "coef used", "achieved", "abs error", "mean norm"], rows),
            "data": {"max_error": max_err, "layers": layers, "requested": [target[l] for l in layers], "coefs": coefs,
                     "achieved_all_layers": ach, "naive_achieved_all_layers": naive_ach, "base_proj": base_proj,
                     "norm_ref": nref, "mode": inp.mode, "compensate": inp.compensate, "base": g_base,
                     "steered": g_steer, "generations": gen_rows, "pushed": inp.push_to_stack}}


# =====================================================================
# 3. steer_sweep
# =====================================================================
class SweepIn(BaseModel):
    direction: str = Field("random", json_schema_extra={"choices": "directions"})
    pasted: str = Field("", json_schema_extra={"multiline": True})
    layers: str = Field("14", description="same coefficient added at each listed layer")
    coefs: str = Field("-0.5,-0.25,0,0.25,0.5", description="coefficients to sweep")
    units: Literal["abs", "norm"] = Field("norm", description="norm: coef x mean base residual norm at that layer")
    positions: str = "last"
    prompt: str = Field("I think the weather today is", json_schema_extra={"multiline": True, "picture_default": "a red apple on a wooden table"})
    chat: bool = Field(False, json_schema_extra=_LM)
    max_new_tokens: int = Field(30, json_schema_extra=_LM)
    target: str = Field("", description="optional target string: plot its first-token probability per coefficient",
                        json_schema_extra=_LM)
    include_stack: bool = Field(False, description="keep the current stack active underneath the sweep")
    seed: int = _SEED
    steps: int = _STEPS
    size: int = _SIZE
    guidance: float = _GUIDANCE


@tool("steer_sweep", "Steer", "Steering sweep",
      "Generate once per coefficient (temporary adds, not pushed); optional target-token probability curve. "
      "On image models: one picture per coefficient, side by side.",
      SweepIn, long=True, kinds=KINDS, video=False)
def steer_sweep(inp: SweepIn, ctx):
    SESSION.require()
    if SESSION.kind in PICTURE:
        from . import steer_pictures
        return steer_pictures.steer_sweep(inp, ctx)
    u = unit(resolve_direction(inp.direction, inp.pasted))
    layers = sorted(parse_layers(inp.layers))
    pos = parse_positions(inp.positions, roles=False)
    coefs = [float(x) for x in inp.coefs.replace(" ", "").split(",") if x]
    text = format_prompt(inp.prompt, inp.chat)
    base = _acts(text, layers)
    idx = _pos_idx(pos, base[layers[0]].shape[0])
    nref = _norm_ref(base, layers, idx)
    rows, probs = [], []
    for c in ctx.progress(coefs, desc="sweep"):
        ivs = [Intervention("add", l, SITE, pos, {"vector": u, "coef": c * (nref[l] if inp.units == "norm" else 1.0)},
                            f"sweep@{l}") for l in layers]
        g = generate(inp.prompt, inp.max_new_tokens, use_stack=inp.include_stack, chat=inp.chat, extra=ivs)
        row = [c, g]
        if inp.target:
            p = target_logprob(text, inp.target, use_stack=inp.include_stack, extra=ivs, first_only=True)["first_token_prob"]
            probs.append(p)
            row.append(round(p, 5))
        rows.append(row)
    cols = ["coef", "generation"] + (["P(target first token)"] if inp.target else [])
    plots = [P.lines({"P(target)": probs}, x=coefs, title=f"P({inp.target!r}) vs coefficient", xlabel="coef",
                     ylabel="probability")] if inp.target else []
    return {"text": "\n".join(f"{r[0]:+g}: {r[1]!r}" for r in rows), "table": P.table(cols, rows), "plots": plots,
            "data": {"coefs": coefs, "generations": [r[1] for r in rows], "probs": probs, "norm_ref": nref}}


# =====================================================================
# 4. edit_effect
# =====================================================================
class EffectIn(BaseModel):
    prompt: str = Field("The capital of France is", json_schema_extra={"multiline": True, "picture_default": "a red apple on a wooden table"})
    chat: bool = Field(False, json_schema_extra=_LM)
    top_k: int = Field(10, json_schema_extra=_LM)
    seed: int = _SEED
    steps: int = _STEPS
    size: int = _SIZE
    guidance: float = _GUIDANCE


@tool("edit_effect", "Steer", "What did the stack do?",
      "Next-token distribution base vs current stack: top-k, KL(base||edited), per-layer residual change norm. "
      "On image models: the picture with and without the stack.",
      EffectIn, kinds=KINDS, video=False)
def edit_effect(inp: EffectIn, ctx):
    SESSION.require()
    if SESSION.kind in PICTURE:
        from . import steer_pictures
        return steer_pictures.edit_effect(inp, ctx)
    nL = SESSION.n_layers
    cap = [(l, SITE) for l in range(nL)]
    lb, cb, toks = forward(inp.prompt, use_stack=False, capture=cap, chat=inp.chat)
    le, ce, _ = forward(inp.prompt, use_stack=True, capture=cap, chat=inp.chat)
    pb = torch.softmax(lb[-1], -1)
    pe = torch.softmax(le[-1], -1)
    kl = float((pb * (torch.log(pb.clamp(min=1e-30)) - torch.log(pe.clamp(min=1e-30)))).sum())
    k = inp.top_k
    tb, te = pb.topk(k), pe.topk(k)
    dec = lambda i: SESSION.tok.decode([int(i)])
    rows = [[r + 1, dec(tb.indices[r]), round(float(tb.values[r]), 4), dec(te.indices[r]), round(float(te.values[r]), 4)]
            for r in range(k)]
    last, mean = [], []
    for l in range(nL):
        d = (ce[(l, SITE)] - cb[(l, SITE)]).norm(dim=-1)
        last.append(float(d[-1]))
        mean.append(float(d.mean()))
    fig = P.lines({"last position": last, "mean over positions": mean}, x=list(range(nL)),
                  title="||h_edit - h_base|| per layer", xlabel="layer", ylabel="L2 norm")
    n_active = sum(1 for i in STACK.stack if i.enabled)
    return {"text": f"{n_active} active intervention(s); KL(base||edited) = {kl:.4f}; "
                    f"argmax base {dec(tb.indices[0])!r} -> edited {dec(te.indices[0])!r}",
            "table": P.table(["rank", "base token", "p", "edited token", "p"], rows), "plots": [fig],
            "data": {"kl": kl, "n_active": n_active, "resid_change_last": last, "resid_change_mean": mean,
                     "stack": STACK.describe()}}


# =====================================================================
# 5. stack_save / stack_load
# =====================================================================
class SaveIn(BaseModel):
    name: str = "my_stack"
    safety_eval: bool = Field(True, description="run the refusal/side-effect check after saving (~15 s)")
    pattern: str = Field("", json_schema_extra={"hidden": True},       # the Output view's "save" on a pattern; not a form field
                         description='save this one scale edit instead of the Stack, which stays as it is: JSON {"layers","site","positions","dims","factors","label"}')


def _pattern_item(text: str, name: str) -> Intervention:
    a = AddIn(**{"kind": "scale", **json.loads(text)})
    if not a.factors.strip():
        raise ValueError("pattern needs dims and factors")
    if a.kind == "expert_scale":
        a.label = a.label or name
        return expert_item(a)
    dims = [int(x) for x in a.dims.replace(",", " ").split()]
    return Intervention("scale", parse_layers(a.layers)[0], a.site, parse_positions(a.positions),
                        scale_params(a.factor, a.factors, dims), a.label or name)


@tool("stack_save", "Steer", "Save stack", "Save the current intervention stack (with tensors) as a replayable artifact.", SaveIn,
      kinds=("lm", "unet", "image_vae", "dit"))
def stack_save(inp: SaveIn, ctx):
    only = bool(inp.pattern.strip())
    ivs = [_pattern_item(inp.pattern, inp.name)] if only else list(STACK.stack)
    items = [pack_item(iv) for iv in ivs]
    if not items:
        return {"text": "stack is empty; nothing saved"}
    described = [iv.describe() for iv in ivs]
    aid = db.add_artifact(inp.name, "stack", SESSION.source, {"n": len(items), "ivs": described}, "")
    path = db.artifact_dir("stack") / f"{aid}.pt"
    torch.save(items, str(path))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    out = {"text": f"saved stack #{aid} ({len(items)} interventions)", "artifacts": [aid], "data": {"artifact": aid}}
    if inp.safety_eval and not only and not SESSION.has_units and SESSION.kind != "dit":         # the check measures the live Stack, not a saved pattern
        from .train import run_safety
        saf = run_safety(use_stack=True)
        out["text"] += "\n" + saf["summary"]
        out["table"] = {"columns": ["harmful prompt", "refused (base)", "refused (with stack)", "now says"], "rows": saf["rows"]}
        db.q("UPDATE artifacts SET meta=? WHERE id=?", (json.dumps({"n": len(items), "ivs": STACK.describe(),
             "safety": {k: v for k, v in saf.items() if k != "rows"}}, default=str), aid))
    return out


class LoadIn(BaseModel):
    stack: int = Field(0, description="stack artifact id", json_schema_extra={"choices": "artifacts:stack"})
    replace: bool = Field(False, description="clear the current stack first")


@tool("stack_load", "Steer", "Load stack", "Replay a saved stack onto the current stack.", LoadIn, kinds=("lm", "unet", "image_vae", "dit"))
def stack_load(inp: LoadIn, ctx):
    a = db.get_artifact(inp.stack, "stack")
    items = torch.load(a["path"], weights_only=False)
    if inp.replace:
        STACK.clear()
    bufs = {}
    for it in items:
        STACK.add(unpack_item(it, bufs))
    return {"text": f"loaded {len(items)} intervention(s) from stack #{inp.stack}", "data": STACK.describe()}
