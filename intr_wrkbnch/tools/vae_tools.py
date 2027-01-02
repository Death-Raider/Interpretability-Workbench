"""VAE tools: train a small variational autoencoder on one point of the model and see how few numbers that point needs.

  train_vae      : collect -> train -> 'vae' artifact; held-out explained variance and next-token KL of the replacement,
                   next to PCA of the same size and the zeroed point
  vae_size_sweep : one collection pass, one VAE and one PCA per latent size
  vae_trajectory : generations as paths in the latent and in the raw space
  stack_vae      : put the replacement on the Stack
  load_vae       : bring in a saved VAE (folder or zip) without any model

Vision sites report the projector's error instead of the KL. Image models with a prompt (text-guided UNets, text-to-image
transformers; docs/PLAN_JOIN.md) learn from pictures of the dataset's prompts and report how much the picture and the predicted
noise change. A UNet without a prompt reports the error of the final picture.
Core code: intr_wrkbnch/core/vae.py. Latents of a VAE are not readable features (that is what an SAE is for).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core import coders as C
from ..core import datasets as D
from ..core import db
from ..core import dit
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core import vae as V
from ..core import visacts as VA
from ..core.conditions import condition, parse as parse_condition
from ..core.gen import format_prompt
from ..core.hooks import SITE_ORDER, STACK, Intervention, site_order
from ..core.registry import tool
from ..core.sae import load_artifact
from ..core.session import SESSION
from .coders_tools import (_check_layer, _estimate_result, _estimate_run, _estimate_text, _free, _gen, _is_cuda, _kl_rows,
                           _PictureTrain, _split_images, _split_texts)
from .sae_tools import LM, PICTURE, _dev, _new_artifact_dir
from .stack import parse_positions, parse_steps
from .steer_pictures import _positions

GROUP = "VAE"
NOTE = "Latents of a VAE are not readable features. To find those, train an SAE."
UNET_RUN_STEPS = 20              # denoising steps of a UNet without a prompt, unless set
UNET_PICTURES = 256              # most pictures to denoise for training
UNET_HELD = 4
DIT_HELD = 2                     # held-out prompts of a model with a prompt: one of its pictures takes long
SIDE = 256                       # pictures the VAE tools make on a transformer, and at most on a text UNet
KINDS = ("lm", "unet", "dit")
COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#72b7b2", "#ff9da6", "#9d755d"]

Site = Literal["resid_pre", "attn_out", "mlp_in", "mlp_out", "resid_post", "vis_resid_pre", "vis_attn_out", "vis_mlp_in",
               "vis_mlp_out", "vis_resid_post", "block_out"]
OutSite = Literal["same", "resid_pre", "attn_out", "mlp_in", "mlp_out", "resid_post", "vis_resid_pre", "vis_attn_out",
                  "vis_mlp_in", "vis_mlp_out", "vis_resid_post", "block_out"]


class _Point(BaseModel):
    layer: int = Field(14, description="layer the VAE reads (vision sites: vision block; image UNet: unit)")
    in_site: Site = Field("resid_post", description="point it reads; vision-language models also have the vis_* sites, an image UNet has block_out",
                          json_schema_extra={"unet_enum": ["block_out"]})
    out_layer: int = Field(-1, description="layer it writes; -1 = same as layer")
    out_site: OutSite = Field("same", description="same = the point it reads (an autoencoder). A later point makes it predict that one from the first",
                              json_schema_extra={"unet_enum": ["same", "block_out"]})


class _Train(_PictureTrain):
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = 256 or smaller; a UNet without a prompt ignores it)",
                      json_schema_extra=PICTURE)
    dataset: str = Field("corpus_mix", description="a text dataset (image models: its texts are the prompts), an image dataset for "
                                                   "vision sites, ignored for an image UNet that takes no prompt",
                         json_schema_extra={"choices": "datasets", "picture_default": "picture_prompts"})
    n_texts: int = Field(1500, ge=1, description=f"texts (vision sites: pictures; image models: pictures to make, at most {UNET_PICTURES})",
                         json_schema_extra={"picture_default": 64})
    max_tokens: int = Field(60000, ge=2, description="tokens (image patches, UNet pixels) to train on")
    max_length: int = Field(64, json_schema_extra=LM)
    hidden: int = Field(512, ge=0, description="width of the one hidden layer of encoder and decoder; 0 = a linear VAE")
    beta: float = Field(0.3, ge=0, description="weight of the KL term; higher = a smoother latent that keeps less")
    warmup: float = Field(0.3, ge=0, le=1, description="share of the steps over which beta rises from 0")
    free_bits: float = Field(0.1, ge=0, description="nats per latent unit that cost nothing (keeps units from switching off)")
    steps: int = Field(3000, ge=1)
    lr: float = 1e-3
    batch: int = Field(512, ge=1)
    seed: int = Field(0, description="same seed and data = same result")
    condition: str = Field("base", description="base | current | stack:<id> | lora:<id> (combine with +): the model version to learn")
    confirm: bool = Field(False, description="False = only ESTIMATE time + GPU memory. Tick to train.")
    name: str = ""


class _Lat(BaseModel):
    d_lat: int = Field(32, ge=1, description="size of the latent: how many numbers the point must fit into")


class _Sizes(BaseModel):
    sizes: str = Field("4,8,16,32,64,128", description="latent sizes, one VAE and one PCA each")
    keep: int = Field(0, description="save the VAE of this size (0 = keep none)")


class TrainVAEIn(_Train, _Lat, _Point):          # the form shows the last base first: point, size, training
    pass


class SweepIn(_Train, _Sizes, _Point):
    pass


# ---------------------------------------------------------------- pictures (the other VAE tools use these too)
def _pictures() -> bool:
    return SESSION.kind in ("unet", "dit")


def picture_kw(inp=None, steps: int | None = None) -> dict:
    """steps, size, guidance, seed of the pictures: the form's where set, else a small size and `steps` (None = the model's)."""
    side = None
    if SESSION.kind == "dit":
        side = SIDE
    elif SESSION.is_text:
        from ..core import diffusion as DF
        side = min(DF.native_size(), SIDE)
    g = getattr(inp, "guidance", -1.0)
    return {"steps": getattr(inp, "steps", 0) or steps, "size": getattr(inp, "size", 0) or side,
            "guidance": None if g < 0 else g, "seed": getattr(inp, "seed", 0)}


def n_steps(kw: dict) -> int:
    from ..core import text_unet
    return kw["steps"] or (dit.family().steps if SESSION.kind == "dit" else text_unet.STEPS if SESSION.is_text else 20)


def picture_positions(spec: str):
    """The Stack positions of a VAE edit: on a transformer "all" means the picture, which is what the VAE learnt."""
    pos = _positions(spec)
    return "image" if SESSION.kind == "dit" and pos == "all" else pos


def picture_prompts(dataset: str, n: int, held: int = DIT_HELD) -> tuple[list[str], list[str]]:
    """(training prompts, held-out prompts); a UNet without a prompt takes empty ones."""
    if SESSION.kind == "unet" and not SESSION.is_text:
        return [""] * n, [""] * held
    texts = [t for t in D.texts(dataset, n + held) if t and t.strip()]
    if len(texts) < held + 1:
        raise ValueError(f"dataset {dataset!r} has {len(texts)} texts: at least {held + 1} prompts are needed")
    return texts[:-held][:n], texts[-held:]


def places(run, step: int, key: tuple, extra: list | None = None) -> torch.Tensor:
    """(places, d): what the point holds at a step of `run`, with `extra` on and the Stack off."""
    h = PI.at_step(run, step, [key], use_stack=False, extra=extra)[key]
    return PA._grid(h[None] if h.dim() == 2 else h, key[0], getattr(run, "grid", None))[0].float()


def picture_damage(ivs: list, prompts: list[str], seed: int, use_stack: bool = True, ctx=None,
                   gen: dict | None = None) -> tuple[list, list]:
    """Per list of edits in `ivs`: how much the picture changes (RMS, pixels 0-1), and the predicted noise (relative error at
    the recorded steps of the unedited run), both as means over the prompts. gen: picture settings other than the usual ones."""
    kw = {**picture_kw(), **(gen or {})}
    record = kw.pop("record", None)
    change, noise = [0.0] * len(ivs), [0.0] * len(ivs)
    todo = [(i, j) for i in range(len(prompts)) for j in range(-1, len(ivs))]       # -1 = the plain picture
    for i, j in ctx.progress(todo, desc="evaluate: plain picture, then one per replacement") if ctx else todo:
        kw["seed"] = seed + i
        if j < 0:
            base = PI.render(prompts[i], use_stack=use_stack, **kw)
            steps = PA.record_steps(record, len(base.run.timesteps))
            want = [PI.at_step(base.run, s, [], use_stack, out=True)["noise"] for s in steps]
            continue
        extra = ivs[j]
        change[j] += PI.change(base.picture, PI.render(prompts[i], use_stack=use_stack, extra=extra, **kw).picture) / len(prompts)
        got = [PI.at_step(base.run, s, [], use_stack, extra=extra, out=True)["noise"] for s in steps]
        noise[j] += sum(float((g - w).norm() / w.norm().clamp(min=1e-8)) for g, w in zip(got, want)) / len(steps) / len(prompts)
    return change, noise


def _picture_gen(inp) -> dict:
    """The form's picture settings; the size, where not set, is the small one of these tools."""
    gen = _gen(inp)
    return {**gen, "size": gen["size"] or picture_kw()["size"]}


def _steps(inp, w: dict) -> int:
    return inp.denoise_steps or (n_steps(picture_kw()) if w["prompted"] else UNET_RUN_STEPS)


def _kept(inp, w: dict) -> list[int]:
    """The denoising steps to learn from. A UNet without a prompt keeps every step unless `record` says otherwise."""
    record, n = parse_steps(inp.record), _steps(inp, w)
    return list(range(n)) if record is None and not w["prompted"] else PA.record_steps(record, n)


def _prompt_acts(inp, w: dict, prompts: list[str], seed: int, max_tokens: int, ctx=None) -> torch.Tensor:
    """(places, sources, d): one picture per prompt, at the kept steps. Leaves the places of one picture in w["places"]."""
    kept = _kept(inp, w)
    per = max(1, math.ceil(min(max_tokens, 10 ** 9) / (len(prompts) * len(kept))))
    with condition(inp.condition):
        X, _, info = PA.collect(prompts, _pairs(w), **{**_picture_gen(inp), "seed": seed, "record": kept}, per_picture=per,
                                use_stack=True, ctx=ctx)
    w["places"] = math.prod(info["grid"])
    return X if len(X) <= max_tokens else X[torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))[:max_tokens]]


# ---------------------------------------------------------------- where to read and write
def _where(inp) -> dict:
    """Checked points of the run: modality, layer, lo, in_site, out_site, same, what, dev, d_in, d_out."""
    SESSION.require()
    layer = inp.layer
    in_site = inp.in_site
    lo = layer if inp.out_layer < 0 else inp.out_layer
    out_site = in_site if inp.out_site == "same" else inp.out_site
    parse_condition(inp.condition)
    if SESSION.kind == "unet":
        in_site, out_site = SESSION.canon_site(in_site), SESSION.canon_site(out_site)
        modality = "unet"
        for L_, s_ in ((layer, in_site), (lo, out_site)):
            if s_ != "block_out":
                raise ValueError(f"on an image UNet a VAE reads and writes block_out, not {s_!r}")
            if not 0 <= L_ < SESSION.n_layers:
                raise ValueError(f"layer {L_} out of range 0..{SESSION.n_layers - 1}")
        if lo < layer:
            raise ValueError("the output unit must not come before the input unit")
        if SESSION.layers[layer].meta["hw"] != SESSION.layers[lo].meta["hw"]:
            raise ValueError(f"units {layer} and {lo} have feature maps of different sizes: pick two of one resolution")
        d_in, d_out = SESSION.site_dim(in_site, layer), SESSION.site_dim(out_site, lo)
    elif SESSION.kind == "dit":
        modality = "dit"
        for L_, s_ in ((layer, in_site), (lo, out_site)):
            PA.check_point(L_, s_)
            if s_ not in SITE_ORDER or s_ == "cross_out":
                raise ValueError(f"site {s_!r}: choose resid_pre, attn_out, mlp_in, mlp_out or resid_post")
        if (lo, out_site) != (layer, in_site) and site_order(lo, out_site) <= site_order(layer, in_site):
            raise ValueError(f"output (block {lo} {out_site}) must be the input point (block {layer} {in_site}) or come after it")
        d_in, d_out = SESSION.site_dim(in_site, layer), SESSION.site_dim(out_site, lo)
    elif in_site in VA.TC_SITES or out_site in VA.TC_SITES or D.is_images(inp.dataset):
        modality = "vision"
        if not SESSION.is_vlm:
            raise ValueError("vision sites need a vision-language model (e.g. LLaVA): load one first")
        if in_site not in VA.TC_SITES or out_site not in VA.TC_SITES:
            raise ValueError(f"with an image dataset both points must be vision-block sites: {list(VA.TC_SITES)}")
        if not D.is_images(inp.dataset):
            raise ValueError(f"vision sites need an image dataset, but {inp.dataset!r} holds text (Data > Add image dataset)")
        if inp.condition.strip() != "base":
            raise ValueError("condition must stay 'base' on vision sites")
        for L_ in (layer, lo):
            VA.check_layer(in_site, L_)
        if (lo, out_site) != (layer, in_site) and VA.site_order(lo, out_site) <= VA.site_order(layer, in_site):
            raise ValueError("the output point must be the input point or come after it")
        d_in, d_out = SESSION.site_dim(in_site), SESSION.site_dim(out_site)
    else:
        modality = "text"
        _check_layer(layer)
        _check_layer(lo)
        for s_ in (in_site, out_site):
            if s_ not in SITE_ORDER:
                raise ValueError(f"site {s_!r}: choose one of {list(SITE_ORDER)}")
        if (lo, out_site) != (layer, in_site) and site_order(lo, out_site) <= site_order(layer, in_site):
            raise ValueError(f"output (L{lo} {out_site}) must be the input point (L{layer} {in_site}) or come after it")
        d_in = d_out = SESSION.d_model
    same = (lo, out_site) == (layer, in_site)
    blk = {"text": "L", "vision": "vision block ", "unet": "unit ", "dit": "block "}[modality]
    what = f"{blk}{layer} {in_site}" + ("" if same else f" -> {blk}{lo} {out_site}")
    prompted = modality == "dit" or (modality == "unet" and SESSION.is_text)          # pictures made from prompts
    return {"prompted": prompted, "modality": modality, "layer": layer, "lo": lo, "in_site": in_site, "out_site": out_site, "same": same, "what": what,
            "dev": _dev(), "d_in": d_in, "d_out": d_out}


def _pairs(w: dict) -> list[tuple[int, str]]:
    return [(w["layer"], w["in_site"])] + ([] if w["same"] else [(w["lo"], w["out_site"])])


def _items(inp, w: dict):
    """(training items, held-out items): texts, (name, path) pictures, or (seed, number of pictures) for a UNet."""
    if w["modality"] == "text":
        return _split_texts(inp.dataset, inp.n_texts)
    if w["modality"] == "vision":
        return _split_images(inp.dataset, inp.n_texts)
    if w["prompted"]:
        train, held = picture_prompts(inp.dataset, min(inp.n_texts, UNET_PICTURES))
        return (train, inp.seed), (held, inp.seed + 1000)
    return (inp.seed, min(inp.n_texts, UNET_PICTURES)), (inp.seed + 1000, UNET_HELD)


@torch.no_grad()
def _unet_acts(inp, w: dict, seed: int, n: int, max_tokens: int, ctx=None) -> torch.Tensor:
    """(tokens, sources, d) float16 from seeded denoising runs of a UNet without a prompt. Every picture and kept step gives the
    same number of pixels."""
    from ..core import diffusion as DF
    pairs = _pairs(w)
    hw = SESSION.layers[w["layer"]].meta["hw"]
    px = hw[0] * hw[1]
    steps, kept = _steps(inp, w), set(_kept(inp, w))
    per = min(px, max(1, math.ceil(max_tokens / (n * len(kept)))))
    g = torch.Generator().manual_seed(seed)
    out = []
    starts = range(0, n, 8)
    with condition(inp.condition):
        for i in (ctx.progress(starts, desc="denoise + collect") if ctx else starts):
            run = DF.sample(seed=seed + i, steps=steps, n=min(8, n - i), use_stack=True, size=DF.native_size())
            for s, t in enumerate(run.timesteps):
                if s not in kept:
                    continue
                with STACK.run(use_stack=True, step=s, capture=pairs) as cap:
                    DF.call(run, run.xs[s].to(SESSION.device, SESSION.dtype), t)
                sel = torch.rand(run.n, px, generator=g).argsort(1)[:, :per]
                cols = [cap[k][0].flatten(2).transpose(1, 2) for k in pairs]          # (n, HW, C)
                out.append(torch.stack([c.gather(1, sel[..., None].expand(-1, -1, c.shape[-1])).flatten(0, 1)
                                        .clamp(-65000, 65000).half() for c in cols], 1))
    X = torch.cat(out)
    return X if len(X) <= max_tokens else X[torch.randperm(len(X), generator=g)[:max_tokens]]


def _collect(inp, w: dict, items, ctx=None) -> tuple[torch.Tensor, torch.Tensor, float | None]:
    """Training data -> (x, y, outlier_norm). y is x for a same-point VAE. Attention sinks are dropped, as collect_aligned does."""
    if w["prompted"]:
        X = _prompt_acts(inp, w, items[0], items[1], inp.max_tokens, ctx)
        lim = V.OUTLIER_X * float(X[:, 0].float().norm(dim=-1).median()) if w["modality"] == "dit" else None
    elif w["modality"] == "unet":
        X = _unet_acts(inp, w, items[0], items[1], inp.max_tokens, ctx)
        lim = None
    elif w["modality"] == "vision":
        X = VA.collect(items, _pairs(w), max_patches=inp.max_tokens, outlier_x=V.OUTLIER_X, ctx=ctx)[0]
        lim = V.OUTLIER_X * float(X[:, 0].float().norm(dim=-1).median())
    else:
        srcs = [(L_, s_, inp.condition) for L_, s_ in _pairs(w)]
        X, _, info = C.collect_aligned(items, srcs, inp.max_tokens, inp.max_length, outlier_x=V.OUTLIER_X, ctx=ctx)
        lim = V.OUTLIER_X * info["median_norms"][0]
    x = X[:, 0].contiguous()
    return x, x if w["same"] else X[:, 1].contiguous(), lim


def _heldout(inp, w: dict, items, lim, ctx=None) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Held-out activations without the tokens a replacement leaves alone, and the share of those tokens."""
    first = 0
    if w["prompted"]:
        X = _prompt_acts(inp, w, items[0], items[1], 50_000, ctx)
    elif w["modality"] == "unet":
        X = _unet_acts(inp, w, items[0], items[1], 50_000)
    elif w["modality"] == "vision":
        X = VA.collect(items, _pairs(w))[0]
    else:
        X = C.collect_aligned(items, [(L_, s_, inp.condition) for L_, s_ in _pairs(w)], 10 ** 9, inp.max_length, outlier_x=float("inf"))[0]
        first = len(items)                                          # position 0 of every text (not collected)
    keep = torch.ones(len(X), dtype=torch.bool) if lim is None else X[:, 0].float().norm(dim=-1) <= lim
    left = (int((~keep).sum()) + first) / max(1, len(X) + first)
    x = X[keep, 0]
    return x, x if w["same"] else X[keep, 1], left


# ---------------------------------------------------------------- measurements
@torch.no_grad()
def _ev(m, x: torch.Tensor, y: torch.Tensor, dev) -> float:
    m = m.to(dev)
    mean = y.float().mean(0).to(dev)
    num = den = 0.0
    for i in range(0, len(x), 8192):
        yb = y[i:i + 8192].to(dev).float()
        num += float((m(x[i:i + 8192].to(dev))[0] - yb).pow(2).sum())
        den += float((yb - mean).pow(2).sum())
    return 1 - num / max(den, 1e-12)


@torch.no_grad()
def _behaviour(inp, w: dict, models: list, held, ctx=None) -> list[float]:
    """What the replacement does to the model, one number per VAE in `models`: next-token KL (text), relative error of the
    projector output (vision) or of the final picture (UNet without a prompt), against the unedited run. Models with a prompt:
    the change of the picture; the errors of the predicted noise are left in w["noise"]."""
    dev = w["dev"]
    where = "image" if w["modality"] == "dit" else "all"
    ivs = [[Intervention("vae_replace", w["lo"], w["out_site"], where, {"tc": m.to(dev).eval().requires_grad_(False)})] for m in models]
    total = [0.0] * len(models)
    if w["modality"] == "text":
        n = 0
        with condition(inp.condition):
            for t in (ctx.progress(held, desc="evaluate") if ctx else held):
                enc = SESSION.encode(t, max_length=inp.max_length)
                if enc["input_ids"].shape[1] < 3:
                    continue
                outs = []
                for extra in [[]] + ivs:
                    with STACK.run(use_stack=True, extra=extra):
                        outs.append(SESSION.model(**enc).logits[0, 1:].float().cpu())          # drop position 0
                total = [s + _kl_rows(outs[0], o) for s, o in zip(total, outs[1:])]
                n += 1
        return [s / max(1, n) for s in total]
    if w["modality"] == "vision":
        key, errs = [(0, "proj_out")], [[] for _ in models]
        for enc in VA.encoded_batches(held, 4):
            base = torch.cat(list(VA.capture(enc, key)[key[0]]))
            den = base.norm(dim=-1).clamp(min=1e-6)
            for e, extra in zip(errs, ivs):
                e.append(((torch.cat(list(VA.capture(enc, key, extra=extra)[key[0]])) - base).norm(dim=-1) / den).flatten())
        return [float(torch.cat(e).mean()) for e in errs]
    if w["prompted"]:
        with condition(inp.condition):
            change, w["noise"] = picture_damage(ivs, held[0], held[1], ctx=ctx, gen=_picture_gen(inp))
        return change
    from ..core import diffusion as DF
    seed, n = held
    kw = {"seed": seed, "steps": _steps(inp, w), "n": n, "use_stack": True}
    runs = [[]] + ivs
    with condition(inp.condition):
        out = [DF.sample(extra=extra, **kw).xs[-1]
               for extra in (ctx.progress(runs, desc="evaluate: plain pictures, then one set per replacement") if ctx else runs)]
    den = out[0].flatten(1).norm(dim=1).clamp(min=1e-6)
    return [float(((x - out[0]).flatten(1).norm(dim=1) / den).mean()) for x in out[1:]]


def _measure(w: dict) -> tuple[str, str]:
    return MEASURE["dit" if w["prompted"] else w["modality"]]


MEASURE = {"text": ("next-token KL", "kl"), "vision": ("projector output rel. error", "rel_err"), "unet": ("final picture rel. error", "rel_err"),
           "dit": ("picture change (RMS)", "change")}


def _verdict(d_vae: float, d_pca: float, ev_vae: float, ev_pca: float, measure: str) -> tuple[str, str]:
    """(code, sentence): does the nonlinear VAE earn its keep over PCA of the same size?"""
    on_behaviour, on_ev = d_vae < 0.95 * d_pca, ev_vae > ev_pca + 0.01
    nums = f"({measure} {d_vae:.4g} vs {d_pca:.4g}, held-out explained variance {ev_vae:.3f} vs {ev_pca:.3f})"
    if on_behaviour and on_ev:
        return "vae", f"The VAE does better than PCA of the same size {nums}."
    if on_behaviour or on_ev:
        better = measure if on_behaviour else "explained variance"
        return "mixed", f"Mixed result: the VAE is better than PCA only on {better} {nums}."
    return "pca", f"PCA of the same size does as well or better: the nonlinear VAE adds nothing here {nums}."


def _collapse_text(active: int, d_lat: int) -> str:
    if active == 0:
        return (f"POSTERIOR COLLAPSE: none of the {d_lat} latent units carries information (the decoder ignores the latent). "
                f"Lower beta or raise free_bits.")
    if active < d_lat / 2:
        return f"Partial posterior collapse: only {active} of {d_lat} latent units are active (the rest say nothing about the input)."
    return f"Active latent units: {active} of {d_lat}."


def _cfg(inp, w: dict, lim, n_tok: int) -> dict:
    return {"layer": w["layer"], "in_site": w["in_site"], "site": w["in_site"], "out_layer": w["lo"], "out_site": w["out_site"],
            "model": SESSION.source, "dataset": "" if w["modality"] == "unet" and not w["prompted"] else inp.dataset, "condition": inp.condition,
            "seed": inp.seed, "outlier_norm": lim, "n_tokens": n_tok, **({} if w["modality"] == "text" else {"modality": w["modality"]})}


def _name(inp, w: dict, d_lat: int) -> str:
    b = {"text": "L", "vision": "B", "unet": "U", "dit": "D"}[w["modality"]]
    out = "" if w["same"] else f"-{b}{w['lo']}{w['out_site']}"
    data = "" if w["modality"] == "unet" and not w["prompted"] else f"_{inp.dataset}"
    return inp.name or f"vae_{b}{w['layer']}{w['in_site']}{out}_{d_lat}{data}"


def _fit(inp, w: dict, x, y, lim, d_lat: int, ctx, cfg: dict):
    """One VAE and the PCA of the same size, on the same rows."""
    vae, hist, met = V.train_vae(x, y, d_lat, inp.hidden, inp.beta, inp.warmup, inp.free_bits, inp.steps, inp.lr, inp.batch,
                                 w["dev"], ctx, seed=inp.seed)
    pca = V.linear_baseline(x, y, d_lat, seed=inp.seed, device=w["dev"])
    vae.cfg.update(cfg, name=_name(inp, w, d_lat))
    pca.cfg.update(cfg, name="pca")
    return vae, pca, hist, met


def _save(vae, met: dict) -> tuple[int, dict]:
    vae.cfg.update(met)                                   # cfg.json carries its own facts, so a download describes itself
    meta = dict(vae.cfg)
    aid, folder = _new_artifact_dir("vae", vae.cfg["name"], meta, SESSION.source)
    vae.save(folder)
    return aid, meta


def _estimate(inp, w: dict, train, held, d_lat: int, n_models: int) -> dict:
    """Sample, 50 training steps, extrapolation (as the other trainers do)."""
    dev = w["dev"]

    def steps50(Xs, bs):
        x = Xs[:, 0]
        V.train_vae(x, x if w["same"] else Xs[:, -1], d_lat, inp.hidden, inp.beta, inp.warmup, inp.free_bits, 50, inp.lr, bs, dev,
                    seed=inp.seed)
    n_vec = 1 if w["same"] else 2
    eval_sec = held_n = 0
    n_eval = 2 * n_models + 1                                       # a VAE and a PCA per size, and zeroed
    if w["modality"] in ("unet", "dit"):
        unet = not w["prompted"]
        total = train[1] if unet else len(train[0])
        n = min(2 if unet else 1, total)
        most = max(2, inp.max_tokens * n // total)
        t0 = time.time()
        Xs = _unet_acts(inp, w, train[0], n, most) if unet else _prompt_acts(inp, w, train[0][:n], train[1], most)
        per_pic = (time.time() - t0) / n
        kept = len(_kept(inp, w))
        per_run = kept * (math.prod(SESSION.layers[w["layer"]].meta["hw"]) if unet else w["places"])
        n_exp = int(min(inp.max_tokens, total * per_run))
        held_n = held[1] if unet else len(held[0])
        noise = 0 if unet else kept / _steps(inp, w)                # the predicted noise is compared at the kept steps
        eval_sec = per_pic * held_n * (1 + (1 + n_eval) * (1 + noise))      # held-out collection, then the pictures
        base = 0
        if _is_cuda(dev):
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        steps50(Xs, min(inp.batch, len(Xs)))
        t_step, collect_sec = (time.time() - t0) / 50, per_pic * total
        row = n_vec * Xs.shape[-1] * 4
        mem = {"data_bytes": n_exp * row}
        if _is_cuda(dev):
            peak = torch.cuda.max_memory_allocated() - base
            mem.update(peak_delta=peak, extrapolated=peak + max(0, n_exp - len(Xs)) * row, resident=base)
        _free()
    else:
        srcs = [(L_, s_, inp.condition) for L_, s_ in _pairs(w)]
        Xs, n_exp, collect_sec, t_step, mem = _estimate_run(train, srcs, inp, dev, n_vec, steps50, vision=w["modality"] == "vision")
    what = f"VAE {w['what']} (latent {d_lat}, condition {inp.condition})"
    txt = _estimate_text(what, n_exp, collect_sec, t_step, inp.steps * n_models, mem, dev,
                         f"  {n_models} sizes, one after the other on one collection pass." if n_models > 1 else "")
    if held_n:
        total_sec = collect_sec + t_step * inp.steps * n_models + eval_sec
        txt = txt.replace("(+ evaluation)", "(before evaluation)") + (
            f"\n  evaluation: {held_n * (1 + n_eval)} held-out pictures ~{eval_sec / 60:.1f} min; total with it "
            f"~{total_sec / 60:.1f} min.")
    res = _estimate_result(txt, Xs, n_exp, collect_sec, t_step, mem)
    if held_n:
        res["data"]["eval_sec"] = eval_sec
    return res


# =====================================================================================
# 1. train_vae
# =====================================================================================
@tool("train_vae", GROUP, "Train VAE",
      "Train a small variational autoencoder on one point of the model and test it as a replacement, next to PCA of the same size "
      "and the zeroed point. Run with confirm off first for a time + memory estimate.", TrainVAEIn, long=True, kinds=KINDS, video=False)
def train_vae(inp: TrainVAEIn, ctx):
    w = _where(inp)
    train, held = _items(inp, w)
    ctx.cleanup.append(_free)
    if not inp.confirm:
        return _estimate(inp, w, train, held, inp.d_lat, 1)
    x, y, lim = _collect(inp, w, train, ctx)
    ctx.log(f"collected {len(x)} tokens")
    vae, pca, hist, met = _fit(inp, w, x, y, lim, inp.d_lat, ctx, _cfg(inp, w, lim, len(x)))
    n_tok = len(x)
    del x, y
    aid, meta = _save(vae, met)
    ctx.log("evaluating on held-out data")
    xh, yh, left = _heldout(inp, w, held, lim, ctx)
    zero = V.zero_map(w["d_in"], w["d_out"])
    zero.cfg.update(layer=w["layer"], in_site=w["in_site"], out_layer=w["lo"], out_site=w["out_site"], outlier_norm=lim)
    models = [vae, pca, zero]
    ev = [_ev(m, xh, yh, w["dev"]) for m in models]
    beh = _behaviour(inp, w, models, held, ctx)
    label, key = _measure(w)
    code, sentence = _verdict(beh[0], beh[1], ev[0], ev[1], label)
    res = {"artifact": aid, "d_in": w["d_in"], "d_lat": inp.d_lat, "n_tokens": n_tok, **met,
           "heldout_explained_variance": ev[0], "pca_explained_variance": ev[1], "zero_explained_variance": ev[2],
           f"{key}_replace": beh[0], f"{key}_pca": beh[1], f"{key}_zero": beh[2], "kl_replace": beh[0], "kl_pca": beh[1],
           "kl_zero": beh[2], "left_alone": left, "collapsed": met["active_units"] == 0, "verdict": code,
           "n_heldout": len(held[0]) if w["prompted"] else held[1] if w["modality"] == "unet" else len(held)}
    if "noise" in w:
        res.update(noise_err_replace=w["noise"][0], noise_err_pca=w["noise"][1], noise_err_zero=w["noise"][2])
    db.q("UPDATE artifacts SET meta=? WHERE id=?", (json.dumps({**meta, **res}), aid))
    vae.cfg.update({k: res[k] for k in V.METRICS if k in res})
    vae.save(db.get_artifact(aid)["path"])
    txt = (f"VAE artifact {aid}: {w['what']}, {w['d_in']} -> {inp.d_lat} numbers, {n_tok} tokens.\n"
           f"held-out explained variance: VAE {ev[0]:.3f}, PCA {ev[1]:.3f}, zeroed {ev[2]:.3f}\n"
           f"{label} with the point replaced: VAE {beh[0]:.4g}, PCA {beh[1]:.4g}, zeroed {beh[2]:.4g}\n"
           + ("" if "noise" not in w else "predicted noise, relative error: VAE {:.4g}, PCA {:.4g}, zeroed {:.4g}\n".format(*w["noise"]))
           + f"{sentence}\n{_collapse_text(met['active_units'], inp.d_lat)} KL of the latent: {met['kl_nats']:.2f} nats per token.\n"
           + (f"{left:.1%} of the held-out tokens are left as they are (position 0 and very large norms). " if w["modality"] not in ("unet", "dit") else "")
           + NOTE)
    plots = [P.lines({"val explained variance": hist["val_explained_variance"]}, x=hist["step"], title="VAE training", xlabel="step"),
             P.lines({"KL (nats)": hist["kl_nats"], "active units": hist["active_units"]}, x=hist["step"], title="The latent",
                     xlabel="step")]
    rows = [["held-out explained variance"] + [round(v, 4) for v in ev], [label] + [round(v, 5) for v in beh]]
    del models, vae, pca, zero
    return {"text": txt, "plots": plots, "data": res, "artifacts": [aid],
            "table": P.table(["metric", "VAE", f"PCA ({inp.d_lat})", "zeroed"], rows)}


# =====================================================================================
# 2. vae_size_sweep
# =====================================================================================
@tool("vae_size_sweep", GROUP, "VAE size sweep",
      "Train one VAE and one PCA per latent size on the same activations and plot how much each keeps: how few numbers does this "
      "point need? Run with confirm off first for an estimate.", SweepIn, long=True, kinds=KINDS, video=False)
def vae_size_sweep(inp: SweepIn, ctx):
    try:
        sizes = sorted({int(s) for s in inp.sizes.replace(" ", "").split(",") if s})
    except ValueError:
        raise ValueError(f"sizes must be whole numbers separated by commas, got {inp.sizes!r}")
    if not sizes or sizes[0] < 1:
        raise ValueError(f"sizes must be positive, got {inp.sizes!r}")
    if inp.keep and inp.keep not in sizes:
        raise ValueError(f"keep={inp.keep} is not one of the sizes {sizes}")
    w = _where(inp)
    train, held = _items(inp, w)
    ctx.cleanup.append(_free)
    if not inp.confirm:
        return _estimate(inp, w, train, held, sizes[-1], len(sizes))
    x, y, lim = _collect(inp, w, train, ctx)
    ctx.log(f"collected {len(x)} tokens")
    cfg = _cfg(inp, w, lim, len(x))
    fits = []
    for d_lat in sizes:
        vae, pca, _, met = _fit(inp, w, x, y, lim, d_lat, ctx, cfg)
        fits.append((vae, pca, met))
    n_tok = len(x)
    del x, y
    ctx.log("evaluating on held-out data")
    xh, yh, left = _heldout(inp, w, held, lim, ctx)
    zero = V.zero_map(w["d_in"], w["d_out"])
    zero.cfg.update(layer=w["layer"], in_site=w["in_site"], out_layer=w["lo"], out_site=w["out_site"], outlier_norm=lim)
    models = [m for f in fits for m in f[:2]] + [zero]
    ev = [_ev(m, xh, yh, w["dev"]) for m in models]
    beh = _behaviour(inp, w, models, held, ctx)
    label, key = _measure(w)
    data = {"sizes": sizes, "ev_vae": ev[:-1:2], "ev_pca": ev[1:-1:2], "ev_zero": ev[-1], f"{key}_vae": beh[:-1:2],
            f"{key}_pca": beh[1:-1:2], f"{key}_zero": beh[-1], "active_units": [f[2]["active_units"] for f in fits],
            "kl_nats": [f[2]["kl_nats"] for f in fits], "n_tokens": n_tok, "left_alone": left, "artifact": None}
    codes = [_verdict(data[f"{key}_vae"][i], data[f"{key}_pca"][i], data["ev_vae"][i], data["ev_pca"][i], label)[0]
             for i in range(len(sizes))]
    data["verdicts"] = codes
    if "noise" in w:
        data.update(noise_err_vae=w["noise"][:-1:2], noise_err_pca=w["noise"][1:-1:2], noise_err_zero=w["noise"][-1])

    def at(code):
        return ", ".join(str(s) for s, c in zip(sizes, codes) if c == code)
    lines = [f"VAE size sweep of {w['what']}: {n_tok} tokens, {len(sizes)} sizes."]
    if at("pca"):
        lines.append(f"PCA does as well or better than the VAE at size(s) {at('pca')}.")
    if at("vae"):
        lines.append(f"The VAE does better than PCA at size(s) {at('vae')}.")
    if at("mixed"):
        lines.append(f"Mixed (one measure each way) at size(s) {at('mixed')}.")
    flat = [s for s, f in zip(sizes, fits) if f[2]["active_units"] == 0]
    if flat:
        lines.append(f"Posterior collapse at size(s) {', '.join(map(str, flat))}: no latent unit carries information.")
    lines.append((f"{left:.1%} of the held-out tokens are left as they are. " if w["modality"] not in ("unet", "dit") else "") + NOTE)
    arts = []
    if inp.keep:
        vae, _, met = fits[sizes.index(inp.keep)]
        i = sizes.index(inp.keep)
        met = {**met, "d_lat": inp.keep, "heldout_explained_variance": data["ev_vae"][i], "pca_explained_variance": data["ev_pca"][i],
               f"{key}_replace": data[f"{key}_vae"][i], f"{key}_pca": data[f"{key}_pca"][i], f"{key}_zero": data[f"{key}_zero"]}
        aid, _ = _save(vae, met)
        data["artifact"] = aid
        arts = [aid]
        lines.append(f"Kept the VAE of size {inp.keep} as artifact {aid}.")
    n = len(sizes)
    plots = [P.lines({"VAE": data["ev_vae"], "PCA": data["ev_pca"], "zeroed": [data["ev_zero"]] * n}, x=sizes,
                     title="Held-out explained variance", xlabel="latent size"),
             P.lines({"VAE": data[f"{key}_vae"], "PCA": data[f"{key}_pca"], "zeroed": [data[f"{key}_zero"]] * n}, x=sizes,
                     title=f"{label} with the point replaced", xlabel="latent size")]
    for p in plots:
        p["layout"]["xaxis"]["type"] = "log"
    rows = [[s, round(data["ev_vae"][i], 4), round(data["ev_pca"][i], 4), round(data[f"{key}_vae"][i], 5),
             round(data[f"{key}_pca"][i], 5), data["active_units"][i]] for i, s in enumerate(sizes)]
    del models, fits, zero
    return {"text": "\n".join(lines), "plots": plots, "data": data, "artifacts": arts,
            "table": P.table(["size", "explained var. VAE", "explained var. PCA", f"{label} VAE", f"{label} PCA", "active units"], rows)}


# =====================================================================================
# 3. vae_trajectory / stack_vae
# =====================================================================================
_VAE = Field(0, description="VAE artifact id", json_schema_extra={"choices": "artifacts:vae"})


def _load_vae(aid: int):
    """The VAE, checked against the loaded model."""
    SESSION.require()
    vae = load_artifact(aid, _dev(), types=("vae",))
    c = vae.cfg
    if any(c.get(k) is None for k in ("layer", "in_site", "out_layer", "out_site")):
        raise ValueError(f"VAE #{aid} does not say which layer and site it was trained on, so no text can be run through it")
    mod = c.get("modality") if c.get("modality") in ("unet", "dit") else ""
    if mod != (SESSION.kind if _pictures() else ""):
        on = {"unet": "an image UNet", "dit": "a text-to-image transformer"}.get(mod, "a language model")
        raise ValueError(f"VAE #{aid} was trained on {on}; load that kind of model")
    if c.get("modality") == "vision" and not SESSION.is_vlm:
        raise ValueError(f"VAE #{aid} reads a vision encoder: load a vision-language model")
    for L_, s_, d in ((c["layer"], c["in_site"], c["d_in"]), (c["out_layer"], c["out_site"], c["d_out"])):
        if s_.startswith("vis_"):
            VA.check_layer(s_, L_)
        elif not 0 <= L_ < SESSION.n_layers:
            raise ValueError(f"VAE #{aid} uses layer {L_}, the loaded model has layers 0..{SESSION.n_layers - 1}")
        have = SESSION.site_dim(s_, L_)
        if have != d:
            raise ValueError(f"VAE #{aid} is {d} wide at {s_}, the loaded model is {have} wide there: it was trained on another model")
    return vae


def _other_model(vae) -> str:
    """A note when the VAE comes from another model of the same shape, e.g. the base of the loaded fine-tune. Allowed, but said."""
    trained, loaded = (Path(str(s or "").rstrip("/\\")).name for s in (vae.cfg.get("model"), SESSION.source))
    return f"Note: this VAE was trained on {trained}, the loaded model is {loaded}." if trained and trained.lower() != loaded.lower() else ""


class StackVAEIn(BaseModel):
    vae: int = _VAE
    positions: str = Field("all", description="all | last | prompt | gen | image | text | 3,4,-1. Pictures: all = the whole picture")


@tool("stack_vae", GROUP, "Replace a point with its VAE",
      "Add a Stack edit: the VAE's output point is replaced by what the VAE makes of its input point.", StackVAEIn,
      kinds=KINDS, video=False)
def stack_vae(inp: StackVAEIn, ctx):
    vae = _load_vae(inp.vae)
    c = vae.cfg
    pos = picture_positions(inp.positions) if _pictures() else parse_positions(inp.positions)
    iv = ctx.stack.add(Intervention("vae_replace", c["out_layer"], c["out_site"], pos, {"tc": vae},
                                    f"VAE #{inp.vae} @{c['out_layer']} {c['out_site']}"))
    blk = {"vision": "vision block ", "unet": "unit ", "dit": "block "}.get(c.get("modality"), "L")
    return {"text": f"added: {blk}{c['out_layer']} {c['out_site']} := VAE #{inp.vae} ({c['d_lat']} numbers) of {blk}{c['layer']} {c['in_site']}"
                    + (f"\n{note}" if (note := _other_model(vae)) else ""),
            "data": [iv.describe()]}


class TrajIn(BaseModel):
    vae: int = _VAE
    prompts: str = Field("The capital of France is\nThe capital of Japan is", description="one prompt per line; the first is the reference",
                         json_schema_extra={"multiline": True, "picture_default": "a photo of a cat\na photo of a dog"})
    new_tokens: int = Field(20, ge=0, le=512, description="tokens to generate (greedy); 0 = only read the prompt", json_schema_extra=LM)
    compare_stack: bool = Field(True, description="with an active Stack: also run every prompt without it")
    seeds: str = Field("0", description="seeds, e.g. 0,1: every prompt is drawn with every seed", json_schema_extra=PICTURE)
    place: str = Field("mean", description="mean = the whole picture, or one place: row,column", json_schema_extra=PICTURE)
    steps: int = Field(0, ge=0, description="denoising steps (0 = the model's own)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = 256 or smaller)", json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)


@torch.no_grad()
def _path(vae, prompt: str, new_tokens: int, use_stack: bool) -> dict:
    """Greedy generation; the VAE's input point of every token but position 0. -> {"ids", "n_prompt", "raw" (T, d)}."""
    c = vae.cfg
    key = (c["layer"], c["in_site"])
    enc = SESSION.encode(format_prompt(prompt))
    n = enc["input_ids"].shape[1]
    with STACK.run(use_stack=use_stack, capture=[key], prompt_len=n) as cap:
        if new_tokens:      # one token more than asked: the last one generated is never read by the model
            ids = SESSION.model.generate(**enc, do_sample=False, max_new_tokens=new_tokens + 1, pad_token_id=SESSION.tok.pad_token_id)[0]
        else:
            SESSION.model(**enc)
            ids = enc["input_ids"][0]
    raw = torch.cat([h[0] for h in cap[key]])
    ids = ids[:len(raw)].tolist()
    return {"ids": ids[1:], "n_prompt": n - 1, "raw": raw[1:]}


def _picture_path(vae, prompt: str, seed: int, inp, use_stack: bool) -> dict:
    """One place (or the mean of the picture) at every denoising step. -> {"raw", "mu", "sd" (steps, d), "labels", "picture"}."""
    key = (vae.cfg["layer"], vae.cfg["in_site"])
    kw = {**picture_kw(inp), "seed": seed}
    n = n_steps(kw)
    X, _, info = PA.collect([prompt], [key], record=range(n), use_stack=use_stack, **kw)
    X = X[:, 0].float().reshape(n, -1, X.shape[-1])
    h, w = info["grid"]
    if inp.place.strip().lower() not in ("", "mean"):
        try:
            r, c = (int(v) for v in inp.place.split(","))
        except ValueError:
            raise ValueError(f"place must be mean or row,column, got {inp.place!r}")
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"place {inp.place!r} is outside the {h} x {w} grid")
        X = X[:, r * w + c:r * w + c + 1]
    mu, logvar = (t.float().cpu() for t in vae.encode_dist(X.reshape(-1, X.shape[-1]).to(vae.b_in.device)))
    mean = lambda t: t.reshape(n, -1, t.shape[-1]).mean(1)
    return {"raw": X.mean(1), "mu": mean(mu), "sd": mean((0.5 * logvar).exp()), "labels": [f"step {s}" for s in range(n)],
            "picture": info["pictures"][0]}


def _pca3(clouds: list[torch.Tensor]) -> list[list]:
    """Joint PCA of all paths -> one list of [x, y, z] per path."""
    X = torch.cat(clouds)
    mean = X.mean(0)
    Vh = torch.linalg.svd(X - mean, full_matrices=False)[2][:3]
    out = [(c - mean) @ Vh.T for c in clouds]
    return [torch.nn.functional.pad(p, (0, 3 - p.shape[1])).tolist() for p in out]


def _mean_distance(X: torch.Tensor) -> float:
    """Mean distance between random pairs of points."""
    g = torch.Generator().manual_seed(0)
    i, j = torch.randint(len(X), (2, 4000), generator=g)
    d = (X[i] - X[j])[i != j].norm(dim=-1)
    return float(d.mean()) if len(d) and float(d.mean()) > 0 else 1.0


def _rank_corr(a: list, b: list) -> float | None:
    """Spearman correlation (ties get their average rank); None when there is nothing to rank."""
    if len(a) < 3:
        return None

    def ranks(v):
        _, inv, count = torch.unique(torch.tensor(v, dtype=torch.float64), return_inverse=True, return_counts=True)
        return (count.cumsum(0) - (count - 1) / 2.0)[inv]
    x, y = ranks(a), ranks(b)
    x, y = x - x.mean(), y - y.mean()
    den = float(x.norm() * y.norm())
    return float(x @ y) / den if den > 0 else None


@tool("vae_trajectory", GROUP, "VAE trajectories",
      "Follow generations as paths in a VAE's latent and in the raw activation space, and see where they part. On pictures a "
      "path runs over the denoising steps.", TrajIn, long=True, kinds=KINDS, video=False)
def vae_trajectory(inp: TrajIn, ctx):
    vae = _load_vae(inp.vae)
    if vae.cfg.get("modality") == "vision":
        raise ValueError("vae_trajectory follows text tokens: trajectories on pictures are not available yet")
    pic = _pictures()
    prompts = [p.strip() for p in inp.prompts.splitlines() if p.strip()]
    seeds = [0]
    if pic:
        try:
            seeds = [int(s) for s in inp.seeds.replace(" ", "").split(",") if s] or [0]
        except ValueError:
            raise ValueError(f"seeds must be whole numbers separated by commas, got {inp.seeds!r}")
        if not SESSION.is_text and SESSION.kind == "unet":
            prompts = [""]
    if not prompts:
        raise ValueError("give at least one prompt")
    edits = sum(i.enabled for i in STACK.stack)
    modes = ([False, True] if inp.compare_stack else [True]) if edits else [False]
    todo = [(p, seed, s) for s in modes for p in prompts for seed in seeds]
    raws, mus, sds, paths, shots = [], [], [], [], []
    for prompt, seed, stacked in ctx.progress(todo, desc="trajectories"):
        if pic:
            r = _picture_path(vae, prompt, seed, inp, stacked)
            raws.append(r["raw"])
            mus.append(r["mu"])
            sds.append(r["sd"])
            shots.append(r["picture"])
            paths.append({"prompt": prompt, "seed": seed, "stack": stacked, "tokens": r["labels"], "n_prompt": 0})
            continue
        r = _path(vae, prompt, inp.new_tokens, stacked)
        if not r["ids"]:
            raise ValueError(f"prompt {prompt!r} has a single token and new_tokens is 0: nothing to follow")
        mu, logvar = (t.float().cpu() for t in vae.encode_dist(r["raw"].to(vae.b_in.device)))
        raws.append(r["raw"].float())
        mus.append(mu)
        sds.append((0.5 * logvar).exp())
        paths.append({"prompt": prompt, "stack": stacked, "tokens": SESSION.token_labels(r["ids"]), "n_prompt": r["n_prompt"],
                      "ids": r["ids"]})
    lat_scale, raw_scale = _mean_distance(torch.cat(mus)), _mean_distance(torch.cat(raws))
    split, ref = [], paths[0].get("ids")
    for i, (pth, lat, raw) in enumerate(zip(paths, _pca3(mus), _pca3(raws))):
        n = min(len(mus[i]), len(mus[0]))
        pth.update(latent=lat, raw=raw, dist_latent=((mus[i][:n] - mus[0][:n]).norm(dim=-1) / lat_scale).tolist(),
                   dist_raw=((raws[i][:n] - raws[0][:n]).norm(dim=-1) / raw_scale).tolist())
        if pic:                                 # the first step more than a quarter of a random distance from path 1
            for space in ("latent", "raw"):
                pth[f"split_{space}"] = next((t for t, d in enumerate(pth[f"dist_{space}"]) if d > .25), None)
            split.append(pth["split_latent"])
            continue
        ids = pth.pop("ids")
        first = next((t for t, (a, b) in enumerate(zip(ids, ref)) if a != b), None)
        split.append(first if first is not None or len(ids) == len(ref) else min(len(ids), len(ref)))
    rho = _rank_corr([d for p in paths[1:] for d in p["dist_latent"]], [d for p in paths[1:] for d in p["dist_raw"]])
    sd = torch.cat(sds)
    floor = float(sd.norm(dim=-1).mean()) / lat_scale
    colors = [COLORS[i % len(COLORS)] for i in range(len(paths))]
    names = [f"{i + 1}. {p['prompt'][:30]}" + (f" (seed {p['seed']})" if pic else "") + (" [Stack]" if p["stack"] else "")
             for i, p in enumerate(paths)]
    plots = []
    for space, title in (("latent", "Paths in the VAE latent (joint PCA)"), ("raw", "The same paths in the raw activations (joint PCA)")):
        groups = {names[i]: {**{a: [pt[k] for pt in p[space]] for k, a in enumerate("xyz")}, "text": p["tokens"],
                             "line": {"color": colors[i]}, "marker": {"size": 3, "color": colors[i]}} for i, p in enumerate(paths)}
        plots.append(P.scatter3d(groups, title=title, mode="lines+markers"))
    at = f"L{vae.cfg['layer']} {vae.cfg['in_site']} (position 0 left out)" if not pic else \
        f"{'unit' if SESSION.kind == 'unet' else 'block'} {vae.cfg['layer']} {vae.cfg['in_site']} over the denoising steps ({inp.place})"
    text = [f"{len(paths)} path(s) through {at}, latent of {vae.cfg['d_lat']} numbers."]
    if len(paths) > 1:
        for space in ("latent", "raw"):
            plots.append(P.lines({names[i]: p[f"dist_{space}"] for i, p in enumerate(paths) if i},
                                 title=f"Distance to path 1, {space} space (1 = two random {'points' if pic else 'tokens'})",
                                 xlabel="step" if pic else "token"))
        where = [f"path {i + 1} at {'step' if pic else 'token'} {s}" for i, s in enumerate(split) if i and s is not None]
        if pic:
            raw_at = [f"path {i + 1} at step {p['split_raw']}" for i, p in enumerate(paths) if i and p["split_raw"] is not None]
            text.append("Parts from path 1 (a quarter of a random distance) in the latent: " + (", ".join(where) or "never")
                        + "; in the raw activations: " + (", ".join(raw_at) or "never") + ".")
        else:
            text.append("First different token from path 1: " + (", ".join(where) if where else "none, the tokens are the same") + ".")
    else:
        text.append("Give a second prompt, or put an edit on the Stack, to compare paths.")
    text.append(f"The latent's own uncertainty is about {floor:.2f} of a random distance: smaller differences than that mean nothing.")
    if rho is not None:
        text.append(f"Rank correlation of the latent and raw distance curves: {rho:.3f}." +
                    (" The latent shows nothing the raw space does not." if rho > 0.95 else ""))
    text += [n for n in (_other_model(vae),) if n] + [NOTE]
    said = lambda v: "" if v is None else v
    if pic:
        plots.insert(0, PI.strip(shots, [f"path {i + 1}" for i in range(len(shots))], "the finished pictures"))
        columns = ["path", "steps", "parts at (latent)", "parts at (raw)"]
        rows = [[names[i], len(p["tokens"]), said(p["split_latent"]), said(p["split_raw"])] for i, p in enumerate(paths)]
    else:
        columns = ["path", "tokens", "splits at", "generated"]
        rows = [[names[i], len(p["tokens"]), said(split[i]), "".join(p["tokens"][p["n_prompt"]:])[:80]] for i, p in enumerate(paths)]
    data = {"vae": inp.vae, "layer": vae.cfg["layer"], "site": vae.cfg["in_site"], "paths": paths, "split": split, "colors": colors,
            "floor": floor, "posterior_sd": float(sd.mean()), "rank_correlation": rho}
    return {"text": "\n".join(text), "plots": plots, "data": data, "table": P.table(columns, rows)}


# =====================================================================================
# 4. load_vae
# =====================================================================================
class LoadVAEIn(BaseModel):
    path: str = Field("", description="a folder or .zip on this machine with cfg.json and vae_weights.safetensors (the download of a VAE)")
    file: str = Field("", description="or an uploaded .zip", json_schema_extra={"choices": "uploads", "upload": True})
    name: str = Field("", description="blank = the name it was saved with")


@tool("load_vae", GROUP, "Load a saved VAE",
      "Add a VAE from its saved files to the library. No model is needed; running text through it needs the model it was trained on.",
      LoadVAEIn, needs_model=False)
def load_vae(inp: LoadVAEIn, ctx):
    path, upload = inp.path.strip().strip('"'), inp.file.strip()
    if bool(path) == bool(upload):
        raise ValueError("give either a path or an uploaded file")
    vae = V.read_saved(db.DATA / "uploads" / Path(upload).name if upload else Path(path).expanduser())
    c = vae.cfg
    c["name"] = str(inp.name or c.get("name") or "vae")
    aid, folder = _new_artifact_dir("vae", c["name"], c, c.get("model"))
    vae.save(folder)
    ev = c.get("heldout_explained_variance")
    point = "an unstated point" if c.get("layer") is None or c.get("in_site") is None else f"layer {c['layer']} {c['in_site']}"
    return {"text": f"loaded VAE artifact {aid} ({c['name']}): {c['d_in']} -> {c['d_lat']} -> {c['d_out']} numbers, trained on "
                    f"{c.get('model') or 'an unnamed model'} at {point}"
                    + ("" if ev is None else f", held-out explained variance {ev:.3f}") + f". {NOTE}",
            "data": {"artifact": aid, **{k: c.get(k) for k in ("d_in", "hidden", "d_lat", "d_out", "model", "layer", "in_site",
                                                               "out_layer", "out_site", "beta", "heldout_explained_variance")}},
            "artifacts": [aid]}
