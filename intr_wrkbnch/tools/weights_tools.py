"""Weight-space tools (P4): weight directions from many sources, the 2-D perturbation
landscape (ported from the perturbation notebook), comparing weight directions across
trained models, and per-layer weight diffs between checkpoints.

Weight-direction specs: random[:seed] | model:<hf id or folder> | wdir:<artifact id> | grad:<probe dataset> | lora:<id>
(see intr_wrkbnch/core/weights.py). The model is always restored after a perturbation, even on cancel.
"""
from __future__ import annotations

import time
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core import datasets as D
from ..core import plots as P
from ..core import weights as W
from ..core.hooks import STACK
from ..core import picture_acts as PA
from ..core.gen import padding_safe, target_rows
from ..core.picture_form import KINDS, LM, PICTURE, _PictureIn
from ..core.registry import tool
from ..core.session import SESSION
from . import weights_pictures as WP
from .stack import parse_layers

G = "Weights"
Norm = Literal["filter", "none", "unit"]
WDIR_HELP = "random[:seed] | model:<hf id or folder> | wdir:<artifact id> | grad:<probe dataset> | lora:<id>"


# ---------------- batched probe scoring ----------------
def _probe_batch(rows):
    tok = SESSION.tok
    seqs, spans = [], []
    for r in rows:
        p = tok(r["input"])["input_ids"]
        t = tok(r["target"], add_special_tokens=False)["input_ids"] or [tok.eos_token_id]
        seqs.append(p + t)
        spans.append((len(p), len(p) + len(t)))
    T = max(map(len, seqs))
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (T - len(s)) for s in seqs], device=SESSION.device)
    mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=SESSION.device)
    return ids, mask, spans


@torch.no_grad()
def _score(batch, use_stack: bool, ref_lp=None, chunk: int = 8) -> dict:
    """Sub-batches of `chunk` rows: full-vocab logits are big (rows x T x ~150k floats)."""
    ids, mask, spans = batch
    first, seq, last = [], [], []
    if not padding_safe(use_stack):                   # one row at a time, following generation
        for i, (a, b) in enumerate(spans):
            target = ids[i, a:b].tolist()
            lp = target_rows(ids[i, :a].tolist(), target, use_stack)
            tl = lp[torch.arange(len(target)), target]
            first.append(float(tl[0].exp()))
            seq.append(float(tl.sum()))
            last.append(lp[0])
        spans = []
    with STACK.run(use_stack=use_stack):
        for c0 in range(0, len(spans), chunk):
            logits = SESSION.model(input_ids=ids[c0:c0 + chunk], attention_mask=mask[c0:c0 + chunk]).logits
            for i, (a, b) in enumerate(spans[c0:c0 + chunk]):
                lp = torch.log_softmax(logits[i, a - 1:b - 1].float(), -1)
                tl = lp.gather(-1, ids[c0 + i, a:b, None]).squeeze(-1)
                first.append(float(tl[0].exp()))
                seq.append(float(tl.sum()))
                last.append(lp[0].cpu())
            del logits
    last = torch.stack(last)
    out = {"first_prob": first, "seq_logprob": seq, "last_lp": last}
    if ref_lp is not None:
        out["kl"] = (ref_lp.exp() * (ref_lp - last)).sum(-1).tolist()
    return out


def _cats(rows):
    cats = {}
    for i, r in enumerate(rows):
        cats.setdefault(r.get("category", "default"), []).append(i)
    return cats


def _grid(rng: str, steps: int) -> list[float]:
    a, b = [float(x) for x in rng.replace(" ", "").split(",")]
    return torch.linspace(a, b, steps).tolist() if steps > 1 else [a]


def _dirs(spec: str, layer: int, norm: str, ctx=None) -> dict:
    if ctx:
        ctx.log(f"L{layer}: resolving {spec}")
    return W.normalise(W.resolve_wdir(spec, layer), layer, norm)


def _rel_sizes(d: dict, layer: int, keys) -> list[float]:
    """|d[k]| / |W[k]| for each tensor key of one layer."""
    params = W.layer_params(layer)
    return [float(d[k].norm() / params[k].detach().float().norm().cpu().clamp(min=1e-12)) for k in keys]


# =====================================================================================
class LandIn(BaseModel):
    layers: str = Field("14", description="one grid per layer: '14' | '10,14,20'. Image UNets: units moved together in one grid "
                                          "(blank = the middle one)", json_schema_extra={"picture_default": ""})
    d1: str = Field("random:0", description=WDIR_HELP, json_schema_extra={"choices": "wdirs"})
    d2: str = Field("random:1", description="blank = 1-D sweep along d1 only", json_schema_extra={"choices": "wdirs"})
    norm: Norm = Field("filter", description="filter = per-tensor unit x weight norm (notebook); none = raw (model: alpha 1 = that checkpoint)")
    orthogonalise: bool = Field(True, description="remove d1's component from d2 (per tensor)")
    alpha: str = Field("-1,1", description="range along d1", json_schema_extra={"picture_default": "-0.2,0.2"})
    beta: str = Field("-1,1", description="range along d2", json_schema_extra={"picture_default": "-0.2,0.2"})
    steps: int = Field(11, description="grid points per axis (11x11 = 121 forward passes per layer)",
                       json_schema_extra={"picture_default": 5})
    dataset: str = Field("probe_words", json_schema_extra={"choices": "datasets:probe", **LM})
    max_rows: int = Field(64, json_schema_extra=LM)
    metric: Literal["first_prob", "seq_logprob", "kl"] = Field("first_prob", description="kl = KL(base || perturbed) at the answer position",
                                                               json_schema_extra=LM)
    prompt: str = Field("a photo of a cat", description="the picture's prompt", json_schema_extra=PICTURE)
    denoise_steps: int = Field(0, ge=0, description="denoising steps of the picture (0 = the model's own)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the picture in pixels (0 = the model's own)", json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)
    seed: int = Field(0, ge=0, description="seed of the picture", json_schema_extra=PICTURE)
    record: str = Field("", description="denoising steps to measure at (blank = 4 spread over the run)", json_schema_extra=PICTURE)
    use_stack: bool = False


@tool("perturb_landscape", G, "Weight-perturbation landscape",
      "W = W0 + a*d1 + b*d2 on one decoder layer; scores a probe set at every grid point (per category). "
      "Directions: random, another checkpoint (e.g. model:Qwen/Qwen3-0.6B-Base), a gradient, or a saved wdir. "
      "Image UNets: the weights of units move; height = change of the prediction, with pictures at the corners and the centre.",
      LandIn, long=True, kinds=KINDS)
def perturb_landscape(inp: LandIn, ctx):
    if PA.is_picture_model():
        return WP.perturb_landscape(inp, ctx)
    rows = D.rows(inp.dataset, inp.max_rows)
    if not rows or "input" not in rows[0]:
        raise ValueError("needs a probe dataset (input/target/category)")
    batch = _probe_batch(rows)
    cats = _cats(rows)
    A = _grid(inp.alpha, inp.steps)
    B = _grid(inp.beta, inp.steps) if inp.d2.strip() else [0.0]
    base = _score(batch, inp.use_stack)
    plots, data, notes = [], {"alpha": A, "beta": B, "layers": {}}, []
    t0 = time.time()
    for layer in parse_layers(inp.layers):
        d1 = _dirs(inp.d1, layer, inp.norm, ctx)
        d2 = None
        if inp.d2.strip():
            d2 = _dirs(inp.d2, layer, inp.norm, ctx)
            cos = W.cosine(d1, d2)
            if inp.orthogonalise:
                d2 = W.orthogonalise(d2, d1)
            notes.append(f"L{layer}: cos(d1,d2) before orthogonalising = {cos:.4f}")
        rel = sum(float(v.norm() ** 2) for v in d1.values()) ** .5 / \
            sum(float(p.detach().float().norm() ** 2) for p in W.layer_params(layer).values()) ** .5
        notes.append(f"L{layer}: |d1| / |W| = {rel:.4f}")
        grid = {c: [[0.0] * len(A) for _ in B] for c in cats}
        grid_all = [[0.0] * len(A) for _ in B]
        pts = [(i, j) for i in range(len(B)) for j in range(len(A))]
        with W.perturbed(layer) as setw:
            for i, j in ctx.progress(pts, desc=f"L{layer} grid"):
                terms = [(A[j], d1)] + ([(B[i], d2)] if d2 is not None else [])
                setw(terms)
                s = _score(batch, inp.use_stack, base["last_lp"] if inp.metric == "kl" else None)
                vals = s[inp.metric]
                for c, idx in cats.items():
                    grid[c][i][j] = sum(vals[k] for k in idx) / len(idx)
                grid_all[i][j] = sum(vals) / len(vals)
        data["layers"][layer] = {"by_category": grid, "all": grid_all}
        zl = {"first_prob": "target prob", "seq_logprob": "target log-prob", "kl": "KL vs base"}[inp.metric]
        if d2 is not None:
            plots.append(P.surface(grid_all, A, B, f"L{layer} landscape: mean {zl}", "alpha (d1)", "beta (d2)", zl))
            for c, z in grid.items():
                plots.append(P.heatmap(z, A, B, f"L{layer} [{c}] mean {zl}", "alpha (d1)", "beta (d2)"))
        else:
            plots.append(P.lines({c: z[0] for c, z in grid.items()} | {"all": grid_all[0]}, A,
                                 f"L{layer}: {zl} along d1", "alpha", zl))
    # self-check: weights restored exactly
    after = _score(batch, inp.use_stack)
    drift = max(abs(a - b) for a, b in zip(after["seq_logprob"], base["seq_logprob"]))
    notes.append(f"restore check: max |log-prob drift| after the run = {drift:.2e} (should be 0)")
    cat_base = {c: round(sum(base[inp.metric if inp.metric != 'kl' else 'first_prob'][k] for k in idx) / len(idx), 4)
                for c, idx in cats.items()}
    text = (f"{len(rows)} probes, {len(A)}x{len(B)} grid, {time.time() - t0:.0f}s. Unperturbed per category: {cat_base}\n"
            + "\n".join(notes))
    return {"text": text, "plots": plots, "data": data}


# =====================================================================================
_GRAD_PROMPTS = Field("a photo of a cat\na photo of a dog", description="prompts of a grad direction on an image UNet, one per "
                      "line (the first 4)", json_schema_extra={"multiline": True, **PICTURE})


class WDirIn(_PictureIn):
    source: str = Field("model:Qwen/Qwen3-0.6B-Base", description=WDIR_HELP,
                        json_schema_extra={"choices": "wdirs", "picture_default": "random:0"})
    layers: str = Field("all", description="layers stored now ('all' | '10-20' | '3'); any other layer is rebuilt from the same recipe when used "
                                           "(image models: blank = the middle one)", json_schema_extra={"picture_default": ""})
    prompts: str = _GRAD_PROMPTS
    norm: Norm = "none"
    name: str = ""


@tool("weight_direction", G, "Make weight direction",
      "Build and save a per-layer weight direction (wdir artifact) from another checkpoint, a probe gradient or random; "
      "shows how big it is relative to each layer's weights. Image models: units or blocks; a gradient only on UNets.",
      WDirIn, long=True, kinds=KINDS)
def weight_direction(inp: WDirIn, ctx):
    if PA.is_picture_model():
        return WP.weight_direction(inp, ctx)
    layers = parse_layers(inp.layers)
    dirs, rel_rows = {}, []
    kinds = None
    for L in ctx.progress(layers, desc="layers"):
        dirs[L] = d = W.normalise(W.resolve_wdir(inp.source, L), L, inp.norm)
        kinds = list(d)
        rel_rows.append(_rel_sizes(d, L, kinds))
    name = inp.name or inp.source.replace(":", "_").replace("/", "_")
    aid = W.save_wdir(name, dirs, {"source": inp.source, "norm": inp.norm})
    short = [k.replace(".weight", "") for k in kinds]
    plots = [P.heatmap(rel_rows, short, layers, f"|delta| / |W| per tensor ({inp.source})", "tensor", "layer"),
             P.lines({"mean rel. size": [sum(r) / len(r) for r in rel_rows]}, layers, "relative size per layer", "layer")]
    return {"text": f"saved weight direction wdir:{aid} '{name}' over {len(layers)} layers.",
            "plots": plots, "artifacts": [aid], "data": {"wdir": aid}}


# =====================================================================================
class WCmpIn(_PictureIn):
    directions: str = Field("model:Qwen/Qwen3-0.6B-Base\ngrad:probe_words\nrandom:0",
                            description="one weight direction per line (" + WDIR_HELP + ")",
                            json_schema_extra={"multiline": True, "picture_default": "random:0\nrandom:1"})
    layers: str = Field("0,4,8,12,16,20,24,27", description="image models: blank = 4 spread over the model",
                        json_schema_extra={"picture_default": ""})
    prompts: str = _GRAD_PROMPTS
    detail_layer: int = Field(-1, description="also show per-tensor cosines at this layer (-1 = off)")


@tool("weight_compare", G, "Compare weight directions",
      "Cosine similarity between weight directions (e.g. what fine-tuning changed vs a probe gradient vs random), per layer.",
      WCmpIn, long=True, kinds=KINDS)
def weight_compare(inp: WCmpIn, ctx):
    if PA.is_picture_model():
        return WP.weight_compare(inp, ctx)
    specs = [s.strip() for s in inp.directions.splitlines() if s.strip()]
    if len(specs) < 2:
        raise ValueError("give at least two directions")
    layers = parse_layers(inp.layers)
    pairs = [(a, b) for i, a in enumerate(specs) for b in specs[i + 1:]]
    z = [[0.0] * len(layers) for _ in pairs]
    detail = None
    for li, L in enumerate(ctx.progress(layers, desc="layers")):
        ds = {s: W.resolve_wdir(s, L) for s in specs}
        for pi, (a, b) in enumerate(pairs):
            z[pi][li] = W.cosine(ds[a], ds[b])
        if L == inp.detail_layer:
            keys = list(ds[specs[0]])
            detail = P.table(["pair"] + [k.replace(".weight", "") for k in keys],
                             [[f"{a} vs {b}"] + [round(W.cosine({k: ds[a][k]}, {k: ds[b][k]}), 4) for k in keys]
                              for a, b in pairs])
    labels = [f"{a} | {b}" for a, b in pairs]
    out = {"text": "cosine over all tensors of each layer (random pairs sit near 0 in this many dimensions).",
           "plots": [P.heatmap(z, layers, labels, "cosine(direction A, direction B) per layer", "layer",
                               colorscale="RdBu", zmin=-1, zmax=1),
                     P.lines(dict(zip(labels, z)), layers, "cosine per layer", "layer", "cosine")],
           "data": {"pairs": labels, "layers": layers, "cos": z}}
    if detail:
        out["table"] = detail
    return out


# =====================================================================================
class WDiffIn(BaseModel):
    other: str = Field("Qwen/Qwen3-0.6B-Base", description="HF id / link / folder of a checkpoint with the same architecture "
                                                           "(image UNet: a diffusers model; transformer: a model file)",
                       json_schema_extra={"picture_default": ""})


@tool("weight_diff", G, "Weight diff vs another checkpoint",
      "Relative change |W_other - W| / |W| for every tensor of every layer: where did training change the model?",
      WDiffIn, long=True, kinds=KINDS)
def weight_diff(inp: WDiffIn, ctx):
    if PA.is_picture_model():
        return WP.weight_diff(inp, ctx)
    ref = inp.other.strip()
    rows, keys = [], None
    for L in ctx.progress(range(SESSION.n_layers), desc="layers"):
        d = W.model_delta(ref, L)
        keys = keys or list(d)
        rows.append(_rel_sizes(d, L, keys))
    short = [k.replace(".weight", "") for k in keys]
    per_layer = [sum(r) / len(r) for r in rows]
    per_tensor = [sum(r[i] for r in rows) / len(rows) for i in range(len(keys))]
    top = sorted(((rows[L][i], L, short[i]) for L in range(len(rows)) for i in range(len(keys))), reverse=True)[:10]
    return {"text": f"{ref} vs {SESSION.source}: most-changed tensors: " +
                    ", ".join(f"L{L} {k} {v:.3%}" for v, L, k in top),
            "plots": [P.heatmap(rows, short, list(range(len(rows))), "relative change |dW|/|W|", "tensor", "layer"),
                      P.lines({"mean": per_layer}, None, "mean relative change per layer", "layer"),
                      P.bars(short, per_tensor, "mean relative change per tensor type")],
            "data": {"tensors": short, "rel": rows}}
