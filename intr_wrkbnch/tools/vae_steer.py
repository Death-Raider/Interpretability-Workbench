"""Two tools on top of a saved VAE (docs/VAE.md), in the VAE group.

  vae_steer      : move the latent along "mean of side A - mean of side B" and compare with a plain steering vector of the same
                   size of change, at the same point
  compare_coders : a VAE, PCA of its size, an SAE and a transcoder as replacements of the same point

Text layers of language models; image UNets and text-to-image transformers (docs/PLAN_JOIN.md), where the damage is the
change of the picture.
"""
from __future__ import annotations

from typing import Literal

import math

import torch
from pydantic import BaseModel, Field

from ..core import coders as C
from ..core import db
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core import vae as V
from ..core.gen import forward, generate
from ..core.hooks import SITE_ORDER, STACK, Intervention, site_order, tc_sites
from ..core.registry import tool
from ..core.sae import load_artifact
from ..core.session import SESSION
from .coders_tools import _check_layer, _free, _kl_rows, _split_texts
from .sae_tools import LM, PICTURE, _dev
from .stack import parse_positions
from .steer import DirIn, _pos_idx, contrast_sides
from .vae_tools import (GROUP, KINDS, NOTE, _load_vae, _other_model, _pictures, n_steps, picture_damage, picture_kw,
                        picture_positions, picture_prompts, places)

LATER = 4                       # the projection effect is measured this many layers after the edit (or at the last one)
NEUTRAL = ("I think the weather today is\nThe meeting on Tuesday was\nMy neighbour said that the\nThe package arrived and it\n"
           "We walked to the station and\nThe report says the new system\nThis morning the kitchen was\nThe book on the table is")
CLEAR = 0.1                     # a method is called better when it is ahead by this share at every damage level


def _side(name: str):
    """make_direction's field, unchanged."""
    return DirIn.model_fields[name]


class VAESteerIn(BaseModel):
    vae: int = Field(0, description="VAE artifact id (one that reads and writes the same point)", json_schema_extra={"choices": "artifacts:vae"})
    source: Literal["contrast dataset", "two datasets", "two prompts"] = _side("source")
    contrast: str = _side("contrast")
    dataset_a: str = _side("dataset_a")
    dataset_b: str = _side("dataset_b")
    prompt_a: str = _side("prompt_a")
    prompt_b: str = _side("prompt_b")
    max_rows: int = _side("max_rows")
    strengths: str = Field("0.5,1,2,4", description="multiples of the latent difference mean(A) - mean(B); negative steers toward B")
    positions: str = Field("all", description="all | last | prompt | gen | 3,4,-1")
    prompts: str = Field(NEUTRAL, description="neutral texts, one per line: damage and effect are measured on them, the first one is continued",
                         json_schema_extra={"multiline": True, "picture_default": "a house by a lake\na road through a forest"})
    target: str = Field("", description="a word: the effect is the change in its next-word log-probability (blank = projection at a later layer)",
                        json_schema_extra=LM)
    foil: str = Field("", description="a word to compare the target against (with a target)", json_schema_extra=LM)
    max_new_tokens: int = Field(20, ge=1, le=256, json_schema_extra=LM)
    add_to_stack: float = Field(0.0, description="strength of the latent edit to add to the Stack afterwards (0 = add nothing)")
    pictures: int = Field(2, ge=1, description="how many of the neutral texts are drawn for damage and effect",
                          json_schema_extra=PICTURE)
    steps: int = Field(0, ge=0, description="denoising steps (0 = the model's own)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = 256 or smaller)", json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)
    seed: int = Field(0, ge=0, description="seed of the first picture; picture i uses seed + i", json_schema_extra=PICTURE)



def _point(vae, aid: int) -> tuple[int, str]:
    """The one point of a VAE that can be steered."""
    c = vae.cfg
    if c.get("modality") == "vision":
        raise ValueError(f"VAE #{aid} is on {c['modality']} activations: vae_steer works on the text layers of a language model")
    if (c["layer"], c["in_site"]) != (c["out_layer"], c["out_site"]):
        raise ValueError(f"VAE #{aid} reads L{c['layer']} {c['in_site']} and writes L{c['out_layer']} {c['out_site']}: steering through "
                         "the latent needs a VAE trained with input point = output point")
    return int(c["layer"]), c["in_site"]


@torch.no_grad()
def _side_means(texts: list[str], key, later, vae, ctx, desc: str, pool: list | None = None):
    """Means over texts of (latent mu, activation at the VAE's point, activation at the later point). Position 0 and the tokens the
    VAE leaves alone are left out."""
    sums = [0, 0, 0]
    lim = vae.cfg.get("outlier_norm")
    for t in ctx.progress(texts, desc=desc):
        _, cap, _ = forward(t, use_stack=False, capture=[key, *([later] if later else [])])
        h = cap[key].float()
        keep = torch.arange(len(h)) >= min(1, len(h) - 1)
        if lim is not None and (keep & (h.norm(dim=-1) <= lim)).any():
            keep &= h.norm(dim=-1) <= lim
        h = h[keep]
        if pool is not None:
            pool.append(h)
        sums[0] = sums[0] + vae.encode(h).mean(0).float().cpu()
        sums[1] = sums[1] + h.mean(0).cpu()
        if later:
            sums[2] = sums[2] + cap[later].float()[keep].mean(0).cpu()
    return [s / len(texts) if torch.is_tensor(s) else None for s in sums]


@torch.no_grad()
def _side_means_picture(texts: list[str], key, later, vae, kw: dict, ctx, pool: list | None = None):
    """_side_means on pictures: means over prompts of (latent mu, activation at the point, at the later point), each the mean
    over places and four recorded steps."""
    def read(point):
        X, refs, _ = PA.collect(texts, [point], per_picture=256, ctx=ctx, **kw)
        return [X[refs[:, 0] == i, 0].float() for i in range(len(texts))]
    lim = vae.cfg.get("outlier_norm")
    sums = [0, 0, 0]
    for h in read(key):
        if lim is not None and (h.norm(dim=-1) <= lim).any():
            h = h[h.norm(dim=-1) <= lim]
        if pool is not None:
            pool.append(h)
        sums[0] = sums[0] + vae.encode(h).mean(0).float().cpu()
        sums[1] = sums[1] + h.mean(0)
    if later:
        sums[2] = sum(h.mean(0) for h in read(later))
    return [s / len(texts) if torch.is_tensor(s) else None for s in sums]


@torch.no_grad()
def latent_size(vae, h: torch.Tensor, offset: torch.Tensor) -> float:
    """Mean size of what moving the latent of the rows h by `offset` changes (rows the VAE leaves alone count as 0)."""
    z = vae.encode(h.to(vae.b_in.device))
    d = (vae.decode(z + offset.to(z.device, z.dtype)) - vae.decode(z)).float().norm(dim=-1).cpu()
    lim = vae.cfg.get("outlier_norm")
    if lim:
        d = torch.where(h.norm(dim=-1) > lim, 0.0, d)
    return float(d.mean())


def _interp(points: list[tuple[float, float]], x: float) -> float:
    """Value at x on the line through points sorted by their first entry."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def _which(vae_pts: list, plain_pts: list) -> str:
    """Effect at equal damage, read off the two (damage, effect toward the intended side) curves, both starting at (0, 0).
    -> "vae" | "plain" | "same" | "none" (neither moves the target the intended way)."""
    v, p = sorted([(0.0, 0.0), *vae_pts]), sorted([(0.0, 0.0), *plain_pts])
    top = min(v[-1][0], p[-1][0])
    at = [(_interp(v, x), _interp(p, x)) for x in sorted({x for x, _ in v + p if 0 < x <= top})]
    if not at or max(max(a, b) for a, b in at) <= 0:
        return "none"
    gaps = [(a - b) / max(abs(a), abs(b), 1e-9) for a, b in at]
    return "vae" if min(gaps) > CLEAR else "plain" if max(gaps) < -CLEAR else "same"


SAID = {"vae": "steering through the VAE latent gives more effect for the same damage than the plain vector.",
        "plain": "the PLAIN steering vector gives more effect for the same damage than steering through the VAE latent.",
        "same": "no clear difference between steering through the latent and the plain vector.",
        "none": "neither method moves the target the intended way."}


@tool("vae_steer", GROUP, "Steer through the VAE latent",
      "Move a VAE's latent along the difference between two sets of texts and compare with a plain steering vector that changes the "
      "activation by the same amount: effect, damage and a short generation. Text layers only; the VAE must read and write one point.",
      VAESteerIn, long=True, kinds=KINDS, video=False, text=True)
def vae_steer(inp: VAESteerIn, ctx):
    vae = _load_vae(inp.vae)
    L, site = _point(vae, inp.vae)
    try:
        strengths = [float(s) for s in inp.strengths.replace(" ", "").split(",") if s]
    except ValueError:
        raise ValueError(f"strengths must be numbers separated by commas, got {inp.strengths!r}")
    if not strengths:
        raise ValueError("give at least one strength")
    if _pictures():
        return _vae_steer_picture(inp, ctx, vae, (L, site), strengths)
    pos = parse_positions(inp.positions, roles=False)
    prompts = [p.strip() for p in inp.prompts.splitlines() if p.strip()]
    if not prompts:
        raise ValueError("give at least one neutral text")
    if inp.foil.strip() and not inp.target.strip():
        raise ValueError("a foil needs a target word")
    key, later, ids = (L, site), None, []
    if inp.target.strip():
        ids = [SESSION.tok(" " + w.strip(), add_special_tokens=False)["input_ids"][0] for w in (inp.target, inp.foil) if w.strip()]
        measure = f"change in log P({inp.target.strip()!r})" + (f" - log P({inp.foil.strip()!r})" if inp.foil.strip() else "")
    else:
        later = (min(L + LATER, SESSION.n_layers - 1), "resid_post")
        if site_order(*later) <= site_order(*key):
            raise ValueError(f"L{L} {site} has no later layer to measure the effect at: give a target word")
        measure = f"change in the projection on the raw A - B difference at L{later[0]} resid_post"

    A, B, _ = contrast_sides(inp)
    mu_a, raw_a, late_a = _side_means(A, key, later, vae, ctx, "A")
    mu_b, raw_b, late_b = _side_means(B, key, later, vae, ctx, "B")
    d, raw = mu_a - mu_b, raw_a - raw_b
    if float(d.norm()) < 1e-6 or float(raw.norm()) < 1e-6:
        raise ValueError("the two sides have the same mean (a collapsed VAE, or identical texts): there is no direction to steer")
    plain = raw / raw.norm()
    u = None if later is None else (late_a - late_b) / (late_a - late_b).norm().clamp(min=1e-8)

    measured = "last" if pos == "gen" else pos               # "gen" touches no prompt token: the last one stands in
    caps = [key, *([later] if later else [])]

    def run(text, extra):
        logits, cap, _ = forward(text, use_stack=False, extra=extra, capture=caps)
        h = cap[key].float()
        score = float((cap[later].float() @ u)[-1]) if later else float(
            torch.log_softmax(logits[-1], -1)[ids[0]] - (torch.log_softmax(logits[-1], -1)[ids[1]] if len(ids) > 1 else 0))
        return logits, h, score

    base = [run(t, []) for t in prompts]
    edited = [[i for i in _pos_idx(measured, len(h)) if i] for _, h, _ in base]    # never position 0
    if not sum(map(len, edited)):
        raise ValueError(f"positions {inp.positions!r} touch no token of the neutral texts besides the first")
    h_norm = float(torch.cat([h[i] for (_, h, _), i in zip(base, edited)]).norm(dim=-1).mean())

    def measure_one(iv):
        size, kl, eff = [], [], []
        for t, (lb, hb, sb), idx in zip(prompts, base, edited):
            logits, h, s = run(t, [iv(measured)])
            size += (h[idx] - hb[idx]).norm(dim=-1).tolist()
            kl.append(_kl_rows(lb[1:], logits[1:]) if len(lb) > 1 else 0.0)
            eff.append(s - sb)
        return sum(size) / len(size), sum(kl) / len(kl), sum(eff) / len(eff)

    def latent(a):
        return lambda where: Intervention("vae_steer", L, site, where, {"tc": vae, "direction": d, "coef": a},
                                          f"VAE #{inp.vae} latent x{a:g} @{L} {site}")

    rows = []
    gen0 = generate(prompts[0], inp.max_new_tokens, use_stack=False)
    for a in ctx.progress(strengths, desc="strengths"):
        size, kl, eff = measure_one(latent(a))
        # the plain vector, scaled so that its mean change of h is what the latent edit's was
        add = lambda where: Intervention("add", L, site, where, {"vector": plain, "coef": size if a > 0 else -size if a < 0 else 0.0,
                                                                 "keep_sink": True}, "plain")
        for name, iv, m in (("latent", latent(a), (size, kl, eff)), ("plain", add, measure_one(add))):
            rows.append({"strength": a, "method": name, "size": m[0], "size_share": m[0] / max(h_norm, 1e-9), "kl": m[1], "effect": m[2],
                         "generation": generate(prompts[0], inp.max_new_tokens, use_stack=False, extra=[iv(pos)])})

    verdicts = {}
    for sign, side in ((1, "toward A"), (-1, "toward B")):
        pts = {n: [(r["kl"], sign * r["effect"]) for r in rows if r["method"] == n and r["strength"] * sign > 0] for n in ("latent", "plain")}
        if pts["latent"]:
            verdicts[side] = _which(pts["latent"], pts["plain"])
    lines = [f"Steering L{L} {site} through VAE #{inp.vae} (latent {vae.cfg['d_lat']}) next to a plain steering vector, on {len(A)} + "
             f"{len(B)} texts for the direction and {len(prompts)} neutral text(s). At every strength both change h by the same mean amount.",
             f"Effect: {measure}. Damage: next-token KL from the unedited model."]
    lines += [f"{side}: {SAID[code]}" for side, code in verdicts.items()]
    lines.append(f"This is one direction, one VAE and a few texts, so read small gaps as noise. Unedited: {gen0!r}")
    if pos == "gen":
        lines.append("positions 'gen' touches no prompt token: size, damage and effect are measured with the last prompt token instead.")
    if inp.add_to_stack:
        iv = ctx.stack.add(latent(inp.add_to_stack)(pos))
        lines.append(f"Added to the Stack: #{iv.id} vae_steer, strength {inp.add_to_stack:g}.")
    lines += [n for n in (_other_model(vae),) if n] + [NOTE]

    fig = P.lines({}, title="Effect against damage", xlabel="next-token KL (damage)", ylabel=measure)
    for name, label in (("latent", "VAE latent"), ("plain", "plain vector")):
        pts = sorted([(r["strength"], r["kl"], r["effect"]) for r in rows if r["method"] == name] + [(0.0, 0.0, 0.0)])
        fig["data"].append({"type": "scatter", "mode": "lines+markers", "name": label, "x": [p[1] for p in pts], "y": [p[2] for p in pts],
                            "text": [f"strength {p[0]:g}" for p in pts]})
    table = [[r["strength"], r["method"], round(r["size"], 3), round(r["size_share"], 3), round(r["kl"], 4), round(r["effect"], 4),
              r["generation"]] for r in rows]
    return {"text": "\n".join(lines), "plots": [fig],
            "table": P.table(["strength", "method", "size of change", "size / |h|", "KL", "effect", "generation"], table),
            "data": {"vae": inp.vae, "layer": L, "site": site, "measure": measure, "rows": rows, "verdicts": verdicts,
                     "unedited": gen0, "direction_norm": float(d.norm()), "h_norm": h_norm}}


def _vae_steer_picture(inp: VAESteerIn, ctx, vae, key, strengths: list[float]) -> dict:
    """vae_steer on pictures: damage = change of the picture, effect = projection of a later layer on the raw A - B difference."""
    L, site = key
    pos = picture_positions(inp.positions)
    prompts = [p.strip() for p in inp.prompts.splitlines() if p.strip()][:inp.pictures]
    if not prompts:
        raise ValueError("give at least one neutral text")
    later = (min(L + LATER, SESSION.n_layers - 1), "resid_post" if SESSION.kind == "dit" else "block_out")
    if later[0] <= L:
        raise ValueError(f"{L} is the last layer, so there is no later one to measure the effect at: use an earlier point")
    kw = picture_kw(inp)
    steps = PA.record_steps(None, n_steps(kw))
    A, B, _ = contrast_sides(inp)
    mu_a, raw_a, late_a = _side_means_picture(A, key, later, vae, kw, ctx)
    mu_b, raw_b, late_b = _side_means_picture(B, key, later, vae, kw, ctx)
    d, raw = mu_a - mu_b, raw_a - raw_b
    if float(d.norm()) < 1e-6 or float(raw.norm()) < 1e-6:
        raise ValueError("the two sides have the same mean (a collapsed VAE, or identical prompts): there is no direction to steer")
    plain = raw / raw.norm()
    u = (late_a - late_b) / (late_a - late_b).norm().clamp(min=1e-8)
    measure = f"change in the projection on the raw A - B difference at {later[0]} {later[1]}"
    score = lambda run, extra: sum(float((places(run, s, later, extra) @ u).mean()) for s in steps) / len(steps)
    render = lambda i, extra: PI.render(prompts[i], use_stack=False, extra=extra, **{**kw, "seed": inp.seed + i})

    base = [render(i, []) for i in range(len(prompts))]
    before = [score(s.run, None) for s in base]
    h = [torch.cat([places(s.run, t, key) for t in steps]) for s in base]
    h_norm = float(torch.cat(h).norm(dim=-1).mean())

    def latent(a):
        return Intervention("vae_steer", L, site, pos, {"tc": vae, "direction": d, "coef": a},
                            f"VAE #{inp.vae} latent x{a:g} @{L} {site}")

    rows, first = [], {"latent": [base[0]], "plain": [base[0]]}
    for a in ctx.progress(strengths, desc="strengths"):
        size = sum(latent_size(vae, x, a * d) for x in h) / len(h)
        add = Intervention("add", L, site, pos, {"vector": plain, "coef": math.copysign(size, a) if a else 0.0}, "plain")
        for name, iv in (("latent", latent(a)), ("plain", add)):
            shots = [render(i, [iv]) for i in range(len(prompts))]
            first[name].append(shots[0])
            rows.append({"strength": a, "method": name, "size": size, "size_share": size / max(h_norm, 1e-9),
                         "change": sum(PI.change(b.picture, s.picture) for b, s in zip(base, shots)) / len(prompts),
                         "effect": sum(score(s.run, [iv]) - v for s, v in zip(shots, before)) / len(prompts)})

    verdicts = {}
    for sign, side in ((1, "toward A"), (-1, "toward B")):
        pts = {n: [(r["change"], sign * r["effect"]) for r in rows if r["method"] == n and r["strength"] * sign > 0]
               for n in ("latent", "plain")}
        if pts["latent"]:
            verdicts[side] = _which(pts["latent"], pts["plain"])
    lines = [f"Steering {L} {site} through VAE #{inp.vae} (latent {vae.cfg['d_lat']}) next to a plain steering vector, on {len(A)} + "
             f"{len(B)} prompts for the direction and {len(prompts)} picture(s). At every strength both change h by the same mean amount.",
             f"Effect: {measure}. Damage: change of the picture (RMS, pixels 0-1)."]
    lines += [f"{side}: {SAID[code]}" for side, code in verdicts.items()]
    lines.append("This is one direction, one VAE and a few pictures, so read small gaps as noise.")
    if inp.add_to_stack:
        iv = ctx.stack.add(latent(inp.add_to_stack))
        lines.append(f"Added to the Stack: #{iv.id} vae_steer, strength {inp.add_to_stack:g}.")
    lines += [n for n in (_other_model(vae),) if n] + [NOTE]
    fig = P.lines({}, title="Effect against damage", xlabel="change of the picture (damage)", ylabel=measure)
    for name, label in (("latent", "VAE latent"), ("plain", "plain vector")):
        pts = sorted([(r["strength"], r["change"], r["effect"]) for r in rows if r["method"] == name] + [(0.0, 0.0, 0.0)])
        fig["data"].append({"type": "scatter", "mode": "lines+markers", "name": label, "x": [p[1] for p in pts], "y": [p[2] for p in pts],
                            "text": [f"strength {p[0]:g}" for p in pts]})
    labels = ["0"] + [f"{a:g}" for a in strengths]
    strips = [PI.strip(first[n], labels, f"{label}: {prompts[0]!r} at strength") for n, label in
              (("latent", "VAE latent"), ("plain", "plain vector"))]
    table = [[r["strength"], r["method"], round(r["size"], 3), round(r["size_share"], 3), round(r["change"], 4), round(r["effect"], 4)]
             for r in rows]
    return {"text": "\n".join(lines), "plots": [fig, *strips],
            "table": P.table(["strength", "method", "size of change", "size / |h|", "picture change", "effect"], table),
            "data": {"vae": inp.vae, "layer": L, "site": site, "measure": measure, "rows": rows, "verdicts": verdicts,
                     "direction_norm": float(d.norm()), "h_norm": h_norm}}


# =====================================================================================
# compare_coders
# =====================================================================================
class CompareCodersIn(BaseModel):
    vae: int = Field(0, description="VAE artifact id (0 = none; PCA is computed at its latent size)",
                     json_schema_extra={"optional": True, "choices": "artifacts:vae"})
    sae: int = Field(0, description="SAE artifact id (0 = none)", json_schema_extra={"optional": True, "choices": "artifacts:sae"})
    transcoder: int = Field(0, description="transcoder artifact id (0 = none)",
                            json_schema_extra={"optional": True, "choices": "artifacts:transcoder"})
    dataset: str = Field("corpus_mix", description="text dataset: PCA is fitted on it, the next 30 texts are held out",
                         json_schema_extra={"choices": "datasets", "picture_default": "picture_prompts"})
    n_texts: int = Field(1500, ge=1, description="texts to fit PCA on", json_schema_extra=LM)
    max_tokens: int = Field(60000, ge=2, description="tokens to fit PCA on")
    max_length: int = Field(64, json_schema_extra=LM)
    pictures: int = Field(32, ge=1, description="prompts of the dataset to make pictures of and fit PCA on", json_schema_extra=PICTURE)


class _Map:
    """Any of the methods as the object a vae_replace edit takes, so that all are put into the model by the same rules."""

    def __init__(self, f, cfg: dict):
        self.f, self.cfg = f, cfg

    def encode(self, x):
        return x

    def decode(self, x):
        return self.f(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], -1)


def _coder_point(kind: str, aid: int, c: dict) -> tuple[int, str, int, str]:
    """(in_layer, in_site, out_layer, out_site) of a saved artifact, checked against the loaded model."""
    what = f"{kind} #{aid}"
    pic = _pictures()
    if c.get("modality") == "vision" or (c.get("modality") and not pic):
        raise ValueError(f"{what} is on {c['modality']} activations: compare_coders works on the text layers of a language model")
    if kind == "transcoder":
        p = (c.get("layer"), c.get("in_site"), c.get("out_layer", c.get("layer")), c.get("out_site"))
    elif kind == "SAE":
        p = (c.get("layer"), c.get("site") or "resid_post") * 2
    else:
        p = (c.get("layer"), c.get("in_site"), c.get("out_layer"), c.get("out_site"))
    if pic and all(v is not None for v in p):
        for L_, s_, d in ((p[0], p[1], c.get("d_in")), (p[2], p[3], c.get("d_out"))):
            PA.check_point(L_, s_)
            if d is not None and int(d) != SESSION.site_dim(s_, int(L_)):
                raise ValueError(f"{what} is {d} wide, the loaded model is not at layer {L_} {s_}: it was trained on another model")
        return (int(p[0]), SESSION.canon_site(p[1]), int(p[2]), SESSION.canon_site(p[3]))
    if any(v is None for v in p) or p[1] not in SITE_ORDER or p[3] not in SITE_ORDER:
        raise ValueError(f"{what} is not on a text-layer point this tool knows ({p[1]} -> {p[3]})")
    _check_layer(p[0])
    _check_layer(p[2])
    for d in (c.get("d_in"), c.get("d_out")):
        if d is not None and int(d) != SESSION.d_model:
            raise ValueError(f"{what} is {d} wide, the loaded model is {SESSION.d_model} wide: it was trained on another model")
    return (int(p[0]), p[1], int(p[2]), p[3])


def _coders_on_pictures(ctx, point, facts: dict, names: list, ivs: list, held: list, n_tokens: int, models: dict) -> dict:
    change, noise = picture_damage([[iv] for iv in ivs], held, 1000, use_stack=False, ctx=ctx)
    zero = change[-1]
    for name, c, e in zip(names, change, noise):
        if name in facts:
            facts[name].update(change=c, noise_err=e, relative_change=c / zero if zero > 0 else None)
    rows = [[n, round(f["explained_variance"], 4), round(f["change"], 5),
             None if f["relative_change"] is None else round(f["relative_change"], 4), round(f["noise_err"], 5),
             round(f["numbers_per_token"], 1), f["parameters"]] for n, f in facts.items()]
    best, best_ev = min(facts, key=lambda n: facts[n]["change"]), max(facts, key=lambda n: facts[n]["explained_variance"])
    lines = [f"{_where_text(point)} replaced, measured on {len(held)} pictures ({n_tokens} places). Relative change: 0 = the same "
             f"picture, 1 = as changed as by zeroing the point (RMS {zero:.4g}).",
             f"Smallest picture change: {best}. Highest explained variance: {best_ev}. They spend different amounts of numbers and "
             "parameters, so compare those columns too.", "VAE and PCA latents are not readable features."]
    if "VAE" in models:
        lines += [n for n in (_other_model(models["VAE"]),) if n]
    fig = P.bars(list(facts), [f["relative_change"] for f in facts.values()], title="Relative picture change (lower is better)",
                 ylabel="relative change")
    return {"text": "\n".join(lines), "plots": [fig],
            "table": P.table(["method", "explained variance", "picture change", "relative change", "noise error",
                              "numbers per token", "parameters"], rows),
            "data": {"point": list(point), "methods": facts, "change_zero": zero, "n_tokens": n_tokens}}


def _where_text(p) -> str:
    return f"L{p[0]} {p[1]}" + ("" if p[:2] == p[2:] else f" -> L{p[2]} {p[3]}")


@tool("compare_coders", GROUP, "Compare VAE, PCA, SAE, transcoder",
      "Put a VAE, PCA of its size, an SAE and a transcoder in place of the same point and compare: held-out explained variance, KL, "
      "numbers per token, parameters. All must be on the same point. On pictures the damage is how much the picture changes.",
      CompareCodersIn, long=True, kinds=KINDS, video=False)
def compare_coders(inp: CompareCodersIn, ctx):
    SESSION.require()
    given = [(k, a) for k, a in (("VAE", inp.vae), ("SAE", inp.sae), ("transcoder", inp.transcoder)) if a]
    if not given:
        raise ValueError("give at least one of vae, sae, transcoder")
    dev = _dev()
    models, points = {}, {}
    for kind, aid in given:
        type_ = kind.lower()
        db.get_artifact(aid, type_)                                    # the field says what it must be
        m = load_artifact(aid, dev, types=(type_,))
        points[kind] = _coder_point(kind, aid, m.cfg)
        models[kind] = m
    first = given[0][0]
    point = points[first]
    for kind, aid in given:
        if points[kind] != point:
            raise ValueError(f"{kind} #{aid} is on {_where_text(points[kind])} but the {first} is on {_where_text(point)}: only things "
                             "at the same pair of points can be compared (a transcoder reads mlp_in and writes mlp_out)")
    li, si, lo, so = point
    same = (li, si) == (lo, so)
    pic = _pictures()
    pairs = [(li, si)] + ([] if same else [(lo, so)])
    srcs = [(L_, s_, "base") for L_, s_ in pairs]
    ctx.cleanup.append(_free)
    if pic:
        train, held = picture_prompts(inp.dataset, inp.pictures)
        per = max(1, math.ceil(inp.max_tokens / (len(train) * 4)))
        X = PA.collect(train, pairs, per_picture=per, ctx=ctx, **picture_kw())[0][:inp.max_tokens]
        lim = V.OUTLIER_X * float(X[:, 0].float().norm(dim=-1).median())
    else:
        train, held = _split_texts(inp.dataset, inp.n_texts)
        X, _, info = C.collect_aligned(train, srcs, inp.max_tokens, inp.max_length, outlier_x=V.OUTLIER_X, ctx=ctx)
        lim = V.OUTLIER_X * info["median_norms"][0]
    if "VAE" in models:
        x = X[:, 0].contiguous()
        pca = V.linear_baseline(x, x if same else X[:, 1].contiguous(), int(models["VAE"].cfg["d_lat"]), device=dev).to(dev)
        models = {"VAE": models["VAE"], "PCA": pca, **{k: v for k, v in models.items() if k != "VAE"}}
    H = PA.collect(held, pairs, **{**picture_kw(), "seed": 1000})[0] if pic else \
        C.collect_aligned(held, srcs, 10 ** 9, inp.max_length, outlier_x=float("inf"))[0]
    H = H[H[:, 0].float().norm(dim=-1) <= lim]
    xh, yh = H[:, 0].float(), H[:, -1].float()
    sse_den = float((yh - yh.mean(0)).pow(2).sum().clamp(min=1e-12))

    funcs, facts = {}, {}
    for name, m in models.items():
        funcs[name] = lambda x, m=m: m(x)[0]
        with torch.no_grad():
            err, used = 0.0, 0.0
            for i in range(0, len(xh), 4096):
                xb = xh[i:i + 4096].to(dev)
                yhat, z = m(xb)
                err += float((yhat.float().cpu() - yh[i:i + 4096]).pow(2).sum())
                used += float((z != 0).float().sum())
        if name == "PCA":
            n, d = m.cfg["d_lat"], m.cfg["d_in"]
            params = d * n + d if same else 2 * d * n + 2 * d           # one shared basis and the mean; two maps and two means
        else:
            params = sum(p.numel() for p in m.parameters())
        per_token = int(m.cfg["d_lat"]) if name in ("VAE", "PCA") else used / max(1, len(xh))
        facts[name] = {"explained_variance": 1 - err / sse_den, "numbers_per_token": per_token, "parameters": int(params)}
    funcs["zeroed"] = torch.zeros_like if same else lambda x: x.new_zeros((len(x), yh.shape[1]))

    cfg = {"layer": li, "in_site": si, "out_layer": lo, "out_site": so, "outlier_norm": lim}
    ivs = [Intervention("vae_replace", lo, so, "image" if SESSION.kind == "dit" else "all", {"tc": _Map(f, cfg)})
           for f in funcs.values()]
    if pic:
        return _coders_on_pictures(ctx, point, facts, list(funcs), ivs, held, len(xh), models)
    total, n_texts = [0.0] * len(ivs), 0
    with torch.no_grad():
        for t in ctx.progress(held, desc="evaluate"):
            enc = SESSION.encode(t, max_length=inp.max_length)
            if enc["input_ids"].shape[1] < 3:
                continue
            outs = []
            for extra in [[]] + [[iv] for iv in ivs]:
                with STACK.run(use_stack=False, extra=extra):
                    outs.append(SESSION.model(**enc).logits[0, 1:].float().cpu())      # drop position 0
            total = [s + _kl_rows(outs[0], o) for s, o in zip(total, outs[1:])]
            n_texts += 1
    kl = {name: s / max(1, n_texts) for name, s in zip(funcs, total)}
    zero_kl = kl["zeroed"]
    for name, f in facts.items():
        f.update(kl=kl[name], relative_kl=kl[name] / zero_kl if zero_kl > 0 else None)

    rows = [[n, round(f["explained_variance"], 4), round(f["kl"], 5), None if f["relative_kl"] is None else round(f["relative_kl"], 4),
             round(f["numbers_per_token"], 1), f["parameters"]] for n, f in facts.items()]
    best_kl, best_ev = min(facts, key=lambda n: facts[n]["kl"]), max(facts, key=lambda n: facts[n]["explained_variance"])
    lines = [f"{_where_text(point)} replaced, measured on {n_texts} texts ({len(xh)} tokens). Relative KL: 0 = no change to the model, "
             f"1 = as bad as zeroing the point (KL {zero_kl:.4g}).",
             f"Lowest KL: {best_kl}. Highest explained variance: {best_ev}. They spend different amounts of numbers and parameters, so "
             "compare those columns too."]
    if "SAE" in facts or "transcoder" in facts:
        lines.append("An SAE or transcoder also needs the index of each active feature, so one of its numbers costs more than one of "
                     "the VAE's or PCA's. Their features are the ones meant to be read.")
    if "PCA" not in facts:
        lines.append("No PCA: it is computed at a VAE's latent size, so give a VAE to get it.")
    lines.append("PCA was not fitted on the held-out texts; the saved artifacts may have been trained on them.")
    if "VAE" in facts:
        lines += [n for n in (_other_model(models["VAE"]),) if n]
    lines.append("VAE and PCA latents are not readable features.")
    fig = P.bars(list(facts), [f["relative_kl"] for f in facts.values()], title="Relative KL (lower is better)", ylabel="relative KL")
    return {"text": "\n".join(lines), "plots": [fig],
            "table": P.table(["method", "explained variance", "KL", "relative KL", "numbers per token", "parameters"], rows),
            "data": {"point": list(point), "methods": facts, "kl_zero": zero_kl, "n_tokens": int(len(xh))}}
