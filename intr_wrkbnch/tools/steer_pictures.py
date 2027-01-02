"""The steering tools of tools/steer.py on image UNets and text-to-image transformers (docs/PLAN_JOIN.md)."""
from __future__ import annotations

import numpy as np
import torch

from ..core import pictures as PI
from ..core import plots as P
from ..core.conditions import condition
from ..core.hooks import STACK, Intervention
from ..core.session import SESSION
from ..core.vectors import resolve_direction
from .stack import parse_curve, parse_layers, parse_positions
from .steer import SITE, contrast_sides, make_ivs, save_directions, unit

PLACES = 256            # places read per picture and step


def _settings(inp) -> dict:
    """The form's 0 / -1 mean the model's own."""
    return {"seed": inp.seed, "steps": inp.steps or None, "size": inp.size or None,
            "guidance": None if inp.guidance < 0 else inp.guidance}


def _prompt(inp) -> str:
    return "" if SESSION.kind == "unet" and not SESSION.is_text else inp.prompt


def _positions(spec: str):
    """"last", the forms' default, is a language model's: on pictures it (or blank) means the whole picture."""
    if spec.strip().lower() in ("", "last"):
        return "image" if SESSION.kind == "dit" else "all"
    return parse_positions(spec)


def _direction(inp, layers: list[int]) -> torch.Tensor:
    widths = sorted({SESSION.site_dim(SITE, l) for l in layers})
    if len(widths) > 1:
        raise ValueError(f"these layers have different widths {widths}, and a direction fits one width: "
                         "pick layers of one width")
    return unit(resolve_direction(inp.direction, inp.pasted, width=widths[0]))


def _groups(layers: list[int], site: str) -> list[list[int]]:
    """Layers that picture_acts can read in one go: same grid and width (all blocks of a transformer)."""
    if SESSION.kind == "dit":
        return [layers]
    out: dict = {}
    for l in layers:
        meta = SESSION.layers[l].meta
        out.setdefault((meta["hw"], meta["hw_in"], SESSION.site_dim(site, l)), []).append(l)
    return list(out.values())


def _read(prompts: list[str], layers: list[int], site: str, inp, ctx) -> dict:
    """{layer: (pictures, d)}: for every prompt's picture the mean over places and recorded steps, with the Stack of the caller's condition()."""
    from ..core import picture_acts
    out = {}
    for group in _groups(layers, site):
        X, refs, _ = picture_acts.collect(prompts, [(l, site) for l in group], per_picture=PLACES, ctx=ctx, use_stack=True,
                                          **_settings(inp))
        for j, l in enumerate(group):
            out[l] = torch.stack([X[refs[:, 0] == i, j].float().mean(0) for i in range(len(prompts))])
    return out


def _norms(inp, layers: list[int], ctx) -> dict:
    """Mean residual norm per layer over the places of the prompt's picture."""
    from ..core import picture_acts
    out = {}
    for group in _groups(layers, SITE):
        X, _, _ = picture_acts.collect([_prompt(inp)], [(l, SITE) for l in group], per_picture=PLACES, ctx=ctx,
                                       **_settings(inp))
        for j, l in enumerate(group):
            out[l] = float(X[:, j].float().norm(dim=-1).mean())
    return out


def make_direction(inp, ctx, layers: list[int], site: str) -> dict:
    PI.require()
    if SESSION.kind == "unet" and not SESSION.is_text:
        raise ValueError("a direction is made from two lists of prompts, and the loaded image UNet takes no prompt")
    A, B, ds = contrast_sides(inp)
    with condition(inp.condition):
        actsA, actsB = _read(A, layers, site, inp, ctx), _read(B, layers, site, inp, ctx)
    mean = lambda acts: {L: acts[L].mean(0) for L in layers}
    res, _ = save_directions(inp, layers, site, mean(actsA), actsA, mean(actsB), actsB, ds, (len(A), len(B)),
                             "mean_diff/picture")
    # how far apart the two lists are, as a share of the layer's size: the strength that turns a picture of B into one of A
    share = {L: float((actsA[L].mean(0) - actsB[L].mean(0)).norm() / torch.cat([actsA[L], actsB[L]]).norm(dim=-1).mean()) for L in layers}
    for L in layers:
        res["data"]["layers"][str(L)]["natural"] = share[L]
    at = share[inp.layer]
    raw = float((actsA[inp.layer].mean(0) - actsB[inp.layer].mean(0)).norm()) if inp.normalise else 1.0       # Stack edits take raw units
    res["data"]["natural"], res["data"]["natural_raw"] = at, raw
    res["text"] += (f"\nA and B differ by {at:.1%} of the usual size of layer {inp.layer}. Start steering near coef {at:.2g} (units = norm), which is coef {raw:.3g} in a Stack edit, "
                    "on one layer, or divide it over several layers. Much more breaks the picture.")
    return res


def steer_curve(inp, ctx) -> dict:
    PI.require()
    layers = sorted(parse_layers(inp.layers))
    u = _direction(inp, layers)
    req = parse_curve(inp.curve, len(layers))
    nref = _norms(inp, layers, ctx) if inp.units == "norm" else {}
    coefs = [r * nref.get(l, 1.0) for r, l in zip(req, layers)]
    ivs = make_ivs(inp.mode, layers, coefs, u, _positions(inp.positions), inp.label)
    kw = _settings(inp)
    ctx.log("making the plain and the steered picture ...")
    plain = PI.render(_prompt(inp), use_stack=False, **kw)
    steered = PI.render(_prompt(inp), use_stack=False, extra=ivs, **kw)
    if inp.push_to_stack:
        for iv in ivs:
            iv.params["direction"] = inp.direction
            STACK.add(iv)
    moved = PI.change(plain.picture, steered.picture)
    rows = [[l, round(c, 4), round(nref[l], 2) if l in nref else None] for l, c in zip(layers, coefs)]
    return {"text": f"picture changed by {moved:.4g} (RMS, pixels 0-1); "
                    f"{len(ivs)} intervention(s) {'pushed' if inp.push_to_stack else 'not pushed'}.",
            "plots": [PI.strip([plain, steered], ["plain", "steered"], f"seed {inp.seed}")],
            "table": P.table(["layer", "coef used", "mean norm"], rows),
            "data": {"layers": layers, "coefs": coefs, "norm_ref": nref, "mode": inp.mode, "change": moved,
                     "pushed": inp.push_to_stack}}


def steer_sweep(inp, ctx) -> dict:
    PI.require()
    layers = sorted(parse_layers(inp.layers))
    u = _direction(inp, layers)
    pos = _positions(inp.positions)
    coefs = [float(x) for x in inp.coefs.replace(" ", "").split(",") if x]
    nref = _norms(inp, layers, ctx) if inp.units == "norm" else {}
    kw = dict(_settings(inp), use_stack=inp.include_stack)
    plain = PI.render(_prompt(inp), **kw)
    shots = []
    for c in ctx.progress(coefs, desc="sweep"):
        ivs = [Intervention("add", l, SITE, pos, {"vector": u, "coef": c * nref.get(l, 1.0)}, f"sweep@{l}")
               for l in layers]
        shots.append(PI.render(_prompt(inp), extra=ivs, **kw))
    moved = [PI.change(plain.picture, s.picture) for s in shots]
    return {"text": "changed (RMS, pixels 0-1): " + ", ".join(f"{c:+g}: {m:.4g}" for c, m in zip(coefs, moved)),
            "plots": [PI.strip(shots, [f"{c:+g} (changed {m:.3f})" for c, m in zip(coefs, moved)], f"seed {inp.seed}")],
            "table": P.table(["coef", "change"], [[c, round(m, 5)] for c, m in zip(coefs, moved)]),
            "data": {"coefs": coefs, "changes": moved, "norm_ref": nref}}


def edit_effect(inp, ctx) -> dict:
    PI.require()
    kw = _settings(inp)
    base = PI.render(_prompt(inp), use_stack=False, **kw)
    edited = PI.render(_prompt(inp), use_stack=True, **kw)
    layers = list(range(SESSION.n_layers))
    pairs = [(l, SITE) for l in layers]
    n_steps = len(base.run.timesteps)
    grid = [[0.0] * n_steps for _ in layers]
    for s in ctx.progress(range(n_steps), desc="change per step"):
        a = PI.at_step(base.run, s, pairs, use_stack=False)
        b = PI.at_step(edited.run, s, pairs, use_stack=True)
        for l in layers:
            d = (b[pairs[l]] - a[pairs[l]])[0]
            if SESSION.kind == "dit":                   # (tokens, width), the prompt's first
                grid[l][s] = float(d[len(base.run.emb):].norm(dim=-1).mean())
            else:                                       # (channels, h, w)
                grid[l][s] = float(d.norm(dim=0).mean())
    diff = np.abs(edited.picture.astype(np.float32) - base.picture)
    top = float(diff.max())
    shown = (diff / max(top, 1) * 255).astype(np.uint8)
    moved = PI.change(base.picture, edited.picture)
    labels = [m["label"] for m in SESSION.unet_units()] if SESSION.has_units else [f"block {l}" for l in layers]
    fig = P.heatmap(grid, x=list(range(n_steps)), y=labels, title="||h_edit - h_base|| per layer and step (mean over places)",
                    xlabel="step", ylabel="layer", height=max(320, 90 + 16 * len(layers)))
    fig["layout"]["yaxis"] = {"type": "category", "autorange": "reversed"}
    n_active = sum(1 for i in STACK.stack if i.enabled)
    return {"text": f"{n_active} active intervention(s); picture changed by {moved:.4g} (RMS, pixels 0-1)",
            "plots": [PI.strip([base, edited, shown], ["without the Stack", "with the Stack",
                                                       f"difference (brightest = {top / 255:.3g})"], f"seed {inp.seed}"), fig],
            "data": {"change": moved, "n_active": n_active, "resid_change": grid, "stack": STACK.describe()}}
