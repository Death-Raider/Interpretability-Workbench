"""The inspect views on image UNets and text-to-image transformers (docs/PLAN_JOIN.md, 2.0.3): where the picture looks, size
per layer and step, the places of pictures as points, and one place through the layers or the denoising steps."""
from __future__ import annotations

import math
import re

import numpy as np
import torch

from ..core import dit
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core.hooks import STACK
from ..core.session import SESSION
from .circuit_pictures import _names, _places, _prompt
from .stack import parse_layers, parse_steps

TILE = 192              # largest side of one attention map
POINTS = 4000           # most points of one 3D plot


# ----------------------------------------------------------------------------- helpers
def _render(inp, prompt: str, seed: int, use_stack: bool) -> PI.Shot:
    size = inp.size or (256 if SESSION.kind == "dit" else None)
    return PI.render(_prompt(prompt), seed=seed, steps=inp.steps or None, size=size,
                     guidance=None if inp.guidance < 0 else inp.guidance, use_stack=use_stack)


def _step(inp, run) -> int:
    """The one step to look at; blank = the middle of the run."""
    n, got = len(run.timesteps), parse_steps(inp.record)
    if got is None:
        return n // 2
    if len(got) != 1 or got[0] >= n:
        raise ValueError(f"record must be one step 0..{n - 1} here, got {inp.record!r}")
    return got[0]


def _acts(run, step: int, layers: list[int], use_stack: bool) -> dict:
    """{layer: ((places, width), grid)} of the layers' outputs at one step."""
    pairs = [PA.check_point(l, "resid_post") for l in layers]
    got = PI.at_step(run, step, pairs, use_stack)
    out = {}
    for p in pairs:
        h, grid = _places(got[p], p[0], run)
        out[p[0]] = h.float().cpu(), grid
    return out


def _place(text: str, grid: tuple) -> tuple[int, int]:
    h, w = grid
    if not text.strip():
        return h // 2, w // 2
    m = re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*", text)
    if not m or int(m[1]) >= h or int(m[2]) >= w:
        raise ValueError(f"place must be row,col inside the {h}x{w} grid, got {text!r}")
    return int(m[1]), int(m[2])


def _lines(text: str) -> list[str]:
    got = [p.strip() for p in text.splitlines() if p.strip()]
    if not got:
        raise ValueError("no prompts")
    return got


def _labels(prompts: list[str]) -> list[str]:
    return [(_prompt(p)[:30] or "picture") + (f" #{i + 1}" if not _prompt(p) or prompts.count(p) > 1 else "")
            for i, p in enumerate(prompts)]


def _resize(img: np.ndarray, w: int, h: int, how: str = "BOX") -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((w, h), getattr(Image.Resampling, how)))


# ----------------------------------------------------------------------------- attention
def _with_attention() -> list[int]:
    return [l for l in range(SESSION.n_layers) if not SESSION.has_units or hasattr(SESSION.layers[l], "attn")]


def _attention_layer(layer: int) -> int:
    able, n, names = _with_attention(), SESSION.n_layers, _names()
    if not able:
        raise ValueError("no unit of this UNet has self-attention")
    if -len(able) <= layer < 0:
        return able[layer]
    if not 0 <= layer < n:
        raise ValueError(f"layer {layer} out of range 0..{n - 1}")
    if layer not in able:
        raise ValueError(f"unit {layer} ({names[layer]}) has no self-attention: use one of "
                         + ", ".join(f"{l} ({names[l]})" for l in able))
    return layer


def attention_rows(run, layer: int, step: int, place: str, use_stack: bool):
    """-> (weights (heads, h, w) from one place onto the picture, weight on the words per head or None, (row, col))."""
    got, handles, info = [], [], {}
    if SESSION.kind == "dit":
        grid = tuple(run.grid[-2:])
        info["at"] = _place(place, grid)
        p = info["at"][0] * grid[1] + info["at"][1]
        handles = dit.family().watch_attention(SESSION.layers[layer], run.grid, [], got.append, place=p)
    else:
        u = SESSION.layers[layer]

        def pre(attn, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            h, grid = PA._grid(h[:1], layer, None)
            h = h[None]
            if attn.group_norm is not None:
                h = attn.group_norm(h.transpose(1, 2)).transpose(1, 2)
            info["grid"], info["at"] = grid, _place(place, grid)
            p = info["at"][0] * grid[1] + info["at"][1]
            q, k = attn.to_q(h[:, p:p + 1]), attn.to_k(h)
            if attn.norm_q is not None:
                q = attn.norm_q(q)
            if attn.norm_k is not None:
                k = attn.norm_k(k)
            row = attn.get_attention_scores(attn.head_to_batch_dim(q), attn.head_to_batch_dim(k))[:, 0]
            got.append((row.float().cpu(), None))

        blocks = [u.attn] if u.block is None else [b.attn1 for b in u.attn.transformer_blocks]
        handles = [b.register_forward_pre_hook(pre, with_kwargs=True) for b in blocks]
    try:
        PI.at_step(run, step, [], use_stack)
    finally:
        for h in handles:
            h.remove()
    grid = info.get("grid") or tuple(run.grid[-2:])
    rows = torch.stack([r for r, _ in got]).mean(0).reshape(-1, *grid)
    words = None if got[0][1] is None else torch.stack([w for _, w in got]).mean(0)
    return rows, words, info["at"]


def _overlay(picture: np.ndarray, m: torch.Tensor, at: tuple) -> np.ndarray:
    """The picture, dimmed, with one map in yellow and a white frame at the place looked from."""
    side = max(min(max(picture.shape[:2]), TILE), *m.shape)
    img = _resize(picture, side, side).astype(np.float32)
    a = (m / m.max().clamp(min=1e-12)).numpy()
    ys, xs = (np.arange(side) * n // side for n in m.shape)
    a = a[ys][:, xs][..., None]
    out = (img * .45 * (1 - a) + np.array([255, 220, 0], np.float32) * a).astype(np.uint8)
    y, x = np.flatnonzero(ys == at[0]), np.flatnonzero(xs == at[1])
    out[[y[0], y[-1]], x[0]:x[-1] + 1] = 255
    out[y[0]:y[-1] + 1, [x[0], x[-1]]] = 255
    return out


def attention(inp, ctx):
    PI.require()
    layer = _attention_layer(inp.layer)
    ctx.log("making the picture ...")
    shot = _render(inp, inp.prompt, inp.seed, inp.use_stack)
    step = _step(inp, shot.run)
    rows, words, at = attention_rows(shot.run, layer, step, inp.place, inp.use_stack)
    H, grid = len(rows), rows.shape[1:]
    spec = inp.heads.strip().lower()
    heads = list(range(H)) if spec in ("", "all") else [int(x) for x in spec.replace(" ", "").split(",") if x]
    bad = [h for h in heads if not 0 <= h < H]
    if bad:
        raise ValueError(f"heads {bad} out of range 0..{H - 1}")
    skipped, heads = max(0, len(heads) - 16), heads[:16]
    maps = [rows.mean(0)] + [rows[h] for h in heads]
    tiles = [_overlay(shot.picture, m, at) for m in ctx.progress(maps, desc="maps")]
    names = ["mean of all heads"] + [f"head {h}" for h in heads]
    title = f"{_names()[layer]}, step {step}: where place {at[0]},{at[1]} looks"
    plots = [PI.strip(tiles[i:i + 5], names[i:i + 5], title) for i in range(0, len(tiles), 5)]
    table = []
    for h in heads:
        r, c = divmod(int(rows[h].argmax()), grid[1])
        table.append([h, f"{r},{c}", round(float(rows[h].max()), 4), round(float(rows[h][at]), 4),
                      *([] if words is None else [round(float(words[h]), 4)])])
    note = f" ({skipped} more heads not drawn)" if skipped else ""
    return {"text": f"{_names()[layer]} at step {step}, from place {at[0]},{at[1]} of the {grid[0]}x{grid[1]} grid (white "
                    f"frame): {len(heads)} head(s) of {H}{note}. Brighter = more attention, each map on its own scale."
                    + ("" if words is None else " Each head's weights add to 1 with its share on the words; word_maps shows which words."),
            "table": P.table(["head", "looks most at (row,col)", "weight there", "weight on itself",
                              *([] if words is None else ["weight on the words"])], table),
            "plots": plots,
            "data": {"layer": layer, "step": step, "n_heads": H, "grid": list(grid), "place": list(at), "heads": heads,
                     "attention": [rows[h].tolist() for h in heads],
                     **({} if words is None else {"words": words[heads].tolist()})}}


# ----------------------------------------------------------------------------- layer statistics
def layer_stats(inp, ctx):
    PI.require()
    ctx.log("making the picture ...")
    shot = _render(inp, inp.prompt, inp.seed, inp.use_stack)
    steps = PA.record_steps(parse_steps(inp.record), len(shot.run.timesteps))
    layers, names = list(range(SESSION.n_layers)), _names()
    norm = [[0.0] * len(steps) for _ in layers]
    for j, s in enumerate(ctx.progress(steps, desc="steps")):
        for l, (h, _) in _acts(shot.run, s, layers, inp.use_stack).items():
            norm[l][j] = float(h.norm(dim=-1).mean())
    cols = [f"step {s}" for s in steps]
    fig = P.heatmap(norm, x=cols, y=names, title="Mean norm of each layer's output", xlabel="denoising step",
                    ylabel="layer", height=max(320, 90 + 18 * len(names)))
    fig["layout"]["yaxis"] = {**fig["layout"].get("yaxis", {}), "type": "category", "autorange": "reversed"}
    return {"text": f"Mean length of the vector at each place of the picture, per layer and step."
                    + (" Units of a UNet differ in width, and a wider one has a longer vector by itself." if SESSION.has_units else ""),
            "table": P.table(["layer"] + cols, [[names[l]] + [round(v, 3) for v in norm[l]] for l in layers]),
            "plots": [P.lines({c: [r[j] for r in norm] for j, c in enumerate(cols)}, x=names, title="Size per layer",
                              xlabel="layer", ylabel="L2 norm"), fig],
            "data": {"layers": names, "steps": steps, "norm": norm}}


# ----------------------------------------------------------------------------- places as points
def activation_pca_3d(inp, ctx):
    from .compare import _pca3
    PI.require()
    prompts = _lines(inp.prompts)
    layers = parse_layers(inp.layers)[:4] if inp.layers.strip() else [SESSION.n_layers // 2]
    names, labels = _names(), _labels(prompts)
    acts, shots = [], []
    for i, p in enumerate(ctx.progress(prompts, desc="pictures")):
        shots.append(_render(inp, p, inp.seed + i, inp.use_stack))
        step = _step(inp, shots[-1].run)
        acts.append(_acts(shots[-1].run, step, layers, inp.use_stack))
    plots, ev_all = [], {}
    for l in layers:
        grid = acts[0][l][1]
        h, w = grid
        coords, ev = _pca3(torch.cat([a[l][0] for a in acts]), inp.standardize)
        every = math.ceil(len(coords) / POINTS)
        groups = {}
        for i, shot in enumerate(shots):
            colours = _resize(shot.picture, w, h).reshape(-1, 3)
            at = range(0, h * w, every)
            c = coords[[i * h * w + k for k in at]]
            groups[labels[i]] = {"x": c[:, 0].tolist(), "y": c[:, 1].tolist(), "z": c[:, 2].tolist(),
                                 "text": [f"{labels[i]} · place {k // w},{k % w}" for k in at],
                                 "marker": {"size": 4, "color": ["rgb({},{},{})".format(*colours[k]) for k in at]}}
        fig = P.scatter3d(groups, title=f"{names[l]}, step {step}: places, var {ev.sum() * 100:.1f}%")
        fig["layout"]["showlegend"] = False
        plots.append(fig)
        ev_all[l] = ev.tolist()
    plots.append(PI.strip(shots, labels, "the pictures"))
    return {"text": f"{len(prompts)} picture(s), one point per place, coloured as the finished picture is there. Explained "
                    "variance of PC1-3: " + "; ".join(f"{names[l]}: " + "/".join(f"{x * 100:.1f}%" for x in e)
                                                     for l, e in ev_all.items()),
            "plots": plots, "data": {"explained_variance": ev_all, "step": step, "picture": True}}


# ----------------------------------------------------------------------------- one place through layers or steps
def _sets(acts: dict) -> list[list[int]]:
    """The layers grouped by (width, grid): only those of one group live in one space. Largest group first."""
    got: dict = {}
    for l, (h, grid) in acts.items():
        got.setdefault((h.shape[1], grid), []).append(l)
    return sorted(got.values(), key=len, reverse=True)


def layer_trajectory_3d(inp, ctx):
    from .compare import TRAJ_COLORS, _pca3
    PI.require()
    if inp.along not in ("layers", "steps"):
        raise ValueError("along must be 'layers' or 'steps'")
    prompts, names, n = _lines(inp.prompts), _names(), SESSION.n_layers
    labels = _labels(prompts)
    modes = [False, True] if inp.compare_stack else [inp.use_stack]
    if inp.compare_stack and not any(i.enabled for i in STACK.stack):
        ctx.log("compare_stack is on but the stack is empty/disabled: both trajectories will coincide")
    by_layer = inp.along == "layers"
    chosen = parse_layers(inp.layers) if by_layer else [n // 2 if inp.layer == -1 else inp.layer]
    paths, used, note, at, ticks = [], None, "", None, []
    for i, p in enumerate(ctx.progress(prompts, desc="trajectories")):
        for us in modes:
            run = _render(inp, p, inp.seed + i, us).run
            if by_layer:
                acts = _acts(run, _step(inp, run), chosen, us)
                if used is None:
                    used = sorted(_sets(acts)[0])
                    if len(used) < 2:
                        every = [sorted(s) for s in _sets(_acts(run, 0, list(range(n)), us)) if len(s) > 1]
                        raise ValueError("no two of the chosen layers have the same width and grid, so they share no space: "
                                         + ("pick layers of one of these sets: "
                                            + "; ".join(",".join(f"{l}" for l in s) for s in every) if every else
                                            "use along = steps"))
                    left = [names[l] for l in chosen if l not in used]
                    if left:
                        note = " Left out (another width or grid): " + ", ".join(left) + "."
                got = [acts[l] for l in used]
                ticks = [names[l] for l in used]
            else:
                if not 0 <= chosen[0] < n:
                    raise ValueError(f"layer {inp.layer} out of range 0..{n - 1}")
                steps = parse_steps(inp.record) or list(range(len(run.timesteps)))
                if steps[-1] >= len(run.timesteps):
                    raise ValueError(f"record must be steps 0..{len(run.timesteps) - 1}")
                got = [_acts(run, s, chosen, us)[chosen[0]] for s in steps]
                ticks = [f"step {s}" for s in steps]
            grid = got[0][1]
            at = _place(inp.place, grid)
            paths.append((i, us, torch.stack([h[at[0] * grid[1] + at[1]] for h, _ in got])))
    L = len(ticks)
    allp = torch.cat([x for _, _, x in paths])
    if inp.unit_norm:
        allp = allp / allp.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    coords, ev = _pca3(allp)
    groups = {}
    for k, (i, us, _) in enumerate(paths):
        c, col = coords[k * L:(k + 1) * L], TRAJ_COLORS[i % len(TRAJ_COLORS)]
        groups[labels[i] + (" [stack]" if us else "")] = {
            "x": c[:, 0].tolist(), "y": c[:, 1].tolist(), "z": c[:, 2].tolist(), "text": ticks,
            "line": {"color": col, "width": 4, **({"dash": "dash"} if us else {})}, "marker": {"size": 3, "color": col}}
    what = f"{L} layers" if by_layer else f"{L} steps at {names[chosen[0]]}"
    plots = [P.scatter3d(groups, title=f"Place {at[0]},{at[1]} through {what} (joint PCA, var {ev.sum() * 100:.1f}%)",
                         mode="lines+markers")]
    text = (f"Place {at[0]},{at[1]} through {what}; {len(prompts)} prompt(s) x {len(modes)} condition(s); PC1-3 explain "
            + "/".join(f"{x * 100:.1f}%" for x in ev) + "." + note)
    data = {"explained_variance": ev.tolist(), "layers": L, "prompts": labels, "colors": TRAJ_COLORS, "picture": True,
            "along": inp.along, "ticks": ticks, "place": list(at),
            "paths": [{"prompt": i, "stack": us, "pcs": coords[k * L:(k + 1) * L].tolist()}
                      for k, (i, us, _) in enumerate(paths)]}
    if inp.compare_stack:
        div = [(paths[2 * i + 1][2] - paths[2 * i][2]).norm(dim=-1).tolist() for i in range(len(prompts))]
        data["divergence_per_layer"] = div
        text += " Stack-vs-off distance (last point): " + ", ".join(f"{d[-1]:.3g}" for d in div) + "."
        plots.append(P.lines({labels[i]: d for i, d in enumerate(div)}, x=ticks, title="Distance between stack on and off",
                             xlabel="layer" if by_layer else "step", ylabel="L2 distance"))
    return {"text": text, "plots": plots, "data": data}
