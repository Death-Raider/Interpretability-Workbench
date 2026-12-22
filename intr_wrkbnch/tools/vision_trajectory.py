"""patch_trajectory: one image patch's way through the vision encoder and then through the language model (at its image token).

Two halves with their own widths, so two PCAs. At every level (the vision embeddings, the residual after each vision block,
and resid_post of each decoder layer at the image tokens) the mean over all non-outlier patches is removed and the result is
divided by their RMS distance to it; one PCA per half is fitted on all non-outlier patches of all levels. A path therefore
reads "how this patch differs from the rest of the picture", on one scale across layers (not norm growth).
"""
from __future__ import annotations

import re

import torch
from pydantic import BaseModel, Field

from ..core.gen import forward
from ..core.hooks import STACK
from ..core.registry import check_cancel, tool
from ..core.session import SESSION
from ..core.visacts import grid_of, norm_outliers, run_active, token_of_patch
from ..core import plots as P
from .compare import TRAJ_COLORS, _lens_top
from .vision_tools import G, _clean, _image_positions, _need_image

MAX_PATHS = 6
N_AUTO = 4
FIT_ROWS = 20000            # most rows the PCA is fitted on (evenly spaced over all levels beyond that)


class PatchTrajIn(BaseModel):
    patches: str = Field("", description="'row,col; row,col' or a box 'r0-r1,c0-c1' (its average, for an object), at most 6 paths; "
                                         "blank = 4 patches far apart in the last vision block")
    prompt: str = Field("<image>\nWhat is in this picture?", json_schema_extra={"multiline": True},
                        description="used for the language-model half; must contain <image> (the first image in it is followed)")
    chat: bool = Field(True, description="wrap in the chat template, as the model is used")
    into_lm: bool = Field(True, description="also follow each patch's image token through the language model (one full forward pass)")
    grid: str = Field("", description="'rows,cols' of the grid the patch numbers are counted in; blank = the vision encoder's own")
    use_stack: bool = Field(True, description="apply the intervention stack")
    compare_stack: bool = Field(False, description="draw each path twice: stack off (solid) and on (dashed)")


def parse_patches(text: str, grid: tuple[int, int], source: tuple[int, int] | None = None) -> list[tuple[int, int, int, int]]:
    """'r,c; r0-r1,c0-c1' counted in `source` (default `grid`) -> [(r0, r1, c0, c1)] inclusive, in `grid`."""
    R, C = grid
    gR, gC = source or grid
    out = []
    for part in (p.strip() for p in text.split(";")):
        if not part:
            continue
        m = re.fullmatch(r"\(?\s*(\d+)(?:\s*-\s*(\d+))?\s*,\s*(\d+)(?:\s*-\s*(\d+))?\s*\)?", part)
        if not m:
            raise ValueError(f"cannot read patch {part!r}: write 'row,col' or a box 'r0-r1,c0-c1', several separated by ';'")
        r0, r1, c0, c1 = (None if g is None else int(g) for g in m.groups())
        r1, c1 = r0 if r1 is None else r1, c0 if c1 is None else c1
        if r1 < r0 or c1 < c0:
            raise ValueError(f"box {part!r} is backwards: write the smaller number first")
        if r1 >= gR or c1 >= gC:
            raise ValueError(f"patch {part!r} is outside the {gR}x{gC} patch grid (rows 0..{gR - 1}, columns 0..{gC - 1})")
        if (gR, gC) != (R, C):                       # a cell of a coarser / finer grid -> the vision patches it covers
            r0, r1 = r0 * R // gR, -(-(r1 + 1) * R // gR) - 1
            c0, c1 = c0 * C // gC, -(-(c1 + 1) * C // gC) - 1
        out.append((r0, r1, c0, c1))
    if len(out) > MAX_PATHS:
        raise ValueError(f"at most {MAX_PATHS} paths, got {len(out)}")
    return out


def far_apart(z: torch.Tensor, ok, n: int = N_AUTO) -> list[int]:
    """n distinct non-outlier rows of z (T, d, centred), far apart: the one farthest from the mean, then greedy max-min."""
    idx = torch.nonzero(torch.as_tensor(ok)).flatten()
    x = z[idx]
    pick = [int(x.norm(dim=-1).argmax())]
    near = (x - x[pick[0]]).norm(dim=-1)
    while len(pick) < min(n, len(x)):
        near[pick] = -1.0
        pick.append(int(near.argmax()))
        near = torch.minimum(near, (x - x[pick[-1]]).norm(dim=-1))
    return [int(idx[i]) for i in pick]


def _stats(x: torch.Tensor):
    """(T, d) -> (mean, RMS distance to it, mask of non-outlier rows)."""
    ok = torch.from_numpy(~norm_outliers(x.norm(dim=-1).numpy()))
    if not ok.any():
        ok = torch.ones(len(x), dtype=torch.bool)
    mean = x[ok].mean(0)
    rms = float((x[ok] - mean).pow(2).sum(-1).mean().sqrt())
    return mean, (rms if rms > 1e-12 else 1.0), ok


def fit_basis(levels: list[list[torch.Tensor]], masks: list[list[torch.Tensor]]):
    """levels[mode][l] = normalised (T, d). -> (V (d, 3), explained variance ratio of each) over the non-outlier rows."""
    rows = torch.cat([x[m] for zs, ms in zip(levels, masks) for x, m in zip(zs, ms)])
    if len(rows) > FIT_ROWS:
        rows = rows[torch.linspace(0, len(rows) - 1, FIT_ROWS).long()]
    rows = rows - rows.mean(0)
    C = (rows.T @ rows).double()
    w, v = torch.linalg.eigh(C)
    k = min(3, len(w))
    V = v.flip(1)[:, :k]
    V = V * torch.sign(V.gather(0, V.abs().argmax(0, keepdim=True))).clamp(min=-1)      # fixed sign: same picture every run
    ev = w.flip(0)[:k].clamp(min=0) / C.diagonal().sum().clamp(min=1e-12)
    if k < 3:
        V, ev = torch.cat([V, V.new_zeros(len(w), 3 - k)], 1), torch.cat([ev, ev.new_zeros(3 - k)])
    return V.float(), ev.tolist()


def _normalise(runs: list[list[torch.Tensor]], base: int):
    """runs[mode][level] raw (T, d) -> (normalised, masks). Every mode uses the mean and scale of runs[base] (the plain run)."""
    stats = [_stats(x) for x in runs[base]]
    z = [[(x - m) / s for x, (m, s, _) in zip(r, stats)] for r in runs]
    masks = [[stats[l][2] if i == base else _stats(x)[2] for l, x in enumerate(r)] for i, r in enumerate(runs)]
    return z, masks


def _shape(path: torch.Tensor, labels: list[str]) -> tuple[float, str]:
    """(length of the path, the level where it turns most) from the (levels, d) normalised vectors."""
    step = path[1:] - path[:-1]
    n = step.norm(dim=-1)
    if len(step) < 2:
        return float(n.sum()), ""
    cos = (step[1:] * step[:-1]).sum(-1) / (n[1:] * n[:-1]).clamp(min=1e-12)
    cos = torch.where((n[1:] > 1e-9) & (n[:-1] > 1e-9), cos, torch.ones_like(cos))
    return float(n.sum()), labels[1 + int(cos.argmin())]


def _words(lens: list[list[str]]) -> str:
    """The distinct top words of the last layers, latest first."""
    out = []
    for row in reversed(lens):
        w = _clean(row[0])
        if w not in out:
            out.append(w)
        if len(out) == 3:
            break
    return ", ".join(out)


def _name(box) -> str:
    r0, r1, c0, c1 = box
    f = lambda a, b: str(a) if a == b else f"{a}-{b}"
    return f"({f(r0, r1)}, {f(c0, c1)})"


def _plot(paths, key, labels, ev, title):
    groups = {}
    for p in paths:
        c = p[key]
        groups[p["name"] + (" [stack]" if p["stack"] else "")] = {
            "x": [v[0] for v in c], "y": [v[1] for v in c], "z": [v[2] for v in c], "text": labels,
            "line": {"color": p["color"], "width": 4, **({"dash": "dash"} if p["stack"] else {})},
            "marker": {"size": 3, "color": p["color"]}}
    return P.scatter3d(groups, title=f"{title} (var {sum(ev) * 100:.1f}%)", mode="lines+markers")


@tool("patch_trajectory", G, "Patch trajectories",
      "Follow image patches through the vision encoder's blocks and then the language model (at their image tokens), "
      "drawn as 3D paths.", PatchTrajIn, long=True)
def patch_trajectory(inp: PatchTrajIn, ctx):
    _need_image()
    active = SESSION._image_enc()
    extra = active[0] if active else {}
    pv = extra.get("pixel_values")
    if extra.get("image_grid_thw") is None and extra.get("image_position_ids") is None and pv is not None and pv.dim() == 4 and len(pv) > 1:
        raise ValueError("this picture is cut into several tiles (anyres): patch trajectories need one patch grid per picture")
    n_vis = len(SESSION.vision_layers)
    pos = pgrid = None
    if inp.into_lm:
        pos, pgrid = _image_positions(inp.prompt, inp.chat)
    modes = [False, True] if inp.compare_stack else [inp.use_stack]
    if inp.compare_stack and not any(i.enabled for i in STACK.stack):
        ctx.log("compare_stack is on but the stack is empty/disabled: both paths will coincide")

    vis_keys = [(0, "vis_resid_pre")] + [(l, "vis_resid_post") for l in range(n_vis)]
    lm_keys = [(l, "resid_post") for l in range(SESSION.n_layers)]
    vis_runs, lm_runs, vg = [], [], None
    steps = [(us, half) for us in modes for half in ("vision", "language")[:1 + inp.into_lm]]
    for us, half in ctx.progress(steps, desc="patch trajectories: forward passes"):
        if half == "vision":
            got, vg = run_active(vis_keys, use_stack=us)
            vis_runs.append([got[k].float() for k in vis_keys])
        else:
            _, cap, _ = forward(inp.prompt, use_stack=us, chat=inp.chat, capture=lm_keys)
            lm_runs.append([cap[k].float()[pos] for k in lm_keys])
    T = len(vis_runs[0][0])
    vg = tuple(vg) if vg else grid_of(T)
    if not vg or vg[0] * vg[1] != T:
        raise ValueError(f"the vision encoder's {T} patches do not form one plain grid here, so a patch has no (row, col)")
    R, C = vg

    source = None
    if inp.grid.strip():
        m = re.fullmatch(r"\s*(\d+)\s*[,x]\s*(\d+)\s*", inp.grid)
        if not m or not int(m[1]) or not int(m[2]):
            raise ValueError(f"grid must be 'rows,cols', got {inp.grid!r}")
        source = (int(m[1]), int(m[2]))
    boxes = parse_patches(inp.patches, vg, source)

    base = modes.index(False) if inp.compare_stack else 0
    check_cancel()
    vz, vmask = _normalise(vis_runs, base)
    if not boxes:
        boxes = [(r, r, c, c) for r, c in (divmod(i, C) for i in far_apart(vz[base][-1], vmask[base][-1]))]
    idxs = [[r * C + c for r in range(b[0], b[1] + 1) for c in range(b[2], b[3] + 1)] for b in boxes]
    Vv, ev_vis = fit_basis(vz, vmask)

    lz = tokens = Vl = ev_lm = None
    if inp.into_lm:
        check_cancel()
        Tp = len(pos)
        pg = pgrid if pgrid and pgrid[0] * pgrid[1] == Tp else (grid_of(Tp) or (1, Tp))
        tokens = [[token_of_patch(i, vg, pg, T, Tp) for i in ix] for ix in idxs]
        lz, lmask = _normalise(lm_runs, base)
        Vl, ev_lm = fit_basis(lz, lmask)

    vis_levels = ["emb"] + [f"V{l}" for l in range(n_vis)]
    lm_layers = list(range(SESSION.n_layers)) if inp.into_lm else []
    lm_labels = [f"L{l}" for l in lm_layers]
    paths, rows = [], []
    last_norm = [_stats(vis_runs[base][-1])[2]]
    outliers = [_name(b) for b, ix in zip(boxes, idxs) if not bool(last_norm[0][ix].all())]
    for k in ctx.progress(range(len(boxes)), desc="patch trajectories: paths"):
        for mi, us in enumerate(modes):
            v = torch.stack([x[idxs[k]].mean(0) for x in vz[mi]])            # a box = the average of its patches
            p = {"name": _name(boxes[k]), "patch": k, "color": TRAJ_COLORS[k % len(TRAJ_COLORS)], "stack": bool(us),
                 "patches": [[i // C, i % C] for i in idxs[k]], "vis": (v @ Vv).tolist(), "lm": None, "lens": None}
            vlen, vturn = _shape(v, vis_levels)
            row = [p["name"]] + ([("on" if us else "off")] if inp.compare_stack else []) + [round(vlen, 2), vturn]
            if inp.into_lm:
                l = torch.stack([x[tokens[k]].mean(0) for x in lz[mi]])
                raw = torch.stack([x[tokens[k]].mean(0) for x in lm_runs[mi]])
                p["lm"], p["lens"] = (l @ Vl).tolist(), _lens_top(raw)
                llen, lturn = _shape(l, lm_labels)
                row += [round(llen, 2), lturn, _words(p["lens"])]
            paths.append(p)
            rows.append(row)

    columns = ["patch (row, col)"] + (["stack"] if inp.compare_stack else []) + ["path length (vision)", "turns most at"]
    if inp.into_lm:
        columns += ["path length (LM)", "turns most at (LM)", "top words (last layers)"]
    plots = [_plot(paths, "vis", vis_levels, ev_vis, "Vision encoder")]
    if inp.into_lm:
        plots.append(_plot(paths, "lm", lm_labels, ev_lm, "Language model, image tokens"))
    pct = lambda e: "/".join(f"{x * 100:.1f}%" for x in e)
    text = (f"{len(boxes)} path(s) over a {R}x{C} patch grid, {len(modes)} condition(s). Vision: {len(vis_levels)} levels, PC1-3 "
            f"explain {pct(ev_vis)}." + (f" Language model: {len(lm_layers)} layers, PC1-3 explain {pct(ev_lm)}." if inp.into_lm else "") +
            " Each level has the mean of all patches removed and is divided by their spread, so a path shows how the patch "
            "differs from the rest of the picture." +
            (" Outlier patches (norm > 4x the median in the last vision block), left out of mean and fit: " + ", ".join(outliers) + "." if outliers else ""))
    data = {"kind": "patch", "grid": [R, C], "colors": TRAJ_COLORS, "paths": paths, "vis_levels": vis_levels, "lm_layers": lm_layers,
            "ev_vis": ev_vis, "ev_lm": ev_lm, "image": SESSION.image_name, "image_version": getattr(SESSION, "image_version", 0)}
    return {"text": text, "plots": plots, "table": {"columns": columns, "rows": rows}, "data": data}
