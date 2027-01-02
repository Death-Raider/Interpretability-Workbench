"""fit_rotation and rotation_spheres on image models (docs/PLAN_JOIN.md, 2.0.4). Rows are places of pictures; both sides are
read on the same latents: those of the pictures version A makes."""
from __future__ import annotations

import math
import random
import re
import time

import torch

from ..core import db
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core import rotation as RT
from ..core import rotplanes as RP
from ..core.hooks import Intervention
from ..core.picture_form import unset
from ..core.session import SESSION
from .circuit_pictures import _names, _places, _positions
from .stack import parse_layers, parse_steps
from .weights_pictures import _shot, version

PROMPTS = ("a photo of a cat\na photo of a dog\na red car on a road\na house in the snow\n"
           "a bowl of fruit\na portrait of an old man\na mountain lake\na city street at night")


def _sides(inp) -> tuple[str, str]:
    return inp.model_a, unset(inp, "model_b", "current")


def _gather(inp, ctx) -> dict:
    """The states of both sides. rows[l] = (A (n, d), B (n, d), prompt of each row); full[side][prompt, step, layer] = all
    places of the held-out pictures."""
    PA.require()
    across = inp.mode == "across_models"
    spec = unset(inp, "layers", "")
    n_layers = SESSION.n_layers
    if spec.strip():
        layers = sorted(set(parse_layers(spec)))
    else:
        layers = sorted({n_layers // 4, n_layers // 2, 3 * n_layers // 4})

    def has(l):
        try:
            PA.check_point(l, inp.site)
            return True
        except ValueError:
            return False
    if not across:
        if not spec.strip():
            layers = list(range(n_layers))
        layers = [l for l in layers if l + 1 < n_layers and has(l) and has(l + 1)]
    need = sorted(set(layers) | ({l + 1 for l in layers} if not across else set()))
    pairs = [PA.check_point(l, inp.site) for l in need]
    if not pairs:
        raise ValueError("no usable layers")
    prompts = [p.strip() for p in (unset(inp, "prompts", "") or PROMPTS).splitlines() if p.strip()]
    if len(prompts) < 2:
        raise ValueError("give at least 2 prompts: some are held out")
    order = list(range(len(prompts)))
    random.Random(inp.seed).shuffle(order)
    held = set(order[:max(1, round(inp.heldout_frac * len(prompts)))]) if inp.heldout_frac > 0 else set()
    keep = held or set(order)
    opt = {k: getattr(inp, k) for k in ("steps", "size", "guidance")}
    gen = torch.Generator().manual_seed(inp.seed)
    sides = _sides(inp) if across else (inp.model_a,)
    runs, picks, grids = [], {}, {}
    sampled = [{l: [] for l in need} for _ in sides]
    who = {l: [] for l in need}
    full = [{} for _ in sides]
    for side, spec_ in enumerate(sides):
        with version(spec_):
            for i, prompt in enumerate(ctx.progress(prompts, desc=f"reading {'AB'[side]} ({spec_})")):
                if side == 0:
                    runs.append(_shot(opt, prompt, inp.seed + i, True).run)
                run = runs[i]
                recorded = PA.record_steps(parse_steps(inp.record), len(run.timesteps))
                per = max(1, inp.max_rows // (len(prompts) * len(recorded)))
                for s in recorded:
                    got = PI.at_step(run, s, pairs, True)
                    for l, p in zip(need, pairs):
                        h, grid = _places(got[p], l, run)
                        h = h.float().cpu()
                        grids[l] = grid
                        if (i, s, grid) not in picks:      # layers of one grid share their places, on both sides
                            picks[i, s, grid] = torch.randperm(len(h), generator=gen)[:per].sort().values
                        if side == 0:
                            who[l] += [i] * len(picks[i, s, grid])
                        sampled[side][l].append(h[picks[i, s, grid]].half())
                        if i in keep:
                            full[side][i, s, l] = h.half()
    if not across:
        layers = [l for l in layers if grids[l] == grids[l + 1] and sampled[0][l][0].shape[1] == sampled[0][l + 1][0].shape[1]]
        if not layers:
            raise ValueError("no two neighbouring layers have the same width and grid: pick other layers")
    rows = {l: (torch.cat(sampled[0][l]).float(),
                torch.cat(sampled[1][l] if across else sampled[0][l + 1]).float(), torch.tensor(who[l])) for l in layers}
    return {"layers": layers, "rows": rows, "full": full, "runs": runs, "held": held, "prompts": prompts, "grids": grids}


def _patch_test(inp, g, maps: dict, ctx) -> dict:
    """Under B: the change of B's prediction when A's activations (rotated, or as they are) replace B's at one layer."""
    got = {l: {"mapped": [0.0, 0.0], "identity": [0.0, 0.0]} for l in g["layers"]}
    with version(_sides(inp)[1]):
        for i in ctx.progress(sorted(g["held"] or range(len(g["runs"]))), desc="patch test"):
            m = PI.Measure(g["runs"][i], parse_steps(inp.record), "", True)
            for l in g["layers"]:
                R, s, mx, my = maps[l]
                for name in ("mapped", "identity"):
                    for step in m.steps:
                        x = g["full"][0][i, step, l].float()
                        source = RT.apply_map(R, s, mx, my, x) if name == "mapped" else x
                        iv = Intervention("patch", l, SESSION.canon_site(inp.site),
                                          _positions(torch.ones(len(x), dtype=torch.bool), m.run),
                                          {"source": source, "picture": True}, "patch", steps=[step])
                        n, d = m.parts(m.at(step, extra=[iv])[1], m.base[step])
                        got[l][name][0] += n
                        got[l][name][1] += d
    return {l: {k: n / max(d, 1e-12) for k, (n, d) in r.items()} for l, r in got.items()}


def _spheres(folder, g, layers, Rs, scales, mus, across, n_samples, n_planes, seed, ctx) -> int:
    """The planes, drawn with held-out places: the same (prompt, step, spot) at every layer."""
    from .rotation_tools import _write_planes
    keys = sorted({(i, s) for i, s, _ in g["full"][0]})
    rng = random.Random(seed)
    spots = [(*rng.choice(keys), rng.random(), rng.random()) for _ in range(max(4, n_samples))]

    def take(side, l, at):
        out = []
        for i, s, u, v in spots:
            h, w = g["grids"][at]
            out.append(g["full"][side][i, s, at][int(u * h) * w + int(v * w)])
        return torch.stack(out).double().numpy()
    states = lambda l: (take(0, l, l), take(1, l, l) if across else take(0, l + 1, l + 1))          # noqa: E731
    labels = [f"{g['prompts'][i][:30] or 'picture'} step {s} at {u:.0%},{v:.0%}" for i, s, u, v in spots]
    _write_planes(folder, layers, Rs, scales, {l: (a.double().numpy(), b.double().numpy()) for l, (a, b) in mus.items()},
                  states, labels, across, n_planes, ctx, decode=False)
    return len(spots)


def fit_rotation(inp, ctx):
    across = inp.mode == "across_models"
    g = _gather(inp, ctx)
    layers, held = g["layers"], g["held"]
    Rs, scales, mus, maps, per = {}, {}, {}, {}, {}
    n_tr = n_ho = 0
    for l in ctx.progress(layers, desc="fit rotations"):
        X, Y, who = g["rows"][l]
        out = torch.tensor([int(i) in held for i in who])
        tr, ho = (~out).nonzero().flatten(), (out if held else ~out).nonzero().flatten()
        if len(tr) < 8 or len(ho) < 4:
            raise ValueError(f"too few places (train {len(tr)}, held-out {len(ho)}): add prompts or raise max_rows")
        n_tr, n_ho = len(tr), len(ho)
        R, s, mx, my, info = RT.fit_procrustes(X[tr], Y[tr], inp.centre)
        m = RT.heldout_metrics(R, s, mx, my, X[ho], Y[ho], seed=inp.seed + l)
        m.update(RT.rotation_summary(R))
        m.update({"scale": s, **info})
        m["dirs"] = [{"value": d["value"], "angle_deg": d["angle_deg"], "plus": [], "minus": []} for d in m.pop("top_dirs")]
        Rs[l], scales[l], maps[l], per[l] = R, s, (R, s, mx, my), m
        if inp.centre:
            mus[l] = (mx, my)
    for a, b in zip(layers, layers[1:]):
        if Rs[a].shape == Rs[b].shape:
            per[a]["diff_next"] = per[b]["diff_prev"] = float((Rs[a] - Rs[b]).norm())
    patch = _patch_test(inp, g, maps, ctx) if inp.patch_test and across else None
    if patch:
        for l in layers:
            per[l]["patch_change"] = patch[l]

    a, b = _sides(inp) if across else (inp.model_a, inp.model_a)
    names, d = [_names()[l] for l in layers], Rs[layers[0]].shape[0]
    name = inp.name.strip() or f"rotation_{'x' if across else 'adj'}_{layers[0]}-{layers[-1]}"
    folder = db.artifact_dir("rotation") / re.sub(r"[^\w.\-]", "_", f"{name}_{int(time.time())}")
    config = {**inp.model_dump(), "layers": ",".join(map(str, layers)), "model_b": b, "prompts": "\n".join(g["prompts"]),
              "picture": True, "layers_fitted": layers, "d": d, "n_layers": SESSION.n_layers, "n_prompts": len(g["prompts"]),
              "n_train_rows": n_tr, "n_heldout_rows": n_ho, "model": SESSION.source}
    RT.save_artifact(folder, Rs, scales, mus, {"layers": per, "patch": None, "patch_note": ""}, config, SESSION.n_layers)
    match = lambda k: {str(l): round(100 * per[l][k]["match"], 2) for l in layers}           # noqa: E731
    meta = {"mode": inp.mode, "model_a": a, "model_b": b, "site": inp.site, "layers": layers, "d": d, "positions": "places",
            "centre": inp.centre, "n_train": n_tr, "n_heldout": n_ho, "match": match("map"), "identity": match("identity"),
            "random": match("random"), "dist": {str(l): round(per[l]["dist_identity"], 4) for l in layers}}
    if patch:
        meta["patch_change"] = {str(l): patch[l]["mapped"] for l in layers}
    if inp.spheres:
        _spheres(folder, g, layers, Rs, scales, mus, across, 24, RP.PLANES_K, inp.seed, ctx)
    aid = db.add_artifact(name, "rotation", SESSION.source, meta, str(folder))

    series = lambda k: {t: [round(per[l][m][k], 4) for l in layers]                           # noqa: E731
                        for t, m in (("A -> B rotation", "map"), ("identity map", "identity"), ("random rotation", "random"))}
    plots = [P.lines(series("match"), x=names, title="Held-out match (nearest neighbour by cosine)", xlabel="layer",
                     ylabel="share matched"),
             P.lines(series("cos"), x=names, title="Mean cosine to the true target (held-out)", xlabel="layer", ylabel="cosine"),
             P.lines({"||R - I||_F / sqrt(2d)": [per[l]["dist_identity"] for l in layers]}, x=names,
                     title="How far each R is from identity", xlabel="layer", ylabel="distance"),
             P.heatmap([per[l]["angle_hist"] for l in layers],
                       x=[round((i + .5) * 180 / RT.ANGLE_BINS) for i in range(RT.ANGLE_BINS)], y=names,
                       title="Rotation angle spectrum of R", xlabel="angle (degrees)", ylabel="layer", colorscale="Blues")]
    if patch:
        plots.append(P.lines({"mapped (s R x)": [patch[l]["mapped"] for l in layers],
                              "identity (x as is)": [patch[l]["identity"] for l in layers]}, x=names,
                             title="Patch test: change of B's prediction with A's activations (0 = none)", xlabel="layer",
                             ylabel="change"))
    cols = ["layer", "match %", "identity %", "random %", "cos", "rel err", "R2", "||R-I||", "scale", "mean angle"]
    cols += ["patch change", "patch change identity"] if patch else []
    table = P.table(cols, [[_names()[l]] + [round(100 * per[l][m]["match"], 1) for m in ("map", "identity", "random")] +
                           [round(per[l]["map"][k], 3) for k in ("cos", "rel_err", "r2")] +
                           [round(per[l]["dist_identity"], 3), round(per[l]["scale"], 3), round(per[l]["mean_angle_deg"], 1)] +
                           ([float(f"{patch[l][k]:.4g}") for k in ("mapped", "identity")] if patch else []) for l in layers])
    avg = sum(per[l]["map"]["match"] for l in layers) / len(layers)
    text = (f"{inp.mode}: {len(layers)} layer(s) at {inp.site}, {a} -> {b if across else 'next layer'}; {n_tr} train / {n_ho} "
            f"held-out places of {len(g['prompts'])} pictures. Held-out match {100 * avg:.1f}%, mean angle "
            f"{sum(per[l]['mean_angle_deg'] for l in layers) / len(layers):.1f} degrees."
            + (f" Patch test: change {sum(patch[l]['mapped'] for l in layers) / len(layers):.4g} mapped, "
               f"{sum(patch[l]['identity'] for l in layers) / len(layers):.4g} as is." if patch else "")
            + f" Saved as rotation #{aid}.")
    data = {"layers": layers, "match": meta["match"], "identity": meta["identity"], "random": meta["random"],
            "dist": meta["dist"], "patch_change": patch, "n_train": n_tr, "n_heldout": n_ho,
            "mean_angle_deg": [per[l]["mean_angle_deg"] for l in layers]}
    return {"text": text, "table": table, "plots": plots, "data": data, "artifacts": [aid]}


def rotation_spheres(inp, ra: RT.RotationArtifact, ctx):
    from .rotation_tools import RotIn
    import numpy as np
    cfg = ra.config
    fitted = ra.layers()
    layers = [l for l in parse_layers(inp.layers if inp.layers != "all" else ",".join(map(str, fitted))) if l in fitted]
    if not layers:
        raise ValueError(f"no requested layer is fitted (fitted: {fitted})")
    rin = RotIn(**{k: cfg[k] for k in RotIn.model_fields if k in cfg})
    g = _gather(rin, ctx)
    mus = {}
    if rin.centre:
        with np.load(ra.folder / "R.npz") as z:
            mus = {l: (torch.from_numpy(z[f"mu_a_{l}"]), torch.from_numpy(z[f"mu_b_{l}"])) for l in layers}
    n = _spheres(ra.folder, g, layers, {l: ra.R(l) for l in layers}, {l: ra.scale(l) for l in layers}, mus,
                 rin.mode == "across_models", inp.n_samples, inp.planes, rin.seed, ctx)
    return {"text": f"rotation #{ra.id}: planes + spheres computed for layers {layers} from {n} held-out places.",
            "data": {"layers": layers, "n_samples": n}}
