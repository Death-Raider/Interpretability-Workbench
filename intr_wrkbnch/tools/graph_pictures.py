"""feature_graph, clt_graph and graph_edit on image UNets and text-to-image transformers (docs/PLAN_JOIN.md, 2.0.3). A feature is
read over the places of the picture at the recorded steps (or at one place), and a second target is the prediction in a region."""
from __future__ import annotations

import json

import torch

from ..core import datasets as D
from ..core import db
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core.coders import SITE_ORDER_IN_UNIT
from ..core.hooks import STACK, tc_sites
from ..core.session import SESSION
from . import graph as G
from .circuit_pictures import SHOWN, _places, _positions, _prompt, _shots


def _ends(d) -> tuple[int, str, int, str]:
    """(layer, site) a dictionary reads and (layer, site) it writes."""
    if hasattr(d, "clt"):                                      # one source layer of a CLT
        si, so = d.clt.sites(d.layer)
        return d.layer, si, d.layer, so
    if G._is_tc(d):
        return tc_sites(d)
    return int(d.cfg["layer"]), d.cfg["site"], int(d.cfg["layer"]), d.cfg["site"]


def _sites(src, dst) -> tuple[tuple, tuple]:
    """((layer, site) the source is read at, (layer, site) the target is read at), checked."""
    (ls, si, lw, sw), (ld, sd, _, _) = _ends(src), _ends(dst)
    ks, kd = PA.check_point(ls, si), PA.check_point(ld, sd)
    for d, (l, s) in ((src, ks), (dst, kd)):
        width = SESSION.site_dim(s, l)
        have = d.cfg.get("d_in", width)
        if have != width:
            raise ValueError(f"a dictionary reads {have} numbers but layer {l} {s} of the loaded model has {width}")
    order = lambda l, s: (l, SITE_ORDER_IN_UNIT.get(SESSION.canon_site(s), 5))
    if order(*kd) <= order(lw, sw):
        raise ValueError(f"target (reads L{kd[0]} {kd[1]}) must be at a later layer, or the same layer and a later site, "
                         f"than what the source writes (L{lw} {sw})")
    return ks, kd


def _mask(grid: tuple, m: PI.Measure, place) -> torch.Tensor:
    return PI.region_mask(place, grid, m.grid)


def _runs(inp, prompts: list[str], ctx) -> list:
    """[(Shot, Measure)] without the Stack, one per prompt (prompt i with seed + i)."""
    from .stack import parse_steps
    out = []
    for i, prompt in enumerate(ctx.progress(prompts, desc="pictures")):
        shot = PI.render(prompt, seed=inp.seed + i, steps=inp.steps or None, size=inp.size or None,
                         guidance=None if inp.guidance < 0 else inp.guidance, use_stack=False)
        out.append((shot, PI.Measure(shot.run, parse_steps(inp.record), inp.region, use_stack=False)))
    return out


def _read(runs: list, dicts: list, keys: list, place, clamp=None) -> tuple[list, float]:
    """([mean activation per feature of each dictionary], change of the prediction) with one feature clamped to 0, or not."""
    sums, num, old, n = [0] * len(dicts), 0.0, 0.0, 0
    for shot, m in runs:
        ivs = []
        if clamp:
            d, f, key = clamp
            iv = G._clamp_iv(d, f, 0.0)
            grid = tuple(SESSION.layers[key[0]].meta["hw"]) if SESSION.has_units else m.grid
            mask = _mask(grid, m, place)
            iv.positions = _positions(mask, m.run)
            ivs = [iv]
        for s in m.steps:
            caps, pred = m.at(s, keys, extra=ivs)
            a, b = m.parts(pred, m.base[s])
            num, old, n = num + a, old + b, n + 1
            for i, (d, key) in enumerate(zip(dicts, keys)):
                h, grid = _places(caps[key], key[0], m.run)
                z = d.encode(h[_mask(grid, m, place)].to(SESSION.device).float())
                sums[i] = sums[i] + z.float().mean(0).cpu()
    return [s / n for s in sums], num / max(old, 1e-12)


def build(inp, ctx, src, dst, prompts: list[str], method: str, head: dict, name: str) -> dict:
    """The graph artifact of a source and a target dictionary. head: its ids (src_sae/dst_sae or src_clt/dst_clt)."""
    PI.require()
    ks, kd = _sites(src, dst)
    place = PI.parse_region(inp.place)
    prompts = [_prompt(p) for p in prompts]
    runs = _runs(inp, prompts, ctx)
    (ms, md), _ = _read(runs, [src, dst], [ks, kd], place)
    sf = ms.topk(min(inp.n_src, int((ms > 0).sum()) or 1)).indices.tolist()
    df = md.topk(min(inp.n_dst, int((md > 0).sum()) or 1)).indices.tolist()
    base = md[df]
    rows, pred_src = [], []
    for f in ctx.progress(sf, desc="ablate source features"):
        (m2,), changed = _read(runs, [dst], [kd], place, (src, f, ks))
        rows.append(base - m2[df])
        pred_src.append(changed)
    pred_dst = [_read(runs, [], [], place, (dst, f, kd))[1] for f in ctx.progress(df, desc="ablate target features")]
    if method == "virtual":
        dec = torch.stack([src.decoder_dir(f).float().cpu() for f in sf])
        if dec.shape[1] != dst.W_enc.shape[0]:
            raise ValueError("virtual weights need a source and a target of one width: use ablation")
        W = dec @ dst.W_enc[:, df].detach().float().cpu() * dst.scale
        note = G.VIRTUAL_NOTE
    else:
        W = torch.stack(rows)
        note = "ablation weights: mean target activation (base - ablated) when the source feature is clamped to 0"
    note += ("; 'prediction' edges = change of the prediction with that feature clamped to 0"
             + (f" in region {inp.region}" if inp.region.strip() else "") + (f"; features read and clamped at place {inp.place}"
                                                                             if place else ""))
    g = {**head, "src_layer": ks[0], "src_site": ks[1], "dst_layer": kd[0], "dst_site": kd[1], "method": method, "note": note,
         "n_texts": len(prompts), "picture": True, "place": inp.place, "region": inp.region, "src_feats": sf, "dst_feats": df,
         "src_mean": ms[sf].tolist(), "dst_mean": base.tolist(), "src_labels": [str(f) for f in sf],
         "dst_labels": [str(f) for f in df], "pred_src": pred_src, "pred_dst": pred_dst, "W": W.tolist()}
    g["edges"] = [{"src": sf[i], "dst": df[j], "w": float(W[i, j])} for i in range(len(sf)) for j in range(len(df))]
    aid = db.add_artifact(name, "graph", SESSION.source, {k: g[k] for k in (
        *head, "src_layer", "dst_layer", "src_site", "dst_site", "method", "n_texts", "picture")}, "")
    folder = db.artifact_dir("graph") / str(aid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.json").write_text(json.dumps(g))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(folder), aid))
    net, hm, tab, _ = G._render(g)
    # the strongest source features, switched off, as finished pictures of the first prompt
    shot, m = runs[0]
    top = sorted(zip(pred_src, sf), reverse=True)[:SHOWN]
    grid = tuple(SESSION.layers[ks[0]].meta["hw"]) if SESSION.has_units else m.grid
    jobs = []
    for value, f in top:
        iv = G._clamp_iv(src, f, 0.0)
        iv.positions = _positions(_mask(grid, m, place), m.run)
        jobs.append((f"feature {f}", value, [iv]))
    from types import SimpleNamespace
    plain = SimpleNamespace(seed=inp.seed, steps=inp.steps, size=inp.size, guidance=inp.guidance, use_stack=False)
    strip = _shots(plain, prompts[0], shot, jobs, ctx)
    nz = int((W.abs() > 1e-6).sum())
    return {"text": f"graph artifact {aid}: {len(sf)} src x {len(df)} dst features over {len(prompts)} pictures, L{ks[0]} "
                    f"{ks[1]} -> L{kd[0]} {kd[1]}, method {method}; {nz}/{W.numel()} nonzero edges.\n{note}",
            "table": tab, "plots": [net, hm, strip["strip"]],
            "data": {"artifact": aid, "max_abs": float(W.abs().max()), "pred_src": pred_src, "pred_dst": pred_dst,
                     "picture_change": strip["moved"]}, "artifacts": [aid]}


def prompts_of(inp) -> list[str]:
    own = "prompts" in inp.model_fields_set or "dataset" not in inp.model_fields_set      # a dataset given: not the default prompts
    lines = [l.strip() for l in inp.prompts.splitlines() if l.strip()] if own else []
    most = inp.max_texts if "max_texts" in inp.model_fields_set else 3      # a picture takes seconds
    if SESSION.kind == "unet" and not SESSION.is_text:
        return [""] * most
    got = lines or [t for t in D.texts(inp.dataset, most) if t and t.strip()][:most]
    if not got:
        raise ValueError("no prompts")
    return got


def edit(inp, ctx, src, dst, ivs: list, notes: list[str], lab: str, ids: tuple) -> dict:
    """graph_edit after its items are on the Stack: the picture, the two features and the prediction, before and after."""
    from .stack import parse_steps
    ks, kd = _sites(src, dst)
    if SESSION.kind == "dit":
        for iv in ivs:
            iv.positions = "image"
    elif len(ivs) == 2 and SESSION.layers[ks[0]].meta["hw"] != SESSION.layers[kd[0]].meta["hw"]:
        for iv in ivs:
            STACK.remove(iv.id)
        raise ValueError("an edge edit adds the source feature's map to the target's, so both layers need the same grid: "
                         "use clamp_src or clamp_dst")
    gen = dict(seed=inp.seed, steps=inp.steps or None, size=inp.size or None,
               guidance=None if inp.guidance < 0 else inp.guidance)
    prompt = _prompt(inp.prompt)
    ctx.log("making the two pictures ...")
    base, edited = PI.render(prompt, use_stack=False, **gen), PI.render(prompt, use_stack=True, **gen)
    m = PI.Measure(base.run, parse_steps(inp.record), inp.region, use_stack=False)
    means = {False: [0.0, 0.0], True: [0.0, 0.0]}
    new = {}
    for use in (False, True):
        for s in m.steps:
            got = PI.at_step(m.run, s, [ks, kd], use_stack=use, out=True)
            if use:
                v = got["noise"][0]
                new[s] = v if SESSION.kind != "dit" else v[-m.grid[0] * m.grid[1]:].T.reshape(-1, *m.grid)
            for i, (d, key, f) in enumerate(((src, ks, inp.feature), (dst, kd, inp.feature2))):
                h = _places(got[key], key[0], m.run)[0]
                means[use][i] += float(d.encode(h.to(SESSION.device).float())[:, f].mean()) / len(m.steps)
    (b_src, b_dst), (a_src, a_dst) = means[False], means[True]
    changed, moved = m.change(new), PI.change(base.picture, edited.picture)
    lines = [f"pushed: {lab} ({len(ivs)} intervention(s), stack now {len(STACK.stack)})"] + notes + [
        f"target feature {inp.feature2} mean activation: {b_dst:.4f} -> {a_dst:.4f} (change {a_dst - b_dst:+.4f})",
        f"source feature {inp.feature} mean activation: {b_src:.4f} -> {a_src:.4f}",
        f"change of the prediction {changed:.4g}; the picture changed by {moved:.4g} (RMS, pixels 0-1)",
        "(before = no stack; after = the whole stack, including anything already on it)"]
    return {"text": "\n".join(lines),
            "table": P.table(["feature", "dictionary", "before", "after"],
                             [[f"dst {inp.feature2}", ids[1], round(b_dst, 5), round(a_dst, 5)],
                              [f"src {inp.feature}", ids[0], round(b_src, 5), round(a_src, 5)]]),
            "plots": [PI.strip([base, edited], ["without the Stack", "with the Stack"], f"seed {inp.seed}")],
            "data": {"stack": [i.describe() for i in ivs], "dst_before": b_dst, "dst_after": a_dst, "src_before": b_src,
                     "src_after": a_src, "prediction_change": changed, "change": moved}}
