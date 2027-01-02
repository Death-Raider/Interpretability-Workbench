"""Graph tools: build, view and EDIT a feature graph between two SAEs (source dictionary -> target dictionary).

The user picks the source SAE and the target SAE (each carries its own layer + site in cfg), i.e. where to connect.
  feature_graph : edge weights by ablation (measured) or virtual weights (W_dec @ W_enc), saved as a 'graph' artifact
  graph_view    : re-render a saved graph (no model needed)
  graph_edit    : turn an edit of the graph into a real intervention on the shared stack and show its effect
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core import datasets as D
from ..core import db
from ..core import picture_acts as PA
from ..core import plots as P
from ..core import visacts as VA
from ..core.clt import LayerView, load_clt
from ..core.gen import forward, generate
from ..core.hooks import STACK, Intervention, site_order, tc_sites
from ..core.registry import tool
from ..core.sae import load_artifact
from ..core.session import SESSION
from .sae_tools import KINDS, LM, PICTURE, _clean, _dev, _PictureIn

GROUP = "Graph"
VIRTUAL_NOTE = "virtual weights: ignores everything between the layers"
CHOICES = "artifacts:sae,transcoder"


# ---------------------------------------------------------------- helpers
def _is_tc(d) -> bool:
    return d.cfg.get("kind") == "transcoder"


def _dict_iv(d, op: str, f: int, label: str, **params) -> Intervention:
    """Intervention `op` (clamp/tap/edge) on feature f of dictionary d. An SAE feature acts at its own site. A transcoder
    feature is READ at its input point (tap) and WRITES at its output point (clamp / edge), possibly at a later layer."""
    if isinstance(d, LayerView):
        if op != "clamp":
            raise ValueError("CLT graphs support clamp_src / clamp_dst only: tap / edge edits are not implemented for CLT features")
        return Intervention("clt_clamp", d.layer, "mlp_out", "all", {"clt": d.clt, "feature": f, "source_layer": d.layer, **params}, label)
    if _is_tc(d):
        li, si, lo, so = tc_sites(d)
        layer, site = (li, si) if op == "tap" else (lo, so)
        return Intervention(f"tc_{op}", layer, site, "all", {"tc": d, "feature": f, **params}, label)
    return Intervention(f"sae_{op}", int(d.cfg["layer"]), d.cfg["site"], "all", {"sae": d, "feature": f, **params}, label)


def _clamp_iv(d, f: int, value: float, label: str = "") -> Intervention:
    """Set one feature of dictionary d (SAE or transcoder) to `value`."""
    return _dict_iv(d, "clamp", f, label, value=value)


def _tap_iv(d, f: int, buf: dict, label: str = "") -> Intervention:
    return _dict_iv(d, "tap", f, label, buf=buf)


def _edge_iv(d, f: int, buf: dict, w: float, label: str = "") -> Intervention:
    return _dict_iv(d, "edge", f, label, buf=buf, weight=w)


def _is_vis(d) -> bool:
    """True for a dictionary trained on a vision-encoder site (vis_*): its 'layer' is a vision block, its tokens are image patches."""
    c = getattr(d, "cfg", None) or {}
    return str(c.get("site") or c.get("in_site") or "").startswith("vis_")


def _ly(layer: int, site: str) -> str:
    return f"{'V' if site.startswith('vis_') else 'L'}{layer}"


def _order(layer: int, site: str) -> tuple[int, int]:
    return VA.site_order(layer, site) if site.startswith("vis_") else site_order(layer, site)


def _sites(src, dst) -> tuple[int, str, int, str]:
    """(src layer, src read site, dst layer, dst read site). Ablating a source feature changes what it WRITES: for a
    transcoder that is its output point, so the target's read point must come after that (not before)."""
    if _is_vis(src) != _is_vis(dst):
        raise ValueError("source and target must both be vision dictionaries (vis_* sites) or both language-model ones: "
                         "a vision feature cannot be connected to a text-model feature here")
    if _is_vis(src) and (_is_tc(src) or _is_tc(dst)):
        raise ValueError("vision graphs support SAEs only (not transcoders)")
    ls, ss, ld, sd = int(src.cfg["layer"]), src.cfg["site"], int(dst.cfg["layer"]), dst.cfg["site"]
    if _is_tc(src):
        wl, ws = tc_sites(src)[2:]
        bad = site_order(ld, sd) < site_order(wl, ws)
        what = f"the source transcoder (reads L{ls} {ss}, writes L{wl} {ws})"
    else:
        bad = _order(ld, sd) <= _order(ls, ss)
        what = f"the source SAE ({_ly(ls, ss)} {ss})"
    if bad:
        raise ValueError(f"target (reads {_ly(ld, sd)} {sd}) must be at a later layer, or the same layer and a later site, than {what}")
    return ls, ss, ld, sd


def _texts(dataset: str, max_texts: int, prompts: str) -> list[str]:
    lines = [l.strip() for l in (prompts or "").splitlines() if l.strip()]
    ts = lines if lines else [t for t in D.texts(dataset, max_texts) if t and t.strip()][:max_texts]
    if not ts:
        raise ValueError("no texts")
    return ts


def _vis_files(dataset: str, max_images: int):
    """The pictures of an image dataset for a vision graph; a text dataset gets a clear error naming the image ones."""
    if not D.is_images(dataset):
        names = [d["name"] for d in D.list_all() if d.get("kind") == "images"]
        raise ValueError(f"the SAEs are vision SAEs (vis_* sites), so 'dataset' must be an image dataset, but {dataset!r} holds text. "
                         f"Image datasets: {', '.join(names) if names else 'none yet (Data > Add image dataset)'}")
    files = D.image_files(dataset, max_images)
    if not files:
        raise ValueError(f"image dataset {dataset!r} is empty")
    return files


def _vis_pixels(files, batch: int = 8) -> list:
    """Encoded batches of the pictures (cpu), computed once and reused by the baseline and every ablation pass."""
    return list(VA.encoded_batches(files, batch))


@torch.no_grad()
def _run_vis(pvs: list, capture, saes: list, extra=None, masks=None, ctx=None, desc=""):
    """Vision tower on every pixel batch (the active image is not touched), the captured vis_* sites encoded with the given SAEs.
    All patches count (no position-0 drop). Massive-norm patches (> 8x the picture's median in ANY captured site, as when the
    SAEs were trained) are left out; pass the `masks` of the baseline run so an ablation averages over the same patches.
    Returns (per-SAE mean activation (n_feat,), masks)."""
    sums = [None] * len(saes)
    n = 0
    new_masks = []
    it = ctx.progress(range(len(pvs)), total=len(pvs), desc=desc) if ctx else range(len(pvs))
    for b in it:
        got = VA.capture(pvs[b], list(dict.fromkeys(capture)), extra=extra)
        if masks is None:
            keeps = []                                                                   # one (T,) mask per picture
            for j in range(len(got[capture[0]])):
                nm = torch.stack([v[j].float().norm(dim=-1) for v in got.values()])      # (S, T)
                keeps.append((nm <= 8.0 * nm.median(-1, keepdim=True).values).all(0))
            new_masks.append(keeps)
        keep = (masks or new_masks)[b]
        for i, (key, sae) in enumerate(zip(capture, saes)):
            z = sae.encode(torch.cat([got[key][j][m] for j, m in enumerate(keep)]).to(sae.W_enc.device)).float().cpu()
            sums[i] = z.sum(0) if sums[i] is None else sums[i] + z.sum(0)
        n += sum(int(m.sum()) for m in keep)
    return [s / max(n, 1) for s in sums], (masks or new_masks)


@torch.no_grad()
def _run(texts: list[str], capture, saes: list, extra=None, use_stack=False, ctx=None, desc=""):
    """Run each text (no padding), encode captured sites with the given SAEs (same order as `capture`).
    Returns per-SAE tensors (n_tokens, n_feat) over all texts, position 0 dropped."""
    outs = [[] for _ in saes]
    it = ctx.progress(texts, desc=desc) if ctx else texts
    for t in it:
        _, cap, _ = forward(t, use_stack=use_stack, extra=extra, capture=capture)
        for i, (key, sae) in enumerate(zip(capture, saes)):
            h = cap[key]
            if key[1].startswith("vis_") and (gg := SESSION._gemma4_grids()):
                h = h[:gg[0][0] * gg[0][1]]              # Gemma 4: the rest of a vision site is padding
            h = h[1:] if h.shape[0] > 1 and not key[1].startswith("vis_") else h
            outs[i].append(sae.encode(h.to(sae.W_enc.device)).cpu())
    return [torch.cat(o) for o in outs]


@torch.no_grad()
def _promoted(sae, f: int, n: int = 3) -> list[str]:
    dec = sae.decoder_dir(f, model_space=True)
    try:
        h = dec.to(SESSION.device, SESSION.embed.weight.dtype)[None]
        lg = SESSION.logits_from_resid(h)[0].float().cpu()
    except Exception:
        lg = (SESSION.unembed.weight.float().cpu() @ dec.cpu().float())
    return [_clean(SESSION.tok.decode([i])).strip() or "_" for i in lg.topk(n).indices.tolist()]


def _label(sae, f: int) -> str:
    if _is_vis(sae) or PA.is_picture_model():                                  # a vision feature has no logit-lens words: the number is its label
        return f"{f}"
    return f"{f}: " + " ".join(_promoted(sae, f))


def _render(g: dict, min_abs: float = 0.0, top_edges: int = 40, title: str = ""):
    """Plots + table + text for a graph dict."""
    sf, df = g["src_feats"], g["dst_feats"]
    W = torch.tensor(g["W"])                                    # (n_src, n_dst)
    nodes = [{"id": f"s{f}", "x": 0.0, "y": float(-i), "label": g["src_labels"][i],
              "hover": f"src f{f} mean act {g['src_mean'][i]:.3g}"} for i, f in enumerate(sf)]
    nodes += [{"id": f"d{f}", "x": 1.2, "y": float(-i), "label": g["dst_labels"][i],
               "hover": f"dst f{f} mean act {g['dst_mean'][i]:.3g}"} for i, f in enumerate(df)]
    cand = [(abs(float(W[i, j])), i, j) for i in range(len(sf)) for j in range(len(df))]
    cand = [c for c in sorted(cand, reverse=True) if c[0] >= min_abs][:top_edges]
    edges = [{"src": f"s{sf[i]}", "dst": f"d{df[j]}", "w": float(W[i, j])} for _, i, j in cand]
    pred = [(side, feats[i], float(v)) for side, feats in (("src", sf), ("dst", df))
            for i, v in enumerate(g.get(f"pred_{side}", []))]                 # image models: the prediction as a target
    if pred:
        nodes.append({"id": "prediction", "x": 2.4, "y": 0.0, "label": "prediction", "hover": "change of the prediction"})
        edges += [{"src": f"{side[0]}{f}", "dst": "prediction", "w": v} for side, f, v in pred if v >= min_abs]
    kind, s_id, d_id = ("CLT", g["src_clt"], g["dst_clt"]) if "src_clt" in g else ("SAE", g["src_sae"], g["dst_sae"])
    net = P.network(nodes, edges, title or f"feature graph: {kind} {s_id} ({_ly(g['src_layer'], g['src_site'])} {g['src_site']}) "
                                          f"-> {kind} {d_id} ({_ly(g['dst_layer'], g['dst_site'])} {g['dst_site']}), {g['method']}")
    hm = P.heatmap(W.tolist(), [f"d{f}" for f in df], [f"s{f}" for f in sf],
                   f"edge weights ({g['method']})", "target feature", "source feature", colorscale="RdBu")
    rows = [[sf[i], df[j], round(float(W[i, j]), 5), g["src_labels"][i], g["dst_labels"][j]] for _, i, j in cand]
    rows += [[f, "prediction", round(v, 6), f"{side} feature", ""] for side, f, v in sorted(pred, key=lambda p: -p[2])]
    tab = P.table(["src", "dst", "weight", "src label", "dst label"], rows)
    return net, hm, tab, edges


def _load_graph(aid: int) -> dict:
    a = db.get_artifact(aid)
    if a["type"] != "graph":
        raise ValueError(f"artifact {aid} is type {a['type']!r}, not 'graph'")
    return json.loads((Path(a["path"]) / "graph.json").read_text())


# =====================================================================================
# 1. feature_graph
# =====================================================================================
class _PictureGraph(_PictureIn):
    place: str = Field("", description="one place 'row,column' on the prediction's grid: features are read and clamped there "
                                       "(blank = every place)", json_schema_extra=PICTURE)
    region: str = Field("", description="part of the picture the prediction is measured in: rows,columns, e.g. 0-7,8-15 "
                                        "(blank = all of it)", json_schema_extra=PICTURE)


class GraphIn(_PictureGraph):
    src_sae: int = Field(..., description="source dictionary: SAE or transcoder (earlier layer)",
                         json_schema_extra={"choices": CHOICES})
    dst_sae: int = Field(..., description="target dictionary: SAE or transcoder (later layer, or same layer + later site)",
                         json_schema_extra={"choices": CHOICES})
    dataset: str = Field("probe_words", description="texts; for vision SAEs (vis_* sites) an IMAGE dataset instead",
                         json_schema_extra={"choices": "datasets", "picture_default": "picture_prompts"})
    max_texts: int = Field(16, json_schema_extra={"picture_default": 3})
    prompts: str = Field("", description="one text per line; overrides the dataset when non-empty (not used for vision SAEs)",
                         json_schema_extra={"multiline": True, "picture_default": "a photo of a cat\na photo of a dog"})
    n_src: int = Field(12, description="source features kept (largest mean activation)")
    n_dst: int = Field(12, description="target features kept (largest mean activation)")
    method: Literal["ablation", "virtual"] = Field(
        "ablation", description="ablation = zero the source feature and measure the target change; "
                                "virtual = W_dec[f] @ W_enc[:, g] (ignores everything between the layers)")
    name: str = ""


@tool("feature_graph", GROUP, "Feature graph",
      "Edges between the top features of a source SAE and a target SAE (ablation effect or virtual weights); "
      "saved as a 'graph' artifact.", GraphIn, long=True, kinds=KINDS)
def feature_graph(inp: GraphIn, ctx):
    SESSION.require()
    src, dst = load_artifact(inp.src_sae, _dev()), load_artifact(inp.dst_sae, _dev())
    if PA.is_picture_model():
        from . import graph_pictures as GP
        return GP.build(inp, ctx, src, dst, GP.prompts_of(inp), inp.method, {"src_sae": inp.src_sae, "dst_sae": inp.dst_sae},
                        inp.name or f"graph_s{inp.src_sae}_d{inp.dst_sae}_{inp.method}")
    ls, ss, ld, sd = _sites(src, dst)
    vis = _is_vis(src)
    ks, kd = (ls, ss), (ld, sd)
    if vis:
        for L, s in (ks, kd):
            VA.check_layer(s, L)
        texts = _vis_files(inp.dataset, inp.max_texts)           # the pictures (named 'texts' below: the graph's data rows)
        pvs = _vis_pixels(texts)
        (ms, md), masks = _run_vis(pvs, [ks, kd], [src, dst], ctx=ctx, desc="baseline")
    else:
        texts = _texts(inp.dataset, inp.max_texts, inp.prompts)
        zs, zd = _run(texts, [ks, kd], [src, dst], ctx=ctx, desc="baseline")
        ms, md = zs.mean(0), zd.mean(0)
    sf = ms.topk(min(inp.n_src, int((ms > 0).sum()) or 1)).indices.tolist()
    df = md.topk(min(inp.n_dst, int((md > 0).sum()) or 1)).indices.tolist()
    base = md[df]
    if inp.method == "virtual":
        # the target reads x * its input scale, so that belongs to the product
        W = torch.stack([src.decoder_dir(f).float().cpu() for f in sf]) @ dst.W_enc[:, df].detach().float().cpu() * dst.scale
        note = VIRTUAL_NOTE
    else:
        rows = []
        for f in ctx.progress(sf, desc="ablate source features"):
            iv = _clamp_iv(src, f, 0.0)
            if vis:
                ([m2], _) = _run_vis(pvs, [kd], [dst], extra=[iv], masks=masks)
            else:
                (zd2,) = _run(texts, [kd], [dst], extra=[iv])
                m2 = zd2.mean(0)
            rows.append(base - m2[df])                           # positive = f excites g
        W = torch.stack(rows)
        note = "ablation weights: mean target activation (base - ablated) when the source feature is clamped to 0"
    g = {"src_sae": inp.src_sae, "dst_sae": inp.dst_sae, "src_layer": ls, "src_site": ss, "dst_layer": ld,
         "dst_site": sd, "method": inp.method, "note": note, "n_texts": len(texts),
         "src_feats": sf, "dst_feats": df, "src_mean": ms[sf].tolist(), "dst_mean": base.tolist(),
         "src_labels": [_label(src, f) for f in sf], "dst_labels": [_label(dst, f) for f in df],
         "W": W.tolist()}
    if vis:
        g.update({"vision": True, "dataset": inp.dataset})
    g["edges"] = [{"src": sf[i], "dst": df[j], "w": float(W[i, j])} for i in range(len(sf)) for j in range(len(df))]
    name = inp.name or f"graph_s{inp.src_sae}_d{inp.dst_sae}_{inp.method}"
    aid = db.add_artifact(name, "graph", SESSION.source, {k: g[k] for k in (
        "src_sae", "dst_sae", "src_layer", "dst_layer", "src_site", "dst_site", "method", "n_texts", *(["vision"] * vis))}, "")
    folder = db.artifact_dir("graph") / str(aid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.json").write_text(json.dumps(g))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(folder), aid))
    net, hm, tab, _ = _render(g)
    nz = int((W.abs() > 1e-6).sum())
    return {"text": f"graph artifact {aid}: {len(sf)} src x {len(df)} dst features, {len(texts)} {'images' if vis else 'texts'}, "
                    f"{_ly(ls, ss)} {ss} -> {_ly(ld, sd)} {sd}, method {inp.method}; {nz}/{W.numel()} nonzero edges.\n{note}",
            "table": tab, "plots": [net, hm], "data": {"artifact": aid, "max_abs": float(W.abs().max())},
            "artifacts": [aid]}


# =====================================================================================
# 2. graph_view
# =====================================================================================
class ViewIn(BaseModel):
    graph: int = Field(..., description="graph artifact", json_schema_extra={"choices": "artifacts:graph"})
    min_abs_weight: float = 0.0
    top_edges: int = 40


@tool("graph_view", GROUP, "Graph view", "Re-render a saved feature graph (filter by |weight|, top edges).",
      ViewIn, needs_model=False)
def graph_view(inp: ViewIn, ctx):
    g = _load_graph(inp.graph)
    net, hm, tab, edges = _render(g, inp.min_abs_weight, inp.top_edges)
    top = max((abs(w) for row in g["W"] for w in row), default=0.0)
    hint = (f" No edge reaches min_abs_weight {inp.min_abs_weight:g}: the largest |weight| in this graph is {top:.3g}, "
            f"so set it below that (0 shows the top_edges strongest).") if not edges and top else ""
    return {"text": f"graph {inp.graph}: {len(g['src_feats'])} src x {len(g['dst_feats'])} dst, "
                    f"{_ly(g['src_layer'], g['src_site'])} -> {_ly(g['dst_layer'], g['dst_site'])}, {g['method']}; showing {len(edges)} edges.{hint}\n{g['note']}",
            "table": tab, "plots": [net, hm], "data": {"n_edges_shown": len(edges)}}


# =====================================================================================
# 3. graph_edit
# =====================================================================================
class EditIn(_PictureIn):
    graph: int = Field(0, description="graph artifact (optional; supplies the SAE ids and the edge weights for cut_edge)",
                       json_schema_extra={"choices": "artifacts:graph"})
    src_sae: int = Field(0, description="used when no graph is given (SAE or transcoder)", json_schema_extra={"optional": True, "choices": CHOICES})
    dst_sae: int = Field(0, description="used when no graph is given (SAE or transcoder)", json_schema_extra={"optional": True, "choices": CHOICES})
    action: Literal["clamp_src", "clamp_dst", "scale_edge", "cut_edge"] = "scale_edge"
    feature: int = Field(0, description="source feature")
    feature2: int = Field(0, description="target feature")
    value: float = Field(0.0, description="clamp_src / clamp_dst: value to clamp the feature to")
    weight: float = Field(1.0, description="scale_edge: dst feature += weight * src activation")
    prompt: str = Field("The cat sat on the mat. Paris is the capital of France.", description="test prompt",
                        json_schema_extra={"multiline": True, "picture_default": "a photo of a cat"})
    max_new_tokens: int = Field(30, json_schema_extra=LM)
    region: str = Field("", description="part of the picture the prediction is measured in: rows,columns (blank = all of it)",
                        json_schema_extra=PICTURE)
    label: str = ""


def _feat_mean(sae, key, text: str, use_stack: bool, f: int) -> float:
    (z,) = _run([text], [key], [sae], use_stack=use_stack)
    return float(z[:, f].mean())


@tool("graph_edit", GROUP, "Graph edit",
      "Push a graph edit (clamp a node, scale or cut an edge) onto the intervention stack and show its effect.",
      EditIn, long=True, kinds=KINDS)
def graph_edit(inp: EditIn, ctx):
    SESSION.require()
    g = _load_graph(inp.graph) if inp.graph else None
    clt_graph = bool(g) and "src_clt" in g
    sid, did = (g["src_clt" if clt_graph else "src_sae"], g["dst_clt" if clt_graph else "dst_sae"]) if g else (inp.src_sae, inp.dst_sae)
    if not sid or not did:
        raise ValueError("give a graph artifact or both src_sae and dst_sae")
    if clt_graph:
        src, dst = LayerView(load_clt(sid, _dev()), g["src_layer"]), LayerView(load_clt(did, _dev()), g["dst_layer"])
    else:
        src, dst = load_artifact(sid, _dev()), load_artifact(did, _dev())
    if PA.is_picture_model():
        from . import graph_pictures as GP
        GP._sites(src, dst)
    else:
        ls, ss, ld, sd = _sites(src, dst)
    lab = inp.label or f"{inp.action} s{sid}:{inp.feature}->s{did}:{inp.feature2}"
    notes = []
    if inp.action == "clamp_src":
        ivs = [ctx.stack.add(_clamp_iv(src, inp.feature, inp.value, lab))]
    elif inp.action == "clamp_dst":
        ivs = [ctx.stack.add(_clamp_iv(dst, inp.feature2, inp.value, lab))]
    else:
        if inp.action == "scale_edge":
            w = inp.weight
        else:
            if not g:
                raise ValueError("cut_edge needs a graph artifact (the edge weight is read from it)")
            if inp.feature not in g["src_feats"] or inp.feature2 not in g["dst_feats"]:
                raise ValueError("cut_edge: both features must be nodes of the graph")
            i, j = g["src_feats"].index(inp.feature), g["dst_feats"].index(inp.feature2)
            e = g["W"][i][j]
            if g["method"] == "ablation":
                m = g["src_mean"][i]
                w = -e / m if m > 1e-9 else 0.0
                notes.append(f"cut_edge: measured ablation edge {e:.4g} (mean target change when the source is zeroed) / "
                             f"source mean activation {m:.4g} -> edge weight {w:.4g}. Approximation: assumes the edge is "
                             f"linear and the target change is proportional to the source activation, so the cut removes "
                             f"on average the part of the target explained by this edge, not exactly per token.")
            else:
                w = -e
                notes.append(f"cut_edge: virtual edge {e:.4g} negated (target += -w * source activation). "
                             f"{VIRTUAL_NOTE}.")
        buf: dict = {}
        tap = ctx.stack.add(_tap_iv(src, inp.feature, buf, lab + " (tap)"))
        edge = ctx.stack.add(_edge_iv(dst, inp.feature2, buf, w, lab))
        ivs = [tap, edge]
    if _is_tc(dst):
        _, _, lo, so = tc_sites(dst)
        notes.append(f"target is a transcoder: the edit writes into its OUTPUT point (L{lo} {so}, the feature's contribution), "
                     "so the target feature's own activation (read at its input point) is not expected to change; read the "
                     "generation / downstream effect instead.")
    if PA.is_picture_model():
        return GP.edit(inp, ctx, src, dst, ivs, notes, lab, (sid, did))
    base_gen = generate(inp.prompt, inp.max_new_tokens, use_stack=False)
    edit_gen = generate(inp.prompt, inp.max_new_tokens, use_stack=True)
    kd, ks = (ld, sd), (ls, ss)
    b_dst = _feat_mean(dst, kd, inp.prompt, False, inp.feature2)
    a_dst = _feat_mean(dst, kd, inp.prompt, True, inp.feature2)
    b_src = _feat_mean(src, ks, inp.prompt, False, inp.feature)
    a_src = _feat_mean(src, ks, inp.prompt, True, inp.feature)
    lines = [f"pushed: {lab} ({len(ivs)} intervention(s), stack now {len(STACK.stack)})"] + notes + [
        f"target feature {inp.feature2} (SAE {did}, {_ly(ld, sd)} {sd}) mean activation on the test prompt: "
        f"{b_dst:.4f} -> {a_dst:.4f} (change {a_dst - b_dst:+.4f})",
        f"source feature {inp.feature} (SAE {sid}, {_ly(ls, ss)} {ss}) mean activation: {b_src:.4f} -> {a_src:.4f}",
        "(before = no stack; after = the whole stack, including anything already on it)",
        "", "--- without stack ---", base_gen, "", "--- with stack ---", edit_gen]
    tab = P.table(["feature", "SAE", "before", "after"],
                  [[f"dst {inp.feature2}", did, round(b_dst, 5), round(a_dst, 5)],
                   [f"src {inp.feature}", sid, round(b_src, 5), round(a_src, 5)]])
    return {"text": "\n".join(lines), "table": tab,
            "data": {"stack": [i.describe() for i in ivs], "dst_before": b_dst, "dst_after": a_dst,
                     "src_before": b_src, "src_after": a_src, "base_generation": base_gen,
                     "edited_generation": edit_gen}}
