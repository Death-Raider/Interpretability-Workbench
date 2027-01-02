"""circuit_diff: run the SAME circuit analysis under several model conditions (base / stack:<id> /
lora:<id> / combos, see core/conditions.py) and show what changed - "did steering / a LoRA change the
circuit?". Reuses the analyses in circuits.py (called as plain functions inside `condition(spec)`)."""
from __future__ import annotations

import math
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core import picture_acts as PA
from ..core import plots as P
from ..core.conditions import condition, label as cond_label
from ..core.picture_form import KINDS, LM
from ..core.registry import tool
from ..core.session import SESSION
from . import circuit_pictures as CP
from . import circuits as C

# Verdict heuristics (not statistics): thresholds on grid correlation and top-10 overlap.
SAME_CORR = 0.9
SAME_OVERLAP = 8
PARTLY_CORR = 0.6
ILL_DEFINED = 0.5       # |m_clean - m_corrupt| below this -> patching recovery is ill-defined
TOP_OVERLAP = 10


class DiffIn(CP.PicIn):
    analysis: Literal["activation_patching", "head_ablation_scan", "neuron_attribution", "logit_metric"] = \
        "activation_patching"
    conditions: str = Field("base", json_schema_extra={"multiline": True},
                            description="one condition per line (base | current | stack:<id> | lora:<id> | a+b); "
                                        "the first line is the reference")
    clean: str = Field("The capital of France is", json_schema_extra={"multiline": True, "picture_default": "a photo of a cat"})
    corrupt: str = Field("The capital of Italy is", json_schema_extra={"multiline": True, "picture_default": "a photo of a dog"},
                         description="used by activation_patching (same token length as clean) and for the metric line")
    target: str = Field(" Paris", description="target token (mind the leading space)", json_schema_extra=LM)
    foil: str = Field(" Rome", description="foil token; blank = log P(target)", json_schema_extra=LM)
    layers: str = Field("all", description="'all', '10-27' or 0,6,12")
    site: str = Field("resid_post", description="activation_patching site: resid_post | resid_pre | attn_out | mlp_out")
    mode: str = Field("zero", description="head_ablation_scan: zero | mean", json_schema_extra=LM)
    top_n: int = Field(15, description="neurons per condition (neuron_attribution) / rows in the changed-cells table")


# ----------------------------------------------------------------------------- stats
def _pearson(a: list[float], b: list[float]):
    x, y = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    if x.numel() < 2 or x.std() == 0 or y.std() == 0:
        return None
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def _cosine(a: list[float], b: list[float]):
    x, y = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    n = float(x.norm() * y.norm())
    return float(x @ y) / n if n > 0 else None


def _topk_idx(v: list[float], k: int) -> list[int]:
    return sorted(range(len(v)), key=lambda i: -abs(v[i]))[:k]


def _compare(ref: list[float], cur: list[float], labels: list[str]) -> dict:
    corr, cos = _pearson(ref, cur), _cosine(ref, cur)
    k = min(TOP_OVERLAP, len(ref))
    overlap = len(set(_topk_idx(ref, k)) & set(_topk_idx(cur, k)))
    diff = [c - r for r, c in zip(ref, cur)]
    top = [{"cell": labels[i], "ref": ref[i], "cond": cur[i], "diff": diff[i]} for i in _topk_idx(diff, 5)]
    # overlap threshold scales if fewer than 10 cells exist
    need = SAME_OVERLAP if k == TOP_OVERLAP else math.ceil(SAME_OVERLAP * k / TOP_OVERLAP)
    if corr is not None and corr >= SAME_CORR and overlap >= need:
        verdict = "same circuit"
    elif corr is not None and corr >= PARTLY_CORR:
        verdict = "partly changed"
    else:
        verdict = "rewired"
    return {"corr": corr, "cosine": cos, "overlap": overlap, "overlap_of": k, "top_changed": top,
            "verdict": verdict, "diff": diff}


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------- per-condition runs
def _metrics(clean: str, corrupt: str, t: int, f, use_stack=True):
    cid = torch.tensor([C._ids(clean)], device=SESSION.device)
    xid = torch.tensor([C._ids(corrupt)], device=SESSION.device)
    mc, _ = C._run_metric(cid, t, f, use_stack)
    mx, _ = C._run_metric(xid, t, f, use_stack)
    return float(mc[0]), float(mx[0])


def _run_one(inp: DiffIn, ctx, t: int, f) -> dict:
    """Run the chosen analysis in the CURRENT condition. Returns {m_clean, m_corrupt, kind, grid/neurons, ...}."""
    out: dict = {}
    a = inp.analysis
    if a == "activation_patching":
        r = C.activation_patching(C.PatchIn(clean=inp.clean, corrupt=inp.corrupt, target=inp.target, foil=inp.foil,
                                            site=inp.site, layers=inp.layers, use_stack=True), ctx)["data"]
        out.update(m_clean=r["m_clean"], m_corrupt=r["m_corrupt"], grid=r["recovery"], layers=r["layers"],
                   cols=[f"{p}:{tk}" for p, tk in enumerate(r["tokens"])], kind="patch")
    elif a == "head_ablation_scan":
        r = C.head_ablation_scan(C.HeadScanIn(prompt=inp.clean, target=inp.target, foil=inp.foil, layers=inp.layers,
                                              mode=inp.mode, use_stack=True), ctx)["data"]
        mc, mx = r["base"], _metrics(inp.clean, inp.corrupt, t, f)[1]
        out.update(m_clean=mc, m_corrupt=mx, grid=r["delta"], layers=r["layers"],
                   cols=[f"H{h}" for h in range(len(r["delta"][0]))], kind="head")
        den = mc if abs(mc) > 1e-6 else 1.0
        out["grid_norm"] = [[v / abs(den) for v in row] for row in r["delta"]]
    elif a == "neuron_attribution":
        k = max(100, inp.top_n * 5)
        r = C.neuron_attribution(C.NeuronIn(prompt=inp.clean, target=inp.target, foil=inp.foil, layers=inp.layers,
                                            top_k=k, positions="last", verify=False, use_stack=True), ctx)["data"]
        out.update(m_clean=r["base"], m_corrupt=_metrics(inp.clean, inp.corrupt, t, f)[1], kind="neuron",
                   neurons={(x["layer"], x["neuron"]): x["attribution"] for x in r["top"]})
    else:
        mc, mx = _metrics(inp.clean, inp.corrupt, t, f)
        out.update(m_clean=mc, m_corrupt=mx, kind="logit")
    return out


def _sym(grids: list[list[list[float]]]) -> float:
    m = max((abs(v) for g in grids for row in g for v in row), default=1.0)
    return m if m > 0 else 1.0


@tool("circuit_diff", "Circuits", "Circuit diff across conditions",
      "Run activation patching / head scan / neuron attribution / logit metric under several model conditions "
      "(base, stack:<id>, lora:<id>) and compare the circuits.", DiffIn, long=True, kinds=KINDS)
def circuit_diff(inp: DiffIn, ctx):
    if PA.is_picture_model():
        return CP.circuit_diff(inp, ctx)
    specs = [s.strip() for s in inp.conditions.splitlines() if s.strip()]
    if len(specs) < 1:
        raise ValueError("give at least one condition")
    if inp.analysis == "activation_patching":
        C._check_site(inp.site)
    notes: list[str] = []
    t, f = C._targets(inp.target, inp.foil, notes)
    res: list[dict] = []
    for spec in specs:
        ctx.log(f"condition {cond_label(spec)}")
        with condition(spec):
            r = _run_one(inp, ctx, t, f)
        r["spec"] = cond_label(spec)
        res.append(r)

    lines = [f"analysis = {inp.analysis}; metric = {C._metric_desc(t, f)}; reference = {res[0]['spec']}. "
             f"Verdict thresholds are heuristics: 'same circuit' if corr >= {SAME_CORR} and top-{TOP_OVERLAP} overlap >= "
             f"{SAME_OVERLAP}; 'partly changed' if corr >= {PARTLY_CORR}; else 'rewired'."]
    for r in res:
        d = r["m_clean"] - r["m_corrupt"]
        w = ""
        if abs(d) < ILL_DEFINED:
            w = (f"  WARNING: |clean - corrupt| = {abs(d):.3f} < {ILL_DEFINED}; "
                 + ("patching recovery is ill-defined for this condition." if inp.analysis == "activation_patching"
                    else "the prompts barely differ under this condition."))
        lines.append(f"[{r['spec']}] m_clean = {r['m_clean']:.4f}, m_corrupt = {r['m_corrupt']:.4f}{w}")

    data = {"analysis": inp.analysis, "conditions": [r["spec"] for r in res],
            "metrics": {r["spec"]: {"m_clean": r["m_clean"], "m_corrupt": r["m_corrupt"]} for r in res},
            "stats": {}, "grids": {}, "thresholds": {"same_corr": SAME_CORR, "same_overlap": SAME_OVERLAP,
                                                      "partly_corr": PARTLY_CORR}}
    if inp.analysis == "logit_metric":
        for r in res[1:]:
            lines.append(f"[{r['spec']}] vs reference: clean metric {r['m_clean'] - res[0]['m_clean']:+.4f}, "
                         f"corrupt metric {r['m_corrupt'] - res[0]['m_corrupt']:+.4f}")
        bars = P.bars([r["spec"] for r in res], [r["m_clean"] for r in res], title="Clean-prompt metric per condition",
                      xlabel="condition", ylabel="metric")
        bars["data"].append({"type": "bar", "name": "corrupt", "x": [r["spec"] for r in res],
                             "y": [r["m_corrupt"] for r in res]})
        bars["data"][0]["name"] = "clean"
        bars["layout"]["barmode"] = "group"
        return {"text": "\n".join(lines + notes), "plots": [bars], "data": data}

    # ---- flatten each condition to (labels, vector)
    plots: list = []
    if res[0]["kind"] == "neuron":
        top_n = max(1, inp.top_n)
        union: dict = {}
        for r in res:
            for key, _ in sorted(r["neurons"].items(), key=lambda kv: -abs(kv[1]))[:top_n]:
                union[key] = True
        ref_n = res[0]["neurons"]
        keys = sorted(union, key=lambda k: -abs(ref_n.get(k, 0.0)))
        labels = [f"L{l}:N{n}" for l, n in keys]
        for r in res:
            r["vec"] = [r["neurons"].get(k, 0.0) for k in keys]
        lines.append(f"Union of each condition's top-{top_n} neurons = {len(keys)} neurons; a neuron outside a "
                     f"condition's top-{max(100, top_n * 5)} attribution list counts as 0 there.")
    else:
        layers = res[0]["layers"]
        cols = res[0]["cols"]
        labels = [f"L{l} {c}" if res[0]["kind"] == "patch" else f"L{l}{c}" for l in layers for c in cols]
        for r in res:
            r["vec"] = [v for row in r["grid"] for v in row]
            if "grid_norm" in r:
                r["vec_norm"] = [v for row in r["grid_norm"] for v in row]

    ref = res[0]
    stats, rows = {}, []
    for r in res[1:]:
        s = _compare(ref["vec"], r["vec"], labels)
        stats[r["spec"]] = s
        tops = "; ".join(f"{c['cell']} {c['diff']:+.3f} ({c['ref']:.3f}->{c['cond']:.3f})" for c in s["top_changed"])
        lines.append(f"[{r['spec']}] vs [{ref['spec']}]: corr = {_f(s['corr'])}, cosine = {_f(s['cosine'])}, "
                     f"top-{s['overlap_of']} overlap = {s['overlap']}/{s['overlap_of']} -> {s['verdict'].upper()}. "
                     f"Most changed: {tops}")
        if "vec_norm" in r:
            sn = _compare(ref["vec_norm"], r["vec_norm"], labels)
            s["normalised"] = {k: sn[k] for k in ("corr", "cosine", "overlap", "overlap_of", "verdict")}
            s["normalised"]["top_changed"] = sn["top_changed"]
            lines.append(f"   normalised by each condition's clean metric (change / |m_clean|): corr = {_f(sn['corr'])}, "
                         f"top-{sn['overlap_of']} overlap = {sn['overlap']}/{sn['overlap_of']} -> {sn['verdict']}; "
                         f"most changed: " + "; ".join(f"{c['cell']} {c['diff']:+.3f}" for c in sn["top_changed"]))
        order = _topk_idx(s["diff"], max(1, inp.top_n))
        for i in order:
            rows.append([r["spec"], labels[i], round(ref["vec"][i], 4), round(r["vec"][i], 4), round(s["diff"][i], 4)])
    data["stats"] = {k: {kk: vv for kk, vv in v.items() if kk != "diff"} for k, v in stats.items()}

    # ---- plots
    if res[0]["kind"] == "neuron":
        fig = P.bars(labels, ref["vec"], title=f"Neuron attribution per condition (union of top-{inp.top_n})",
                     xlabel="neuron", ylabel="attribution")
        fig["data"][0]["name"] = ref["spec"]
        for r in res[1:]:
            fig["data"].append({"type": "bar", "name": r["spec"], "x": labels, "y": r["vec"]})
        fig["layout"]["barmode"] = "group"
        plots.append(fig)
        if len(res) > 1:
            d = P.bars(labels, stats[res[1]["spec"]]["diff"], title="Attribution change (condition - reference)",
                       xlabel="neuron", ylabel="change")
            d["data"][0]["name"] = res[1]["spec"]
            for r in res[2:]:
                d["data"].append({"type": "bar", "name": r["spec"], "x": labels, "y": stats[r["spec"]]["diff"]})
            d["layout"]["barmode"] = "group"
            plots.append(d)
        data["neurons"] = [{"layer": l, "neuron": n, **{r["spec"]: r["vec"][i] for r in res}}
                           for i, (l, n) in enumerate(keys)]
    else:
        layers = res[0]["layers"]
        ncol = len(res[0]["cols"])
        zmax = _sym([r["grid"] for r in res])
        y = [f"L{l}" for l in layers]
        for r in res:
            plots.append(C._recolor(P.heatmap(r["grid"], x=res[0]["cols"], y=y, zmin=-zmax, zmax=zmax,
                                              xlabel="token position" if r["kind"] == "patch" else "head", ylabel="layer",
                                              height=C._height(len(layers)),
                                              title=f"{inp.analysis} [{r['spec']}] (shared colour scale +-{zmax:.2f})")))
        diffs = {r["spec"]: [[r["grid"][i][j] - ref["grid"][i][j] for j in range(ncol)] for i in range(len(layers))]
                 for r in res[1:]}
        dmax = _sym(list(diffs.values())) if diffs else 1.0
        for spec, dg in diffs.items():
            plots.append(C._recolor(P.heatmap(dg, x=res[0]["cols"], y=y, zmin=-dmax, zmax=dmax,
                                              xlabel="token position" if ref["kind"] == "patch" else "head",
                                              ylabel="layer", height=C._height(len(layers)),
                                              title=f"Difference [{spec}] - [{ref['spec']}] (scale +-{dmax:.2f})")))
        data["layers"] = layers
        data["columns"] = res[0]["cols"]
        data["grids"] = {r["spec"]: r["grid"] for r in res}
        data["diff_grids"] = diffs
        if ref["kind"] == "head":
            data["grids_normalised"] = {r["spec"]: r["grid_norm"] for r in res}

    table = P.table(["condition", "cell", "reference", "condition value", "change"], rows)
    return {"text": "\n".join(lines + notes), "table": table, "plots": plots, "data": data}
