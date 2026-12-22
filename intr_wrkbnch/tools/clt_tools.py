"""Cross-layer transcoder tools (core: intr_wrkbnch/core/clt.py).

  train_clt     : MLP inputs + outputs of a layer RANGE -> one CLT ('clt' artifact). Estimate first (confirm off): parameters,
                  GPU memory (weights + Adam + batch), CPU memory of the collected activations, time, and whether it fits.
  clt_features  : browse a CLT: most frequent features per layer, or explicit ids 'L5:123, L6:7'; where each writes.
  clt_graph     : edges between the features of source layer a and target layer b of ONE CLT, by ablation; saved as a
                  'graph' artifact (same format as feature_graph: graph_view / graph_edit / the 3D scene read it).
Hook kinds clt_replace / clt_clamp live in core/hooks.py.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch
from pydantic import BaseModel, Field
from safetensors.torch import load_file

from ..core import clt as K
from ..core import coders as C
from ..core import db
from ..core import plots as P
from ..core.conditions import parse as parse_condition
from ..core.hooks import Intervention
from ..core.registry import tool
from ..core.session import SESSION
from . import graph as G
from .coders_tools import (_Contexts, _check_layer, _feature_stats, _free, _gb, _is_cuda, _save_browse, _split_texts)
from .sae_tools import _dev, _new_artifact_dir
from .stack import parse_layers

GROUP = "Coders"
TOPN = 3


def _layer_range(spec: str) -> list[int]:
    ls = parse_layers(spec)
    if len(ls) < 1 or ls != list(range(ls[0], ls[-1] + 1)):
        raise ValueError(f"layers {spec!r}: give one consecutive range such as '4-8'")
    return ls


# =====================================================================================
# 1. train_clt
# =====================================================================================
class CLTIn(BaseModel):
    layers: str = Field("4-8", description="consecutive layer range, e.g. '4-8': features of layer l read its MLP input and "
                                           "write to the MLP output of every layer l..last")
    dataset: str = Field("corpus_mix", json_schema_extra={"choices": "datasets"})
    n_texts: int = 1500
    max_tokens: int = 60000
    max_length: int = 64
    expansion: int = Field(4, description="features PER LAYER = d_model * expansion")
    k: int = Field(32, description="TopK per source layer")
    steps: int = 3000
    lr: float = 1e-3
    batch: int = 1024
    seed: int = Field(0, description="same seed and data = same result")
    condition: str = Field("base", description="base | current | stack:<id> | lora:<id> (combine with +): the model version to learn")
    confirm: bool = Field(False, description="False = only an ESTIMATE of memory (GPU + CPU), time and whether it fits. Tick to train.")
    name: str = ""


def _probe_rates(dev) -> tuple[float, float]:
    """(fp32 matmul FLOP/s, host->device bytes/s) measured on this machine, 0.3 s of work."""
    a = torch.randn(2048, 2048, device=dev)
    for _ in range(2):
        a @ a
    if _is_cuda(dev):
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(8):
        a @ a
    if _is_cuda(dev):
        torch.cuda.synchronize()
    flops = 8 * 2 * 2048 ** 3 / (time.time() - t)
    h = torch.empty(32 * 2 ** 20, dtype=torch.float16)
    t = time.time()
    h.to(dev)
    if _is_cuda(dev):
        torch.cuda.synchronize()
    return flops, h.numel() * 2 / max(time.time() - t, 1e-6)


def _estimate(inp: CLTIn, layers: list[int], train_texts: list[str], srcs: list, dev) -> dict:
    R, d = len(layers), SESSION.d_model
    n = d * inp.expansion
    sz = K.clt_sizes(R, d, n, inp.batch)
    t0 = time.time()
    n_s = min(10, len(train_texts))
    Xs, _, _ = C.collect_aligned(train_texts[:n_s], srcs, 10 ** 9, inp.max_length)
    per_tok = (time.time() - t0) / max(1, len(Xs))
    n_exp = int(min(inp.max_tokens, len(Xs) / n_s * len(train_texts)))
    del Xs
    cpu_final = n_exp * 2 * R * d * 2
    flops, h2d = _probe_rates(dev)
    t_step = 1.3 * K.clt_step_flops(R, d, n, inp.batch) / flops + inp.batch * 2 * R * d * 2 / h2d
    need = sz["param_bytes"] + sz["act_bytes"]
    cuda = _is_cuda(dev)
    free = torch.cuda.mem_get_info()[0] if cuda else None
    fits = free is not None and need < 0.9 * free
    try:
        import psutil
        ram = psutil.virtual_memory().available
    except ImportError:
        ram = None
    cpu_fits = ram is None or cpu_final * 3 < ram
    t_col, t_train = per_tok * n_exp, t_step * inp.steps
    lines = [f"ESTIMATE for a CLT over layers {layers[0]}-{layers[-1]} ({R} layers, {n} features per layer = {R * n} total, "
             f"k={inp.k}, condition {inp.condition}); nothing trained, tick confirm to run:",
             f"  parameters: {sz['params'] / 1e6:.1f} M ({R} encoders + {sz['n_dec']} decoder blocks of {n} x {d}).",
             f"  GPU memory: weights + gradients + Adam {_gb(sz['param_bytes'])}, one batch of {inp.batch} {_gb(sz['act_bytes'])}, "
             f"total ~{_gb(need)} (on top of the model).",
             f"  CPU memory: ~{n_exp} tokens x {2 * R} sites x {d} in fp16 = {_gb(cpu_final)} kept, ~{_gb(3 * cpu_final)} at the "
             f"peak of collection" + (f" (RAM available {_gb(ram)})" if ram else "") + ".",
             f"  time: collection ~{t_col / 60:.1f} min; training {inp.steps} steps at ~{t_step * 1000:.0f} ms/step ~{t_train / 60:.1f} min "
             f"(from a measured {flops / 1e12:.1f} TFLOP/s fp32 matmul and {h2d / 1e9:.1f} GB/s host-to-GPU copy, +30% overhead); "
             f"total ~{(t_col + t_train) / 60:.1f} min.",
             (f"  VERDICT: {'FITS' if fits else 'DOES NOT FIT'} on this GPU (free {_gb(free)}, need ~{_gb(need)})"
              if cuda else f"  no GPU (device {dev}): it would train on the CPU, which is very slow")
             + ("" if cpu_fits else "; CPU RAM is also too small for the collected activations (lower max_tokens)") + "."]
    if cuda and not fits:
        lines.append("  to fit: fewer layers, a smaller expansion or batch, or a bigger GPU.")
    return {"text": "\n".join(lines), "data": {"estimate": True, "layers": layers, "params": sz["params"], "gpu_need_bytes": need,
                                               "gpu_free_bytes": free, "fits_gpu": bool(fits), "cpu_bytes": cpu_final,
                                               "expected_tokens": n_exp, "sec_per_step": t_step, "collect_sec": t_col}}


@tool("train_clt", GROUP, "Train cross-layer transcoder",
      "Train a CLT over a range of layers: features read one layer's MLP input and write to the MLP outputs of all later layers "
      "in the range. Run with confirm off first for a memory + time estimate and a fits-on-this-GPU verdict.", CLTIn, long=True)
def train_clt_tool(inp: CLTIn, ctx):
    SESSION.require()
    layers = _layer_range(inp.layers)
    for l in layers:
        _check_layer(l)
    parse_condition(inp.condition)
    dev = _dev()
    d, R = SESSION.d_model, len(layers)
    n = d * inp.expansion
    srcs = [(l, "mlp_in", inp.condition) for l in layers] + [(l, "mlp_out", inp.condition) for l in layers]
    train_texts, _ = _split_texts(inp.dataset, inp.n_texts)
    if not inp.confirm:
        return _estimate(inp, layers, train_texts, srcs, dev)
    if _is_cuda(dev):
        need = (lambda s: s["param_bytes"] + s["act_bytes"])(K.clt_sizes(R, d, n, inp.batch))
        free = torch.cuda.mem_get_info()[0]
        if need > 0.9 * free:
            raise ValueError(f"does not fit on this GPU: needs ~{_gb(need)}, free {_gb(free)}. Lower layers / expansion / batch "
                             "(run with confirm off for the full estimate).")
    X, toks, st = C.collect_aligned(train_texts, srcs, inp.max_tokens, inp.max_length, ctx=ctx)
    ctx.log(f"collected {st['n_tokens']} tokens x {2 * R} sites ({st['dropped_outliers']} outliers dropped)")
    Xin, Yout = X[:, :R], X[:, R:]
    clt, hist, met = K.train_clt(Xin, Yout, n, inp.k, inp.steps, inp.lr, inp.batch, dev, ctx, layers=layers, seed=inp.seed)
    n_tok = int(len(X))
    name = inp.name or f"clt_L{layers[0]}-{layers[-1]}_{inp.condition.replace(':', '').replace('+', '_')}_{inp.dataset}"
    clt.cfg.update({"name": name, "model": SESSION.source, "dataset": inp.dataset, "condition": inp.condition,
                    "n_tokens": n_tok, "expansion": inp.expansion, "seed": inp.seed})
    ctx.log("feature statistics for browsing")
    stats = {}
    for i, l in enumerate(layers):
        stats |= {f"{l}.{k}": v for k, v in _feature_stats(clt, Xin[:, i], dev, layer=l).items()}
    ev = dict(zip(map(str, layers), met["val_explained_variance_per_layer"]))
    meta = {"layers": layers, "k": inp.k, "d_sae": n, "expansion": inp.expansion, "dataset": inp.dataset,
            "condition": inp.condition, "n_tokens": n_tok, "val_fvu": dict(zip(map(str, layers), met["val_fvu_per_layer"])),
            "val_fvu_mean": met["val_fvu_mean"], "model": SESSION.source, "seed": inp.seed}
    aid, folder = _new_artifact_dir("clt", name, meta, SESSION.source)
    clt.save(folder)
    _save_browse(folder, stats, train_texts, toks, inp.max_length)
    del X, Xin, Yout, clt
    _free()
    steps_x = [round((i + 1) * inp.steps / len(hist["fvu_mean"])) for i in range(len(hist["fvu_mean"]))]
    plots = [P.lines({"val FVU (mean over target layers)": hist["fvu_mean"], "never-fired fraction": hist["dead_frac"]},
                     x=steps_x, title="CLT training", xlabel="step"),
             P.bars([f"L{l}" for l in layers], met["val_fvu_per_layer"], "validation FVU of the MLP output per target layer",
                    "target layer", "FVU (lower is better)")]
    lines = [f"clt artifact {aid}: layers {layers[0]}-{layers[-1]}, {n} features per layer, k={inp.k}, {n_tok} tokens.",
             "explained variance of the MLP output per target layer: " + ", ".join(f"L{l} {v:.3f}" for l, v in zip(layers, ev.values())),
             f"never-fired features in the last window: {met['never_fired_last_window']:.1%}"]
    return {"text": "\n".join(lines), "plots": plots, "artifacts": [aid],
            "data": {"artifact": aid, "layers": layers, "val_explained_variance": ev, "n_tokens": n_tok,
                     "never_fired": met["never_fired_last_window"]},
            "table": P.table(["target layer", "val FVU", "explained variance"],
                             [[l, round(f, 4), round(1 - f, 4)] for l, f in zip(layers, met["val_fvu_per_layer"])])}


# =====================================================================================
# 2. clt_features
# =====================================================================================
class _CLTBrowse(_Contexts):
    def __init__(self, aid: int):
        a = db.get_artifact(aid)
        if a["type"] != "clt":
            raise ValueError(f"artifact {aid} is type {a['type']!r}, not 'clt'")
        self.aid, folder = aid, Path(a["path"])
        self.clt = K.load_clt(aid, "cpu")
        self.stats = load_file(str(folder / "feat_stats.safetensors"))
        j = json.loads((folder / "texts.json").read_text())
        super().__init__(j["texts"], j["max_length"], j["toks"])

    def row(self, l: int, f: int) -> list:
        R = self.clt.layers
        share = self.clt.write_share(l)[f]
        ctxs = [self.context(int(self.stats[f"{l}.top_idx"][j, f])) if float(self.stats[f"{l}.top_val"][j, f]) > 0 else ""
                for j in range(TOPN)]
        return ([l, f, round(float(self.stats[f"{l}.freq"][f]), 5), round(float(self.stats[f"{l}.mean_act"][f]), 3)]
                + [round(float(share[t - l]), 3) if t >= l else "" for t in R] + ctxs)


class CLTFIn(BaseModel):
    clt: int = Field(..., description="CLT artifact", json_schema_extra={"choices": "artifacts:clt"})
    mode: str = Field("top", description="top (the most frequent features of every layer) | feature ids 'L5:123, L6:7' "
                                         "(layer:feature)")
    n: int = Field(10, description="top: features per layer")
    layers: str = Field("", description="top: only these source layers (blank = all of the CLT's layers)")


@tool("clt_features", GROUP, "CLT features",
      "Browse a cross-layer transcoder: most frequent features per layer or explicit 'L5:123' ids, with the share of each "
      "feature's decoder norm that writes to every target layer, and top contexts.", CLTFIn, long=True)
def clt_features(inp: CLTFIn, ctx):
    SESSION.require()
    br = _CLTBrowse(inp.clt)
    R = br.clt.layers
    pairs = []
    if inp.mode.strip().lower() == "top":
        for l in (parse_layers(inp.layers) if inp.layers.strip() else R):
            br.clt._i(l)
            freq = br.stats[f"{l}.freq"]
            pairs += [(l, int(f)) for f in freq.topk(min(inp.n, int((freq > 0).sum()))).indices]
    else:
        for tok in inp.mode.replace(",", " ").split():
            m = re.fullmatch(r"[Ll]?(\d+):(\d+)", tok)
            if not m:
                raise ValueError(f"{tok!r}: write feature ids as layer:feature, e.g. 'L5:123, L6:7' (or mode top)")
            l, f = int(m[1]), int(m[2])
            br.clt._i(l)
            if not 0 <= f < br.clt.cfg["d_sae"]:
                raise ValueError(f"feature {f} out of range 0..{br.clt.cfg['d_sae'] - 1}")
            pairs.append((l, f))
    rows = [br.row(l, f) for l, f in ctx.progress(pairs, desc="contexts")]
    cols = ["layer", "feature", "freq", "mean act"] + [f"writes L{t}" for t in R] + ["top ctx 1", "top ctx 2", "top ctx 3"]
    far = [float(br.clt.write_share(l)[f][1:].sum()) for l, f in pairs if l < R[-1]]
    txt = (f"CLT {inp.clt} (layers {R[0]}-{R[-1]}): {len(pairs)} features. 'writes Lt' = share of the feature's decoder norm "
           f"that goes to the MLP output of layer t (rows sum to 1 over t >= its own layer)."
           + (f" Mean share written to LATER layers: {sum(far) / len(far):.2f}." if far else ""))
    return {"text": txt, "table": P.table(cols, rows), "data": {"features": [list(p) for p in pairs]}}


# =====================================================================================
# 3. clt_graph
# =====================================================================================
class CLTGIn(BaseModel):
    clt: int = Field(..., description="CLT artifact", json_schema_extra={"choices": "artifacts:clt"})
    src_layer: int = Field(5, description="source layer a (a feature's writes to ALL layers >= a are removed when it is ablated)")
    dst_layer: int = Field(7, description="target layer b > a: the change of its features (read at the MLP input) is measured")
    dataset: str = Field("probe_words", json_schema_extra={"choices": "datasets"})
    max_texts: int = 16
    prompts: str = Field("", description="one text per line; overrides the dataset when non-empty", json_schema_extra={"multiline": True})
    n_src: int = Field(12, description="source features kept (largest mean activation)")
    n_dst: int = Field(12, description="target features kept (largest mean activation)")
    name: str = ""


@tool("clt_graph", "Graph", "CLT graph",
      "Edges between the top features of CLT layer a and layer b > a by ablation: clamp a source feature to 0 (its writes to "
      "every later layer vanish) and measure the change of the target features. Saved as a 'graph' artifact.", CLTGIn, long=True)
def clt_graph(inp: CLTGIn, ctx):
    SESSION.require()
    clt = K.load_clt(inp.clt, _dev())
    a, b = inp.src_layer, inp.dst_layer
    for l in (a, b):
        clt._i(l)
    if b <= a:
        raise ValueError(f"dst_layer ({b}) must be after src_layer ({a})")
    src, dst = K.LayerView(clt, a), K.LayerView(clt, b)
    texts = G._texts(inp.dataset, inp.max_texts, inp.prompts)
    ks, kd = (a, "mlp_in"), (b, "mlp_in")
    zs, zd = G._run(texts, [ks, kd], [src, dst], ctx=ctx, desc="baseline")
    ms, md = zs.mean(0), zd.mean(0)
    sf = ms.topk(min(inp.n_src, int((ms > 0).sum()) or 1)).indices.tolist()
    df = md.topk(min(inp.n_dst, int((md > 0).sum()) or 1)).indices.tolist()
    base = md[df]
    rows = []
    for f in ctx.progress(sf, desc="ablate source features"):
        iv = Intervention("clt_clamp", a, "mlp_out", "all", {"clt": clt, "feature": f, "source_layer": a, "value": 0.0})
        (zd2,) = G._run(texts, [kd], [dst], extra=[iv])
        rows.append(base - zd2.mean(0)[df])
    W = torch.stack(rows)
    note = (f"ablation weights: mean target activation (base - ablated) at L{b} when the source feature of L{a} is clamped to 0 "
            f"(its writes to every MLP output l >= {a} are removed, so indirect paths through layers {a}..{b - 1} are included)")
    g = {"src_clt": inp.clt, "dst_clt": inp.clt, "src_layer": a, "src_site": "mlp_in", "dst_layer": b, "dst_site": "mlp_in",
         "method": "ablation", "note": note, "n_texts": len(texts), "src_feats": sf, "dst_feats": df,
         "src_mean": ms[sf].tolist(), "dst_mean": base.tolist(),
         "src_labels": [G._label(src, f) for f in sf], "dst_labels": [G._label(dst, f) for f in df], "W": W.tolist()}
    g["edges"] = [{"src": sf[i], "dst": df[j], "w": float(W[i, j])} for i in range(len(sf)) for j in range(len(df))]
    name = inp.name or f"clt_graph_c{inp.clt}_L{a}-L{b}"
    aid = db.add_artifact(name, "graph", SESSION.source, {k: g[k] for k in (
        "src_clt", "dst_clt", "src_layer", "dst_layer", "src_site", "dst_site", "method", "n_texts")}, "")
    folder = db.artifact_dir("graph") / str(aid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.json").write_text(json.dumps(g))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(folder), aid))
    net, hm, tab, _ = G._render(g)
    nz = int((W.abs() > 1e-6).sum())
    return {"text": f"graph artifact {aid}: {len(sf)} src x {len(df)} dst features, {len(texts)} texts, CLT {inp.clt} "
                    f"L{a} -> L{b}; {nz}/{W.numel()} nonzero edges.\n{note}",
            "table": tab, "plots": [net, hm], "data": {"artifact": aid, "max_abs": float(W.abs().max())}, "artifacts": [aid]}
