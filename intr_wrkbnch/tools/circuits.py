"""Circuit tools: activation patching, attribution patching (gradient approximation), per-head
ablation scan and neuron attribution. Metric = logit(target) - logit(foil) at the last position
(or log P(target) when the foil is blank). All tools accept `use_stack` and then run on top of the
user's intervention stack."""
from __future__ import annotations

import torch
from pydantic import BaseModel, Field

from ..core import datasets as DS
from ..core import picture_acts as PA
from ..core import plots as P
from ..core.hooks import STACK, Intervention
from ..core.picture_form import KINDS, LM
from ..core.registry import tool
from ..core.session import SESSION
from . import circuit_pictures as CP
from .stack import parse_layers

SITES = ("resid_post", "resid_pre", "attn_out", "mlp_out")


# ----------------------------------------------------------------------------- helpers
def _tok(i: int) -> str:
    return SESSION.tok.decode([int(i)]).replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def _labels(ids) -> list[str]:
    names = SESSION.token_labels(list(map(int, ids)))
    return [f"{k}:{n}" for k, n in enumerate(n.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r") for n in names)]


def _ids(text: str) -> list[int]:
    return SESSION.ids(text)


def _target_id(s: str, what: str, notes: list[str]) -> int:
    t = SESSION.tok(s, add_special_tokens=False)["input_ids"]
    if not t:
        raise ValueError(f"{what} {s!r} tokenises to nothing")
    if len(t) > 1:
        notes.append(f"WARNING: {what} {s!r} is {len(t)} tokens; using the first, {_tok(t[0])!r}")
    return t[0]


def _targets(target: str, foil: str, notes: list[str]):
    if target == "":
        raise ValueError("target token is required")
    t = _target_id(target, "target", notes)
    f = _target_id(foil, "foil", notes) if foil != "" else None
    return t, f


def _metric(logits: torch.Tensor, t: int, f: int | None) -> torch.Tensor:
    """logits (B, V) float -> (B,)"""
    if f is None:
        return torch.log_softmax(logits, -1)[:, t]
    return logits[:, t] - logits[:, f]


def _metric_desc(t: int, f: int | None) -> str:
    return f"logit({_tok(t)!r}) - logit({_tok(f)!r})" if f is not None else f"log P({_tok(t)!r})"


def _last_logits(ids: torch.Tensor) -> torch.Tensor:
    """(B, T) ids -> (B, V) float logits at the last position (avoids a (B,T,V) tensor)."""
    try:
        out = SESSION.model(input_ids=ids, logits_to_keep=1)
    except TypeError:
        out = SESSION.model(input_ids=ids)
    return out.logits[:, -1].float()


def _stack_note(use_stack: bool) -> str:
    n = sum(i.enabled for i in STACK.stack) if use_stack else 0
    return f"stack on ({n} active)" if use_stack and n else "no intervention"


def _check_site(site: str):
    if site not in SITES:
        raise ValueError(f"site must be one of {SITES}")


def _pair(clean: str, corrupt: str):
    c, x = _ids(clean), _ids(corrupt)
    if len(c) != len(x):
        raise ValueError(f"clean and corrupt prompts must tokenize to the same length "
                         f"(clean {len(c)}, corrupt {len(x)}).\n"
                         f"clean:   {[_tok(i) for i in c]}\ncorrupt: {[_tok(i) for i in x]}")
    dev = SESSION.device
    return (torch.tensor([c], device=dev), torch.tensor([x], device=dev), c)


def _div(m_clean: float, m_corrupt: float) -> float:
    d = m_clean - m_corrupt
    return d if abs(d) > 1e-6 else 1.0


def _height(n_layers: int) -> int:
    return max(320, 24 * n_layers + 120)


def _top_cells(grid: list[list[float]], layers: list[int]) -> list[tuple]:
    """(value, layer, position) for every cell of a (layers x positions) grid, largest |value| first."""
    return sorted(((row[p], layers[i], p) for i, row in enumerate(grid) for p in range(len(row))),
                  key=lambda c: -abs(c[0]))


def _recolor(fig: dict, zmid: float | None = 0):
    tr = fig["data"][0]
    tr["colorscale"] = "RdBu"
    if zmid is not None:
        tr["zmid"] = zmid
    return fig


@torch.no_grad()
def _run_metric(ids, t, f, use_stack, extra=None, capture=None):
    with STACK.run(use_stack=use_stack, extra=extra, capture=capture, prompt_len=ids.shape[1]) as cap:
        m = _metric(_last_logits(ids), t, f)
    return m, cap


@torch.no_grad()
def _patched_metric(ids, t, f, layer, site, pos, src, use_stack) -> float:
    """True activation patching of one cell via the stack's 'patch' intervention."""
    iv = Intervention("patch", layer, site, [pos], {"source": src}, label="patch")
    m, _ = _run_metric(ids, t, f, use_stack, extra=[iv])
    return float(m[0])


def _grad_pass(ids, t, f, keys, use_stack):
    """One forward with grad, hooks on every (layer, site) in keys (sorted).
    Returns (metric, {key: act (1,T,d)}, {key: grad})."""
    keys = sorted(keys)
    acts: dict = {}
    handles = []
    with torch.enable_grad(), STACK.run(use_stack=use_stack, prompt_len=ids.shape[1]):
        for n, (layer, site) in enumerate(keys):
            def fn(h, key=(layer, site), first=(n == 0)):
                if first:
                    h = h.detach().requires_grad_(True)   # start of the graph: leaf
                    acts[key] = h
                    return h
                h.retain_grad()
                acts[key] = h
                return None
            handles.append(STACK._register(layer, site, fn))
        try:
            m = _metric(_last_logits(ids), t, f)[0]
            grads = torch.autograd.grad(m, [acts[k] for k in keys], allow_unused=True)
        finally:
            for h in handles:
                h.remove()
    grads = {k: (g if g is not None else torch.zeros_like(acts[k])) for k, g in zip(keys, grads)}
    return float(m.detach()), {k: a.detach() for k, a in acts.items()}, grads


# =====================================================================================
# 1. activation patching
# =====================================================================================
class PatchIn(CP.PicIn):
    clean: str = Field("The Eiffel Tower is in the city of", description="on an image model: prompt A, copied from",
                       json_schema_extra={"multiline": True, "picture_default": "a photo of a cat"})
    corrupt: str = Field("The Colosseum is in the city of", description="on an image model: prompt B, copied into",
                         json_schema_extra={"multiline": True, "picture_default": "a photo of a dog"})
    target: str = Field(" Paris", description="target token (mind the leading space)", json_schema_extra=LM)
    foil: str = Field(" Rome", description="foil token; blank = use log P(target) as the metric", json_schema_extra=LM)
    site: str = Field("resid_post", description="resid_post | resid_pre | attn_out | mlp_out")
    layers: str = Field("all", description="'all', '0-27' or 0,6,12")
    use_stack: bool = False


@tool("activation_patching", "Circuits", "Activation patching",
      "Patch each (layer, position) of the clean run into the corrupt run; heatmap of recovered metric. Image models: each (layer, denoising step) of prompt A into prompt B.",
      PatchIn, long=True, kinds=KINDS)
def activation_patching(inp: PatchIn, ctx):
    if PA.is_picture_model():
        return CP.activation_patching(inp, ctx)
    _check_site(inp.site)
    notes: list[str] = []
    clean_ids, corrupt_ids, toks = _pair(inp.clean, inp.corrupt)
    t, f = _targets(inp.target, inp.foil, notes)
    layers = parse_layers(inp.layers)
    T = clean_ids.shape[1]
    m_clean, cap = _run_metric(clean_ids, t, f, inp.use_stack, capture=[(l, inp.site) for l in layers])
    m_corrupt, _ = _run_metric(corrupt_ids, t, f, inp.use_stack)
    m_clean, m_corrupt = float(m_clean[0]), float(m_corrupt[0])
    denom = _div(m_clean, m_corrupt)
    if abs(m_clean - m_corrupt) <= 1e-6:
        notes.append("WARNING: clean and corrupt metrics are equal; recovery is not normalised")
    dev = SESSION.device
    idx = torch.arange(T, device=dev)
    rec = []
    for l in ctx.progress(layers, desc="activation patching"):
        src = cap[(l, inp.site)][0][0]                      # (T, d) float cpu
        srcd = src.to(dev)

        def fn(h, srcd=srcd):                               # row i gets position i patched
            h = h.clone()
            h[idx, idx] = srcd.to(h.dtype)
            return h
        batch = corrupt_ids.repeat(T, 1)
        with torch.no_grad(), STACK.run(use_stack=inp.use_stack, prompt_len=T):
            hd = STACK._register(l, inp.site, fn)
            try:
                m = _metric(_last_logits(batch), t, f)
            finally:
                hd.remove()
        rec.append(((m.cpu() - m_corrupt) / denom).tolist())
    y = [f"L{l}" for l in layers]
    fig = _recolor(P.heatmap(rec, x=_labels(toks), y=y, zmin=-1, zmax=1, xlabel="token position (clean tokens)",
                             ylabel="layer", height=_height(len(layers)),
                             title=f"Activation patching ({inp.site}): normalised recovery - {_stack_note(inp.use_stack)}"))
    top = "; ".join(f"L{l} pos {p} ({_tok(toks[p])!r}) = {v:.3f}" for v, l, p in _top_cells(rec, layers)[:5])
    text = (f"metric = {_metric_desc(t, f)}; m_clean = {m_clean:.4f}, m_corrupt = {m_corrupt:.4f}. "
            f"Recovery = (m_patched - m_corrupt) / (m_clean - m_corrupt). Top 5 cells: {top}. "
            f"{_stack_note(inp.use_stack)}. " + " ".join(notes))
    return {"text": text, "plots": [fig],
            "data": {"m_clean": m_clean, "m_corrupt": m_corrupt, "layers": layers, "recovery": rec,
                     "tokens": [_tok(i) for i in toks], "site": inp.site}}


# =====================================================================================
# 2. attribution patching
# =====================================================================================
class AttrPatchIn(PatchIn):
    verify_top: int = Field(3, description="run true patching on the top-k cells and compare (0 = off)")


@tool("attribution_patching", "Circuits", "Attribution patching",
      "Gradient approximation of activation patching: (clean - corrupt) . dMetric/dact for every cell in 2 passes.",
      AttrPatchIn, long=True, kinds=KINDS)
def attribution_patching(inp: AttrPatchIn, ctx):
    if PA.is_picture_model():
        return CP.attribution_patching(inp, ctx)
    _check_site(inp.site)
    notes: list[str] = []
    clean_ids, corrupt_ids, toks = _pair(inp.clean, inp.corrupt)
    t, f = _targets(inp.target, inp.foil, notes)
    layers = parse_layers(inp.layers)
    T = clean_ids.shape[1]
    keys = [(l, inp.site) for l in layers]
    ctx.log("clean forward")
    m_clean, cap = _run_metric(clean_ids, t, f, inp.use_stack, capture=keys)
    m_clean = float(m_clean[0])
    ctx.log("corrupt forward + backward")
    m_corrupt, acts, grads = _grad_pass(corrupt_ids, t, f, keys, inp.use_stack)
    denom = _div(m_clean, m_corrupt)
    est = []
    for l in ctx.progress(layers, desc="attribution"):
        k = (l, inp.site)
        diff = cap[k][0][0] - acts[k][0].float().cpu()            # (T, d) clean - corrupt
        est.append(((diff * grads[k][0].float().cpu()).sum(-1) / denom).tolist())
    y = [f"L{l}" for l in layers]
    fig = _recolor(P.heatmap(est, x=_labels(toks), y=y, xlabel="token position (clean tokens)", ylabel="layer",
                             height=_height(len(layers)),
                             title=f"Attribution patching ({inp.site}): estimated recovery - {_stack_note(inp.use_stack)}"))
    totals = [sum(r) for r in est]
    fig2 = P.lines({"sum over positions": totals}, x=layers, title="Estimated recovery per layer (sum over positions)",
                   xlabel="layer", ylabel="estimated recovery")
    cells = _top_cells(est, layers)
    rows = [[l, p, _tok(toks[p]), round(v, 4), None] for v, l, p in cells[:5]]
    ver_txt = ""
    if inp.verify_top > 0:
        k = min(inp.verify_top, len(cells))
        vrows = []
        for v, l, p in ctx.progress(cells[:k], desc="verify (true patching)"):
            src = cap[(l, inp.site)][0][0]
            mp = _patched_metric(corrupt_ids, t, f, l, inp.site, p, src, inp.use_stack)
            actual = (mp - m_corrupt) / denom
            vrows.append([l, p, _tok(toks[p]), round(v, 4), round(actual, 4)])
        rows = vrows + [r for r in rows if not any(r[0] == q[0] and r[1] == q[1] for q in vrows)]
        ver_txt = " Verification (estimate -> actual): " + "; ".join(
            f"L{r[0]}/pos{r[1]}: {r[3]:.3f} -> {r[4]:.3f}" for r in vrows) + "."
    text = (f"metric = {_metric_desc(t, f)}; m_clean = {m_clean:.4f}, m_corrupt = {m_corrupt:.4f}. "
            f"Estimates are normalised by (m_clean - m_corrupt).{ver_txt} {_stack_note(inp.use_stack)}. "
            + " ".join(notes))
    return {"text": text, "table": P.table(["layer", "pos", "token", "estimate", "actual (true patch)"], rows),
            "plots": [fig, fig2],
            "data": {"m_clean": m_clean, "m_corrupt": m_corrupt, "layers": layers, "estimate": est,
                     "per_layer_total": totals, "tokens": [_tok(i) for i in toks],
                     "verify": [{"layer": r[0], "pos": r[1], "estimate": r[3], "actual": r[4]} for r in rows
                                if r[4] is not None]}}


# =====================================================================================
# 3. head ablation scan
# =====================================================================================
class HeadScanIn(CP.PicIn):
    prompt: str = Field("The Eiffel Tower is in the city of",
                        json_schema_extra={"multiline": True, "picture_default": "a photo of a cat"})
    target: str = Field(" Paris", description="target token (mind the leading space)", json_schema_extra=LM)
    foil: str = Field(" Rome", description="foil token; blank = use log P(target)", json_schema_extra=LM)
    layers: str = Field("all", description="'all', '0-27' or 0,6,12")
    mode: str = Field("zero", description="zero | mean (mean = head's o_proj input averaged over a corpus)", json_schema_extra=LM)
    mean_dataset: str = Field("corpus_mix", description="corpus used for mean ablation",
                              json_schema_extra={"choices": "datasets:corpus", **LM})
    mean_texts: int = Field(64, description="number of corpus texts for the mean", json_schema_extra=LM)
    push_top: int = Field(0, description="if > 0, push ablations of the top-N heads onto the stack after the scan")
    use_stack: bool = False


def _head_means(layers: list[int], dataset: str, n: int, max_tokens: int, ctx) -> dict:
    texts = DS.texts(dataset, n)
    keys = [(l, "attn_heads") for l in layers]
    sums = {l: None for l in layers}
    count = 0
    for tx in ctx.progress(texts, desc="mean activations"):
        enc = SESSION.encode(tx, max_length=max_tokens)
        T = enc["input_ids"].shape[1]
        with torch.no_grad(), STACK.run(use_stack=False, capture=keys, prompt_len=T) as cap:
            SESSION.model(**enc, logits_to_keep=1)
        for l in layers:
            x = cap[(l, "attn_heads")][0][0].sum(0)
            sums[l] = x if sums[l] is None else sums[l] + x
        count += T
    return {l: s / max(count, 1) for l, s in sums.items()}


@tool("head_ablation_scan", "Circuits", "Head ablation scan",
      "Ablate every attention head one at a time (zero or corpus-mean) and measure the metric change.",
      HeadScanIn, long=True, kinds=KINDS)
def head_ablation_scan(inp: HeadScanIn, ctx):
    if PA.is_picture_model():
        return CP.head_ablation_scan(inp, ctx)
    if inp.mode not in ("zero", "mean"):
        raise ValueError("mode must be 'zero' or 'mean'")
    notes: list[str] = []
    ids = torch.tensor([_ids(inp.prompt)], device=SESSION.device)
    t, f = _targets(inp.target, inp.foil, notes)
    layers = parse_layers(inp.layers)
    H = SESSION.n_heads
    means = _head_means(layers, inp.mean_dataset, inp.mean_texts, 128, ctx) if inp.mode == "mean" else {}
    base, _ = _run_metric(ids, t, f, inp.use_stack)
    base = float(base[0])
    jobs = [(l, h) for l in layers for h in range(H)]
    cur = {}
    for l, h in ctx.progress(jobs, desc="head ablation"):
        iv = Intervention("ablate_heads", l, "attn_heads", "all",
                          {"heads": [h], "mode": inp.mode, "mean": means.get(l)})
        m, _ = _run_metric(ids, t, f, inp.use_stack, extra=[iv])
        cur[(l, h)] = float(m[0]) - base
    delta = [[cur[(l, h)] for h in range(H)] for l in layers]
    fig = _recolor(P.heatmap(delta, x=[f"H{h}" for h in range(H)], y=[f"L{l}" for l in layers],
                             xlabel="head", ylabel="layer", height=_height(len(layers)),
                             title=f"Metric change when ablating one head ({inp.mode}) - {_stack_note(inp.use_stack)}"))
    ranked = sorted(cur.items(), key=lambda kv: -abs(kv[1]))
    rows = [[l, h, round(v, 4)] for (l, h), v in ranked[:10]]
    pushed = ""
    if inp.push_top > 0:
        for (l, h), v in ranked[:inp.push_top]:
            ctx.stack.add(Intervention("ablate_heads", l, "attn_heads", "all",
                                       {"heads": [h], "mode": inp.mode, "mean": means.get(l)},
                                       label=f"ablate L{l}H{h} ({inp.mode})"))
        pushed = f" Pushed {min(inp.push_top, len(ranked))} head ablation(s) onto the stack."
    top = "; ".join(f"L{l}H{h} {v:+.3f}" for (l, h), v in ranked[:10])
    text = (f"metric = {_metric_desc(t, f)}; unablated = {base:.4f}. Change = ablated - unablated. "
            f"Top 10 heads by |change|: {top}.{pushed} {_stack_note(inp.use_stack)}. " + " ".join(notes))
    return {"text": text, "table": P.table(["layer", "head", "metric change"], rows), "plots": [fig],
            "data": {"base": base, "layers": layers, "delta": delta, "mode": inp.mode,
                     "top": [{"layer": l, "head": h, "delta": v} for (l, h), v in ranked[:10]]}}


# =====================================================================================
# 4. neuron attribution
# =====================================================================================
class NeuronIn(CP.PicIn):
    prompt: str = Field("The Eiffel Tower is in the city of",
                        json_schema_extra={"multiline": True, "picture_default": "a photo of a cat"})
    target: str = Field(" Paris", description="target token (mind the leading space)", json_schema_extra=LM)
    foil: str = Field(" Rome", description="foil token; blank = use log P(target)", json_schema_extra=LM)
    layers: str = Field("all", description="'all', '0-27' or 0,6,12")
    top_k: int = 20
    positions: str = Field("last", description="last | all (sum attribution over positions)", json_schema_extra=LM)
    verify: bool = Field(True, description="zero-ablate each top neuron and report the actual metric change")
    use_stack: bool = False


@tool("neuron_attribution", "Circuits", "Neuron attribution",
      "MLP neurons ranked by activation x gradient of the metric; optionally verified by zero-ablation.",
      NeuronIn, long=True, kinds=KINDS)
def neuron_attribution(inp: NeuronIn, ctx):
    if PA.is_picture_model():
        return CP.neuron_attribution(inp, ctx)
    if inp.positions not in ("last", "all"):
        raise ValueError("positions must be 'last' or 'all'")
    notes: list[str] = []
    ids = torch.tensor([_ids(inp.prompt)], device=SESSION.device)
    t, f = _targets(inp.target, inp.foil, notes)
    layers = parse_layers(inp.layers)
    keys = [(l, "mlp_neurons") for l in layers]
    ctx.log("forward + backward")
    base, acts, grads = _grad_pass(ids, t, f, keys, inp.use_stack)
    k = max(1, inp.top_k)
    cand = []                                       # (|attr|, attr, layer, neuron, act, grad)
    for l in ctx.progress(layers, desc="neurons"):
        a = acts[(l, "mlp_neurons")][0].float().cpu()          # (T, dm)
        g = grads[(l, "mlp_neurons")][0].float().cpu()
        if inp.positions == "last":
            a, g = a[-1], g[-1]
            attr = a * g
        else:
            attr = (a * g).sum(0)
            a, g = a.sum(0), g.sum(0)   # summary columns: summed act / grad
        for j in attr.abs().topk(min(k, attr.numel())).indices.tolist():
            cand.append((abs(float(attr[j])), float(attr[j]), l, j, float(a[j]), float(g[j])))
    cand.sort(key=lambda c: -c[0])
    cand = cand[:k]
    rows = [[l, n, round(a, 4), round(g, 4), round(attr, 4), round(-attr, 4), None] for _, attr, l, n, a, g in cand]
    if inp.verify:
        for r in ctx.progress(rows, desc="verify (zero-ablate)"):
            iv = Intervention("zero", r[0], "mlp_neurons", "last" if inp.positions == "last" else "all",
                              {"dims": [r[1]]})
            m, _ = _run_metric(ids, t, f, inp.use_stack, extra=[iv])
            r[6] = round(float(m[0]) - base, 4)
    labels = [f"L{r[0]}:N{r[1]}" for r in rows]
    fig = P.bars(labels, [r[4] for r in rows], title=f"Top neurons by activation x gradient ({inp.positions})",
                 xlabel="neuron", ylabel="attribution")
    if inp.verify:
        fig["data"].append({"type": "bar", "name": "actual change when zeroed", "x": labels, "y": [r[6] for r in rows]})
        fig["data"][0]["y"] = [r[5] for r in rows]
        fig["data"][0]["name"] = "estimated change when zeroed (-act x grad)"
        fig["layout"]["barmode"] = "group"
        fig["layout"]["title"] = {"text": f"Zero-ablation of top neurons: estimate vs actual ({inp.positions})"}
    corr = None
    if inp.verify and len(rows) > 2:
        e = torch.tensor([r[5] for r in rows])
        a = torch.tensor([r[6] for r in rows])
        if e.std() > 0 and a.std() > 0:
            corr = float(torch.corrcoef(torch.stack([e, a]))[0, 1])
    text = (f"metric = {_metric_desc(t, f)}; base = {base:.4f}. attribution = act x grad "
            f"({'last position' if inp.positions == 'last' else 'summed over positions'}); zeroing a neuron is "
            f"estimated to change the metric by -attribution."
            + (f" Estimate vs actual correlation over the top {len(rows)}: {corr:.3f}." if corr is not None else "")
            + f" {_stack_note(inp.use_stack)}. " + " ".join(notes))
    return {"text": text,
            "table": P.table(["layer", "neuron", "act", "grad", "attribution", "est. change if zeroed",
                              "actual change if zeroed"], rows),
            "plots": [fig], "data": {"base": base, "top": [dict(zip(
                ["layer", "neuron", "act", "grad", "attribution", "estimated_change", "actual_change"], r)) for r in rows],
                "correlation": corr}}
