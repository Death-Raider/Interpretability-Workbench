"""circuit_graph: SEE a circuit as a graph, per model version, and what changed between versions.

Method = edge attribution patching (EAP, Syed et al. 2023), one forward pass per prompt plus one
backward pass per condition:
  senders   = token embedding, every attention head (its own slice of o_proj), every MLP
  receivers = every attention layer input, every MLP input, the final logits
  edge u -> v score = sum over positions of (out_u[corrupt] - out_u[clean]) . dM/d(input of v)[clean]
  i.e. a first-order estimate of how much the metric M (logit(target) - logit(foil)) changes if
  only that one connection receives the corrupted value. We show importance = -score:
  importance > 0 means the edge carries the clean answer (cutting it lowers M).

The receiver gradient is taken through v ONLY (a zero tensor that requires grad is added to the
input of v's norm), so an edge is a direct connection through the residual stream, not a path.
The graph shows the top-K edges by |importance|.

Comparing conditions (base / stack:<id> / lora:<id> / combos, see core/conditions.py):
  retention   = sum over the reference circuit's edges of the condition's importance (sign-aware)
                / sum of the reference importances   -> 100% = that circuit is as strong, 0% = gone,
                >100% = strengthened, <0 = reversed
  new share   = share of the condition's top-K importance carried by edges NOT in the reference top-K
                (a new route for the same behaviour)
  edge classes in the difference graph: strengthened (>= x1.25), weakened (<= x0.8), flipped sign,
  new (only in the condition's top-K), lost (only in the reference top-K).
"""
from __future__ import annotations

import torch
from pydantic import BaseModel, Field

from ..core import picture_acts as PA
from ..core import plots as P
from ..core.conditions import condition, label as cond_label
from ..core.hooks import STACK
from ..core.picture_form import KINDS, LM
from ..core.registry import tool
from ..core.session import SESSION
from . import circuit_pictures as CP
from . import circuits as C

STRONGER, WEAKER = 1.25, 0.8
VERIFY_KEYS = ("corr", "sign_agree", "abs_ratio", "joint_est", "joint_true")
COLORS = {"stronger": "rgba(44,160,44,0.85)", "weaker": "rgba(214,39,40,0.85)", "flipped": "rgba(255,127,14,0.9)",
          "new": "rgba(148,103,189,0.9)", "lost": "rgba(127,127,127,0.6)", "same": "rgba(31,119,180,0.45)"}


class GraphIn(CP.PicIn):
    conditions: str = Field("base", json_schema_extra={"multiline": True},
                            description="one per line; the first is the reference (base | stack:<id> | lora:<id> | a+b)")
    clean: str = Field("The movie was wonderful. I felt so", description="prompt where the behaviour happens",
                       json_schema_extra={"picture_default": "a photo of a cat"})
    corrupt: str = Field("The movie was terrible. I felt so", description="same length; the behaviour should flip", json_schema_extra=LM)
    target: str = Field(" happy", description="token the clean prompt should predict", json_schema_extra=LM)
    foil: str = Field(" sad", description="token the corrupt prompt should predict (blank = use log P(target))", json_schema_extra=LM)
    top_k: int = Field(60, description="edges drawn per graph / that define 'the circuit'")
    min_layer: int = Field(0, description="hide edges whose sender is below this layer (the embedding is always kept)")
    trace_change: bool = Field(True, description="also draw, per version, the connections that carry the DIFFERENCE "
                               "between that version and the reference on the clean prompt (where the edit lives)",
                               json_schema_extra=LM)
    verify: int = Field(20, description="patch the top N connections FOR REAL (one forward pass each) and show the true "
                        "effect next to the first-order estimate; also patches all N at once. 0 = off", json_schema_extra=LM)


def _norm_mods():
    out = []
    for L in SESSION.layers:
        a = next((getattr(L, n) for n in ("input_layernorm", "ln_1", "attention_norm") if hasattr(L, n)), None)
        m = next((getattr(L, n) for n in ("pre_feedforward_layernorm", "post_attention_layernorm", "ln_2", "ffn_norm")
                  if hasattr(L, n)), None)        # Gemma: post_attention_layernorm comes after attention, not before the MLP
        if a is None or m is None:
            raise ValueError(f"the circuit graph does not support {type(L).__name__}: its pre-attention and pre-MLP norms were not found")
        out.append((a, m))
    return out, SESSION.final_norm


def _post_attn_scale(l: int, total: torch.Tensor):
    """Gemma normalises the attention output before adding it to the stream. An RMS norm only multiplies, so each head's
    share is its own output times this (T, d) factor. 1 for models without that norm."""
    norm = SESSION.module_for(l, "attn_out")
    if norm not in (getattr(SESSION.layers[l], n, None) for n in ("post_attention_layernorm", "post_self_attn_layernorm")):
        return 1.0
    w = norm(torch.ones(1, total.shape[-1], device=SESSION.device, dtype=torch.float32)).float().cpu()    # rms(ones) = 1
    return w / total.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)


def _effective_weight(mod) -> torch.Tensor:
    """Module weight as the next run computes with it: the Stack's weight masks and edits, then every enabled LoRA."""
    from ..core import lora as LR
    W = mod.weight.detach().float().cpu().clone()
    mine = [i for i in STACK.stack if i.enabled and i.kind in ("weight_mask", "weight_edit")
            and SESSION.model.get_submodule(i.params["module"]) is mod]
    for i in mine:                                             # masks cut the stored weights, edits add on top
        if i.kind == "weight_mask":
            p = i.params
            block = W[int(p["r0"]):int(p["r1"]), int(p["c0"]):int(p["c1"])]
            a = mod.weight.detach().float().cpu()[int(p["r0"]):int(p["r1"]), int(p["c0"]):int(p["c1"])].abs()
            block[(a >= float(p["threshold"])) if p.get("invert") else (a < float(p["threshold"]))] = 0
    for i in mine:
        if i.kind == "weight_edit":
            for r, c, d in i.params["edits"]:
                W[int(r), int(c)] += float(d)
    for l in LR.ACTIVE.values():
        if l.enabled:
            for k, m in l.modules.items():
                if m is mod:
                    W = W + (l.B[k] @ l.A[k]).detach().float().cpu() * (l.scale * l.strength)
    return W


@torch.no_grad()
def _sender_outputs(ids):
    """{name: (T, d)} outputs written to the residual stream by every sender, for one prompt."""
    nL, H, hd = SESSION.n_layers, SESSION.n_heads, SESSION.head_dim
    after = sorted({i.layer for i in STACK.stack if i.enabled and not i.part and i.site == "attn_out"
                    and i.kind not in ("weight_mask", "weight_edit", "ablate_heads", "bypass")})
    if after:
        raise ValueError(f"the Stack edits attn_out of layer {after}, after the heads are added up, so the circuit graph cannot "
                         "split that layer's attention into heads: switch the edit off, or edit the heads (ablate_heads, weights)")
    keys = [(l, "attn_heads") for l in range(nL)] + [(l, "mlp_out") for l in range(nL)] + [(0, "resid_pre")]
    with STACK.run(use_stack=True, capture=keys) as cap:
        SESSION.model(input_ids=ids)
    out = {"emb": cap[(0, "resid_pre")][0][0].float()}
    gone = {(i.layer, i.params.get("part", "block")) for i in STACK.stack if i.enabled and i.kind == "bypass"}
    for l in range(nL):
        z = cap[(l, "attn_heads")][0][0].float()                       # (T, H*hd)
        Wo = _effective_weight(SESSION.module_for(l, "attn_heads"))     # (d, H*hd), incl. active LoRAs
        scale = _post_attn_scale(l, z @ Wo.T)
        for h in range(H):
            sl = slice(h * hd, (h + 1) * hd)
            out[f"L{l}.H{h}"] = z[:, sl] @ Wo[:, sl].T * (0 if (l, "attn") in gone or (l, "block") in gone else scale)
        out[f"L{l}.MLP"] = cap[(l, "mlp_out")][0][0].float() * (0 if (l, "block") in gone else 1)    # a skipped part writes nothing
    return out


def _receiver_grads(ids, t, f):
    """{receiver: (T, d)} gradient of the metric w.r.t. that receiver's own input (clean run)."""
    norms, fin = _norm_mods()
    T, d = ids.shape[1], SESSION.d_model
    deltas, handles = {}, []

    def add(mod, name):
        dl = torch.zeros(1, T, d, device=SESSION.device, dtype=SESSION.model.dtype, requires_grad=True)
        deltas[name] = dl

        def hook(m, args, kwargs):
            if args:
                return (args[0] + dl,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs, hidden_states=kwargs["hidden_states"] + dl)
            return args, kwargs
        handles.append(mod.register_forward_pre_hook(hook, with_kwargs=True))

    for l, (a, m) in enumerate(norms):
        add(a, f"L{l}.attn_in")
        add(m, f"L{l}.mlp_in")
    add(fin, "logits")
    try:
        with torch.enable_grad(), STACK.run(use_stack=True):
            M = C._metric(C._last_logits(ids), t, f)[0]
            M.backward()
    finally:
        for h in handles:
            h.remove()
    return {k: v.grad[0].float().cpu() for k, v in deltas.items()}, float(M)


def _valid(sender: str, receiver: str) -> bool:
    if sender == "emb":
        return True
    sl = int(sender[1:].split(".")[0])
    if receiver == "logits":
        return True
    rl = int(receiver[1:].split(".")[0])
    if ".H" in sender:                      # head output enters the residual before this layer's MLP
        return rl > sl or (rl == sl and receiver.endswith("mlp_in"))
    return rl > sl                          # MLP output


def _edge_dict(senders: list, recv: list, S: torch.Tensor) -> dict:
    return {(s, r): float(S[i, j]) for i, s in enumerate(senders) for j, r in enumerate(recv) if _valid(s, r)}


def _change_edges(cid, ref_spec, spec, t, f) -> tuple[dict, float, float, dict]:
    """Edges carrying the difference between version `spec` and `ref_spec` on the same prompt:
    importance = -(out_u[ref] - out_u[spec]) . dM/d(input of v)[spec]  (>0: reverting this edge to the
    reference's value would lower M, i.e. the edge carries the version's change)."""
    with condition(ref_spec):
        o_ref = _sender_outputs(cid)
        with torch.no_grad(), STACK.run(use_stack=True):
            m_ref = float(C._metric(C._last_logits(cid), t, f)[0])
    with condition(spec):
        o = _sender_outputs(cid)
        grads, m = _receiver_grads(cid, t, f)
    senders, recv = list(o), list(grads)
    D = torch.stack([o_ref[s] - o[s] for s in senders])
    G = torch.stack([grads[r] for r in recv])
    S = -torch.einsum("std,rtd->sr", D, G)
    return _edge_dict(senders, recv, S), m_ref, m, {s: D[i] for i, s in enumerate(senders)}


def _edges(cid, kid, t, f) -> tuple[dict, dict, dict]:
    """All edge importances for the current condition."""
    oc, ok = _sender_outputs(cid), _sender_outputs(kid)
    grads, m_clean = _receiver_grads(cid, t, f)
    with torch.no_grad():
        with STACK.run(use_stack=True):
            m_corrupt = float(C._metric(C._last_logits(kid), t, f)[0])
    senders = list(oc)
    D = torch.stack([ok[s] - oc[s] for s in senders])                  # (S, T, d)
    recv = list(grads)
    G = torch.stack([grads[r] for r in recv])                          # (R, T, d)
    S = -torch.einsum("std,rtd->sr", D, G)                             # importance
    return _edge_dict(senders, recv, S), {"m_clean": m_clean, "m_corrupt": m_corrupt}, {s: D[i] for i, s in enumerate(senders)}


# ---------------------------------------------------------------- real patching (verification)
def _receiver_module(name: str):
    norms, fin = _norm_mods()
    if name == "logits":
        return fin
    l, kind = int(name[1:].split(".")[0]), name.split(".", 1)[1]
    return norms[l][0] if kind == "attn_in" else norms[l][1]


@torch.no_grad()
def _patched_metric(ids, t, f, patches: dict) -> float:
    """Metric with `patches` {receiver: (T, d) delta} added to those receivers' inputs ONLY (the residual stream
    itself is untouched, so each patch reaches exactly one receiver = a true edge intervention)."""
    handles = []
    try:
        for r, dl in patches.items():
            d = dl.to(SESSION.device, SESSION.model.dtype)[None]

            def hook(m, args, kwargs, d=d):
                if args:
                    return (args[0] + d,) + tuple(args[1:]), kwargs
                return args, dict(kwargs, hidden_states=kwargs["hidden_states"] + d)
            handles.append(_receiver_module(r).register_forward_pre_hook(hook, with_kwargs=True))
        with STACK.run(use_stack=True):
            return float(C._metric(C._last_logits(ids), t, f)[0])
    finally:
        for h in handles:
            h.remove()


def _verify(ids, t, f, top: list, D: dict, m0: float) -> dict:
    """For each edge (s, r, est) in `top`: true importance = -(M with r receiving s's other-run output - M).
    Same sign convention as the estimate. Also all edges patched together."""
    rows = []
    for s, r, est in top:
        true = -(_patched_metric(ids, t, f, {r: D[s]}) - m0)
        rows.append((s, r, est, true))
    joint = {}
    for s, r, _ in top:
        joint[r] = joint[r] + D[s] if r in joint else D[s].clone()
    joint_true = -(_patched_metric(ids, t, f, joint) - m0) if joint else 0.0
    est = torch.tensor([x[2] for x in rows])
    tru = torch.tensor([x[3] for x in rows])
    corr = float(torch.corrcoef(torch.stack([est, tru]))[0, 1]) if len(rows) > 2 else float("nan")
    sign = float(((est * tru) > 0).float().mean()) if rows else float("nan")
    ratio = float((tru.abs().sum() / est.abs().sum().clamp(min=1e-9))) if rows else float("nan")
    return {"rows": rows, "corr": corr, "sign_agree": sign, "abs_ratio": ratio,
            "joint_est": float(est.sum()) if rows else 0.0, "joint_true": joint_true}


def _verify_line(what: str, v: dict) -> str:
    q = ("GOOD" if v["corr"] >= 0.8 and v["sign_agree"] >= 0.85 else
         "ROUGH" if v["corr"] >= 0.5 and v["sign_agree"] >= 0.7 else "UNRELIABLE")
    return (f"VERIFIED {what}: {len(v['rows'])} top connections patched for real. Estimate vs true: corr "
            f"{v['corr']:.2f}, same sign {v['sign_agree']:.0%}, true/estimated size {v['abs_ratio']:.2f}; all together: "
            f"estimated {v['joint_est']:+.2f}, true {v['joint_true']:+.2f} -> {q}")


# ---------------------------------------------------------------- drawing
def _pos(name: str, H: int):
    """layered layout: y grows with depth; heads spread in x; attn/mlp inputs at the sides."""
    if name == "emb":
        return (H / 2, 0)
    if name == "logits":
        return (H / 2, 2 * SESSION.n_layers + 1)
    l = int(name[1:].split(".")[0])
    rest = name.split(".", 1)[1]
    if rest.startswith("H"):
        return (int(rest[1:]), 2 * l + 1)
    if rest == "attn_in":
        return (-2.5, 2 * l + 0.6)
    if rest in ("MLP", "mlp_in"):
        return (H + 2, 2 * l + 2)
    return (H / 2, 2 * l + 1)


def _node(name: str) -> str:
    """Receivers 'L5.mlp_in' and the sender 'L5.MLP' are the same box on the picture."""
    return name.replace(".mlp_in", ".MLP")


def _draw(edges: list[tuple], title: str, color_of=None, width_max=None):
    """edges: [(sender, receiver, value, class)]"""
    H = SESSION.n_heads
    wmax = width_max or max([abs(e[2]) for e in edges] or [1]) or 1
    data, nodes = [], {}
    for s, r, v, cls in edges:
        a, b = _node(s), _node(r)
        (x0, y0), (x1, y1) = _pos(a, H), _pos(b, H)
        nodes[a], nodes[b] = (x0, y0), (x1, y1)
        col = COLORS[cls] if color_of else ("rgba(31,119,180,0.75)" if v >= 0 else "rgba(214,39,40,0.75)")
        data.append({"type": "scatter", "mode": "lines", "x": [x0, x1], "y": [y0, y1], "hoverinfo": "text",
                     "text": f"{a} → {b}: {v:+.3f}" + (f" ({cls})" if color_of else ""), "showlegend": False,
                     "line": {"width": 0.6 + 7 * abs(v) / wmax, "color": col,
                              "dash": "dot" if cls == "lost" else "solid"}})
    data.append({"type": "scatter", "mode": "markers+text", "x": [p[0] for p in nodes.values()],
                 "y": [p[1] for p in nodes.values()], "text": list(nodes), "textposition": "top center",
                 "textfont": {"size": 9}, "marker": {"size": 9, "color": "#333"}, "showlegend": False,
                 "hoverinfo": "text"})
    legend = COLORS.items() if color_of else (("supports the answer", "rgba(31,119,180,0.9)"),
                                              ("works against it", "rgba(214,39,40,0.9)"))
    for k, c in legend:
        data.append({"type": "scatter", "mode": "lines", "x": [None], "y": [None], "name": k,
                     "line": {"color": c, "width": 4}})
    nL = SESSION.n_layers
    lay = P._lay(title)
    lay.update(height=1100, xaxis={"visible": False, "range": [-5, H + 5]},
               yaxis={"title": "layer (bottom = embedding, top = logits)", "range": [-1, 2 * nL + 2],
                      "tickvals": [0] + [2 * l + 1 for l in range(0, nL, 2)] + [2 * nL + 1],
                      "ticktext": ["emb"] + [f"L{l}" for l in range(0, nL, 2)] + ["logits"]},
               legend={"orientation": "h"})
    return {"data": data, "layout": lay}


def _top(E: dict, k: int, min_layer: int) -> list:
    def ok(s):
        return s == "emb" or int(s[1:].split(".")[0]) >= min_layer
    items = [(s, r, v) for (s, r), v in E.items() if ok(s)]
    return sorted(items, key=lambda e: -abs(e[2]))[:k]


@tool("circuit_graph", "Circuits", "Circuit graph (compare versions)",
      "Draw the circuit (heads, MLPs, logits and the connections between them) for a clean/corrupt prompt pair, "
      "for each model version, plus a difference graph: which connections got stronger, weaker, new or lost.",
      GraphIn, long=True, kinds=KINDS)
def circuit_graph(inp: GraphIn, ctx):
    SESSION.require()
    if PA.is_picture_model():
        return CP.circuit_graph(inp, ctx)
    flags = [(p, p.requires_grad) for p in SESSION.model.parameters()]
    ctx.cleanup.append(lambda: [p.requires_grad_(on) for p, on in flags])
    for p, _ in flags:
        p.requires_grad_(False)
    notes: list[str] = []
    t, f = C._targets(inp.target, inp.foil, notes)
    cid = torch.tensor([C._ids(inp.clean)], device=SESSION.device)
    kid = torch.tensor([C._ids(inp.corrupt)], device=SESSION.device)
    if cid.shape != kid.shape:
        raise ValueError(f"clean and corrupt must have the same number of tokens ({cid.shape[1]} vs {kid.shape[1]}); "
                         "change a word so both tokenise to the same length")
    conds = [c.strip() for c in inp.conditions.splitlines() if c.strip()] or ["base"]
    res, ver_stats, ver_rows = {}, {}, []
    for c in ctx.progress(conds, desc="conditions"):
        with condition(c):
            E, m, D = _edges(cid, kid, t, f)
            res[c] = (E, m)
            if inp.verify > 0:
                v = _verify(cid, t, f, _top(E, inp.verify, inp.min_layer), D, m["m_clean"])
                ver_stats[c] = v
                ver_rows += [[cond_label(c), "circuit", _node(s), _node(r), round(e, 4), round(tr, 4)]
                             for s, r, e, tr in v["rows"]]
            del D
    ref = conds[0]
    E0, m0 = res[ref]
    top0 = _top(E0, inp.top_k, inp.min_layer)
    wmax = max(abs(e[2]) for c in conds for e in _top(res[c][0], inp.top_k, inp.min_layer)) or 1
    plots, rows, stats = [], [], {}
    for c in conds:
        E, m = res[c]
        top = _top(E, inp.top_k, inp.min_layer)
        plots.append(_draw([(s, r, v, "same") for s, r, v in top],
                           f"{cond_label(c)}: top {len(top)} connections  "
                           f"(M clean {m['m_clean']:.2f}, corrupt {m['m_corrupt']:.2f})", width_max=wmax))
    lines = [f"metric M = {C._metric_desc(t, f)} at the last token; clean {inp.clean!r} vs corrupt {inp.corrupt!r}.",
             f"Reference '{ref}': M clean {m0['m_clean']:.2f}, corrupt {m0['m_corrupt']:.2f}; its circuit = top {len(top0)} "
             f"connections ({sum(abs(v) for *_, v in top0):.2f} total importance)."] + notes
    ref_keys = {(s, r) for s, r, _ in top0}
    ref_sum = sum(v for *_, v in top0)
    for c in conds[1:]:
        E, m = res[c]
        topc = _top(E, inp.top_k, inp.min_layer)
        keys_c = {(s, r) for s, r, _ in topc}
        retention = sum(E[k] for k in ref_keys) / ref_sum if ref_sum else float("nan")
        tot_c = sum(abs(v) for *_, v in topc) or 1
        new = [(s, r, v) for s, r, v in topc if (s, r) not in ref_keys]
        new_share = sum(abs(v) for *_, v in new) / tot_c
        a = torch.tensor([E0[k] for k in E0])
        b = torch.tensor([E[k] for k in E0])
        corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
        diff_edges = []
        for k in ref_keys | keys_c:
            v0, v1 = E0[k], E[k]
            if k not in keys_c:
                cls = "lost"
            elif k not in ref_keys:
                cls = "new"
            elif v0 * v1 < 0:
                cls = "flipped"
            elif abs(v1) >= STRONGER * abs(v0):
                cls = "stronger"
            elif abs(v1) <= WEAKER * abs(v0):
                cls = "weaker"
            else:
                cls = "same"
            diff_edges.append((k[0], k[1], v1 if cls != "lost" else v0, cls))
            if cls != "same":
                rows.append([cond_label(c), _node(k[0]), _node(k[1]), round(v0, 4), round(v1, 4), round(v1 - v0, 4), cls])
        counts = {k: sum(1 for e in diff_edges if e[3] == k) for k in COLORS}
        plots.append(_draw(diff_edges, f"{cond_label(c)} vs {ref}: green stronger, red weaker, orange flipped, "
                                       f"purple new, grey dotted lost", color_of=True, width_max=wmax))
        stats[c] = {"m_clean": m["m_clean"], "m_corrupt": m["m_corrupt"], "retention": retention,
                    "new_share": new_share, "corr_all_edges": corr, "counts": counts}
        lines.append(f"'{c}': M clean {m['m_clean']:.2f}, corrupt {m['m_corrupt']:.2f}. Reference circuit retained "
                     f"{retention:.0%} (sign-aware; 100% = as strong, >100% strengthened). New connections carry "
                     f"{new_share:.0%} of this version's top-{inp.top_k}. Correlation over all {len(E0)} edges {corr:.3f}. "
                     f"Edges: {counts['stronger']} stronger, {counts['weaker']} weaker, {counts['flipped']} flipped, "
                     f"{counts['new']} new, {counts['lost']} lost, {counts['same']} about the same.")
    # node-level: total importance flowing out of each sender
    node_rows = [[s] + [round(sum(res[c][0][k] for k in res[c][0] if k[0] == s), 4) for c in conds]
                 for s in sorted({s for (s, _) in E0}, key=lambda s: -sum(abs(E0[k]) for k in E0 if k[0] == s))[:20]]
    rows.sort(key=lambda r: -abs(r[5]))
    for c in conds:
        m = res[c][1]
        if abs(m["m_clean"] - m["m_corrupt"]) < 1.0:
            lines.append(f"WARNING '{c}': clean and corrupt give almost the same M ({m['m_clean']:.2f} vs "
                         f"{m['m_corrupt']:.2f}) - this version no longer distinguishes the prompts (e.g. a steering edit "
                         "saturates the answer), so its clean-vs-corrupt circuit is near-empty by construction and "
                         "'retained' is not meaningful. Use the change-trace graph below instead.")
    if inp.trace_change:
        for c in conds[1:]:
            Ec, m_ref, m_c, Dc = _change_edges(cid, ref, c, t, f)
            topc = _top(Ec, inp.top_k, inp.min_layer)
            if inp.verify > 0:
                with condition(c):
                    v = _verify(cid, t, f, _top(Ec, inp.verify, inp.min_layer), Dc, m_c)
                ver_stats[f"change:{c}"] = v
                ver_rows += [[cond_label(c), "change trace", _node(s), _node(r), round(e, 4), round(tr, 4)]
                             for s, r, e, tr in v["rows"]]
                lines.append(_verify_line(f"change trace '{c}'", v))
                stats[c]["verify_change"] = {k: v[k] for k in VERIFY_KEYS}
            del Dc
            tot = sum(v for *_, v in topc)
            plots.append(_draw([(s, r, v, "same") for s, r, v in topc],
                               f"where '{cond_label(c)}' differs from '{ref}' on the clean prompt "
                               f"(M {m_ref:.2f} -> {m_c:.2f}); blue = carries the change"))
            by_layer, direct_layer = {}, {}
            for (s_, r_), v in Ec.items():
                if s_ != "emb":
                    L = int(s_[1:].split(".")[0])
                    by_layer[L] = by_layer.get(L, 0.0) + v
                    if r_ == "logits":
                        direct_layer[L] = direct_layer.get(L, 0.0) + v
            stats.setdefault(c, {})["change_by_sender_layer"] = by_layer
            stats[c]["change_direct_by_layer"] = direct_layer
            stats[c]["change_top_edges"] = [[s_, r_, v] for s_, r_, v in topc[:15]]
            direct = sum(v for (s_, r_), v in Ec.items() if r_ == "logits")
            stats[c]["change_direct_to_logits"] = direct
            lines.append(f"Change trace '{c}' vs '{ref}' on the clean prompt: M {m_ref:.2f} -> {m_c:.2f} (real change "
                         f"{m_c - m_ref:+.2f}; first-order sum of the connections INTO logits {direct:+.2f} - these "
                         "decompose the change; edges between layers re-count upstream changes, so summing ALL edges "
                         "is not meaningful); top connections carrying it: "
                         + ", ".join(f"{_node(s_)}->{_node(r_)} {v:+.2f}" for s_, r_, v in topc[:6]))
        plots.append(P.lines({c: [stats[c]["change_direct_by_layer"].get(L, 0.0) for L in range(SESSION.n_layers)]
                              for c in conds[1:]}, list(range(SESSION.n_layers)),
                             "where the change in M is written: direct effect on the logits per layer "
                             "(sums to about the real change)", "layer", "share of the change in M"))
        plots.append(P.lines({c: [stats[c]["change_by_sender_layer"].get(L, 0.0) for L in range(SESSION.n_layers)]
                              for c in conds[1:]}, list(range(SESSION.n_layers)),
                             "change routed through each layer: all connections out of that layer (includes "
                             "connections between layers, so it re-counts upstream changes; a fingerprint, not a sum)",
                             "layer", "importance"))
    for c in conds:
        if c in ver_stats:
            lines.append(_verify_line(f"circuit '{c}'", ver_stats[c]))
            stats.setdefault(c, {})["verify"] = {k: ver_stats[c][k] for k in VERIFY_KEYS}
    if ver_stats:
        ests = [r[4] for r in ver_rows]
        trs = [r[5] for r in ver_rows]
        plots.append({"data": [{"type": "scatter", "mode": "markers", "x": ests, "y": trs,
                                "text": [f"{r[0]} {r[1]}: {r[2]}->{r[3]}" for r in ver_rows], "hoverinfo": "text+x+y",
                                "marker": {"size": 7, "opacity": 0.7}},
                               {"type": "scatter", "mode": "lines", "x": [min(ests + trs), max(ests + trs)],
                                "y": [min(ests + trs), max(ests + trs)], "name": "estimate = true",
                                "line": {"dash": "dot", "color": "#888"}}],
                      "layout": P._lay("verification: estimated vs TRUE importance of the top connections "
                                       "(on the dotted line = the estimate was right)", "first-order estimate",
                                       "true (patched)")})
    lines.append("Estimates are first-order (gradient x difference)" + (
        "; the VERIFIED lines patch the top connections for real - trust edges only where those agree."
        if ver_stats else "; set verify > 0 to patch the top connections for real."))
    out_tables = []
    if ver_rows:
        out_tables.append(P.table(["version", "graph", "from", "to", "estimated importance", "TRUE importance (patched)"],
                                  ver_rows))
    return {"text": "\n".join(lines), "plots": plots, "tables": out_tables,
            "table": P.table(["version", "from", "to", "reference importance", "this version", "change", "class"], rows[:60]),
            "table2": P.table(["sender (top 20 by reference)"] + [f"total out: {c}" for c in conds], node_rows),
            "data": {"stats": stats, "reference": ref,
                     "top_edges": {c: [[s, r, v] for s, r, v in _top(res[c][0], inp.top_k, inp.min_layer)] for c in conds}}}
