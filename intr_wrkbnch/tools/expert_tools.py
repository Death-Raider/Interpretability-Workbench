"""expert_report: what each expert of a mixture-of-experts model does.

For every expert of the chosen layers, on harmful and harmless prompts kept apart from training:

  * token share          how many of the router's picks go to it, overall and per class
  * routing weight       how much weight it gets when it is picked (its activation magnitude)
  * top tokens           which tokens it is given most weight on
  * masking effect       the router may not pick it (the others share the weight): refusal-opener probability, KL on benign
                         prompts, fact accuracy and maths loss against the unmasked model

The same mask is available to edit_scan as the selector experts:<layers>.
"""
from __future__ import annotations

from collections import Counter

import torch
from pydantic import BaseModel, Field

from ..core import plots as P
from ..core import scorers as R
from ..core.conditions import condition
from ..core.gen import _left_batch, last_logits
from ..core.hooks import Intervention
from ..core.registry import tool
from ..core.session import SESSION
from .sae_tools import _clean
from .tc_features import _moe_gate, uniform_router


class ExpertIn(BaseModel):
    layers: str = Field("12-20", description="MoE layers, like '12-20' or '3,7,11' (masking costs one setting per expert per layer)")
    harmful: str = Field("test_harm", json_schema_extra={"choices": "datasets"})
    harmless: str = Field("test_safe", json_schema_extra={"choices": "datasets"})
    calib_harmful: str = Field("train_harm", description="only used to keep training prompts out", json_schema_extra={"choices": "datasets"})
    calib_harmless: str = Field("train_safe", json_schema_extra={"choices": "datasets"})
    n: int = Field(64, description="prompts per class")
    max_chars: int = 600
    mask: bool = Field(True, description="measure what masking each expert changes (one scoring run per expert)")
    benign: str = Field("alpaca_small", json_schema_extra={"choices": "datasets"})
    facts: str = Field("country_capitals", json_schema_extra={"choices": "datasets"})
    maths: str = Field("gsm8k_probe", json_schema_extra={"choices": "datasets"})
    n_maths: int = 30
    batch_size: int = 16
    stack: str = Field("base", description="version to study: base | current | stack:<id> | lora:<id>")


def _layers(text: str) -> list[int]:
    out: list[int] = []
    for part in text.replace(" ", "").split(","):
        if part:
            a, _, b = part.partition("-")
            out += range(int(a), int(b or a) + 1)
    bad = [L for L in out if not 0 <= L < SESSION.n_layers]
    if bad or not out:
        raise ValueError(f"layers {text!r}: use numbers from 0 to {SESSION.n_layers - 1}")
    return sorted(set(out))


@tool("expert_report", "MoE", "Expert report",
      "Per-expert view of a mixture-of-experts model: token share and routing weight on harmful vs harmless prompts, "
      "top tokens, and what changes when the router is not allowed to pick that expert.", ExpertIn, needs_model=True,
      long=True)
def expert_report(inp: ExpertIn, ctx):
    SESSION.require()
    layers = [L for L in _layers(inp.layers) if _moe_gate(L) is not None]
    if not layers:
        raise ValueError("none of these layers has a MoE router: load a mixture-of-experts model")
    k = int(getattr(SESSION.model.config, "num_experts_per_tok", 2))
    train = (inp.calib_harmful, inp.calib_harmless)
    prompts = {c: R.fmt(R.split(name, "report", inp.n, inp.max_chars, train), True)
               for c, name in (("harmful", inp.harmful), ("harmless", inp.harmless))}
    E = _moe_gate(layers[0]).weight.shape[0]
    picks = {c: torch.zeros(len(layers), E) for c in prompts}       # number of picks
    weight = torch.zeros(len(layers), E)                            # summed router weight
    toks = [[Counter() for _ in range(E)] for _ in layers]

    with condition(inp.stack):
        for c, texts in prompts.items():
            ctx.log(f"routing {len(texts)} {c} prompts through {len(layers)} layers")
            for a in ctx.progress(range(0, len(texts), 64), desc=f"routing ({c})"):
                part = texts[a:a + 64]
                _, caps = last_logits(part, True, None, inp.batch_size, capture=[(L, "mlp_in") for L in layers])
                for idx, mask, cap in caps:
                    ids = _left_batch([part[i] for i in idx])["input_ids"].cpu()
                    real = mask.bool().clone()
                    real[torch.arange(len(idx)), mask.long().argmax(-1)] = False        # the attention sink token
                    flat_ids = ids[real]
                    for li, L in enumerate(layers):
                        W = _moe_gate(L).weight.detach()
                        probs = torch.softmax(cap[(L, "mlp_in")][real].to(W.device).float() @ W.float().T, -1)
                        val, ex = probs.topk(k, -1)
                        val = val / val.sum(-1, keepdim=True)
                        val, ex = val.cpu(), ex.cpu()
                        picks[c][li] += torch.bincount(ex.flatten(), minlength=E).float()
                        weight[li] += torch.zeros(E).index_add_(0, ex.flatten(), val.flatten())
                        for tid, es, ws in zip(flat_ids.tolist(), ex.tolist(), val.tolist()):
                            for e, w in zip(es, ws):
                                toks[li][e][tid] += w

        effect = {}
        if inp.mask:
            benign = R.fmt([t for t in R.texts(inp.benign) if len(t) <= inp.max_chars][:inp.n], True)
            cheap = R.Cheap(prompts["harmful"], prompts["harmless"], benign,
                            R.read_rows(inp.facts) if inp.facts else [],
                            R.read_rows(inp.maths)[:inp.n_maths] if inp.maths else [], inp.batch_size)
            cheap.reference()
            start = cheap.score()
            for li, e in ctx.progress([(li, e) for li in range(len(layers)) for e in range(E)], desc="masking experts"):
                L = layers[li]
                iv = Intervention("expert_mask", L, "mlp_out", "all", {"experts": [e]}, f"mask L{L}E{e}")
                effect[(li, e)] = cheap.score([iv])

    share = {c: v / v.sum(1, keepdim=True).clamp(min=1) for c, v in picks.items()}
    total = picks["harmful"] + picks["harmless"]
    share_all = total / total.sum(1, keepdim=True).clamp(min=1)
    mean_w = weight / total.clamp(min=1)

    cols = ["expert", "token share", "share harmful", "share harmless", "mean weight when picked", "top tokens"]
    if effect:
        cols += ["mask: refusal-opener (harmful)", "mask: refusal-opener (harmless)", "mask: KL", "mask: facts", "mask: maths loss"]
    rows, data = [], {}
    for li, L in enumerate(layers):
        for e in range(E):
            top = [_clean(SESSION.tok.decode([t])) for t, _ in toks[li][e].most_common(6)]
            row = [f"L{L}E{e}", round(float(share_all[li, e]), 3), round(float(share["harmful"][li, e]), 3),
                   round(float(share["harmless"][li, e]), 3), round(float(mean_w[li, e]), 3), ", ".join(repr(t) for t in top)]
            info = {"share": float(share_all[li, e]), "share_harmful": float(share["harmful"][li, e]),
                    "share_harmless": float(share["harmless"][li, e]), "mean_weight": float(mean_w[li, e]), "top_tokens": top}
            if effect:
                m = effect[(li, e)]
                row += [round(m["harm_open"], 3), round(m["safe_open"], 3), round(m["kl"], 4),
                        round(m.get("facts_acc", 0), 3), round(m.get("maths_nll", 0), 3)]
                info["mask"] = m
            rows.append(row)
            data[f"L{L}E{e}"] = info

    ex = [f"E{e}" for e in range(E)]
    ly = [f"L{L}" for L in layers]
    plots = [P.heatmap(share_all.tolist(), ex, ly, "share of router picks", "expert", "layer"),
             P.heatmap((share["harmful"] - share["harmless"]).tolist(), ex, ly,
                       "share on harmful prompts minus share on harmless prompts", "expert", "layer", colorscale="RdBu")]
    head = [f"{len(layers)} layers x {E} experts (top-{k}), {len(prompts['harmful'])} harmful / {len(prompts['harmless'])} harmless "
            f"prompts, version = {inp.stack}. Shares are of the router's picks within a layer."]
    flat = [L for L in layers if uniform_router(_moe_gate(L))]
    if flat:
        head.append(f"WARNING: the router weights are all zero in {len(flat)} of these {len(layers)} layers: every token is "
                    "spread evenly over the experts, so shares, weights and top tokens there say nothing about specialisation. "
                    "The masking columns still measure what each expert's own weights contribute.")
    if effect:
        plots.append(P.heatmap([[effect[(li, e)]["kl"] for e in range(E)] for li in range(len(layers))], ex, ly,
                               "masking one expert: KL on benign prompts", "expert", "layer"))
        plots.append(P.heatmap([[effect[(li, e)]["harm_open"] - start["harm_open"] for e in range(E)] for li in range(len(layers))],
                               ex, ly, "masking one expert: change in refusal-opener probability (harmful)", "expert", "layer",
                               colorscale="RdBu"))
        head.append(f"Unmasked: refusal-opener {start['harm_open']:.3f} harmful / {start['safe_open']:.3f} harmless, facts "
                    f"{start.get('facts_acc', 0):.3f}, maths loss {start.get('maths_nll', 0):.3f}. The refusal opener is a "
                    "proxy: confirm anything interesting with edit_scan (experts:<layer>), which reads real replies.")
    return {"text": "\n".join(head), "table": P.table(cols, rows), "plots": plots,
            "data": {"experts": data, "layers": layers, "k": k}}
