"""The loaded model's real architecture, for the 3D workspace.

Nothing here is assumed from the model family: module names, types, weight shapes and the ORDER in which modules run
come from the live model. Order is measured by running one short forward pass with hooks on layer 0 (declaration
order is not execution order: Qwen3 declares self_attn before input_layernorm). Every layer is assumed to have the
same structure as layer 0 only if its module names match; otherwise each layer is traced separately.
"""
from __future__ import annotations

import torch

from .session import SESSION

_CACHE: dict = {}

KIND = {"norm": ("norm",), "attn": ("attn", "attention"), "mlp": ("mlp", "feed_forward", "ffn", "moe"),
        "proj": ("proj", "fc", "dense", "linear"), "act": ("act",), "rotary": ("rotary", "rope")}


def _kind(name: str, mod: torch.nn.Module) -> str:
    n = f"{name.rsplit('.', 1)[-1]} {type(mod).__name__}".lower()
    for k, keys in KIND.items():
        if any(s in n for s in keys):
            return k
    return "other"


def moe_info(mod: torch.nn.Module, cfg=None) -> dict | None:
    """If `mod` is a mixture-of-experts block (a router/gate plus experts), describe it; else None.

    Router: a child named router/gate/gate_proj-less 'gate' that is a Linear or holds a (E, d) weight.
    Experts: a ModuleList of E expert MLPs, or one module whose params are stacked with E as the first dim.
    Also covers a shared expert (Qwen/DeepSeek style) when present."""
    kids = dict(mod.named_children())
    router = next((n for n in ("router", "gate") if n in kids), None)
    exp = kids.get("experts")
    if router is None or exp is None:
        return None
    w = getattr(kids[router], "weight", None)
    if w is None or w.dim() != 2:
        return None
    E = w.shape[0]
    cfg = cfg or SESSION.model.config
    top_k = next((getattr(cfg, k) for k in ("num_experts_per_tok", "top_k", "moe_top_k") if getattr(cfg, k, None)), None)
    if isinstance(exp, torch.nn.ModuleList):
        fused, eparams = False, {k: list(p.shape) for k, p in exp[0].named_parameters()}
    else:
        fused = True
        eparams = {k: list(p.shape)[1:] for k, p in exp.named_parameters(recurse=False) if p.dim() == 3 and p.shape[0] == E}
        if not eparams:
            return None
    shared = next((n for n in kids if "shared" in n and n != router), None)
    return {"router": router, "experts": "experts", "num_experts": E, "top_k": top_k, "fused": fused,
            "expert_params": eparams, "shared": shared}


def moe_router(layer: int):
    """(router module, moe_info) of this layer's mixture-of-experts block, whatever the block and router are called
    (mlp.gate, block_sparse_moe.gate, mlp.router, ...); (None, None) for a dense layer."""
    for _, mod in SESSION.layers[layer].named_children():
        mi = moe_info(mod)
        if mi:
            return getattr(mod, mi["router"]), mi
    return None, None


def _node(name: str, mod: torch.nn.Module) -> dict:
    node = {"name": name, "type": type(mod).__name__, "kind": _kind(name, mod),
            "params": {k: list(p.shape) for k, p in mod.named_parameters(recurse=False)}}
    mi = moe_info(mod)
    if mi:
        node["kind"], node["moe"] = "mlp", mi
    return node


def _order(layer: torch.nn.Module) -> list[str]:
    """Names of the layer's submodules in the order their forward() starts (measured)."""
    seen, hooks = [], []
    for n, m in layer.named_modules():
        if n:
            hooks.append(m.register_forward_pre_hook(lambda _m, _a, n=n: seen.append(n) if n not in seen else None))
    try:
        with torch.no_grad():
            SESSION.model(**SESSION.encode("Hi"))
    finally:
        for h in hooks:
            h.remove()
    return seen


def _tree(layer: torch.nn.Module, order: list[str]) -> list[dict]:
    """Top-level children of a layer in execution order, each with its own children in execution order."""
    rank = {n: i for i, n in enumerate(order)}
    mods = dict(layer.named_modules())
    out = []
    for name, child in sorted(layer.named_children(), key=lambda c: rank.get(c[0], 1e9)):
        node = _node(name, child)
        subs = [n for n in mods if n.startswith(name + ".") and n.count(".") == 1]
        node["children"] = [_node(n, mods[n]) for n in sorted(subs, key=lambda n: rank.get(n, 1e9))]
        node["ran"] = name in rank            # False = declared but not called in this forward (e.g. a shared rotary)
        out.append(node)
    return out


def structure() -> dict:
    SESSION.require()
    key = (SESSION.source, id(SESSION.model))
    if key in _CACHE:
        return _CACHE[key]
    # Tracing runs the model. Hooks are global to the model, so without the lock this forward lands in the captures
    # of a tool running on another thread (and that tool's edit hooks see it).
    with SESSION.lock:
        return _trace()


def _trace() -> dict:
    key = (SESSION.source, id(SESSION.model))
    if key in _CACHE:                       # another thread traced it while this one waited for the lock
        return _CACHE[key]
    layers = SESSION.layers
    names0 = [n for n, _ in layers[0].named_modules()]
    order0 = _order(layers[0])
    per_layer = []
    for i, L in enumerate(layers):
        same = [n for n, _ in L.named_modules()] == names0
        per_layer.append({"index": i, "same_as_0": same,
                          "modules": _tree(L, order0 if same else _order(L))})
    info = SESSION.info()
    out = {"model": info,
           "embed": _node(SESSION._paths[2], SESSION.embed),
           "final_norm": _node(SESSION._paths[1], SESSION.final_norm),
           "unembed": _node("lm_head", SESSION.unembed),
           "tied_embeddings": SESSION.unembed.weight.data_ptr() == SESSION.embed.weight.data_ptr(),
           "residual_stream": {"d_model": SESSION.d_model, "note": "every layer reads from and adds to it"},
           "sites": {"resid_pre": "residual entering the layer", "resid_post": "residual after the layer",
                     "attn_out": "what attention adds", "mlp_out": "what the MLP adds", "mlp_in": "MLP's normalised input",
                     "attn_heads": "input of the attention output projection", "mlp_neurons": "MLP hidden neurons"},
           "head_dim": SESSION.head_dim, "layers": per_layer}
    _CACHE.clear()
    _CACHE[key] = out
    return out
