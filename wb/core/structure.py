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

KIND = {"norm": ("norm",), "attn": ("attn", "attention"), "mlp": ("mlp", "feed_forward", "ffn"),
        "proj": ("proj", "fc", "dense", "linear"), "act": ("act",), "rotary": ("rotary", "rope")}


def _kind(name: str, mod: torch.nn.Module) -> str:
    n = f"{name.rsplit('.', 1)[-1]} {type(mod).__name__}".lower()
    for k, keys in KIND.items():
        if any(s in n for s in keys):
            return k
    return "other"


def _node(name: str, mod: torch.nn.Module) -> dict:
    return {"name": name, "type": type(mod).__name__, "kind": _kind(name, mod),
            "params": {k: list(p.shape) for k, p in mod.named_parameters(recurse=False)}}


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
