"""One expert of a mixture-of-experts layer, taken apart: its hidden ("neuron") activations a = act(gate x) * up x and what
it writes back, down a. Used by the `expert_scale` Stack item (core/hooks.py) and the expert Output view (server.py).

Layouts: one module with stacked weights (gate_up_proj + down_proj, or gate/up/down (w1/w3/w2) with the expert first;
gpt-oss's interleaved, transposed one), or a ModuleList of expert MLPs with gate, up and down modules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch.nn.functional import linear
from transformers.activations import ACT2FN

from .session import SESSION
from .structure import moe_info

_NAMES = (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2"))


@dataclass
class Expert:
    n: int                      # hidden units
    n_experts: int
    hidden: Callable            # x (N, d) -> a (N, n), float32
    write: Callable             # a (N, n) -> down a (N, d), float32, without a bias


def experts_of(layer: int):
    """(experts module, moe_info) of this layer's mixture-of-experts block."""
    if not 0 <= layer < SESSION.n_layers:
        raise ValueError(f"layer {layer} out of range (0-{SESSION.n_layers - 1})")
    for _, mod in SESSION.layers[layer].named_children():
        mi = moe_info(mod)
        if mi:
            return getattr(mod, mi["experts"]), mi
    raise ValueError(f"layer {layer} is not a mixture-of-experts layer")


def expert_unit(layer: int, expert: int) -> Expert:
    ex, mi = experts_of(layer)
    E = mi["num_experts"]
    if not 0 <= expert < E:
        raise ValueError(f"expert {expert} out of range (layer {layer} has experts 0-{E - 1})")
    act = getattr(ex, "act_fn", None) or ACT2FN[getattr(SESSION.cfg, "hidden_act", "silu")]
    bad = ValueError(f"unsupported expert layout in layer {layer} ({type(ex).__name__}): the experts' gate, up and down "
                     "projections were not found, so their neurons cannot be read or edited")

    if isinstance(ex, torch.nn.ModuleList):
        e = ex[expert]
        names = next((t for t in _NAMES if all(getattr(e, k, None) is not None for k in t)), None)
        if names is None:
            raise bad
        gate, up, down = (getattr(e, k) for k in names)
        e_act = getattr(e, "act_fn", None) or act
        n = getattr(up, "out_features", None)
        if n is None:
            raise bad
        run = lambda m, x: m(x.to(m.weight.dtype) if m.weight.is_floating_point() else x).float()

        def write(a):                                   # calling the module keeps any weight edit on it
            y = run(down, a)
            bias = getattr(down, "bias", None)
            return y if bias is None else y - bias.float()
        return Expert(n, E, lambda x: e_act(run(gate, x)) * run(up, x), write)

    p = dict(ex.named_parameters(recurse=False))
    w = lambda name: p[name][expert].float()
    if any(v.dim() < 2 or v.shape[0] != E for v in p.values()):
        raise bad
    if set(p) == {"gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias"} and hasattr(ex, "_apply_gate"):
        # gpt-oss: gate_up (E, H, 2I) interleaved, down (E, I, H), clamped gate
        _, H, I2 = p["gate_up_proj"].shape
        if p["down_proj"].shape[1:] != (I2 // 2, H):
            raise bad
        return Expert(I2 // 2, E, lambda x: ex._apply_gate(x.float() @ w("gate_up_proj") + w("gate_up_proj_bias")),
                      lambda a: a @ w("down_proj"))
    if set(p) == {"gate_up_proj", "down_proj"}:          # (E, 2I, H) gate rows then up rows, (E, H, I)
        _, H, n = p["down_proj"].shape
        if p["gate_up_proj"].shape[1:] != (2 * n, H):
            raise bad

        def hidden(x):
            g, u = linear(x.float(), w("gate_up_proj")).chunk(2, dim=-1)
            return act(g) * u
        return Expert(n, E, hidden, lambda a: linear(a, w("down_proj")))
    names = next((t for t in _NAMES if set(p) == set(t)), None)
    if names is None or any(v.dim() != 3 for v in p.values()):
        raise bad
    gate, up, down = names
    _, H, n = p[down].shape
    if p[gate].shape[1:] != (n, H) or p[up].shape[1:] != (n, H):
        raise bad
    return Expert(n, E, lambda x: act(linear(x.float(), w(gate))) * linear(x.float(), w(up)), lambda a: linear(a, w(down)))


def check_dims(dims, n: int):
    bad = [d for d in (dims or []) if not 0 <= int(d) < n]
    if bad:
        raise ValueError(f"neuron(s) {bad[:10]} out of range (an expert here has neurons 0-{n - 1})")
