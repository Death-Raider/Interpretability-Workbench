"""Hook-based LoRA: low-rank adapters attached to Linear modules with forward hooks.

Nothing in the model is replaced, so module paths, the intervention stack and every
other tool keep working, and detaching restores the model exactly.

    y = W x  +  (alpha / r) * B(A(x))         A: (r, in)  B: (out, r), B starts at 0

A LoRA artifact (type "lora") is a safetensors file {"<module path>.A", "<module path>.B"} + meta.
`ACTIVE` holds adapters currently applied to the live model (so every tool sees them).
"""
from __future__ import annotations

import math

import torch
from safetensors.torch import load_file, save_file

from . import db
from .session import SESSION

TARGETS = {"q": ("q_proj", "c_attn", "query_key_value"), "k": ("k_proj",), "v": ("v_proj",),
           "o": ("o_proj", "c_proj", "dense", "out_proj"), "gate": ("gate_proj", "w1"),
           "up": ("up_proj", "c_fc", "dense_h_to_4h", "fc1", "w3"), "down": ("down_proj", "dense_4h_to_h", "fc2", "w2")}


def target_modules(layers: list[int], kinds: list[str]) -> dict[str, torch.nn.Linear]:
    """'model.layers.3.self_attn.q_proj' -> Linear, for the chosen layers and kinds."""
    out = {}
    pre = SESSION._paths[0]
    for L in layers:
        for name, m in SESSION.layers[L].named_modules():
            if isinstance(m, torch.nn.Linear) and any(name.split(".")[-1] in TARGETS[k] for k in kinds):
                out[f"{pre}.{L}.{name}"] = m
    return out


class LoRA:
    def __init__(self, modules: dict[str, torch.nn.Linear], r: int = 8, alpha: float = 16.0,
                 A: dict | None = None, B: dict | None = None, device=None, seed: int = 0):
        self.r, self.alpha, self.scale = r, alpha, alpha / r
        self.modules = modules
        self.A, self.B = {}, {}
        dev = device or SESSION.device
        g = torch.Generator().manual_seed(seed)
        for k, m in modules.items():
            a = A[k] if A else torch.randn(r, m.in_features, generator=g) / math.sqrt(m.in_features)
            b = B[k] if B else torch.zeros(m.out_features, r)
            self.A[k] = a.float().to(dev).requires_grad_(A is None)
            self.B[k] = b.float().to(dev).requires_grad_(B is None)
        self.enabled = True
        self.off_layers: set[int] = set()          # decoder layers whose adapters are skipped (LoRA-by-layer scans)
        self._handles = []

    def parameters(self):
        return list(self.A.values()) + list(self.B.values())

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _hook(self, k):
        layer = int(k[len(SESSION._paths[0]) + 1:].split(".")[0])

        def hook(mod, inp, out):
            if not self.enabled or layer in self.off_layers:
                return None
            x = inp[0]
            d = (x.float() @ self.A[k].T) @ self.B[k].T * self.scale
            return out + d.to(out.dtype)
        return hook

    def attach(self):
        self.detach()
        self._handles = [m.register_forward_hook(self._hook(k)) for k, m in self.modules.items()]
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def delta_w(self) -> dict[str, torch.Tensor]:
        """Merged weight change per module: scale * B @ A  (out, in)."""
        return {k: (self.B[k] @ self.A[k]).detach().float().cpu() * self.scale for k in self.modules}

    # ---------- io ----------
    def save(self, name: str, meta: dict) -> int:
        meta = dict(meta, r=self.r, alpha=self.alpha, modules=list(self.modules), n_params=self.n_params())
        aid = db.add_artifact(name, "lora", SESSION.source, meta, "")
        path = db.artifact_dir("lora") / f"{aid}.safetensors"
        t = {f"{k}.A": self.A[k].detach().cpu().contiguous() for k in self.modules}
        t |= {f"{k}.B": self.B[k].detach().cpu().contiguous() for k in self.modules}
        save_file(t, str(path))
        db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
        return aid

    @classmethod
    def load(cls, aid: int) -> "LoRA":
        a = db.get_artifact(aid, "lora")
        t = load_file(a["path"])
        named = dict(SESSION.model.named_modules())
        mods = {k: named[k] for k in a["meta"]["modules"]}
        return cls(mods, a["meta"]["r"], a["meta"]["alpha"],
                   {k: t[f"{k}.A"] for k in mods}, {k: t[f"{k}.B"] for k in mods})


ACTIVE: dict[int, LoRA] = {}     # artifact id -> attached adapter on the live model


on_change = None      # called after an adapter is applied or removed (core/persist.py)


def apply(aid: int):
    if aid not in ACTIVE:
        ACTIVE[aid] = LoRA.load(aid).attach()
        if on_change:
            on_change()
    return ACTIVE[aid]


def remove(aid: int | None = None):
    for k in ([aid] if aid is not None else list(ACTIVE)):
        if k in ACTIVE:
            ACTIVE.pop(k).detach()
            if on_change:
                on_change()


def wdir_from_lora(lora: LoRA) -> dict[int, dict[str, torch.Tensor]]:
    """Merged LoRA delta as a per-layer weight direction (keys relative to the layer, like weights.py)."""
    pre = SESSION._paths[0] + "."
    out: dict[int, dict] = {}
    for k, d in lora.delta_w().items():
        L, rel = k[len(pre):].split(".", 1)
        out.setdefault(int(L), {})[rel + ".weight"] = d
    return out
