"""Conditions: run any analysis on a chosen version of the model, then restore.

A condition is a short spec string:
  base              no stack, every LoRA switched off
  current           whatever is live now (current stack + active LoRAs)
  stack:<id>        a saved stack, LoRAs off
  lora:<id>         one saved LoRA at strength 1, no stack
  stack:30+lora:31  combinations joined with '+'
  model:<hf id>     another checkpoint of the same architecture (e.g. model:Qwen/Qwen3-0.6B-Base): its weights are
                    copied into the live model for the duration and the originals copied back (exact, bf16 copies
                    kept on the CPU). Combine with stack:/lora: parts as usual.

Inside `condition(spec)` the global STACK and the LoRA set are swapped, so a tool run
with use_stack=True sees exactly that version. Everything is restored on exit (also on errors).
"""
from __future__ import annotations

from contextlib import contextmanager

from . import lora as LR
from .hooks import STACK


def parse(spec: str) -> dict:
    spec = (spec or "base").strip()
    out = {"current": False, "stacks": [], "loras": [], "model": None}
    if spec.lower() in ("", "base"):
        return out
    for part in spec.split("+"):
        part = part.strip()
        if part.lower().startswith("model:"):
            out["model"] = part[6:].strip()
            continue
        part = part.lower()
        if part == "current":
            out["current"] = True
        elif part.startswith("stack:"):
            out["stacks"].append(int(part[6:]))
        elif part.startswith("lora:"):
            out["loras"].append(int(part[5:]))
        elif part != "base":
            raise ValueError(f"bad condition part {part!r}: use base | current | stack:<id> | lora:<id> | model:<hf id>, "
                             "joined with '+'")
    return out


def label(spec: str) -> str:
    return (spec or "base").strip() or "base"


_CKPT: dict[str, dict] = {}       # ref -> {param name: CPU tensor in the live dtype}
_ORIG: dict[str, "torch.Tensor"] = {}   # param name -> CPU copy of the loaded model's own weights


def _other_weights(ref: str) -> dict:
    import torch
    from safetensors.torch import load_file
    from .session import SESSION
    from .weights import _ckpt_files
    if ref not in _CKPT:
        live = dict(SESSION.model.named_parameters())
        raw = {}
        for f in _ckpt_files(ref):
            raw.update(load_file(str(f)))
        out, missing = {}, []
        for n, p in live.items():
            t = raw.get(n)
            if t is None and n == "lm_head.weight":
                t = raw.get("model.embed_tokens.weight")
            if t is None or tuple(t.shape) != tuple(p.shape):
                missing.append(n)
                continue
            out[n] = t.to(p.dtype)
        if missing:
            raise ValueError(f"model:{ref} does not match the loaded model ({len(missing)} parameters missing or "
                             f"different shape, e.g. {missing[:3]})")
        _CKPT.clear()                 # keep at most one other checkpoint in RAM
        _CKPT[ref] = out
    return _CKPT[ref]


@contextmanager
def _swap_model(ref: str):
    import torch
    from .session import SESSION
    other = _other_weights(ref)
    live = dict(SESSION.model.named_parameters())
    if not _ORIG:
        for n, p in live.items():
            _ORIG[n] = p.detach().to("cpu", copy=True)
    try:
        with torch.no_grad():
            for n, t in other.items():
                live[n].copy_(t)
        yield
    finally:
        with torch.no_grad():
            for n, t in _ORIG.items():
                live[n].copy_(t)


def invalidate_original_copy():
    """Call if the loaded model's own weights change (new model loaded)."""
    _ORIG.clear()
    _CKPT.clear()


@contextmanager
def condition(spec: str):
    c = parse(spec)
    if c["model"]:
        rest = "+".join(p for p in (spec or "").split("+") if not p.strip().lower().startswith("model:")) or "base"
        with _swap_model(c["model"]), condition(rest):
            yield
        return
    if c["current"] and (c["stacks"] or c["loras"]):
        raise ValueError("'current' can't be combined with stack:/lora: parts")
    if c["current"]:
        yield
        return
    from ..tools.train import _load_stack_ivs
    old_stack = STACK.stack
    old_hidden = STACK.hidden_stack
    old_state = {k: (l.enabled, l.strength) for k, l in LR.ACTIVE.items()}
    attached = []
    try:
        ivs = []
        for sid in c["stacks"]:
            ivs += _load_stack_ivs(sid)
        if STACK.hidden_stack is None:
            STACK.hidden_stack = old_stack
        STACK.stack = ivs
        for l in LR.ACTIVE.values():
            l.enabled = False
        for lid in c["loras"]:
            if lid in LR.ACTIVE:
                LR.ACTIVE[lid].enabled, LR.ACTIVE[lid].strength = True, 1.0
            else:
                LR.apply(lid)
                attached.append(lid)
        yield
    finally:
        STACK.hidden_stack = old_hidden
        for lid in attached:
            LR.remove(lid)
        for k, l in LR.ACTIVE.items():
            l.enabled, l.strength = old_state.get(k, (True, 1.0))
        STACK.stack = old_stack
