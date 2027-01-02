"""Weight-space helpers: per-layer parameter access, weight directions from many
sources, and safe in-place perturbation (always restored, even on cancel/error).

Weight-direction spec strings (one decoder layer at a time):
  random[:seed]          Gaussian per parameter (the perturbation notebook's method)
  model:<hf id|folder>   other checkpoint's layer weights minus the loaded model's
                         (same architecture; e.g. Qwen/Qwen3-0.6B-Base -> "what post-training changed")
  wdir:<artifact id>     a saved weight direction; layers not saved are rebuilt from its recipe (source + norm)
  grad:<probe dataset>   gradient of the probe-target NLL (direction that lowers target prob)

Normalisation (per parameter tensor, like the notebook):
  filter   unit-normalise then scale to that parameter's own norm   (alpha=1 ~ 100% of the weight)
  none     raw delta (for model:, alpha=1 = exactly the other checkpoint)
  unit     unit norm per parameter
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import db
from .session import SESSION, parse_hf_ref


def layer_prefix(layer: int) -> str:
    return f"{SESSION._paths[0]}.{layer}."


def layer_params(layer: int) -> dict[str, torch.nn.Parameter]:
    """Relative name ('self_attn.q_proj.weight') -> live parameter of decoder layer `layer`."""
    return dict(SESSION.layers[layer].named_parameters())


# ---------------- other checkpoints ----------------
def _ckpt_files(ref: str) -> list[Path]:
    p = Path(ref)
    if not p.exists():
        from huggingface_hub import snapshot_download
        from .hfcache import find_snapshot
        hit = find_snapshot(parse_hf_ref(ref))                      # already on disk -> no download
        p = hit[0] if hit else Path(snapshot_download(parse_hf_ref(ref), allow_patterns=["*.safetensors", "*.json"]))
    files = sorted(p.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors weights in {p}")
    return files


_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(.+)$")


def checkpoint_layer(ref: str, layer: int) -> dict[str, torch.Tensor]:
    """Read only one layer's tensors from another checkpoint (CPU, fp32). Keys relative to the layer."""
    out = {}
    for f in _ckpt_files(ref):
        with safe_open(str(f), framework="pt") as sf:
            for k in sf.keys():
                m = _LAYER_RE.search(k)
                if m and int(m.group(1)) == layer:
                    out[m.group(2)] = sf.get_tensor(k).float()
    if not out:
        raise KeyError(f"layer {layer} not found in {ref}")
    return out


def model_delta(ref: str, layer: int) -> dict[str, torch.Tensor]:
    other = checkpoint_layer(ref, layer)
    mine = layer_params(layer)
    missing = [k for k in mine if k not in other]
    if missing:
        raise ValueError(f"{ref} layer {layer} lacks {missing[:4]}: architectures differ")
    bad = [k for k in mine if other[k].shape != mine[k].shape]
    if bad:
        raise ValueError(f"shape mismatch for {bad[:4]}: architectures differ")
    return {k: other[k] - mine[k].detach().float().cpu() for k in mine}


# ---------------- saved weight directions ----------------
def save_wdir(name: str, dirs: dict[int, dict[str, torch.Tensor]], meta: dict) -> int:
    aid = db.add_artifact(name, "wdir", SESSION.source, dict(meta, layers=sorted(dirs)), "")
    path = db.artifact_dir("wdir") / f"{aid}.safetensors"
    flat = {f"L{l}.{k}": v.detach().float().cpu().contiguous() for l, d in dirs.items() for k, v in d.items()}
    save_file(flat, str(path))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    return aid


def load_wdir(aid: int, layer: int) -> dict[str, torch.Tensor]:
    """A saved weight direction at one layer. Layers that were not saved are rebuilt from the saved recipe
    (meta source + norm), so saving at one layer never limits which layers you can compare later."""
    a = db.get_artifact(aid, "wdir")
    t = load_file(a["path"])
    pre = f"L{layer}."
    out = {k[len(pre):]: v for k, v in t.items() if k.startswith(pre)}
    if out:
        return out
    src, how = a["meta"].get("source"), a["meta"].get("norm", "none")
    if not src or src.strip() == f"wdir:{aid}":
        raise KeyError(f"wdir:{aid} has no layer {layer} (saved layers {a['meta'].get('layers')}) and no recipe to rebuild it")
    return normalise(resolve_wdir(src, layer), layer, how)


# ---------------- gradient direction ----------------
def grad_direction(dataset: str, layer: int, limit: int = 32) -> dict[str, torch.Tensor]:
    """-dNLL/dW for probe targets: the direction that most increases target probability."""
    from . import datasets as D
    rows = D.rows(dataset, limit)
    params = layer_params(layer)
    for p in params.values():
        p.requires_grad_(True)
        p.grad = None
    try:
        with torch.enable_grad():
            for r in rows:
                if "input" not in r:
                    raise ValueError("grad: needs a probe dataset (input/target)")
                p_ids = SESSION.tok(r["input"])["input_ids"]
                t_ids = SESSION.tok(r["target"], add_special_tokens=False)["input_ids"]
                ids = torch.tensor([p_ids + t_ids], device=SESSION.device)
                logits = SESSION.model(input_ids=ids).logits[0, len(p_ids) - 1:-1].float()
                loss = torch.nn.functional.cross_entropy(logits, ids[0, len(p_ids):]) / len(rows)
                loss.backward()
        return {k: -p.grad.detach().float().cpu() for k, p in params.items()}
    finally:
        for p in SESSION.model.parameters():
            p.requires_grad_(False)
            p.grad = None


# ---------------- resolve + normalise ----------------
def resolve_wdir(spec: str, layer: int, seed_offset: int = 0) -> dict[str, torch.Tensor]:
    spec = spec.strip()
    if spec.startswith("random"):
        seed = (int(spec.split(":")[1]) if ":" in spec else 0) + seed_offset
        g = torch.Generator().manual_seed(seed * 1000 + layer)
        return {k: torch.randn(p.shape, generator=g) for k, p in layer_params(layer).items()}
    if spec.startswith("model:"):
        return model_delta(spec[6:], layer)
    if spec.startswith("wdir:"):
        return load_wdir(int(spec[5:]), layer)
    if spec.startswith("grad:"):
        return grad_direction(spec[5:], layer)
    if spec.startswith("lora:"):
        return lora_delta(int(spec[5:]), layer)
    raise ValueError(f"bad weight direction {spec!r} (random[:seed] | model:<hf id> | wdir:<id> | grad:<probe dataset> "
                     "| lora:<id>)")


_LORA_DELTA: dict[int, dict] = {}


def lora_delta(aid: int, layer: int) -> dict[str, torch.Tensor]:
    """A saved LoRA's merged weight change (B @ A * scale) at one layer, computed on the fly (same as the
    *_delta wdir that distil_stack saves). Layers the LoRA does not touch give an error."""
    from . import lora as LR
    if aid not in _LORA_DELTA:
        _LORA_DELTA.clear()
        _LORA_DELTA[aid] = {L: {k: v.detach().float().cpu() for k, v in d.items()}
                            for L, d in LR.wdir_from_lora(LR.LoRA.load(aid)).items()}
    d = _LORA_DELTA[aid]
    if layer not in d:
        raise KeyError(f"LoRA {aid} does not change layer {layer} (changes {sorted(d)})")
    return d[layer]


def normalise(d: dict[str, torch.Tensor], layer: int, how: str, params: dict | None = None) -> dict[str, torch.Tensor]:
    """params: the layer's weights when they are not its parameters (a compressed transformer)."""
    if how == "none":
        return d
    params = params or layer_params(layer)
    out = {}
    for k, v in d.items():
        v = v / v.norm().clamp(min=1e-12)
        out[k] = v * params[k].detach().float().norm().cpu() if how == "filter" else v
    return out


def orthogonalise(d2: dict, d1: dict) -> dict:
    """Per parameter, remove d1's component from d2 (keeps d2's norm per tensor)."""
    out = {}
    for k in d2:
        a, b = d1[k].flatten(), d2[k].flatten()
        r = b - (a @ b) / (a @ a).clamp(min=1e-12) * a
        out[k] = (r * (b.norm() / r.norm().clamp(min=1e-12))).view_as(d2[k])
    return out


def cosine(d1: dict, d2: dict) -> float:
    keys = [k for k in d1 if k in d2]
    a = torch.cat([d1[k].flatten().double() for k in keys])
    b = torch.cat([d2[k].flatten().double() for k in keys])
    return float(a @ b / (a.norm() * b.norm()).clamp(min=1e-12))


# ---------------- in-place perturbation, always restored ----------------
@contextmanager
def perturbed(layer: int):
    """Yields set(dirs_and_coefs): W = W0 + sum(c * d). Restores W0 on exit."""
    params = layer_params(layer)
    orig = {k: p.detach().clone() for k, p in params.items()}
    dev = {}

    def set_(terms: list[tuple[float, dict]]):
        with torch.no_grad():
            for k, p in params.items():
                w = orig[k].float()
                for c, d in terms:
                    if c:
                        if (k, id(d)) not in dev:
                            dev[(k, id(d))] = d[k].to(p.device, torch.float32)
                        w = w + c * dev[(k, id(d))]
                p.copy_(w.to(p.dtype))
    try:
        yield set_
    finally:
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(orig[k])
        dev.clear()


def describe_dirs(d: dict) -> dict:
    return {k: round(float(v.norm()), 4) for k, v in d.items()}


def wdir_meta(aid: int) -> dict:
    return json.loads(json.dumps(db.get_artifact(aid, "wdir")["meta"]))
