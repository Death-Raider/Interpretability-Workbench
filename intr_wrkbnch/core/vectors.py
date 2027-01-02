"""Direction vectors: save/load as artifacts (type 'vector') and resolve a
direction from any source the UI offers.

Direction spec strings (used by every tool that takes a direction):
  vector:<artifact id>            a saved vector
  sae:<artifact id>:<feature>     SAE decoder row, in model space
  random[:seed]                   random unit vector
  dim:<i>                         one-hot on residual dimension i
  paste                           use the pasted numbers (comma/space separated)
"""
from __future__ import annotations

import re

import torch
from safetensors.torch import load_file, save_file

from . import db
from .session import SESSION


def save_vector(name: str, vec: torch.Tensor, meta: dict | None = None) -> int:
    meta = dict(meta or {})
    vec = vec.detach().float().cpu().flatten()
    meta.update({"d": int(vec.numel()), "norm": float(vec.norm())})
    aid = db.add_artifact(name, "vector", SESSION.source, meta, "")
    path = db.artifact_dir("vector") / f"{aid}.safetensors"
    save_file({"vector": vec.contiguous()}, str(path))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    return aid


def load_vector(aid: int) -> torch.Tensor:
    return load_file(db.get_artifact(aid, "vector")["path"])["vector"]


def parse_numbers(text: str) -> torch.Tensor:
    nums = [float(x) for x in re.split(r"[,\s\[\]]+", text.strip()) if x]
    return torch.tensor(nums)


def resolve_direction(spec: str, pasted: str = "", width: int | None = None) -> torch.Tensor:
    """Returns a float32 CPU tensor of shape (d_model,), or (width,): the layers of an image UNet differ."""
    spec = (spec or "").strip()
    d = width or SESSION.d_model
    if spec.startswith("vector:"):
        v = load_vector(int(spec.split(":")[1]))
    elif spec.startswith("sae:"):
        from .sae import load_artifact
        _, aid, f = spec.split(":")
        v = load_artifact(int(aid)).decoder_dir(int(f), model_space=True).cpu()
    elif spec.startswith("cc:"):
        from .coders import load_crosscoder
        parts = spec.split(":")                       # cc:<id>:<feature>[:<source index>]
        cc = load_crosscoder(int(parts[1]), "cpu")
        v = cc.decoder_dir(int(parts[2]), int(parts[3]) if len(parts) > 3 else 0).cpu()
    elif spec.startswith("random"):
        seed = int(spec.split(":")[1]) if ":" in spec else 0
        v = torch.randn(d, generator=torch.Generator().manual_seed(seed))
        v = v / v.norm()
    elif spec.startswith("dim:"):
        v = torch.zeros(d)
        v[int(spec.split(":")[1])] = 1.0
    elif spec == "paste":
        v = parse_numbers(pasted)
    else:
        raise ValueError(f"bad direction spec {spec!r} (vector:<id> | sae:<id>:<f> | cc:<id>:<f>[:<source>] | random[:seed] | dim:<i> | paste)")
    v = v.float().flatten()
    if v.numel() != d:
        raise ValueError(f"direction has {v.numel()} dims, " + (f"model has {d}" if width is None or not SESSION.has_units else
                         f"the layer is {d} wide: a direction only fits layers of the width it was made at"))
    return v
