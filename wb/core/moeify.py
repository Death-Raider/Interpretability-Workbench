"""Dense -> MoE conversion and expert surgery. Everything builds a NEW model and saves it as a normal HF
checkpoint under data/models/<name>; the loaded model is never modified.

Conversions (dense families):  qwen3 -> qwen3_moe,  llama / mistral -> mixtral.
  upcycle : every expert is a copy of the dense MLP, router weights are zero  -> output identical to the dense model.
  split   : the dense MLP's neurons are partitioned into E equal groups, one per expert (MoEfication). down_proj is
            scaled by top_k so that selecting k experts adds their k slices together; top_k == E is exactly the dense
            model, top_k < E drops the unselected slices (approximate until the router is tuned).
Expert surgery on an existing fused-expert MoE: add (copy of expert j, optional noise) / remove experts, with the
router rows and any per-expert buffers resized to match.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch

DENSE_TO_MOE = {"qwen3": "qwen3_moe", "llama": "mixtral", "mistral": "mixtral"}
EXPERT_COUNT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")
TOPK_KEYS = ("num_experts_per_tok",)


def _config_cls(model_type: str):
    from transformers import AutoConfig
    return AutoConfig.for_model(model_type).__class__


def _build(cfg, dtype):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    return m.eval()


def _moe_config(dense_cfg, E: int, k: int, inter: int):
    target = DENSE_TO_MOE.get(dense_cfg.model_type)
    if target is None:
        raise ValueError(f"dense->MoE conversion supports {sorted(DENSE_TO_MOE)}; this model is '{dense_cfg.model_type}'")
    cls = _config_cls(target)
    base = cls()
    d = {k_: v for k_, v in dense_cfg.to_dict().items() if (hasattr(base, k_) or k_ == "head_dim") and k_ not in ("model_type", "architectures")}
    d.update(num_experts_per_tok=k)
    if target == "qwen3_moe":
        d.update(num_experts=E, moe_intermediate_size=inter, norm_topk_prob=True,
                 decoder_sparse_step=1, mlp_only_layers=[], intermediate_size=dense_cfg.intermediate_size)
    else:  # mixtral: expert width = intermediate_size, always renormalises the top-k
        d.update(num_local_experts=E, intermediate_size=inter)
    return cls(**d)


def _groups(g: torch.Tensor, u: torch.Tensor, E: int, how: str, seed: int) -> list[torch.Tensor]:
    I = g.shape[0]
    if I % E:
        raise ValueError(f"intermediate size {I} is not divisible by {E} experts")
    if how == "contiguous":
        return [torch.arange(e * (I // E), (e + 1) * (I // E)) for e in range(E)]
    # balanced k-means over each neuron's (gate, up) input weights: neurons that read similar directions share an expert
    X = torch.cat([g, u], 1).float()
    X = X / (X.norm(dim=1, keepdim=True) + 1e-8)
    gen = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(I, generator=gen)[:E]].clone()
    cap = I // E
    for _ in range(12):
        D = torch.cdist(X, C)                                   # (I, E)
        order = (D.min(1).values - D.median(1).values).argsort()  # most confident neurons pick first
        left = [cap] * E
        assign = torch.empty(I, dtype=torch.long)
        for n in order.tolist():
            for e in D[n].argsort().tolist():
                if left[e]:
                    assign[n] = e; left[e] -= 1; break
        C = torch.stack([X[assign == e].mean(0) for e in range(E)])
    return [(assign == e).nonzero().squeeze(1) for e in range(E)]


@torch.no_grad()
def dense_to_moe(model, mode: str, E: int, k: int, grouping: str = "contiguous", noise: float = 0.0, seed: int = 0):
    """Returns a new CPU MoE model (same dtype as `model`) built from the dense `model`."""
    cfg = model.config
    inter = cfg.intermediate_size if mode == "upcycle" else cfg.intermediate_size // E
    if mode == "split" and cfg.intermediate_size % E:
        raise ValueError(f"intermediate size {cfg.intermediate_size} is not divisible by {E} experts")
    if not 1 <= k <= E:
        raise ValueError("top_k must be between 1 and the number of experts")
    new = _build(_moe_config(cfg, E, k, inter), next(model.parameters()).dtype)
    sd = {n: t.detach().cpu() for n, t in model.state_dict().items()}
    nsd = new.state_dict()
    gen = torch.Generator().manual_seed(seed)
    done = set()
    for n in nsd:
        if ".mlp." in n and (".experts." in n or n.endswith("mlp.gate.weight") or n.endswith("mlp.router.weight")):
            continue
        if n in sd:
            nsd[n] = sd[n].to(nsd[n].dtype); done.add(n)
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}.mlp."
        g, u, d = sd[p + "gate_proj.weight"], sd[p + "up_proj.weight"], sd[p + "down_proj.weight"]
        if mode == "upcycle":
            gu = torch.cat([g, u], 0)[None].repeat(E, 1, 1)
            dn = d[None].repeat(E, 1, 1)
            if noise:
                gu = gu + noise * gu.float().std() * torch.randn(gu.shape, generator=gen).to(gu.dtype)
                dn = dn + noise * dn.float().std() * torch.randn(dn.shape, generator=gen).to(dn.dtype)
        else:
            idx = _groups(g, u, E, grouping, seed + i)
            gu = torch.stack([torch.cat([g[ix], u[ix]], 0) for ix in idx])
            dn = torch.stack([d[:, ix] * k for ix in idx]).to(d.dtype)
        nsd[p + "experts.gate_up_proj"] = gu.to(nsd[p + "experts.gate_up_proj"].dtype)
        nsd[p + "experts.down_proj"] = dn.to(nsd[p + "experts.down_proj"].dtype)
        rn = p + ("gate.weight" if p + "gate.weight" in nsd else "router.weight")
        nsd[rn] = torch.zeros_like(nsd[rn])
    missing = new.load_state_dict(nsd, strict=False)
    bad = [m for m in missing.missing_keys if m != "lm_head.weight"] + list(missing.unexpected_keys)
    if bad:
        raise RuntimeError(f"state dict mismatch: {bad[:6]}")
    new.tie_weights()
    return new


def _moe_blocks(model):
    from .structure import moe_info
    out = []
    for name, mod in model.named_modules():
        mi = moe_info(mod, model.config) if name else None
        if mi:
            out.append((name, mod, mi))
    return out


@torch.no_grad()
def resize_experts(model, keep: list[int], noise: float = 0.0, seed: int = 0):
    """New model whose experts are model's experts `keep` (indices may repeat = copies). All MoE layers get the same
    list, so config.num_experts stays consistent. Router rows / per-expert buffers follow the same indexing."""
    blocks = _moe_blocks(model)
    if not blocks:
        raise ValueError("the loaded model has no MoE blocks")
    E = blocks[0][2]["num_experts"]
    if any(not mi["fused"] for _, _, mi in blocks):
        raise ValueError("experts stored as separate modules are not supported yet (fused-expert models only)")
    if not keep or min(keep) < -1 or max(keep) >= E:
        raise ValueError(f"expert indices must be within 0..{E - 1} (-1 = new all-zero expert)")
    cfg = copy.deepcopy(model.config)
    hit = [key for key in EXPERT_COUNT_KEYS if getattr(cfg, key, None) == E]
    if not hit:
        raise ValueError("could not find the expert-count field in the config")
    for key in hit:
        setattr(cfg, key, len(keep))
    for key in TOPK_KEYS:
        if getattr(cfg, key, None) is not None:
            setattr(cfg, key, min(getattr(cfg, key), len(keep)))
    new = _build(cfg, next(model.parameters()).dtype)
    sd = {n: t.detach().cpu() for n, t in model.state_dict().items()}
    nsd = new.state_dict()
    gen = torch.Generator().manual_seed(seed)
    pre = tuple(f"{n}." for n, _, _ in blocks)
    first_seen = {}
    for j, e in enumerate(keep):
        if e >= 0:
            first_seen.setdefault(e, j)
    for n in nsd:
        if n not in sd:
            continue
        t = sd[n]
        in_moe = n.startswith(pre)
        if in_moe and t.dim() >= 1 and t.shape[0] == E and ".shared" not in n:
            t2 = torch.zeros((len(keep),) + tuple(t.shape[1:]), dtype=t.dtype)   # -1 entries stay all-zero (expert and router row)
            for j, e in enumerate(keep):
                if e >= 0:
                    t2[j] = t[e]
            t = t2
            if noise:
                for j, e in enumerate(keep):
                    if e >= 0 and first_seen[e] != j and t.dim() >= 3:        # only the repeated copies get noise (experts, not router)
                        t[j] = t[j] + noise * t[j].float().std() * torch.randn(t[j].shape, generator=gen).to(t.dtype)
        nsd[n] = t.to(nsd[n].dtype)
    r = new.load_state_dict(nsd, strict=False)
    bad = [m for m in r.missing_keys if m != "lm_head.weight"] + list(r.unexpected_keys)
    if bad:
        raise RuntimeError(f"state dict mismatch: {bad[:6]}")
    new.tie_weights()
    return new


@torch.no_grad()
def compare(ref, new, tok, prompt: str) -> dict:
    """Float32 CPU logits of both models on `prompt`."""
    enc = tok(prompt, return_tensors="pt")
    a = ref.float().cpu().eval()(**enc).logits[0].float()
    b = new.float().cpu().eval()(**enc).logits[0].float()
    return {"max_abs_diff": float((a - b).abs().max()), "logit_scale": float(a.abs().max()),
            "top1_match": float((a.argmax(-1) == b.argmax(-1)).float().mean())}


def save(new, tok, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    new.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    return folder
