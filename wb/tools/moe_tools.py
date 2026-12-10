"""MoE construction tools: dense -> MoE (upcycle / split), add or remove experts. Each saves a normal HF folder
under data/models/<name> and can load it straight away. The currently loaded model is only replaced if 'load' is on."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from ..core import db
from ..core import datasets as D
from ..core import moe_train as T
from ..core import moeify as M
from ..core.hooks import Intervention
from ..core.registry import tool
from ..core.session import SESSION

G = "MoE"
PROMPT = "The capital of France is"


def _name(n: str) -> str:
    n = re.sub(r"[^A-Za-z0-9._-]+", "_", n.strip())
    if not n or n in (".", ".."):
        raise ValueError("give the new model a name")
    return n


def _stage(ctx, frac: float, desc: str):
    """Show which step a conversion is on (the long steps are single torch calls, so progress moves per step, not smoothly)."""
    ctx.log(desc)
    if ctx.job:
        ctx.job.progress, ctx.job.desc = frac, desc


def _finish(ctx, new, name: str, load: bool, ref=None, exact: bool = False, note: str = "approximate (expected)"):
    out = db.DATA / "models" / _name(name)
    _stage(ctx, .65, f"saving {out}")
    M.save(new, SESSION.tok, out)
    text = f"Saved {new.config.model_type} ({sum(p.numel() for p in new.parameters()) / 1e6:.0f}M params) to {out}"
    data = {"folder": str(out)}
    T.sync_models()                       # shows up in the library under Models
    if ref is not None:
        _stage(ctx, .8, "checking logits against the source model (float32, CPU)")
        c = M.compare(ref, new, SESSION.tok, PROMPT)
        rel = c["max_abs_diff"] / (c["logit_scale"] + 1e-9)
        data["check"] = c
        verdict = ("EXACT (as expected)" if rel < 1e-3 else "MISMATCH - expected identical output") if exact else note
        text += f"\nCheck on '{PROMPT}': max logit diff {c['max_abs_diff']:.3g} ({rel:.1e} of logit scale), top-1 agreement {c['top1_match']:.0%} -> {verdict}"
    if load:
        _stage(ctx, .92, "loading the new model")
        ctx.stack.clear()
        from ..core import lora as _lora
        _lora.ACTIVE.clear()
        info = SESSION.load(str(out), None, "bfloat16")
        text += f"\nLoaded {info['source']}"
        data["info"] = info
    return {"text": text, "data": data}


class ToMoeIn(BaseModel):
    name: str = Field("qwen3-moe-upcycled", description="folder name under data/models")
    mode: Literal["upcycle", "split"] = Field("upcycle", description="upcycle: E copies of the MLP (same output). split: partition the MLP's neurons into E experts")
    n_experts: int = Field(4, ge=2, le=64)
    top_k: int = Field(2, ge=1, le=64, description="experts used per token (split with top_k = n_experts is exactly dense)")
    grouping: Literal["contiguous", "cluster"] = Field("contiguous", description="split only: neuron grouping")
    noise: float = Field(0.0, ge=0, description="upcycle only: relative noise added to each expert copy to break symmetry")
    seed: int = 0
    load: bool = Field(True, description="load the new model after saving")


@tool("dense_to_moe", "MoE", "Dense -> MoE", "Convert the loaded dense model (Qwen3, Llama, Mistral) into an MoE checkpoint. "
      "The router starts at zero (all experts tied) - set router rows with the weight tools to make it do something.", ToMoeIn, long=True)
def dense_to_moe(inp: ToMoeIn, ctx):
    SESSION.require()
    if inp.top_k > inp.n_experts:
        raise ValueError("top_k cannot exceed n_experts")
    _stage(ctx, .05, f"building {inp.mode} MoE with {inp.n_experts} experts, top-{inp.top_k}")
    new = M.dense_to_moe(SESSION.model, inp.mode, inp.n_experts, inp.top_k, inp.grouping, inp.noise, inp.seed)
    _stage(ctx, .4, "building a reference copy of the source model for the check")
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_config(SESSION.model.config, dtype=next(SESSION.model.parameters()).dtype)
    ref.load_state_dict({k: v.detach().cpu() for k, v in SESSION.model.state_dict().items()}, strict=False)
    ref.tie_weights()
    exact = (inp.mode == "upcycle" and inp.noise == 0) or (inp.mode == "split" and inp.top_k == inp.n_experts)
    return _finish(ctx, new, inp.name, inp.load, ref, exact)


class AddIn(BaseModel):
    name: str = Field("moe-more-experts", description="folder name under data/models")
    count: int = Field(1, ge=1, le=64, description="experts appended to EVERY MoE layer (the config has one expert count for the whole model)")
    init: Literal["zero", "copy"] = Field("zero", description="zero: new experts and their router rows are all zeros (the expert outputs nothing). copy: duplicate 'source_expert' and its router row")
    source_expert: int = Field(0, ge=0, description="only for init=copy")
    noise: float = Field(0.0, ge=0, description="init=copy: relative noise on the copies")
    seed: int = 0
    load: bool = True


@tool("moe_add_experts", "MoE", "Add experts", "Append experts to every MoE layer of the loaded model and save it. Default: all-zero weights, so the new expert contributes nothing "
      "until you edit it (note a zero router row can still win a top-k slot when other logits are negative; the check below reports the effect).", AddIn, long=True)
def moe_add_experts(inp: AddIn, ctx):
    SESSION.require()
    blocks = M._moe_blocks(SESSION.model)
    if not blocks:
        raise ValueError("the loaded model has no MoE blocks")
    E = blocks[0][2]["num_experts"]
    new_ids = [-1] * inp.count if inp.init == "zero" else [inp.source_expert] * inp.count
    new = M.resize_experts(SESSION.model, list(range(E)) + new_ids, inp.noise, inp.seed)
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_config(SESSION.model.config, dtype=next(SESSION.model.parameters()).dtype)
    ref.load_state_dict({k: v.detach().cpu() for k, v in SESSION.model.state_dict().items()}, strict=False)
    ref.tie_weights()
    return _finish(ctx, new, inp.name, inp.load, ref, False, "output change vs the model before adding")


class RemoveIn(BaseModel):
    name: str = Field("moe-fewer-experts", description="folder name under data/models")
    experts: str = Field("0", description="comma-separated expert indices to remove from every MoE layer")
    load: bool = True


@tool("moe_remove_experts", "MoE", "Remove experts", "Delete experts (and their router rows) from every MoE layer of the loaded model and save it.", RemoveIn, long=True)
def moe_remove_experts(inp: RemoveIn, ctx):
    SESSION.require()
    blocks = M._moe_blocks(SESSION.model)
    if not blocks:
        raise ValueError("the loaded model has no MoE blocks")
    E = blocks[0][2]["num_experts"]
    drop = {int(x) for x in re.split(r"[,\s]+", inp.experts.strip()) if x}
    keep = [e for e in range(E) if e not in drop]
    if not drop or len(keep) < 1:
        raise ValueError("choose at least one expert to remove and leave at least one")
    new = M.resize_experts(SESSION.model, keep)
    return _finish(ctx, new, inp.name, inp.load)


class TrainIn(BaseModel):
    targets: str = Field("router:0", description="what to train, ';' separated: router:3 | router:all | experts:5/0,2 | experts:7-9/all. All are trained together")
    dataset: str = Field("country_capitals", description="corpus (every token) or probe (target tokens only)", json_schema_extra={"choices": "datasets"})
    steps: int = Field(100, ge=1, le=5000)
    lr: float = Field(1e-4, gt=0)
    batch: int = Field(2, ge=1, le=32)
    max_len: int = Field(96, ge=8, le=1024)
    balance: float = Field(0.01, ge=0, description="router load-balancing weight (0 = off)")
    max_rows: int = Field(500, ge=4)
    seed: int = 0
    name: str = ""
    add_to_stack: bool = Field(True, description="apply the result right away as a Stack item")


def _patch_item(ctx, aid: int, label: str = ""):
    layers = sorted({int(m.group(1)) for n in T.load_patch(aid)["items"] for m in [re.search(r"\.(\d+)\.", n)] if m})
    return ctx.stack.add(Intervention("moe_patch", layers[0] if layers else 0, "weights", "all", {"artifact": aid},
                                      label or f"MoE training #{aid}"))


@tool("train_moe", "MoE", "Train router / experts", "Train only the chosen routers and experts (everything else frozen, current Stack applied). "
      "The change is saved to the library and applied through a Stack item; the model's weights are not rewritten.", TrainIn, long=True)
def train_moe(inp: TrainIn, ctx):
    SESSION.require()
    targets = T.parse_targets(inp.targets)
    if T.identical_experts(targets):
        ctx.log("note: the experts in the router's layers are identical, so the language loss cannot move the router "
                "(only the balance term can). Train experts too, or start from a split conversion.")
    rows = D.rows(inp.dataset, inp.max_rows)
    _stage(ctx, 0.0, "training")
    items, m = T.train(targets, rows, inp.steps, inp.lr, inp.batch, inp.max_len, inp.balance, inp.seed,
                       progress=lambda it: ctx.progress(it, desc="training"))
    name = inp.name.strip() or inp.targets.strip()[:60]
    meta = {"targets": inp.targets, "dataset": inp.dataset, "steps": inp.steps, "lr": inp.lr, "params": m["n_params"],
            "eval_loss_before": round(m["eval_loss_before"], 4), "eval_loss_after": round(m["eval_loss_after"], 4)}
    aid = T.save_patch(name, items, meta)
    text = (f"Trained {m['n_params']:,} parameters on {m['n_train']} rows. Held-out loss {m['eval_loss_before']:.4f} -> "
            f"{m['eval_loss_after']:.4f} ({m['n_eval']} rows). Saved as #{aid}.")
    if inp.add_to_stack:
        _patch_item(ctx, aid, f"MoE train #{aid} {inp.targets[:40]}")
        text += " Added to the Stack."
    plot = {"data": [{"y": m["losses"], "type": "scatter", "mode": "lines", "name": "train loss"}],
            "layout": {"title": "training loss", "xaxis": {"title": "step"}, "height": 260}}
    return {"text": text, "plots": [plot], "artifacts": [aid], "data": meta}


class PatchIn(BaseModel):
    artifact: int = Field(..., json_schema_extra={"choices": "artifacts:moe_patch"})


@tool("stack_moe_patch", "Stack", "Apply MoE training", "Add a saved router/expert training result to the Stack (toggle or remove it like any item).", PatchIn)
def stack_moe_patch(inp: PatchIn, ctx):
    SESSION.require()
    T.apply_patch(inp.artifact)()          # fails early if it does not fit this model
    iv = _patch_item(ctx, inp.artifact)
    return {"text": f"added MoE training #{inp.artifact} to the stack", "data": [iv.describe()]}


class BakeIn(BaseModel):
    artifact: int = Field(..., json_schema_extra={"choices": "artifacts:moe_patch"})
    name: str = Field("moe-trained", description="folder name under data/models")


@tool("moe_bake", "MoE", "Save trained model", "Write a copy of the loaded model with one training result merged in, as a normal HF folder.", BakeIn, long=True)
def moe_bake(inp: BakeIn, ctx):
    SESSION.require()
    undo = T.apply_patch(inp.artifact)
    try:
        return _finish(ctx, SESSION.model, inp.name, False)
    finally:
        undo()
