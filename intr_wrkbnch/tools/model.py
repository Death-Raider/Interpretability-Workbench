"""Model tools: load (HF id / HF link / local folder / uploaded zip), info, generate."""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..core import db
from ..core.gen import generate
from ..core.registry import tool
from ..core.session import SESSION


class LoadIn(BaseModel):
    source: str = Field("Qwen/Qwen3-0.6B", description="HF repo id, huggingface.co link, local folder, or an uploaded .zip name")
    device: Literal["auto", "cuda", "cpu"] = "auto"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"


@tool("load_model", "Model", "Load model", "Load any HF causal LM (replaces the current one).", LoadIn, long=True)
def load_model(inp: LoadIn, ctx):
    src = inp.source.strip()
    up = db.DATA / "uploads" / src
    if src.lower().endswith(".zip") and up.exists():
        dest = db.DATA / "models" / Path(src).stem
        if dest.exists() and dest.stat().st_mtime < up.stat().st_mtime:      # a newer zip with the same name was uploaded
            dest = dest.with_name(f"{dest.name}_{int(up.stat().st_mtime)}")
        if not dest.exists():
            ctx.log(f"extracting {src} -> {dest}")
            with zipfile.ZipFile(up) as z:
                z.extractall(dest)
        # the zip may hold one top folder
        cfgs = list(dest.rglob("config.json"))
        src = str(cfgs[0].parent if cfgs else dest)
    ctx.log(f"loading {src} ...")
    info = SESSION.load(src, None if inp.device == "auto" else inp.device, inp.dtype)   # raises: the old model stays
    ctx.stack.clear()   # interventions are layer-indexed; a new model invalidates them
    from ..core import lora as _lora
    _lora.remove()      # adapters belonged to the old model's modules
    return {"text": f"Loaded {info['source']} on {info['device']}", "data": info}


class NoIn(BaseModel):
    pass


@tool("model_info", "Model", "Model info", "Architecture summary and per-layer modules.", NoIn)
def model_info(inp: NoIn, ctx):
    info = SESSION.info()
    if not info["loaded"]:
        return {"text": "no model loaded", "data": info}
    L = SESSION.layers[0]
    rows = [[n, type(m).__name__, round(sum(p.numel() for p in m.parameters()) / 1e6, 2)]
            for n, m in L.named_children()]
    return {"data": info, "table": {"columns": ["layer-0 child", "type", "params (M)"], "rows": rows}}


class GenIn(BaseModel):
    prompt: str = Field("The capital of France is", json_schema_extra={"multiline": True})
    max_new_tokens: int = 40
    chat: bool = Field(False, description="wrap in the chat template (thinking off)")
    compare_base: bool = Field(True, description="also generate with the stack switched off")
    do_sample: bool = False
    temperature: float = 0.7


@tool("generate", "Model", "Generate", "Generate text with the current intervention stack.", GenIn, long=True)
def gen(inp: GenIn, ctx):
    kw = dict(max_new_tokens=inp.max_new_tokens, chat=inp.chat, do_sample=inp.do_sample, temperature=inp.temperature)
    from ..core import lora as LR
    from ..core.registry import Cancelled
    from .train import adapters_off
    phases = 2 if inp.compare_base else 1
    state = {"phase": 0}

    def tick(i, total):
        j = ctx.job
        if j:
            j.desc = f"generating {'base' if inp.compare_base and state['phase'] == 0 else 'with stack'} · token {i}/{total}"
            j.progress = (state["phase"] + min(i, total) / max(total, 1)) / phases
            if j.cancel:
                return True
        return False
    rows = []
    if inp.compare_base:
        with adapters_off():
            rows.append(["base (no stack, no LoRA)", generate(inp.prompt, use_stack=False, on_token=tick, **kw)])
        state["phase"] = 1
    if ctx.job and ctx.job.cancel:
        raise Cancelled()
    edited = generate(inp.prompt, use_stack=True, on_token=tick, **kw)
    if ctx.job and ctx.job.cancel:
        raise Cancelled()
    lor = f" + LoRA {list(LR.ACTIVE)}" if LR.ACTIVE else ""
    rows.append(["with stack (%d active)%s" % (sum(i.enabled for i in ctx.stack.stack), lor), edited])
    return {"table": {"columns": ["run", "output"], "rows": rows}}
