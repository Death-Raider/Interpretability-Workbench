"""Model tools: load (HF id / HF link / local folder / uploaded zip), info, generate."""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..core import db, persist
from ..core.gen import generate
from ..core.registry import tool
from ..core.stream import numel
from ..core.session import MODEL_FILES, SESSION


class LoadIn(BaseModel):
    source: str = Field("Qwen/Qwen3-0.6B", description="HF repo id, huggingface.co link, local folder, an uploaded .zip name, "
                                                   "or a .safetensors / .gguf file (opened view-only)")
    device: Literal["auto", "cuda", "cpu"] = "auto"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    run: bool = Field(False, description="a single image VAE (.safetensors), Qwen-Image 2.1, MOSS-Image, LTX 2.5 or MiniMax H3 file: load it so that it can run "
                                         "(off: open it for viewing only)")
    restore: bool = Field(False, description="bring back the Stack, image and LoRAs you last had on this model")


@tool("load_model", "Model", "Load model", "Load a Hugging Face language model, vision-language model, image UNet, image VAE, or text-to-image or text-to-video file (replaces the current one).", LoadIn, long=True, kinds=None)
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
        cfgs = list(dest.rglob("model_index.json")) or list(dest.rglob("config.json"))     # a diffusers pipeline: its root
        src = str(cfgs[0].parent if cfgs else dest)
    if up.is_file() and src.lower().endswith(MODEL_FILES):      # an uploaded model file
        src = str(up)
    ctx.log(f"loading {src} ...")
    persist.flush()     # the old model's last change, before it is gone
    info = SESSION.load(src, None if inp.device == "auto" else inp.device, inp.dtype, run=inp.run)   # raises: the old model stays
    persist.drop_for_new_model()   # edits and adapters are tied to the old model's layers and modules
    text = f"Loaded {info['source']} on {info['device']}"
    if "blocks_from_file" in info:                       # MiniMax H3: three places for a block
        text += (f"\nBlocks: {info['blocks_on_gpu']} on the GPU, {info['blocks_in_ram']} in RAM, "
                 f"{info['blocks_from_file']} read from the file at every step.")
    if info.get("kind") == "file":
        text = f"Opened {Path(info['source']).name} for viewing only ({info['file_kind']}, {info['size_gb']} GB): nothing runs."
    elif inp.restore:
        r = persist.restore()
        if r is None:
            text += ("\nNothing is saved for this model yet." if persist.is_on() else
                     "\nNothing brought back: saving between sessions is off here (it works in the server, unless WB_RESTORE=0).")
        else:
            text += (f"\nBrought back {r['n']} Stack item(s), {r['loras']} LoRA(s)"
                     + (f" and the image {r['image']}" if r["image"] else "") + ".")
            text += "".join(f"\nSkipped {x}" for x in r["skipped"])
            info = SESSION.info()
    elif persist.has_state():
        text += "\nA saved Stack, image or LoRA from last time is kept for this model (load with restore ticked) until you change something."
    return {"text": text, "data": info}


class NoIn(BaseModel):
    pass


@tool("model_info", "Model", "Model info", "Architecture summary and per-layer modules.", NoIn, kinds=None)
def model_info(inp: NoIn, ctx):
    info = SESSION.info()
    if not info["loaded"]:
        return {"text": "no model loaded", "data": info}
    if SESSION.kind == "file":
        mf = SESSION.model
        fmts = ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in sorted(info["formats"].items(), key=lambda x: -x[1]))
        text = (f"{Path(info['source']).name}: view only\n{info['file_kind']}, {info['arch'] or 'unknown architecture'}, "
                f"{info['size_gb']} GB, {len(mf.names())} tensors, {info['params_M']} M parameters\nformats: {fmts or 'none'}")
        rows = [[p["id"], p["n"], p["tensors"], round(p["numel"] / 1e6, 2)] for p in info["parts"]]
        return {"text": text, "data": info, "table": {"columns": ["part", "blocks", "tensors", "params (M)"], "rows": rows}}
    L = SESSION.layers[0]
    rows = [[n, type(m).__name__, round(numel(m) / 1e6, 2)]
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
        ctx.job.raised = True
        raise Cancelled()
    edited = generate(inp.prompt, use_stack=True, on_token=tick, **kw)
    if ctx.job and ctx.job.cancel:
        ctx.job.raised = True
        raise Cancelled()
    on = [f"{k}" if v.strength == 1 else f"{k} x{v.strength:g}" for k, v in LR.ACTIVE.items() if v.enabled]
    lor = f" + LoRA [{', '.join(on)}]" if on else ""
    rows.append(["with stack (%d active)%s" % (sum(i.enabled for i in ctx.stack.stack), lor), edited])
    note = ""
    if any(not str(r[1]).strip() for r in rows):          # an empty cell explained, not left blank
        note = ("The model ended at once (no tokens)." + ("" if inp.chat else " Chat-tuned models (most VLMs, e.g. LLaVA) "
                "often only answer inside their chat template: tick chat."))
        rows = [[r[0], r[1] if str(r[1]).strip() else "(empty)"] for r in rows]
    return {"text": (note + "\n" if note else "") + edited, "table": {"columns": ["run", "output"], "rows": rows}}


class ImageIn(BaseModel):
    file: str = Field("", description="an uploaded image (png, jpg, ...), or a local file path. Empty = clear the image.",
                      json_schema_extra={"choices": "uploads", "upload": True})
    max_side: int = Field(1024, description="if the picture's longer side is bigger than this many pixels, shrink it to this size "
                                            "(keeps the aspect ratio; the uploaded file is not changed). 0 = keep the original size. "
                                            "Very large pictures can make dynamic-resolution models (e.g. Qwen-VL) run out of memory.")


def image_figure(title: str = "") -> dict | None:
    """The active image as the model sees it (after the processor's resize/crop), with the patch grid drawn on."""
    if SESSION.image is None:
        return None
    import base64
    import io
    img = SESSION.image
    grid = SESSION.image_grid()
    ip = getattr(SESSION.processor, "image_processor", None)
    size = getattr(ip, "crop_size", None) or getattr(ip, "size", None)
    from ..core.visacts import patched_view
    view = patched_view(img)                            # Gemma 4 / Qwen-VL: the dynamic size the patch grid covers
    if view is not None:
        img = view
    elif isinstance(size, dict) and size.get("height") and size.get("width"):
        img = img.resize((size["width"], size["height"]))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    w, h = img.size
    lay = {"title": {"text": title or f"{SESSION.image_name} ({w}x{h})"}, "margin": {"l": 10, "r": 10, "t": 40, "b": 10},
           "xaxis": {"visible": False, "range": [0, w]}, "yaxis": {"visible": False, "range": [h, 0], "scaleanchor": "x"},
           "images": [{"source": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), "xref": "x",
                       "yref": "y", "x": 0, "y": 0, "sizex": w, "sizey": h, "layer": "below"}], "height": 460}
    shapes = []
    if grid:
        r, c = grid
        shapes += [{"type": "line", "x0": w * j / c, "x1": w * j / c, "y0": 0, "y1": h,
                    "line": {"color": "rgba(255,255,255,0.35)", "width": 1}} for j in range(1, c)]
        shapes += [{"type": "line", "x0": 0, "x1": w, "y0": h * i / r, "y1": h * i / r,
                    "line": {"color": "rgba(255,255,255,0.35)", "width": 1}} for i in range(1, r)]
    lay["shapes"] = shapes
    return {"data": [{"type": "scatter", "x": [0, w], "y": [0, h], "mode": "markers", "marker": {"opacity": 0},
                      "hoverinfo": "skip"}], "layout": lay}


@tool("set_image", "Model", "Set image",
      "Vision-language models: set the image that each <image> in a prompt stands for (every tool then sees it).", ImageIn)
def set_image(inp: ImageIn, ctx):
    SESSION.require()
    if not SESSION.is_vlm:
        raise ValueError(f"{SESSION.source} is a text-only model: images need a vision-language model (e.g. LLaVA).")
    f = inp.file.strip()
    if not f:
        SESSION.set_image(None)
        persist.changed()
        return {"text": "image cleared", "data": SESSION.info()}
    up = db.DATA / "uploads" / f
    path = up if up.exists() else Path(f)
    if not path.exists():
        raise ValueError(f"no uploaded file or local path {f!r}")
    from PIL import Image
    img = Image.open(path).convert("RGB")
    size0, note = img.size, ""
    if inp.max_side > 0 and max(img.size) > inp.max_side:
        img.thumbnail((inp.max_side, inp.max_side), Image.LANCZOS)
        note = f" Resized from {size0[0]}x{size0[1]} to {img.size[0]}x{img.size[1]} (max side {inp.max_side})."
    SESSION.set_image(img, name=path.name)
    persist.changed()
    grid = SESSION.image_grid()
    n = len(SESSION.encode(SESSION.image_token)["input_ids"][0]) if SESSION.image_token else None
    text = (f"Image set: {path.name}. Put <image> in a prompt where the image goes, e.g. "
            f"\"<image>\\nWhat is in this picture?\"."
            + (f" One image = {n} tokens" if n else "") + (f" ({grid[0]}x{grid[1]} patch grid)." if grid else ".") + note)
    return {"text": text, "plots": [image_figure()], "data": SESSION.info()}
