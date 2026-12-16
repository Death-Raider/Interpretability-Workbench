"""Interp Workbench server: the FastAPI app and its routes.

Start it with `python app.py`, `python -m intr_wrkbnch.server` or `interp-workbench` (after `pip install -e .`), then open
http://127.0.0.1:8770/ui. From Python, `iwb.serve()` starts it on a background thread of your own process (see intr_wrkbnch/api.py)."""
from __future__ import annotations

import os
import re
import shutil
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import tools as _tools  # noqa: F401  (registers tools)
from .core import datasets as D
from .core import db
from .core import judging
from .core import lora as _lora
from .core.hooks import STACK
from .core.registry import JOBS, TOOLS, get_run, run_tool
from .core.session import SESSION

import json as _json
import math as _math
from fastapi.responses import JSONResponse as _JR


def _clean(o):
    """NaN / Infinity are not valid JSON (browsers cannot parse them): serve them as null."""
    if isinstance(o, float):
        return o if _math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class SafeJSONResponse(_JR):
    def render(self, content) -> bytes:
        try:
            return super().render(content)
        except ValueError:
            return super().render(_clean(content))


app = FastAPI(title="Interp Workbench", default_response_class=SafeJSONResponse)
STATIC = Path(__file__).resolve().parent / "static"          # the web app ships inside the package
app.mount("/static", StaticFiles(directory=STATIC), name="static")   # plotly.min.js is bundled: no CDN needed


@app.middleware("http")
async def revalidate_static(request, call_next):
    """Browsers must re-check our JS/CSS on every load (etag -> 304 if unchanged), so UI updates show after a plain reload."""
    resp = await call_next(request)
    if request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.exception_handler(Exception)
async def _err(request, exc):
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)


@app.get("/")
def index():
    return FileResponse(STATIC / "v2" / "index.html")


@app.get("/v2")
def index_v2():
    return FileResponse(STATIC / "v2" / "index.html")


@app.get("/ui")
def index_ui():
    """The redesigned interface (static/ui): a copy of v2 that is restyled, so the two can be compared side by side."""
    return FileResponse(STATIC / "ui" / "index.html")


@app.get("/classic")
def index_classic():
    return FileResponse(STATIC / "index.html")


@contextmanager
def _model_free(wait: float = 3.0):
    """Hold the model lock while a request reads, hooks or runs the model, or edits the stack. A job holds the lock while
    it runs and hooks are global to the model, so answer 'busy' instead of mixing into it (or tying up a server thread)."""
    if not SESSION.lock.acquire(timeout=wait):
        raise HTTPException(503, "the model is busy with a running job: try again when it finishes")
    try:
        yield
    finally:
        SESSION.lock.release()


def _locked(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with _model_free():
            return fn(*args, **kwargs)
    return wrapper


def _model_state():
    """What a cached forward pass depends on, besides its own arguments."""
    return (SESSION.source, id(SESSION.model), tuple(_lora.ACTIVE), str(STACK.describe()))


@app.get("/api/model/structure")
def model_structure():
    """Real module tree of the loaded model in execution order (intr_wrkbnch/core/structure.py)."""
    from intr_wrkbnch.core.structure import structure
    return structure()


@app.get("/api/model/tensor")
@_locked
def model_tensor(name: str, r0: int = 0, c0: int = 0, rows: int = 16, cols: int = 16):
    """A real slice of one parameter (rows x cols from (r0, c0)) plus whole-tensor stats. Read-only."""
    import torch
    p = dict(SESSION.model.named_parameters(remove_duplicate=False)).get(name)
    if p is None:
        raise ValueError(f"no parameter {name!r}")
    t = p.detach()
    t2 = t if t.dim() == 2 else t.reshape(1, -1)
    rows, cols = max(1, min(rows, 64)), max(1, min(cols, 64))
    sl = t2[r0:r0 + rows, c0:c0 + cols].float().cpu()
    f = t.float()
    return {"name": name, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "r0": r0, "c0": c0,
            "values": sl.tolist(),
            "stats": {"mean": float(f.mean()), "std": float(f.std()), "min": float(f.min()), "max": float(f.max()),
                      "norm": float(torch.linalg.vector_norm(f))},
            "note": "values are the stored weights; LoRA adapters and stack edits are not merged into them"}


@app.get("/api/model/tensor_img")
@_locked
def model_tensor_img(name: str, r0: int = 0, c0: int = 0, rows: int = 0, cols: int = 0, maxpx: int = 512, expert: int = -1):
    """A region of one 2-D parameter as at most maxpx x maxpx values (float16, base64). Block f x f is reduced to its largest-|value|
    entry, so one pixel never hides an outlier; f == 1 means every pixel is one exact weight. Read-only."""
    import base64
    import numpy as np
    import torch
    p = dict(SESSION.model.named_parameters(remove_duplicate=False)).get(name)
    if p is None:
        raise ValueError(f"no parameter {name!r}")
    t = p.detach()
    if t.dim() == 3:                                # fused expert weights (E, out, in): one expert's matrix
        e = max(0, min(expert if expert >= 0 else 0, t.shape[0] - 1))
        t = t[e]
    if t.dim() == 2:
        t2 = t
    else:                                           # a vector (norm weight, bias) is shown as the squarest A x B grid
        n = t.numel()
        A = max(d for d in range(1, int(_math.isqrt(n)) + 1) if n % d == 0)
        t2 = t.reshape(A, n // A)
    R, C = t2.shape
    r0, c0 = max(0, min(r0, R - 1)), max(0, min(c0, C - 1))
    rows = R - r0 if rows <= 0 else min(rows, R - r0)
    cols = C - c0 if cols <= 0 else min(cols, C - c0)
    maxpx = max(16, min(maxpx, 1024))
    fy, fx = max(1, -(-rows // maxpx)), max(1, -(-cols // maxpx))     # each axis reduced on its own, so a 128256 x 2048 matrix is not squeezed to 2 px wide
    f = max(fy, fx) if fy == fx else 0
    reg = t2[r0:r0 + rows, c0:c0 + cols]
    if fy == 1 and fx == 1:
        out = reg.float()
    elif rows * cols > 4e7:                       # huge (embedding / lm_head): sample instead of pooling
        out = reg[::fy, ::fx].float()
    else:
        H, W = -(-rows // fy) * fy, -(-cols // fx) * fx
        x = torch.zeros(H, W)
        x[:rows, :cols] = reg.float()
        b = x.reshape(H // fy, fy, W // fx, fx).permute(0, 2, 1, 3).reshape(H // fy, W // fx, fy * fx)
        out = b.gather(-1, b.abs().argmax(-1, keepdim=True)).squeeze(-1)
    a = out.cpu().numpy()
    mx = float(np.abs(a).max()) or 1.0
    return {"name": name, "shape": list(t.shape), "expert": expert if p.dim() == 3 else None, "n_experts": int(p.shape[0]) if p.dim() == 3 else None, "view": [int(R), int(C)], "dtype": str(t.dtype).replace("torch.", ""), "r0": r0, "c0": c0, "rows": rows, "cols": cols,
            "f": f if fy == fx else max(fy, fx), "fy": fy, "fx": fx, "h": int(a.shape[0]), "w": int(a.shape[1]), "absmax": mx,
            "b64": base64.b64encode(a.astype(np.float16).tobytes()).decode()}


_ACT_CACHE: dict = {}


@app.get("/api/model/act_img")
@_locked
def model_act_img(prompt: str = "The capital of France is", use_stack: bool = True):
    """Neuron activations of every layer at the LAST token of one prompt, for the scene's "see through" view. Per layer: attention heads (input of
    o_proj) and MLP neurons (input of down_proj), each pooled to <= 2048 values (largest |value| per block), float16 base64. One forward pass; cached."""
    import base64
    import numpy as np
    import torch
    from intr_wrkbnch.core.gen import forward
    key = (prompt, use_stack, _model_state())
    if key in _ACT_CACHE:
        return _ACT_CACHE[key]
    n = SESSION.n_layers if hasattr(SESSION, "n_layers") else len(SESSION.model.model.layers)
    def mlp_site(l):                                   # a mixture-of-experts block has no single down_proj: show what the whole block outputs
        try:
            SESSION.module_for(l, "mlp_neurons")
            return "mlp_neurons"
        except Exception:
            return "mlp_out"
    msite = [mlp_site(l) for l in range(n)]
    caps = [(l, site) for l in range(n) for site in ("attn_heads", msite[l])]
    _, cap, toks = forward(prompt, use_stack=use_stack, capture=caps)

    def pool(v, k=2048):
        v = v[-1].float()
        f = max(1, -(-v.numel() // k))
        pad = (-v.numel()) % f
        v = torch.cat([v, torch.zeros(pad)]).reshape(-1, f)
        return v.gather(-1, v.abs().argmax(-1, keepdim=True)).squeeze(-1).numpy()
    out = {"prompt": prompt, "tokens": toks, "layers": []}
    for l in range(n):
        row = {}
        for site, src in (("attn_heads", "attn_heads"), ("mlp_neurons", msite[l])):
            a = pool(cap[(l, src)]) if (l, src) in cap else pool(cap[f"{l}:{src}"])
            row[site] = {"n": int(a.shape[0]), "absmax": float(np.abs(a).max()) or 1.0, "b64": base64.b64encode(a.astype(np.float16).tobytes()).decode()}
        out["layers"].append(row)
    _ACT_CACHE.clear(); _ACT_CACHE[key] = out
    return out


_SITE_CACHE: dict = {}


@app.get("/api/model/site_out")
@_locked
def model_site_out(layer: int, site: str = "mlp_neurons", prompt: str = "The capital of France is", use_stack: bool = True, chat: bool = False):
    """What one component produced for a prompt, NOT pooled: every token x every unit (float16 base64, row-major T x n). Sites: mlp_neurons (input of
    down_proj, d_mlp units), attn_heads (input of o_proj, n_heads x head_dim units), attn_out / mlp_out (d_model). The weight inspector's "output" view
    uses it, and its neuron picks go back as a stack edit on the same site."""
    import base64
    import numpy as np
    from intr_wrkbnch.core.gen import forward
    if site not in ("mlp_neurons", "attn_heads", "attn_out", "mlp_out"):
        raise HTTPException(400, f"site must be mlp_neurons, attn_heads, attn_out or mlp_out (got {site})")
    if not 0 <= layer < SESSION.n_layers:
        raise HTTPException(400, f"layer {layer} out of range (0-{SESSION.n_layers - 1})")
    if site == "mlp_neurons":
        try:
            SESSION.module_for(layer, "mlp_neurons")
        except Exception:
            raise HTTPException(400, f"layer {layer} has no single MLP down projection (mixture of experts?): its neurons cannot be read as one vector")
    key = (layer, site, prompt, use_stack, chat, _model_state())
    if key in _SITE_CACHE:
        return _SITE_CACHE[key]
    _, cap, toks = forward(prompt, use_stack=use_stack, chat=chat, capture=[(layer, site)])
    v = (cap[(layer, site)] if (layer, site) in cap else cap[f"{layer}:{site}"]).float().numpy()      # (T, n)
    keep = max(0, v.shape[0] - 64)                                                                      # long prompts: the last 64 tokens
    v, toks = v[keep:], toks[keep:]
    out = {"layer": layer, "site": site, "tokens": toks, "T": int(v.shape[0]), "n": int(v.shape[1]), "first_token": keep,
           "absmax": float(np.abs(v).max()) or 1.0, "b64": base64.b64encode(v.astype(np.float16).tobytes()).decode()}
    _SITE_CACHE.clear(); _SITE_CACHE[key] = out
    return out


_RES_CACHE: dict = {}


@app.get("/api/model/resid_img")
@_locked
def model_resid_img(prompt: str = "The capital of France is", pos: int = -1, use_stack: bool = True, chat: bool = False):
    """The residual stream (resid_post) after every layer at ONE token position of a prompt, each as a 2048-vector for the scene's matrix tiles."""
    import base64
    import numpy as np
    from intr_wrkbnch.core.gen import forward
    key = (prompt, pos, use_stack, chat, _model_state())
    if key in _RES_CACHE:
        return _RES_CACHE[key]
    n = SESSION.n_layers
    _, cap, toks = forward(prompt, use_stack=use_stack, chat=chat, capture=[(l, "resid_post") for l in range(n)])
    T = len(toks); p = pos if pos >= 0 else T + pos
    p = max(0, min(T - 1, p))
    layers = []
    for l in range(n):
        v = cap[(l, "resid_post")][p].float().numpy()
        layers.append({"n": int(v.shape[0]), "norm": float(np.linalg.norm(v)), "p99": float(np.percentile(np.abs(v), 99)) or 1.0,
                       "b64": base64.b64encode(v.astype(np.float16).tobytes()).decode()})
    out = {"prompt": prompt, "tokens": toks, "pos": p, "layers": layers}
    _RES_CACHE.clear(); _RES_CACHE[key] = out
    return out


_SEQ_CACHE: dict = {}


@app.get("/api/model/resid_seq")
@_locked
def model_resid_seq(prompt: str = "The capital of France is", cont: str = "", chat: bool = False, use_stack: bool = True, max_steps: int = 64):
    """Residual stream after every layer at the last prompt token and at every token of the continuation `cont` (what generate wrote),
    from ONE teacher-forced pass over prompt + continuation: the state the model had at each generation step."""
    import base64
    import numpy as np
    from intr_wrkbnch.core.gen import forward, format_prompt
    key = (prompt, cont, chat, use_stack, max_steps, _model_state())
    if key in _SEQ_CACHE:
        return _SEQ_CACHE[key]
    head = format_prompt(prompt, chat)
    n_p = len(SESSION.encode(head)["input_ids"][0])
    n = SESSION.n_layers
    _, cap, toks = forward(head + cont, use_stack=use_stack, chat=False, capture=[(l, "resid_post") for l in range(n)])
    T = len(toks)
    pos = list(range(max(0, n_p - 1), T))[:max_steps]
    layers = []
    for l in range(n):
        v = cap[(l, "resid_post")][pos].float().numpy()               # (P, d)
        layers.append({"n": int(v.shape[1]), "p99": float(np.percentile(np.abs(v), 99)) or 1.0, "norms": [float(np.linalg.norm(r)) for r in v],
                       "b64": base64.b64encode(v.astype(np.float16).tobytes()).decode()})
    out = {"prompt": prompt, "cont": cont, "pos": pos, "tokens": [toks[i] for i in pos], "n_prompt": n_p, "layers": layers}
    _SEQ_CACHE.clear(); _SEQ_CACHE[key] = out
    return out


_MOE_CACHE: dict = {}


@app.get("/api/model/moe_routing")
@_locked
def model_moe_routing(prompt: str = "The capital of France is", chat: bool = False, use_stack: bool = True):
    """For every mixture-of-experts layer: which experts each prompt token was routed to, and with what weight.
    Read from the routers' own outputs during one real forward pass (so stack edits are included)."""
    import torch
    from intr_wrkbnch.core.gen import forward
    from intr_wrkbnch.core.structure import moe_info
    SESSION.require()
    key = (prompt, chat, use_stack, _model_state())
    if key in _MOE_CACHE:
        return _MOE_CACHE[key]
    got, hooks = {}, []
    for li, L in enumerate(SESSION.layers):
        for name, mod in L.named_children():
            mi = moe_info(mod)
            if not mi:
                continue
            def hook(_m, _a, out, li=li, mi=mi):
                if isinstance(out, (tuple, list)) and len(out) >= 3:      # (router_logits, top_k_weights, top_k_index)
                    logits, w, idx = out[0], out[1], out[2]
                else:
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    k = mi["top_k"] or 2
                    tv, idx = logits.float().reshape(-1, mi["num_experts"]).topk(k, dim=-1)
                    w = torch.softmax(tv, -1)
                E = mi["num_experts"]
                got[li] = {"idx": idx.reshape(-1, idx.shape[-1]).cpu().tolist(),
                           "w": [[round(float(x), 4) for x in r] for r in w.float().reshape(-1, w.shape[-1]).cpu().tolist()],
                           "probs": torch.softmax(logits.float().reshape(-1, E), -1).cpu()}
            hooks.append(getattr(mod, mi["router"]).register_forward_hook(hook))
            break
    try:
        _, _, toks = forward(prompt, use_stack=use_stack, chat=chat)
    finally:
        for h in hooks:
            h.remove()
    layers = {}
    for li, g in got.items():
        E = g["probs"].shape[1]
        load = [0] * E
        for r in g["idx"]:
            for e in r:
                load[e] += 1
        layers[li] = {"idx": g["idx"], "w": g["w"], "load": load,
                      "probs_last": [round(float(x), 4) for x in g["probs"][-1].tolist()],
                      "probs": [[round(float(x), 4) for x in r] for r in g["probs"].tolist()]}      # tokens x experts: the full score matrix
    out = {"prompt": prompt, "tokens": toks, "layers": layers}
    _MOE_CACHE.clear(); _MOE_CACHE[key] = out
    return out


_EXACT_CACHE: dict = {}


@app.get("/api/model/moe_expert_act")
@_locked
def model_moe_expert_act(layer: int, prompt: str = "The capital of France is", token: int = -1, use_stack: bool = True):
    """Every expert's hidden ("neuron") activations in one MoE layer for ONE token: act(gate(x)) * up(x), where x is the block's real
    input captured during a forward pass. Includes experts the router did not pick (what they WOULD compute). Matrix (experts, hidden), float16."""
    import base64
    import numpy as np
    import torch
    from transformers.activations import ACT2FN
    from intr_wrkbnch.core.gen import forward
    from intr_wrkbnch.core.structure import moe_info
    SESSION.require()
    key = (layer, prompt, token, use_stack, _model_state())
    if key in _EXACT_CACHE:
        return _EXACT_CACHE[key]
    L = SESSION.layers[layer]
    blk = next(((n, m, moe_info(m)) for n, m in L.named_children() if moe_info(m)), None)
    if blk is None:
        raise ValueError(f"layer {layer} is not a mixture-of-experts layer")
    _, mod, mi = blk
    got = {}
    h = mod.register_forward_pre_hook(lambda _m, a, kw=None: got.__setitem__("x", a[0].detach()))
    try:
        _, _, toks = forward(prompt, use_stack=use_stack)
    finally:
        h.remove()
    x = got["x"].reshape(-1, got["x"].shape[-1])
    t = max(0, min(token if token >= 0 else x.shape[0] - 1, x.shape[0] - 1))
    xt = x[t].float()
    act = ACT2FN[getattr(SESSION.model.config, "hidden_act", "silu")]
    ex = getattr(mod, mi["experts"])
    with torch.no_grad():
        if mi["fused"] and hasattr(ex, "gate_up_proj_bias"):                       # gpt-oss: (E, H, 2I) + bias, interleaved gate/up, clamped
            gu = torch.einsum("h,ehi->ei", xt, ex.gate_up_proj.float()) + ex.gate_up_proj_bias.float()
            hid = ex._apply_gate(gu)
        elif mi["fused"]:
            gu = ex.gate_up_proj.float()                                    # (E, 2I, H): gate rows then up rows
            g, u = torch.einsum("eih,h->ei", gu, xt).chunk(2, dim=-1)
            hid = act(g) * u
        else:
            rows = []
            for e in ex:
                gate = getattr(e, "gate_proj", None) or getattr(e, "w1", None)
                up = getattr(e, "up_proj", None) or getattr(e, "w3", None)
                if gate is None or up is None:
                    raise ValueError(f"cannot read the hidden activations of {type(e).__name__}")
                rows.append(act(gate(xt.to(gate.weight.dtype)).float()) * up(xt.to(up.weight.dtype)).float())
            hid = torch.stack(rows)
    a = hid.cpu().numpy()
    out = {"layer": layer, "token": t, "tokens": toks, "n_experts": int(a.shape[0]), "n": int(a.shape[1]),
           "absmax": float(np.abs(a).max()) or 1.0, "b64": base64.b64encode(a.astype(np.float16).tobytes()).decode()}
    _EXACT_CACHE.clear(); _EXACT_CACHE[key] = out
    return out


@app.get("/api/status")
def status():
    return {"model": SESSION.info(), "stack": STACK.user_view(), "tool_load_errors": _tools.LOAD_ERRORS,
            "active_loras": list(_lora.ACTIVE),
            "jobs": [j.view() for j in JOBS.values() if j.status == "running"]}


@app.get("/api/activity")
def activity():
    """Which decoder layer the model last entered, how long ago, and a forward-pass counter (scene layer glow)."""
    return SESSION.activity()


_NORM_CACHE: dict = {}
_NORM_TEXTS = ["The weather today is", "I went to the market and bought some bread.", "The capital of France is",
               "She opened the door and looked outside.", "Numbers like 3, 7 and 12 are", "In the morning we usually"]


@app.get("/api/resid_norm")
@_locked
def resid_norm(layer: int, site: str = "resid_post"):
    """Typical activation size at (layer, site): mean L2 norm over the tokens of a few neutral sentences (token 0 skipped,
    it is an attention sink with a huge norm), plain model, no stack. Used to turn 'coef' into 'x typical size' in forms.
    All layers of the site are measured in one pass per sentence and cached per model."""
    import torch
    from intr_wrkbnch.core.gen import forward
    SESSION.require()
    key = (SESSION.source, id(SESSION.model), tuple(_lora.ACTIVE), site)
    if key not in _NORM_CACHE:
        cap_keys = [(l, site) for l in range(SESSION.n_layers)]
        sums = [0.0] * SESSION.n_layers
        with torch.no_grad():
            for t in _NORM_TEXTS:
                _, cap, _ = forward(t, use_stack=False, capture=cap_keys)
                for l in range(SESSION.n_layers):
                    h = cap[(l, site)].float()
                    h = h[1:] if h.shape[0] > 1 else h
                    sums[l] += float(h.reshape(h.shape[0], -1).norm(dim=-1).mean())
        _NORM_CACHE[key] = [s / len(_NORM_TEXTS) for s in sums]
    norms = _NORM_CACHE[key]
    if not 0 <= layer < len(norms):
        raise HTTPException(400, f"layer {layer} out of range 0..{len(norms) - 1}")
    return {"layer": layer, "site": site, "norm": norms[layer], "n_texts": len(_NORM_TEXTS)}


@app.get("/api/tools")
def tools():
    return [t.schema() for t in TOOLS.values()]


@app.get("/api/help")
def help_text():
    """Long help per tool + the overview guide (intr_wrkbnch/tool_help.py); re-read on every call so edits show up."""
    import importlib
    try:
        from . import tool_help, lessons
        importlib.reload(tool_help)
        importlib.reload(lessons)
        try:
            ls = lessons.with_cached_runs()      # every step gets cached_run = newest matching done run id, or None
        except Exception:
            ls = lessons.LESSONS
        return {"tools": tool_help.HELP, "guide": tool_help.GUIDE, "lessons": ls}
    except Exception as e:
        return {"tools": {}, "guide": f"(help not available: {e})"}


@app.post("/api/run/{name}")
def run(name: str, inputs: dict = Body(default={})):
    if name not in TOOLS:
        raise HTTPException(404, f"unknown tool {name}")
    return run_tool(name, inputs)


@app.get("/api/jobs")
def jobs():
    return [j.view() for j in reversed(list(JOBS.values()))]


@app.get("/api/jobs/{jid}")
def job(jid: str):
    return JOBS[jid].view()


@app.delete("/api/jobs")
def jobs_clear():
    """Forget finished jobs (running ones stay; their results remain in the run log)."""
    done = [k for k, j in JOBS.items() if j.status != "running"]
    for k in done:
        JOBS.pop(k, None)
    return {"cleared": len(done)}


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    JOBS[jid].cancel = True
    return {"ok": True}


# ---------- stack ----------
@app.get("/api/stack")
def stack():
    return STACK.user_view()


@app.post("/api/stack/{iid}/toggle")
def stack_toggle(iid: int):
    with _model_free():
        STACK.toggle(iid)
    return STACK.describe()


@app.delete("/api/stack/{iid}")
def stack_remove(iid: int):
    with _model_free():
        STACK.remove(iid)
    return STACK.describe()


@app.delete("/api/stack")
def stack_clear():
    with _model_free():
        STACK.clear()
    return []


# ---------- runs ----------
@app.get("/api/runs")
def runs(limit: int = 100):
    return db.q("SELECT id,tool,status,summary,model,started,seconds FROM runs ORDER BY id DESC LIMIT ?", (limit,))


@app.get("/api/runs/{rid}")
def run_detail(rid: int):
    return get_run(rid)


_label_lock = threading.Lock()


@app.post("/api/runs/{rid}/label")
def label_reply(rid: int, body: dict = Body(...)):
    """Store one hand label (refusal_check, judge = self) in the run's result file."""
    with _label_lock:
        run = get_run(rid)
        if not run.get("result"):
            raise HTTPException(404, "this run has no stored result")
        res = judging.apply_label(run["result"], str(body.get("item")), body.get("label"))
        db.write_text_atomic(Path(run["result_path"]), _json.dumps(res))
    return res


@app.post("/api/runs/{rid}/replay")
def replay(rid: int):
    r = get_run(rid)
    return run_tool(r["tool"], r["inputs"])


# ---------- uploads / choices ----------
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = re.sub(r"[^\w.\-]", "_", os.path.basename(file.filename or "upload"))
    with open(db.DATA / "uploads" / name, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"file": name}


@app.get("/api/choices/{kind}")
def choices(kind: str):
    if kind == "builtins":
        return [{"value": k, "label": f"{k} — {v[1]}"} for k, v in D.BUILTINS.items()]
    if kind.startswith("datasets"):
        want = kind.split(":")[1] if ":" in kind else None
        return [{"value": d["name"], "label": f"{d['name']} ({d['kind']}, {d['n_rows'] if d['n_rows'] is not None else 'built on first use'})"}
                for d in D.list_all() if want in (None, d["kind"])]
    if kind == "uploads":
        return [{"value": p.name, "label": p.name} for p in sorted((db.DATA / "uploads").iterdir())]
    if kind.startswith("artifacts:"):
        # "artifacts:sae,transcoder" = several artifact types in one picker
        types = [t for t in kind.split(":", 1)[1].split(",") if t]
        return [{"value": a["id"], "label": f"#{a['id']} {a['name']}" + (f" [{a['type']}]" if len(types) > 1 else "")}
                for t in types for a in db.list_artifacts(t)]
    if kind == "layers":
        return [{"value": i, "label": str(i)} for i in range(SESSION.n_layers)] if SESSION.model else []
    if kind == "wdirs":
        out = [{"value": "random:0", "label": "random (seed 0)"}, {"value": "random:1", "label": "random (seed 1)"},
               {"value": "model:Qwen/Qwen3-0.6B-Base", "label": "model: Qwen3-0.6B-Base minus loaded (edit id)"},
               {"value": "grad:probe_words", "label": "grad: probe_words (edit dataset)"}]
        out += [{"value": f"wdir:{a['id']}", "label": f"wdir #{a['id']} {a['name']}"} for a in db.list_artifacts("wdir")]
        return out
    if kind == "sites":
        sites = ("resid_post", "resid_pre", "attn_out", "mlp_out", "attn_heads", "mlp_neurons")
        return [{"value": s, "label": s} for s in sites]
    if kind == "sites:transcoder":
        return [{"value": s, "label": s} for s in ("resid_pre", "attn_out", "mlp_in", "mlp_out", "resid_post")]
    if kind == "directions":
        out = [{"value": "random", "label": "random"}, {"value": "paste", "label": "paste numbers"}]
        out += [{"value": f"vector:{a['id']}", "label": f"vector #{a['id']} {a['name']}"} for a in db.list_artifacts("vector")]
        out += [{"value": f"sae:{a['id']}:0", "label": f"SAE #{a['id']} {a['name']} (edit :feature)"} for a in db.list_artifacts("sae")]
        return out
    raise HTTPException(404, kind)


@app.get("/api/artifacts/{aid}/download")
def artifact_download(aid: int):
    """Any artifact as a file: folders (SAEs) are zipped, single files served as-is."""
    a = db.get_artifact(aid)
    p = Path(a["path"])
    safe = re.sub(r"[^\w.\-]", "_", a["name"])
    if p.is_dir():
        out = db.DATA / "exports" / f"{a['type']}_{aid}_{safe}"
        out.parent.mkdir(exist_ok=True)
        zip_path = shutil.make_archive(str(out), "zip", root_dir=p)
        return FileResponse(zip_path, filename=os.path.basename(zip_path))
    return FileResponse(p, filename=f"{a['type']}_{aid}_{safe}{p.suffix}")


@app.get("/api/artifacts/{aid}/graph")
def artifact_graph(aid: int):
    """Read-only: a graph artifact's nodes + weighted edges (for drawing it on the model in the v2 scene)."""
    a = db.get_artifact(aid)
    if a["type"] != "graph":
        raise HTTPException(400, f"artifact {aid} is a {a['type']}, not a graph")
    return FileResponse(Path(a["path"]) / "graph.json", media_type="application/json")


@app.get("/api/artifacts/{aid}/trajectory")
def artifact_trajectory(aid: int):
    """Read-only: a saved trajectory set (lines drawn above the model in the v2 scene)."""
    a = db.get_artifact(aid)
    if a["type"] != "trajectory":
        raise HTTPException(400, f"artifact {aid} is a {a['type']}, not a trajectory set")
    return FileResponse(Path(a["path"]) / "set.json", media_type="application/json")


@app.get("/api/artifacts/{aid}/rotation")
def artifact_rotation(aid: int):
    """Read-only: a rotation artifact's per-layer metrics + 48x48 pooled tiles (|R-I| and |R|) for the 3D scene."""
    from intr_wrkbnch.core import rotation as RT
    ra = RT.RotationArtifact(aid)
    return {"id": aid, "config": ra.config, "metrics": ra.metrics, "layers": ra.layers(), "thumbs": RT.thumbs(aid)}


@app.get("/api/artifacts/{aid}/rotation/spheres")
def artifact_rotation_spheres(aid: int):
    """Read-only: cached planes/spheres (spheres.json) of a rotation artifact, or {"missing": true} until rotation_spheres has run."""
    from intr_wrkbnch.core import rotation as RT
    from intr_wrkbnch.core import rotplanes as RP
    d = RP.load_spheres(RT.RotationArtifact(aid).folder)
    return d if d is not None else {"missing": True}


@app.get("/api/artifacts/{aid}/rotation/{layer}/matrix")
def artifact_rotation_matrix(aid: int, layer: int):
    """The full d x d R of one layer as raw little-endian float16 (row-major), for the zoomable matrix view."""
    from fastapi.responses import Response
    from intr_wrkbnch.core import rotation as RT
    R = RT.RotationArtifact(aid).R(layer)
    return Response(R.numpy().astype("<f2").tobytes(), media_type="application/octet-stream", headers={"X-Dim": str(R.shape[0])})


@app.get("/api/artifacts/{aid}/rotation/compare")
def artifact_rotation_compare(aid: int, a: int, b: int, block: int = 8):
    from intr_wrkbnch.core import rotation as RT
    return RT.compare(aid, a, b, max(1, min(block, 64)))


@app.get("/api/artifacts/{aid}/rotation/{layer}")
def artifact_rotation_layer(aid: int, layer: int, kind: str = "rmi", block: int = 8):
    """One layer's R pooled over block x block cells (kind r | rmi | abs); block 1 = the full matrix."""
    from intr_wrkbnch.core import rotation as RT
    return RT.view(aid, layer, kind, max(1, min(block, 64)))


@app.delete("/api/artifacts/{aid}")
def artifact_delete(aid: int):
    from intr_wrkbnch.core import rotation as RT
    RT.forget(aid)
    db.delete_artifact(aid)
    return {"deleted": aid}


@app.get("/api/artifacts")
def artifacts(type: str | None = None):
    from intr_wrkbnch.core.moe_train import sync_models
    sync_models()
    return db.list_artifacts(type)


def _host() -> str:
    return os.environ.get("WB_HOST", "0.0.0.0")      # 0.0.0.0 = reachable from the local network


def main():
    """Standalone server: load WB_MODEL (unless WB_AUTOLOAD=0) and serve until stopped."""
    # jobs live in memory: a run still marked running in the log is from an earlier server process
    db.q("UPDATE runs SET status='interrupted' WHERE status='running'")
    port = int(os.environ.get("WB_PORT", 8770))
    if os.environ.get("WB_AUTOLOAD", "1") == "1":
        try:
            SESSION.load(os.environ.get("WB_MODEL", "Qwen/Qwen3-0.6B"))
            print("loaded", SESSION.info())
        except Exception as e:
            print("autoload failed:", e)
    uvicorn.run(app, host=_host(), port=port)


if __name__ == "__main__":
    main()
