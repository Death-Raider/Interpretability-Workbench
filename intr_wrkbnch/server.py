"""Interp Workbench server: the FastAPI app and its routes.

Start it with `python app.py`, `python -m intr_wrkbnch.server` or `interp-workbench` (after `pip install -e .`), then open
http://127.0.0.1:8770. From Python, `iwb.serve()` starts it on a background thread of your own process (see intr_wrkbnch/api.py)."""
from __future__ import annotations

import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import tools as _tools  # noqa: F401  (registers tools)
from .core import datasets as D
from .core import db
from .core import judging
from .core import persist
from .core import lora as _lora
from .tools import modelfile_tools as _mft
from .core.hooks import STACK
from .core.registry import JOBS, TOOLS, get_run, run_tool
from .core.session import SESSION, TEXT_SITES, UNET_SITES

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
    """Browsers must re-check our pages and JS/CSS on every load (etag -> 304 if unchanged), so UI updates show after a plain reload."""
    resp = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path in ("/", "/ui", "/classic"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.exception_handler(Exception)
async def _err(request, exc):
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)


@app.get("/")
@app.get("/ui")
def index():
    """The 3D interface (static/ui). /ui is the same page."""
    return FileResponse(STATIC / "ui" / "index.html")


@app.get("/v2")
def index_v2():
    """The old interface is gone: send its bookmarks to /."""
    return RedirectResponse("/", status_code=307)


@app.get("/classic")
def index_classic():
    return FileResponse(STATIC / "index.html")


@contextmanager
def _model_free(wait: float = 3.0):
    """Hold the model lock while a request reads, hooks or runs the model, or edits the stack. A job holds the lock while
    it runs and hooks are global to the model, so answer 'busy' instead of mixing into it (or tying up a server thread)."""
    end = time.time() + 60
    got = SESSION.lock.acquire(timeout=wait)
    while not got and not any(j.status == "running" for j in list(JOBS.values())) and time.time() < end:
        got = SESSION.lock.acquire(timeout=1.0)         # no job: another short read (slow on a model bigger than the GPU) - wait our turn
    if not got:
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


def _gives_back(fn):
    """Weight views: a streamed transformer unpacks a whole matrix on the GPU; its memory must not stay reserved, or the checks
    for what fits would see too little."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            if SESSION.kind == "dit" and str(SESSION.device).startswith("cuda"):
                import torch
                torch.cuda.empty_cache()
    return wrapper


def _needs_run(fn):
    """Endpoints that run the model: an open model file gets the view-only message."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if SESSION.kind == "file":
            raise HTTPException(400, str(SESSION.view_only()))
        return fn(*args, **kwargs)
    return wrapper


def _text_only(fn):
    """Endpoints that feed a prompt or read the unembedding."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if SESSION.kind == "dit":
            raise HTTPException(400, f"this is for language models: the loaded model is a {SESSION.dit_name} "
                                     "(see /api/dit/...)")
        return fn(*args, **kwargs)
    return wrapper


def _model_state():
    """What a cached forward pass depends on, besides its own arguments."""
    return (SESSION.source, id(SESSION.model), _lora.state_key(), str(STACK.describe()), getattr(SESSION, "image_version", 0))


@app.get("/api/model/structure")
def model_structure():
    """Real module tree of the loaded model in execution order (intr_wrkbnch/core/structure.py)."""
    from intr_wrkbnch.core.structure import structure
    return structure()


@app.get("/api/model/image")
def model_image(maxpx: int = 256, v: int | None = None):
    """The active image as the vision encoder sees it (processor-resized, PNG); 404 when none is set or the model is text-only.
    `v` is the image version (info()["image_version"]): it only busts the client's cache, the response is always the active image."""
    import io
    from fastapi.responses import Response
    if SESSION.model is None or not SESSION.is_vlm or SESSION.image is None:
        raise HTTPException(404, "no image is set")
    from intr_wrkbnch.core import visacts
    img = visacts.encoder_view(SESSION.image).copy()
    img.thumbnail((max(16, min(maxpx, 1024)),) * 2)
    buf = io.BytesIO(); img.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/dataset/image")
def dataset_image(name: str, file: str, maxpx: int = 320, raw: bool = False):
    """One picture of an image dataset by its display name (the "image" column of the feature tables), JPEG. By default it is shown as the
    vision encoder sees it (processor-resized / cropped), because the patch grid lies on exactly that; raw=1 gives the original."""
    import io
    from fastapi.responses import Response
    from intr_wrkbnch.core import visacts as VA
    if not D.is_images(name):
        raise HTTPException(404, f"{name!r} is not an image dataset")
    root = (db.DATA / "datasets").resolve()
    for r in D.rows(name):
        if file in (r.get("name"), Path(r["image"]).name):
            path = (root / r["image"]).resolve()
            if root not in path.parents or not path.is_file():
                raise HTTPException(404, f"picture {file!r} of {name!r} is missing on disk")
            img = VA.load_image(path)
            if not raw and SESSION.model is not None and SESSION.is_vlm and SESSION.processor is not None:
                img = VA.encoder_view(img)
            img.thumbnail((max(16, min(maxpx, 1024)),) * 2)
            buf = io.BytesIO(); img.save(buf, "JPEG", quality=88)
            return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})
    raise HTTPException(404, f"no picture {file!r} in dataset {name!r}")


class _FileView:
    """One tensor of an open model file, as the weight views see it: a 2-D view that is read only when asked for."""

    def __init__(self, name: str):
        mf = SESSION.model
        if name not in mf.names():
            from intr_wrkbnch.core.structure import file_names
            name = file_names().get(name, name)
        if name not in mf.names():
            raise ValueError(f"no parameter {name!r}")
        self.name, self.logical, self.dtype = name, tuple(mf.shape(name)), mf.fmt(name)
        n = _math.prod(self.logical)
        if not n:
            raise ValueError(f"{name} is empty")
        dims = list(self.logical)
        while len(dims) > 2 and dims[0] == 1:
            dims.pop(0)
        self.flat = len(dims) < 2                    # a vector
        self.shape = (1, n) if self.flat else (dims[0], n // dims[0])

    def grid(self):
        """A vector as the squarest A x B grid, like the norm weights of a loaded model."""
        if self.flat:
            n = self.shape[1]
            A = max(d for d in range(1, _math.isqrt(n) + 1) if n % d == 0)
            self.shape = (A, n // A)
        return self

    def dim(self):
        return 2

    def full(self):
        return SESSION.model.tensor(self.name).reshape(self.shape)

    def window(self, r0: int, r1: int):
        """Rows r0..r1 of the view; only those are read when the view's rows are the tensor's own."""
        if not self.flat and self.logical[0] == self.shape[0]:
            return SESSION.model.rows(self.name, r0, r1).reshape(-1, self.shape[1])
        return self.full()[r0:r1]


def _pid(p):
    """What tells one tensor's cached numbers from another's."""
    if isinstance(p, _FileView):
        return (SESSION.source, SESSION.image_version)
    return getattr(p, "cache_id", None) or id(p)


def _param(name: str):
    """A parameter by name. The 3D views name layer weights 'model.layers.N...'; other layouts (LLaVA's
    model.language_model.layers, GPT-2's transformer.h, ...) are mapped onto the loaded model's real layer path.
    part:text:5:mlp.fc1.weight = a weight of the text encoder or VAE beside the model."""
    if name.startswith("part:"):
        from intr_wrkbnch.core import parts
        _, part, layer, rest = name.split(":", 3)
        return parts.weight(part, int(layer), rest)
    params = dict(SESSION.model.named_parameters(remove_duplicate=False))
    p = params.get(name)
    if p is None:
        p = params.get(SESSION.real_name(name))
    if p is None and SESSION.kind == "dit":
        p = _stream_weight(SESSION.real_name(name))
    if p is None:
        raise ValueError(f"no parameter {name!r}")
    return p


def _stream_weight(name: str):
    """A compressed weight of a text-to-image transformer, unpacked for the weight views."""
    from intr_wrkbnch.core.stream import StreamLinear
    mod_path, _, leaf = name.rpartition(".")
    mod = dict(SESSION.model.named_modules()).get(mod_path)
    if leaf != "weight" or not isinstance(mod, StreamLinear):
        return None
    w = mod.weight
    w.cache_id = (mod_path, SESSION.source, SESSION.image_version)      # every call unpacks a new tensor
    return w


@app.get("/api/model/tensor")
@_locked
@_gives_back
def model_tensor(name: str, r0: int = 0, c0: int = 0, rows: int = 16, cols: int = 16):
    """A real slice of one parameter (rows x cols from (r0, c0)) plus whole-tensor stats. Read-only."""
    import torch
    if SESSION.kind == "file":
        return _file_slice(name, r0, c0, max(1, min(rows, 64)), max(1, min(cols, 64)))
    p = _param(name)
    t = p.detach()
    t2 = t if t.dim() == 2 else t.reshape(t.shape[0], -1) if t.dim() > 2 and (SESSION.has_units or name.startswith("part:")) else t.reshape(1, -1)
    rows, cols = max(1, min(rows, 64)), max(1, min(cols, 64))
    sl = t2[r0:r0 + rows, c0:c0 + cols].float().cpu()
    f = t.float()
    return {"name": name, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "r0": r0, "c0": c0,
            "values": sl.tolist(),
            "stats": {"mean": float(f.mean()), "std": float(f.std()), "min": float(f.min()), "max": float(f.max()),
                      "norm": float(torch.linalg.vector_norm(f))},
            "note": "values are the stored weights; LoRA adapters and stack edits are not merged into them"}


_STATS_CACHE: dict = {}


def _file_slice(name: str, r0: int, c0: int, rows: int, cols: int) -> dict:
    """model_tensor on an open file: the whole tensor is read once for its statistics, later windows read only their rows."""
    import torch
    v = _FileView(name)
    key, full = (v.name, _pid(v)), None
    if key not in _STATS_CACHE:
        f = full = v.full()
        if len(_STATS_CACHE) > 512:
            _STATS_CACHE.clear()
        _STATS_CACHE[key] = {"mean": float(f.mean()), "std": float(f.std()) if f.numel() > 1 else 0.0, "min": float(f.min()),
                             "max": float(f.max()), "norm": float(torch.linalg.vector_norm(f))}
    r = max(0, min(r0, v.shape[0]))
    sl = (full[r:r + rows] if full is not None else v.window(r, min(r + rows, v.shape[0])))[:, c0:c0 + cols]
    return {"name": name, "shape": list(v.logical), "dtype": v.dtype, "r0": r0, "c0": c0, "values": sl.tolist(),
            "stats": _STATS_CACHE[key], "note": f"values are read from {Path(SESSION.source).name}, unpacked to float32"}


_SCALE_CACHE: dict = {}


def _tensor_scale(key, t2):
    """(scale, absmax) of a whole 2-D tensor: scale = 99.9th percentile of |w| (sampled for huge tensors), absmax = exact. Computed once per tensor,
    so a heatmap's colour scale never depends on which region is on screen."""
    import torch
    if key in _SCALE_CACHE:
        return _SCALE_CACHE[key]
    mn, mx = torch.aminmax(t2)
    absmax = max(abs(float(mn)), abs(float(mx))) or 1.0
    flat = t2.reshape(-1)
    scale = _qs(flat, [0.999], True)[0] if flat.numel() else absmax
    if not scale > 0:
        scale = absmax
    if len(_SCALE_CACHE) > 256:
        _SCALE_CACHE.clear()
    _SCALE_CACHE[key] = (scale, absmax)
    return scale, absmax


def _pool_mean(reg, fy, fx, thr=0.0):
    """Block-average a 2-D region by (fy, fx): returns (mean of w, mean of |w|, fraction of block with |w| >= thr or None, exact count of weights with |w| >= thr),
    the first three float32 tensors. Partial blocks at the edge average only the real entries. Works in row bands so a 128256 x 2048 matrix never needs one big float copy."""
    import torch
    import torch.nn.functional as F
    rows, cols = reg.shape
    band = fy * max(1, int(16e6) // max(1, fy * cols))
    ms, ma, mf, n_ge = [], [], [], 0
    for i in range(0, rows, band):
        x = reg[i:i + band].float()[None, None]
        pool = lambda z: F.avg_pool2d(z, (fy, fx), (fy, fx), ceil_mode=True)[0, 0]
        ms.append(pool(x)); ax = x.abs(); ma.append(pool(ax))
        if thr > 0:
            ge = ax >= thr
            n_ge += int(ge.sum()); mf.append(pool(ge.float()))
    return torch.cat(ms), torch.cat(ma), (torch.cat(mf) if thr > 0 else None), n_ge


_BSTAT_CACHE: dict = {}


def _qs(x, qs, absval=False):
    """Quantiles of a tensor on ITS OWN device, as python floats. torch.quantile rejects > 16M elements, so a big tensor is reduced to a deterministic
    pseudo-random subsample of <= 2M values (fixed seed; a strided sample could alias with the matrix width)."""
    import torch
    x = x.reshape(-1)
    n = x.numel()
    if n == 0:
        return [0.0] * len(qs)
    if n > 2_000_000:                                   # subsample BEFORE .float(): a 262M-element bf16 tensor must not be copied whole
        g = torch.Generator(device="cpu"); g.manual_seed(1234)
        x = x[torch.randint(0, n, (2_000_000,), generator=g).to(x.device)]
    x = x.float()
    if absval:
        x = x.abs()
    return [float(v) for v in torch.quantile(x, torch.tensor(qs, dtype=x.dtype, device=x.device)).cpu()]


def _whole_pool(t2, fy, fx, thr):
    """_pool_mean over the WHOLE tensor at one downsample factor. A tensor over 6e7 weights is sampled in evenly spaced chunks of 64 block-rows."""
    import torch
    R, C = t2.shape
    if R * C <= 6e7:
        return _pool_mean(t2, fy, fx, thr)
    step = 64 * fy
    n_chunks = max(1, int(6e7) // (step * C))
    starts = sorted({(i * (-(-R // step))) // n_chunks * step for i in range(n_chunks)})
    parts = [_pool_mean(t2[a:a + step], fy, fx, thr) for a in starts]
    return (torch.cat([q[0] for q in parts]), torch.cat([q[1] for q in parts]), (torch.cat([q[2] for q in parts]) if thr > 0 else None), 0)


def _block_stats(key, t2, fy, fx, thr):
    """Colour scales of a whole tensor AT ONE DOWNSAMPLE FACTOR, so a zoomed-out view has real contrast and does not change when panning.
    blo/bhi = 2nd / 99.5th percentile of the block mean|w|; vscale = 99.5th percentile of |block mean w| (signed means cancel, so they are far smaller);
    fmed/fhi (only when thr > 0) = median / 99.5th percentile of the per-block fraction of weights with |w| >= thr. Cached per (tensor, factor[, thr])."""
    k = (key, fy, fx)
    if k not in _BSTAT_CACHE:
        v, m, _, _ = _whole_pool(t2, fy, fx, 0.0)
        blo, bhi = _qs(m, [0.02, 0.995]); (vs,) = _qs(v, [0.995], True)
        if len(_BSTAT_CACHE) > 512:
            _BSTAT_CACHE.clear()
        _BSTAT_CACHE[k] = {"blo": blo, "bhi": bhi if bhi > blo else blo + 1e-12, "vscale": vs if vs > 0 else bhi}
    out = dict(_BSTAT_CACHE[k])
    if thr > 0:
        kf = (key, fy, fx, float(f"{thr:.6g}"))
        if kf not in _BSTAT_CACHE:
            _, _, fr, _ = _whole_pool(t2, fy, fx, thr)
            med, hi = _qs(fr, [0.5, 0.995])
            if not hi > med:
                hi = max(float(fr.max()), med + 1e-6)
            _BSTAT_CACHE[kf] = {"fmed": med, "fhi": hi}
        out.update(_BSTAT_CACHE[kf])
    return out


def _view2d(name: str, expert: int):
    """(parameter, the tensor shown, its 2-D view): what the weight views draw for a parameter name."""
    if SESSION.kind == "file":
        v = _FileView(name).grid()
        return v, v, v
    p = _param(name)
    t = p.detach()
    if t.dim() > 2 and name.startswith("part:"):    # a convolution of the VAE, also the 3-D kind
        return p, t, t.reshape(t.shape[0], -1)
    if t.dim() == 3:                                # fused expert weights (E, out, in): one expert's matrix
        e = max(0, min(expert if expert >= 0 else 0, t.shape[0] - 1))
        t = t[e]
    if t.dim() == 2:
        return p, t, t
    if t.dim() == 4 and SESSION.has_units:          # a conv weight: out x (in*kh*kw)
        return p, t, t.reshape(t.shape[0], -1)
    n = t.numel()                                   # a vector (norm weight, bias) is shown as the squarest A x B grid
    A = max(d for d in range(1, int(_math.isqrt(n)) + 1) if n % d == 0)
    return p, t, t.reshape(A, n // A)


_TOP_CACHE: dict = {}


@app.get("/api/model/tensor_top")
@_locked
@_gives_back
def model_tensor_top(name: str, expert: int = -1, k: int = 8):
    """Where to look in one weight matrix (the same 2-D view as tensor_img): the k largest |w| as [row, col, value], the k rows and columns with the
    largest L2 norm, the median row / column norm and the mean |w|. Computed on the tensor's device in row chunks. Read-only."""
    import torch
    p, _, t2 = _view2d(name, expert)
    k = max(1, min(k, 64))
    key = (name, expert if p.dim() == 3 else -1, _pid(p), getattr(p, "_version", 0), k)       # _version moves when the weights are changed in place
    if key in _TOP_CACHE:
        return _TOP_CACHE[key]
    if isinstance(t2, _FileView):
        t2 = t2.full()
    R, C = t2.shape
    step = max(1, int(4e6) // C)
    best = where = None
    rows, col_sq, total = [], None, 0.0
    for a in range(0, R, step):
        x = t2[a:a + step].float()
        ax = x.abs()
        v, i = ax.reshape(-1).topk(min(k, ax.numel()))
        i = i + a * C
        best, where = (v, i) if best is None else (torch.cat([best, v]), torch.cat([where, i]))
        if best.numel() > k:
            best, j = best.topk(k)
            where = where[j]
        sq = x * x
        rows.append(sq.sum(1).sqrt())
        part = sq.sum(0, dtype=torch.float32 if x.device.type == "mps" else torch.float64)   # hundreds of thousands of rows add up here
        col_sq = part if col_sq is None else col_sq + part
        total += float(ax.sum())
    rows, cols = torch.cat(rows), col_sq.sqrt()

    def strongest(x):
        v, i = x.topk(min(k, x.numel()))
        return [[int(j), float(n)] for j, n in zip(i.tolist(), v.tolist())]

    out = {"name": name, "view": [int(R), int(C)],
           "weights": [[j // C, j % C, float(t2[j // C, j % C])] for j in where.tolist()],
           "rows": strongest(rows), "cols": strongest(cols),
           "row_median": float(rows.median()), "col_median": float(cols.median()), "mean_abs": total / (R * C)}
    if len(_TOP_CACHE) > 128:
        _TOP_CACHE.clear()
    _TOP_CACHE[key] = out
    return out


@app.get("/api/model/tensor_img")
@_locked
@_gives_back
def model_tensor_img(name: str, r0: int = 0, c0: int = 0, rows: int = 0, cols: int = 0, maxpx: int = 512, expert: int = -1, mode: str = "max", thr: float = 0.0):
    """A region of one 2-D parameter as at most maxpx x maxpx values (float16, base64); f == 1 means every pixel is one exact weight.
    mode="max" (scene thumbnails): each block f x f is reduced to its largest-|value| entry. mode="mean" (the weight inspector): each block is
    AVERAGED, so a zoomed-out view is a blurred version of the zoomed-in one; b64 = mean of w, mag = mean of |w|, and when thr > 0 also frac =
    fraction of the block with |w| >= thr (uint8, 0..255). "scale" (99.9th percentile of |w|) and "gmax" (exact max) describe the WHOLE tensor and
    are the same for every region. For blocks, "blo"/"bhi" (percentiles of block mean|w|), "vscale" (of |block mean w|) and "fmed"/"fhi" (of the block
    fractions) are the whole-tensor scales AT THIS FACTOR (at factor 1: 0/scale/scale), so colours do not change when panning. "n_ge" = exact count of
    weights in the region with |w| >= thr, "n_tot" = weights in the region. Read-only."""
    import base64
    import numpy as np
    import torch
    p, t, t2 = _view2d(name, expert)
    R, C = t2.shape
    r0, c0 = max(0, min(r0, R - 1)), max(0, min(c0, C - 1))
    rows = R - r0 if rows <= 0 else min(rows, R - r0)
    cols = C - c0 if cols <= 0 else min(cols, C - c0)
    maxpx = max(16, min(maxpx, 1024))
    fy, fx = max(1, -(-rows // maxpx)), max(1, -(-cols // maxpx))     # each axis reduced on its own, so a 128256 x 2048 matrix is not squeezed to 2 px wide
    f = max(fy, fx) if fy == fx else 0
    key = (name, int(expert), _pid(p), tuple(t2.shape))
    if isinstance(t2, _FileView) and key in _SCALE_CACHE and not (mode == "mean" and (fy > 1 or fx > 1)):
        reg = t2.window(r0, r0 + rows)[:, c0:c0 + cols]          # a small window of a file: read just its rows
    else:
        if isinstance(t2, _FileView):
            t2 = t2.full()
        reg = t2[r0:r0 + rows, c0:c0 + cols]
    scale, gmax = _tensor_scale(key, t2)
    res = {"name": name, "shape": list(getattr(t, "logical", t.shape)), "expert": expert if p.dim() == 3 else None, "n_experts": int(p.shape[0]) if p.dim() == 3 else None, "view": [int(R), int(C)], "dtype": str(t.dtype).replace("torch.", ""), "r0": r0, "c0": c0, "rows": rows, "cols": cols,
           "f": f if fy == fx else max(fy, fx), "fy": fy, "fx": fx, "scale": scale, "gmax": gmax}
    if mode == "mean":
        thr = float(thr)
        if fy == 1 and fx == 1:
            v = reg.float(); m = v.abs(); fr = (m >= thr).float() if thr > 0 else None; n_ge = int((m >= thr).sum()) if thr > 0 else 0
            res.update({"blo": 0.0, "bhi": scale, "vscale": scale, "fmed": 0.0, "fhi": 1.0})
        else:
            v, m, fr, n_ge = _pool_mean(reg, fy, fx, thr)
            res.update(_block_stats(key, t2, fy, fx, thr))
        a = v.cpu().numpy()
        res.update({"h": int(a.shape[0]), "w": int(a.shape[1]), "absmax": gmax, "thr": thr, "n_ge": int(n_ge), "n_tot": int(rows * cols), "b64": base64.b64encode(a.astype(np.float16).tobytes()).decode(),
                    "mag": base64.b64encode(m.cpu().numpy().astype(np.float16).tobytes()).decode()})
        if fr is not None:
            res["frac"] = base64.b64encode((fr.cpu().numpy() * 255 + .5).astype(np.uint8).tobytes()).decode()
        return res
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
    res.update({"h": int(a.shape[0]), "w": int(a.shape[1]), "absmax": mx, "b64": base64.b64encode(a.astype(np.float16).tobytes()).decode()})
    return res


_ACT_CACHE: dict = {}


def _pool_abs(v, k: int = 2048):
    """A vector as at most k values: each block of neighbours keeps its largest-|value| entry. -> numpy."""
    import torch
    v = v.float()
    f = max(1, -(-v.numel() // k))
    v = torch.cat([v, torch.zeros((-v.numel()) % f)]).reshape(-1, f)
    return v.gather(-1, v.abs().argmax(-1, keepdim=True)).squeeze(-1).numpy()


@app.get("/api/model/act_img")
@_locked
@_needs_run
@_text_only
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

    pool = lambda v: _pool_abs(v[-1])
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
@_needs_run
@_text_only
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


_UNIT_CACHE: dict = {}


@app.get("/api/model/unit_tokens")
@_locked
@_needs_run
@_text_only
def model_unit_tokens(layer: int, unit: int, site: str = "mlp_neurons", k: int = 8):
    """The tokens one MLP neuron writes toward / against: its column of the MLP down projection (times the weight of the norm applied to the MLP
    output before it is added, where the model has one), read through the unembedding the way direction_tokens does it. Stored weights only."""
    import torch
    from intr_wrkbnch.core.structure import moe_router
    from intr_wrkbnch.tools.inspect_tools import _tok
    if site != "mlp_neurons":
        raise HTTPException(400, f"site must be mlp_neurons (got {site})")
    if not 0 <= layer < SESSION.n_layers:
        raise HTTPException(400, f"layer {layer} out of range (0-{SESSION.n_layers - 1})")
    try:
        if moe_router(layer)[1]:
            raise ValueError("mixture of experts")
        down = SESSION.module_for(layer, "mlp_neurons")
    except Exception:
        raise HTTPException(400, f"layer {layer} has no single MLP down projection (mixture of experts?): its neurons cannot be read one by one")
    k = max(1, min(k, 64))
    key = (layer, unit, k, _model_state())
    if key in _UNIT_CACHE:
        return _UNIT_CACHE[key]
    weight = down.weight.detach()
    if type(down).__name__ == "Conv1D":                 # GPT-2 stores (in, out)
        weight = weight.t()
    if not 0 <= unit < weight.shape[1]:
        raise HTTPException(400, f"neuron {unit} out of range (0-{weight.shape[1] - 1})")
    v = weight[:, unit].float()
    length = float(v.norm())
    note = "from the stored weights (Stack edits and the final norm are not applied)"
    block = SESSION.layers[layer]
    # only a norm AFTER the MLP (Gemma, OLMo 2, GLM-4); Llama / Qwen's post_attention_layernorm comes before it
    post = next((n for n in ("post_feedforward_layernorm", "post_mlp_layernorm") if getattr(getattr(block, n, None), "weight", None) is not None), None)
    if post:
        w = getattr(block, post).weight
        with torch.no_grad():      # an RMS norm of ones is its scale (Gemma 2/3 store it as weight = scale - 1)
            v = v * getattr(block, post)(torch.ones(1, len(v), device=w.device, dtype=w.dtype))[0].float().to(v.device)
        note += f"; includes the {post} scale"
    W = SESSION.unembed.weight
    with torch.no_grad():
        scores = (W @ v.to(W.device, W.dtype)).float().cpu()
    n = min(k, scores.numel())
    hi, hi_i = scores.topk(n)
    lo, lo_i = (-scores).topk(n)
    out = {"layer": layer, "unit": unit, "norm": length,
           "top": [{"t": _tok(i), "v": float(s)} for s, i in zip(hi.tolist(), hi_i.tolist())],
           "bottom": [{"t": _tok(i), "v": float(-s)} for s, i in zip(lo.tolist(), lo_i.tolist())], "note": note}
    if len(_UNIT_CACHE) > 512:
        _UNIT_CACHE.clear()
    _UNIT_CACHE[key] = out
    return out


_RES_CACHE: dict = {}


@app.get("/api/model/resid_img")
@_locked
@_needs_run
@_text_only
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
@_needs_run
@_text_only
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


def _vis_grid(pg, T: int):
    """(patch grid, note) of the active image: the tower's own (rows, cols), else the square one, else a 1xT strip."""
    from intr_wrkbnch.core import visacts
    grid = pg or visacts.grid_of(T)
    return (grid, None) if grid else ((1, T), f"the vision tower has {T} patches and no square grid: shown as a 1x{T} strip")


def _need_image():
    if SESSION.model is None or not SESSION.is_vlm:
        raise HTTPException(400, "the loaded model is not a vision-language model: it has no vision encoder")
    if SESSION.image is None:
        raise HTTPException(400, "no image is set: upload or set an image first")


_VIS_UNIT_SITES = ("vis_mlp_neurons", "vis_attn_heads")
_VIS_UNIT_CAP = 400 << 20       # most bytes of per-patch unit activations kept for all blocks together
_VIS_UNITS: dict = {}           # the last vision run's units (visacts.unit_run), shared by vis_site_out, vis_unit_map and vis_act_img


def _vis_units(use_stack: bool, key_needed=None) -> dict:
    """The cached tower run for the active image. key_needed = (block, site) whose per-patch values are wanted, None = only the
    per-unit strongest values. All blocks' per-patch values are kept when they fit in _VIS_UNIT_CAP, else only the asked block's."""
    from intr_wrkbnch.core import visacts
    key = (getattr(SESSION, "image_version", 0), use_stack, _model_state())
    if _VIS_UNITS.get("key") == key and (key_needed is None or key_needed in _VIS_UNITS["A"]):
        return _VIS_UNITS
    dims = {}
    for s in _VIS_UNIT_SITES:
        try:
            dims[s] = SESSION.site_dim(s)
        except (ValueError, AttributeError):
            pass
    n = len(SESSION.vision_layers)
    sites = [(l, s) for l in range(n) for s in dims]
    enc = SESSION._image_enc()
    grids = visacts.patch_grids(enc[0]) if enc else None
    ps, sz = visacts.patch_dims()
    T = grids[0][0] * grids[0][1] if grids else (sz // ps) ** 2 if ps and sz else 4096
    fits = n * T * sum(dims.values()) * 2 <= _VIS_UNIT_CAP
    full = set(sites) if fits else {k for k in sites if key_needed and k[0] == key_needed[0]}
    _VIS_UNITS.clear()
    try:
        got = visacts.unit_run(sites, full, use_stack=use_stack)
    except ValueError as e:
        raise HTTPException(400, f"the vision units are not available for this vision tower: {e}")
    _VIS_UNITS.update(got, key=key)
    return _VIS_UNITS


def _unit_grid(U: dict, site: str, T: int):
    """_vis_grid for a block site; the projector has its own (merged / pooled) grid of image tokens."""
    if site != "proj_out":
        return _vis_grid(U["grid"], T)
    pg = SESSION.image_grid()
    return _vis_grid(pg if pg and pg[0] * pg[1] == T else None, T)


def _vis_unit_args(layer: int, site: str) -> None:
    _need_image()
    if site == "proj_out":
        if layer != 0:
            raise HTTPException(400, "the projector is not a block: use layer 0")
        return
    if site not in _VIS_UNIT_SITES:
        raise HTTPException(400, f"site must be {' or '.join(_VIS_UNIT_SITES)} or proj_out (got {site})")
    n = len(SESSION.vision_layers)
    if not 0 <= layer < n:
        raise HTTPException(400, f"vision block {layer} out of range (0-{n - 1})")
    try:
        SESSION.module_for(layer, site)
    except ValueError as e:
        raise HTTPException(400, str(e))


def _b64(v, dtype) -> str:
    import base64
    import numpy as np
    return base64.b64encode(np.ascontiguousarray(v, dtype=dtype).tobytes()).decode()


@app.get("/api/model/vis_site_out")
@_locked
@_needs_run
def model_vis_site_out(layer: int, site: str = "vis_mlp_neurons", patch: str = "max", use_stack: bool = True):
    """The vision counterpart of site_out, for the ACTIVE image: one value per unit of one vision block (vis_mlp_neurons = input of the MLP
    down projection, vis_attn_heads = input of the attention output projection, n_heads x head_dim), or with layer 0 per dim of the
    projector's output (proj_out, whose "patches" are the image tokens the language model gets). patch = "max" (signed largest |value|
    over the patches), "mean" (signed mean) or "r,c" (that patch; "position" is then its index for a Stack edit's positions)."""
    import numpy as np
    from intr_wrkbnch.core import visacts
    _vis_unit_args(layer, site)
    want = None
    if patch.strip() not in ("max", "mean"):
        try:
            want = tuple(int(x) for x in patch.split(","))
            assert len(want) == 2
        except (ValueError, AssertionError):
            raise HTTPException(400, f"patch must be 'max', 'mean' or 'row,col', got {patch!r}")
    U = _vis_units(use_stack, (layer, site))
    A = U["A"][(layer, site)].float()
    grid, note = _unit_grid(U, site, len(A))
    R, C = grid
    if want:
        r, c = want
        if not (0 <= r < R and 0 <= c < C):
            raise HTTPException(400, f"patch ({r},{c}) is outside the {R}x{C} patch grid")
        v = A[r * C + c]
    else:
        v = A.mean(0) if patch.strip() == "mean" else visacts._strongest(A)
    v = v.numpy()
    nh, hd = SESSION.vision_heads()
    return {"layer": layer, "site": site, "n": int(v.shape[0]), "b64": _b64(v, np.float16), "absmax": float(np.abs(v).max()) or 1.0,
            "grid": [R, C], "grid_note": note, "patch": list(want) if want else patch.strip(),
            **({"position": int(U["proj_pos" if site == "proj_out" else "pos"][want[0] * C + want[1]])} if want else {}),
            "patch_px": visacts.patch_dims()[0], "image": SESSION.image_name, "image_version": getattr(SESSION, "image_version", 0),
            "n_heads": nh, "head_dim": hd}


@app.get("/api/model/vis_unit_map")
@_locked
@_needs_run
def model_vis_unit_map(layer: int, unit: int, site: str = "vis_mlp_neurons", use_stack: bool = True):
    """One unit's value at every patch of the active image (float32, rows x cols row-major), from the same cached run as vis_site_out.
    max = the value with the largest |value| (sign kept), argmax its [row, col], p99 = 99th percentile of |value|, share = the
    share of patches with |value| above half of |max|."""
    import numpy as np
    _vis_unit_args(layer, site)
    n = SESSION.site_dim(site)
    if not 0 <= unit < n:
        raise HTTPException(400, f"unit {unit} out of range (0-{n - 1})")
    U = _vis_units(use_stack, (layer, site))
    v = U["A"][(layer, site)][:, unit].float().numpy()
    grid, note = _unit_grid(U, site, len(v))
    a = np.abs(v)
    i = int(a.argmax())
    return {"layer": layer, "site": site, "unit": unit, "grid": list(grid), "grid_note": note, "b64": _b64(v, np.float32),
            "p99": float(np.percentile(a, 99)), "max": float(v[i]), "argmax": list(divmod(i, grid[1])),
            "share": float((a > .5 * a[i]).mean()), "image_version": getattr(SESSION, "image_version", 0)}


@app.get("/api/model/vis_act_img")
@_locked
@_needs_run
def model_vis_act_img(use_stack: bool = True):
    """act_img for the vision encoder, for the "see through" view: per block the attention head inputs and the MLP neurons, each the
    signed largest over the image's patches, pooled to <= 2048 values (heads: pooled inside each head), plus the projector's output."""
    import numpy as np
    _need_image()
    U = _vis_units(use_stack)
    nh = SESSION.vision_heads()[0]

    def pack(a, extra=None):
        return {"n": int(a.shape[0]), "absmax": float(np.abs(a).max()) or 1.0, "b64": _b64(a, np.float16), **(extra or {})}
    layers = []
    for l in range(len(SESSION.vision_layers)):
        row = {}
        for site in _VIS_UNIT_SITES:
            v = U["R"].get((l, site))
            if v is None:
                continue
            if site == "vis_attn_heads" and nh and v.numel() % nh == 0:
                a = np.concatenate([_pool_abs(h, max(1, 2048 // nh)) for h in v.reshape(nh, -1)])
                row[site] = pack(a, {"n_heads": nh, "head_dim": len(a) // nh})
            else:
                row[site] = pack(_pool_abs(v))
        layers.append(row)
    return {"layers": layers, "proj": None if U["proj"] is None else pack(_pool_abs(U["proj"])), "image_version": getattr(SESSION, "image_version", 0)}


_VIS_RESID_ACTS: dict = {}      # the last run's vision residuals of every patch (about 120 MB for Gemma 4 E2B)
_VIS_RESID_CACHE: dict = {}


@app.get("/api/model/vis_resid")
@_locked
@_needs_run
def model_vis_resid(patch: str = "", use_stack: bool = True):
    """The residual stream of the VISION encoder for the active image (vision-language models): runs only the vision tower
    (+ projector) once. Per block K: the per-patch L2 norm map of vis_resid_post (float32, R*C, row-major) and the d-dim residual
    vector of ONE patch; the same for the embeddings (vis_resid_pre of block 0) and the projector output. `patch` = "row,col" in the
    vision grid; empty = the patch with the largest final-block norm among the non-outliers (norm <= 4x the median), else the centre.
    Towers without a square patch grid get a 1xN strip (grid_note says so). Honours the Stack when use_stack."""
    import base64
    import numpy as np
    from intr_wrkbnch.core import visacts
    if SESSION.model is None or not SESSION.is_vlm:
        raise HTTPException(400, "the loaded model is not a vision-language model: it has no vision encoder residual stream")
    if SESSION.image is None:
        raise HTTPException(400, "no image is set: upload or set an image first")
    want = None
    if patch.strip():
        try:
            want = tuple(int(x) for x in patch.replace(";", ",").split(","))
            assert len(want) == 2
        except (ValueError, AssertionError):
            raise HTTPException(400, f"patch must be 'row,col' (two integers), got {patch!r}")
    key = (getattr(SESSION, "image_version", 0), use_stack, _model_state(), want)
    if key in _VIS_RESID_CACHE:
        return _VIS_RESID_CACHE[key]
    n = len(SESSION.vision_layers)
    keys = [(0, "vis_resid_pre")] + [(l, "vis_resid_post") for l in range(n)] + [(0, "proj_out")]
    if _VIS_RESID_ACTS.get("key") != key[:3]:                              # one run holds every patch: picking another patch does not run the tower again
        _VIS_RESID_ACTS.clear()
        try:
            cap, pg = visacts.run_active(keys, use_stack=use_stack)        # pg: patchified towers' (rows, cols)
        except ValueError as e:
            raise HTTPException(400, f"vision residuals are not available for this vision tower: {e}")
        _VIS_RESID_ACTS.update(key=key[:3], pg=pg, A={k: v.float().numpy() for k, v in cap.items()})      # key -> (T, d), CLS / padding dropped
    A, pgrid_vis = _VIS_RESID_ACTS["A"], _VIS_RESID_ACTS["pg"]
    emb, post, proj = A[(0, "vis_resid_pre")], [A[(l, "vis_resid_post")] for l in range(n)], A[(0, "proj_out")]
    T, Tp, d = post[-1].shape[0], proj.shape[0], int(post[-1].shape[1])
    grid, note = _vis_grid(pgrid_vis, T)
    pg = SESSION.image_grid()
    pgrid = pg if pg and pg[0] * pg[1] == Tp else (visacts.grid_of(Tp) or (1, Tp))
    R, C = grid
    # which patch
    last = np.linalg.norm(post[-1], axis=1)
    if want is not None:
        r, c = want
        if not (0 <= r < R and 0 <= c < C):
            raise HTTPException(400, f"patch ({r},{c}) is outside the {R}x{C} patch grid")
        basis = "chosen by the client"
    else:
        out = visacts.norm_outliers(last)
        ok = np.where(~out, last, -1.0)
        if ok.max() > 0:
            i = int(ok.argmax()); basis = f"largest final-block norm among the non-outlier patches ({int(out.sum())} outliers > 4x the median skipped)"
        else:
            i = (R // 2) * C + C // 2; basis = "the centre patch (every patch is an outlier)"
        r, c = divmod(i, C)
    idx = r * C + c
    pidx = visacts.token_of_patch(idx, (R, C), pgrid, T, Tp)
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()
    p99 = lambda a: float(np.percentile(np.abs(a), 99)) or 1.0

    def level(a, extra=None):
        nm = np.linalg.norm(a, axis=1)
        return {**(extra or {}), "norm_map_b64": b64(nm), "p99": p99(nm), "mean": float(nm.mean()), "max": float(nm.max())}

    def vector(a, i, extra=None):
        v = a[i]
        return {**(extra or {}), "b64": b64(v), "p99": p99(v), "norm": float(np.linalg.norm(v)), "d": int(v.shape[0]),
                "patch": list(divmod(i, (pgrid if a is proj else grid)[1]))}

    out = {"grid": [R, C], "proj_grid": list(pgrid), "d": d, "grid_note": note, "patch": [r, c], "patch_basis": basis, "patch_user": want is not None,
           "patch_px": visacts.patch_dims()[0], "image_px": visacts.patch_dims()[1], "use_stack": use_stack,
           "image": SESSION.image_name, "image_version": getattr(SESSION, "image_version", 0),
           "embed": level(emb, {"index": -1}), "embed_vector": vector(emb, idx, {"index": -1}),
           "blocks": [level(post[k], {"index": k}) for k in range(n)], "vectors": [vector(post[k], idx, {"index": k}) for k in range(n)],
           "proj": level(proj, {"grid": list(pgrid)}), "proj_vector": vector(proj, pidx, {"d": int(proj.shape[1])})}
    out["proj_vector"]["d"] = int(proj.shape[1])
    if len(_VIS_RESID_CACHE) >= 8:
        _VIS_RESID_CACHE.pop(next(iter(_VIS_RESID_CACHE)))
    _VIS_RESID_CACHE[key] = out
    return out


_MOE_CACHE: dict = {}


@app.get("/api/model/moe_routing")
@_locked
@_needs_run
@_text_only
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
@_needs_run
@_text_only
def model_moe_expert_act(layer: int, prompt: str = "The capital of France is", token: int = -1, use_stack: bool = True, expert: int = -1):
    """Every expert's hidden ("neuron") activations in one MoE layer for ONE token: act(gate(x)) * up(x), where x is the block's real
    input captured during a forward pass. Includes experts the router did not pick (what they WOULD compute). Matrix (experts, hidden), float16.
    With the Stack, the units scaled by expert_scale items are shown scaled. expert >= 0: that one expert for every token instead (the last 64),
    matrix (tokens, hidden) as /api/model/site_out returns it, plus routed: per token the routing weight it was sent to this expert with, or null."""
    import base64
    import numpy as np
    import torch
    from intr_wrkbnch.core.experts import expert_unit, experts_of
    from intr_wrkbnch.core.gen import forward
    SESSION.require()
    key = (layer, prompt, token, use_stack, expert, _model_state())
    if key in _EXACT_CACHE:
        return _EXACT_CACHE[key]
    ex, mi = experts_of(layer)
    which = [expert] if expert >= 0 else list(range(mi["num_experts"]))
    units = [expert_unit(layer, e) for e in which]
    got = {}

    def grab(_m, args):                    # during the run: weight edits are in place and token positions are known
        x = args[0].reshape(-1, args[0].shape[-1])
        T = x.shape[0]
        t = max(0, min(token if token >= 0 else T - 1, T - 1))
        rows = slice(max(0, T - 64), T) if expert >= 0 else slice(t, t + 1)
        hid = []
        for e, u in zip(which, units):
            a = u.hidden(x[rows])
            ivs = [iv for iv in STACK.stack if use_stack and iv.enabled and iv.kind == "expert_scale"
                   and iv.layer == layer and int(iv.params["expert"]) == e]
            if ivs:
                a = a * STACK.expert_factors(ivs, u.n, T, a.device)[rows]
            hid.append(a.cpu())
        got.update(t=t, first=rows.start, hid=torch.stack(hid), idx=args[1].reshape(T, -1).cpu(), w=args[2].reshape(T, -1).float().cpu())

    h = ex.register_forward_pre_hook(grab)
    try:
        _, _, toks = forward(prompt, use_stack=use_stack)
    finally:
        h.remove()
    a = (got["hid"][0] if expert >= 0 else got["hid"][:, 0]).numpy()
    out = {"layer": layer, "tokens": toks, "n_experts": mi["num_experts"], "n": int(a.shape[1]),
           "absmax": float(np.abs(a).max()) or 1.0, "b64": base64.b64encode(a.astype(np.float16).tobytes()).decode()}
    if expert >= 0:
        first = got["first"]
        hit = got["idx"][first:] == expert
        share = (got["w"][first:] * hit).sum(-1)
        out.update(expert=expert, tokens=toks[first:], T=int(a.shape[0]), first_token=first, top_k=int(hit.shape[1]),
                   routed=[float(s) if on else None for s, on in zip(share.tolist(), hit.any(-1).tolist())])
    else:
        out["token"] = got["t"]
    _EXACT_CACHE.clear(); _EXACT_CACHE[key] = out
    return out


# ---------- model files (view only) ----------
@app.get("/api/modelfiles")
def modelfiles():
    return _mft.listing()


@app.post("/api/modelfiles/folder")
def modelfiles_folder(body: dict = Body(...)):
    _mft.set_folder(str(body.get("path", "")), bool(body.get("remove")))
    return _mft.listing()


@app.post("/api/model/part")
def model_part(body: dict = Body(...)):
    with _model_free():
        return SESSION.set_part(str(body.get("part", "")))


@app.get("/api/status")
def status():
    return {"model": SESSION.info(), "stack": STACK.user_view(), "tool_load_errors": _tools.LOAD_ERRORS,
            "active_loras": list(_lora.ACTIVE), "lora_state": _lora.state(), "restored": persist.RESTORED,
            "jobs": [j.view() for j in JOBS.values() if j.status == "running"]}


@app.get("/api/activity")
def activity():
    """Which decoder layer the model last entered, how long ago, and a forward-pass counter (scene layer glow)."""
    return SESSION.activity()


def _vis_resid_norm(layer: int, site: str):
    """resid_norm for vis_* / proj_out: mean L2 norm over the patches of the active image (CLS dropped), plain model. An explicit
    {"norm": None, "available": False, "note": ...} when it cannot be measured, so the UI can say so instead of showing nothing."""
    import torch
    from intr_wrkbnch.core import visacts
    na = lambda why: {"layer": layer, "site": site, "norm": None, "available": False, "vision": True, "note": why}
    if not SESSION.is_vlm:
        return na("n/a for vision sites: the loaded model has no vision encoder")
    if SESSION.image is None:
        return na("n/a for vision sites until an image is set (upload one first)")
    try:
        visacts.check_layer(site, layer)
        key = ("vis", SESSION.source, id(SESSION.model), _lora.state_key(), getattr(SESSION, "image_version", 0), site)
        if key not in _NORM_CACHE:
            n = 1 if site in SESSION.PROJ_SITES else len(SESSION.vision_layers)
            keys = [(l, site) for l in range(n)]
            cap, _ = visacts.run_active(keys)
            _NORM_CACHE[key] = [float(cap[k].float().reshape(cap[k].shape[0], -1).norm(dim=-1).mean()) for k in keys]
        norms = _NORM_CACHE[key]
        return {"layer": layer, "site": site, "norm": norms[0 if site in SESSION.PROJ_SITES else layer], "n_texts": 1, "vision": True,
                "available": True, "note": "mean over the active image's patches"}
    except Exception as e:
        return na(f"n/a for this vision site: {e}")


_NORM_CACHE: dict = {}
_NORM_TEXTS = ["The weather today is", "I went to the market and bought some bread.", "The capital of France is",
               "She opened the door and looked outside.", "Numbers like 3, 7 and 12 are", "In the morning we usually"]


@app.get("/api/resid_norm")
@_locked
@_needs_run
@_text_only
def resid_norm(layer: int, site: str = "resid_post"):
    """Typical activation size at (layer, site): mean L2 norm over the tokens of a few neutral sentences (token 0 skipped,
    it is an attention sink with a huge norm), plain model, no stack. Used to turn 'coef' into 'x typical size' in forms.
    All layers of the site are measured in one pass per sentence and cached per model."""
    import torch
    from intr_wrkbnch.core.gen import forward
    SESSION.require()
    if site.startswith("vis_") or site in SESSION.PROJ_SITES:     # vision sites: per-patch norm on the ACTIVE image (not the text sentences)
        return _vis_resid_norm(layer, site)
    key = (SESSION.source, id(SESSION.model), _lora.state_key(), site)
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


# ---------- image UNets: the denoising run (core/diffusion.py) ----------
def _need_unet():
    if SESSION.kind != "unet":
        raise HTTPException(404, "the loaded model is not an image UNet")


def _need_run():
    from intr_wrkbnch.core import diffusion
    _need_unet()
    if diffusion.LAST is None:
        raise HTTPException(404, "no denoising run yet: run Denoise first")
    return diffusion, diffusion.LAST


def _u8(a, lo: float, hi: float) -> str:
    return _b64(((a - lo) / max(hi - lo, 1e-12) * 255).round().clamp(0, 255).byte(), "uint8")


# ---------- the text encoder and the VAE beside the model (core/parts.py) ----------
def _parts(read):
    """A model without parts, or nothing to show yet: 404 with the sentence."""
    from intr_wrkbnch.core import parts
    try:
        return read(parts)
    except ValueError as e:
        raise HTTPException(404, str(e)) from None


@app.get("/api/parts")
@_locked
def parts_structure():
    return _parts(lambda p: p.structure())


@app.get("/api/parts/text")
@_locked
def parts_text(which: str = "x"):
    return _parts(lambda p: p.text_added(which))


@app.get("/api/parts/text/resid")
@_locked
def parts_text_resid(which: str = "x", word: int = -1):
    return _parts(lambda p: p.text_resid(which, word))


@app.get("/api/parts/vae")
@_locked
def parts_vae(which: str = "x"):
    return _parts(lambda p: p.vae_maps(which))


@app.get("/api/diffusion/state")
@_needs_run
def diffusion_state():
    from intr_wrkbnch.core import diffusion
    _need_unet()
    return diffusion.state()


@app.get("/api/diffusion/frame")
@_needs_run
def diffusion_frame(step: int = 0, which: str = "x", i: int = 0):
    from fastapi.responses import Response
    from intr_wrkbnch.core import parts
    diffusion, run = _need_run()
    if which not in ("x", "x0", "plain"):
        raise HTTPException(400, "which must be x, x0 or plain")
    frames = run.xs if which == "x" else run.x0s
    if which == "plain":                          # the final picture without the Stack (there is only that one)
        plain = parts.plain_latents(run) if parts.key("vae") else run.plain    # VAE edits only: the same latents
        if plain is None:
            raise HTTPException(404, "no picture without the Stack was made for this run")
        frames, step = plain[None], 0
    if not (0 <= step < len(frames) and 0 <= i < run.n):
        raise HTTPException(400, f"step must be 0..{len(frames) - 1} and i 0..{run.n - 1}")
    picture = diffusion.pictures(frames[step, i:i + 1], use_stack=run.use_stack and which != "plain")[0]
    return Response(diffusion.png_bytes(diffusion.to_uint8(picture)), media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/diffusion/maps")
@_locked
@_needs_run
def diffusion_maps(step: int = 0, i: int = 0):
    """RMS over channels of every unit's output, per position."""
    from intr_wrkbnch.core import diffusion
    _need_unet()
    pairs = [(l, "block_out") for l in range(SESSION.n_layers)]
    units = _unit_maps(diffusion.features(step, pairs, i=i), pairs)
    return {"step": step, "t": diffusion.LAST.timesteps[step], "units": units}


@app.get("/api/diffusion/words")
@_locked
@_needs_run
def diffusion_words(step: int = 0):
    """Text UNets: where picture 0 looks at each word of the kept run's prompt at one step, over all units with cross-attention
    ("maps", one per word) and per unit ("units": index and one map per word)."""
    diffusion, run = _need_run()
    if not run.words:
        return {"words": [], "maps": [], "units": []}
    if not 0 <= step < len(run.timesteps):
        raise HTTPException(400, f"step must be 0..{len(run.timesteps) - 1}")
    layers = [l for l, u in enumerate(SESSION.unet_units()) if "cross_out" in u["sites"]]
    per = diffusion.word_attention(step, layers, list(range(len(run.words))))        # (units, words, h, w)

    def u8(a):
        lo, hi = float(a.min()), float(a.flatten().quantile(.98))
        return _u8(a, lo, hi)
    return {"words": run.words, "h": per.shape[-2], "w": per.shape[-1], "maps": [u8(m) for m in per.mean(0)],
            "units": [{"index": l, "data": [u8(m) for m in per[k]]} for k, l in enumerate(layers)]}


@app.get("/api/diffusion/site_out")
@_locked
@_needs_run
def diffusion_site_out(layer: int, site: str = "block_out", step: int = 0, k: int = 24, i: int = 0):
    from intr_wrkbnch.core import diffusion
    _need_unet()
    if not 0 <= layer < SESSION.n_layers:
        raise HTTPException(400, f"layer {layer} out of range (0-{SESSION.n_layers - 1})")
    return _site_channels(diffusion.features(step, [(layer, site)], i=i)[(layer, site)], k)


def _unit_maps(maps: dict, pairs: list) -> list:
    """RMS over channels of every unit's output, per position, as 8-bit."""
    units = []
    for l, site in pairs:
        a = maps[(l, site)].pow(2).mean(0).sqrt()
        lo, hi = float(a.min()), float(a.max())
        units.append({"index": l, "h": a.shape[0], "w": a.shape[1], "lo": lo, "hi": hi, "data": _u8(a, lo, hi)})
    return units


def _site_channels(a, k: int) -> dict:
    """The k strongest channels of one (C, H, W) map."""
    a = a.float()
    rms = a.flatten(1).pow(2).mean(1).sqrt()
    top = rms.topk(max(1, min(k, len(rms)))).indices.tolist()
    return {"h": a.shape[1], "w": a.shape[2], "n_channels": a.shape[0], "rms": rms.tolist(),
            "channels": [{"c": c, "rms": float(rms[c]), "lo": float(a[c].min()), "hi": float(a[c].max()),
                          "data": _b64(a[c].contiguous(), "float32")} for c in top]}


# ---------- text-to-image and text-to-video transformers (core/dit.py) ----------
def _need_dit(run: bool = True):
    from intr_wrkbnch.core import dit
    if SESSION.kind != "dit":
        raise HTTPException(404, "the loaded model is not a text-to-image or text-to-video transformer")
    if run and dit.LAST is None:
        video = SESSION._dit["family"].video
        raise HTTPException(404, f"no {'video yet: run Text to video' if video else 'picture yet: run Text to image'} first")
    return dit


def _latent_frame(values, f: int):
    """A video map (F, h, w) at latent frame f; a picture map (h, w) as it is."""
    if values.dim() == 2:
        return values
    if not 0 <= f < len(values):
        raise HTTPException(400, f"f must be 0..{len(values) - 1}, got {f}")
    return values[f]


@app.get("/api/dit/state")
@_needs_run
def dit_state():
    return _need_dit(run=False).state()


@app.get("/api/dit/frame")
@_locked
@_needs_run
def dit_frame(step: int = -1, which: str = "x", t: int = 0):
    from fastapi.responses import Response
    png = _need_dit().frame(step, which, t)
    if png is None:
        raise HTTPException(404, "no picture without the Stack was made for this run")
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/dit/clip")
@_locked
@_needs_run
def dit_clip(which: str = "x"):
    """The finished video as an animated WebP."""
    from fastapi.responses import Response
    _need_dit(run=False)
    if not SESSION._dit["family"].video:
        raise HTTPException(404, "the loaded model makes pictures, not videos")
    data = _need_dit().clip(which)
    if data is None:
        raise HTTPException(404, "no video without the Stack was made for this run")
    return Response(data, media_type="image/webp", headers={"Cache-Control": "no-store"})


@app.get("/api/dit/maps")
@_locked
@_needs_run
def dit_maps(step: int = 0, f: int = 0):
    """RMS of what each block adds to the stream: per picture token as 8-bit, per prompt token as numbers.
    Video: the tokens of latent frame f (no prompt tokens: "text" holds empty lists)."""
    added, text = _need_dit().views(step)["maps"]
    blocks = _unit_maps({(l, ""): _latent_frame(a, f)[None] for l, a in enumerate(added)}, [(l, "") for l in range(len(added))])
    return {"step": step, "blocks": blocks, "text": text.tolist()}


@app.get("/api/dit/resid")
@_locked
@_needs_run
def dit_resid(step: int = 0, row: int | None = None, col: int | None = None, word: int | None = None):
    """The residual stream after every block at one token (a picture square or a prompt word), each as a vector for the
    scene's matrix tiles, like /api/model/resid_img."""
    import base64
    import numpy as np
    got = _need_dit().resid(step, row, col, word)
    layers = []
    for x in got.pop("vectors"):
        v = None if x is None else x.numpy()
        f = None if v is None else v.astype(np.float32)
        layers.append(None if v is None else {"n": int(v.size), "norm": float(np.linalg.norm(f)), "p99": float(np.percentile(np.abs(f), 99)) or 1.0,
                                              "b64": base64.b64encode(v.tobytes()).decode()})
    return {"step": step, **got, "layers": layers}


@app.get("/api/dit/words")
@_locked
@_needs_run
def dit_words(step: int = 0, layers: str = "", f: int = 0):
    """How much each picture token looks at each prompt token, mean over heads and the blocks `layers` ("a-b", "" = all)."""
    dit = _need_dit()
    m = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", layers) if layers.strip() else None
    if layers.strip() and not m:
        raise HTTPException(400, f"layers must look like 3 or 8-20, got {layers!r}")
    chosen = list(range(int(m[1]), int(m[2] or m[1]) + 1)) if m else list(range(SESSION.n_layers))
    got = dit.views(step)["words"] if len(chosen) == SESSION.n_layers else dit.attention(step, chosen)
    maps = []
    for t, a in enumerate(got["maps"]):
        lo, hi = float(a.min()), float(a.flatten().quantile(.98))      # a single hot patch would hide the rest
        maps.append({"token": t, "lo": lo, "hi": hi, "data": _u8(_latent_frame(a, f), lo, hi)})
    return {"tokens": got["tokens"], "h": got["h"], "w": got["w"], "maps": maps}


@app.get("/api/modelfile/can_run")
@_locked
def modelfile_can_run():
    """Whether the open model file can be run, and what it still needs."""
    out = {"kind": None, "missing": [], "parts": {}}
    if SESSION.kind != "file":
        return out
    from intr_wrkbnch.core import dit
    mf = SESSION.model
    if dit.is_dit(mf):
        parts = dit.find_parts(mf.path)
        out.update(kind="dit", missing=parts.pop("missing"), parts={k: Path(v).name if v else None for k, v in parts.items()})
    elif mf.file_kind == "vae" and mf.path.lower().endswith(".safetensors"):
        out["kind"] = "image_vae"
    return out


# ---------- image VAEs: the current picture (core/image_vae.py) ----------
def _need_image_vae(run: bool = True):
    from intr_wrkbnch.core import image_vae
    if SESSION.kind != "image_vae":
        raise HTTPException(404, "the loaded model is not an image VAE")
    if run and image_vae.LAST is None:
        raise HTTPException(404, "no picture yet: run Encode picture first")
    return image_vae


@app.get("/api/imgvae/state")
@_needs_run
def imgvae_state():
    return _need_image_vae(run=False).state()


@app.get("/api/imgvae/picture")
@_needs_run
def imgvae_picture(which: str = "edited"):
    from fastapi.responses import Response
    from intr_wrkbnch.core.diffusion import png_bytes
    image_vae = _need_image_vae()
    if which not in ("input", "plain", "edited", "diff"):
        raise HTTPException(400, "which must be input, plain, edited or diff")
    return Response(png_bytes(image_vae.picture(which)), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/imgvae/latent")
@_needs_run
def imgvae_latent(which: str = "edited"):
    run = _need_image_vae().LAST
    if which not in ("mean", "std", "edited"):
        raise HTTPException(400, "which must be mean, std or edited")
    z = {"mean": run.mean, "std": run.std, "edited": run.z}[which][0]
    return {"c": z.shape[0], "h": z.shape[1], "w": z.shape[2], "dtype": "f32", "data": _b64(z.contiguous(), "float32"),
            "rms": z.flatten(1).pow(2).mean(1).sqrt().tolist(), "lo": float(z.min()), "hi": float(z.max())}


@app.get("/api/imgvae/maps")
@_locked
@_needs_run
def imgvae_maps():
    image_vae = _need_image_vae()
    pairs = [(l, "block_out") for l in range(SESSION.n_layers)]
    return {"units": _unit_maps(image_vae.features(pairs), pairs)}


@app.get("/api/imgvae/site_out")
@_locked
@_needs_run
def imgvae_site_out(layer: int, site: str = "block_out", k: int = 24):
    image_vae = _need_image_vae()
    if not 0 <= layer < SESSION.n_layers:
        raise HTTPException(400, f"layer {layer} out of range (0-{SESSION.n_layers - 1})")
    return _site_channels(image_vae.features([(layer, site)])[(layer, site)], k)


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
async def cancel(jid: str):        # async: runs on the event loop at once, never queued behind requests that wait for the model
    if jid not in JOBS:
        raise HTTPException(404, f"no job {jid}")
    JOBS[jid].stop()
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
        want = kind.split(":")[1].split(",") if ":" in kind else None      # "datasets:corpus,images" = several kinds in one picker
        return [{"value": d["name"], "label": f"{d['name']} ({d['kind']}, {d['n_rows'] if d['n_rows'] is not None else 'built on first use'})"}
                for d in D.list_all() if want is None or d["kind"] in want]
    if kind == "uploads":
        return [{"value": p.name, "label": p.name} for p in sorted((db.DATA / "uploads").iterdir())]
    if kind.startswith("artifacts:"):
        # "artifacts:sae,transcoder" = several artifact types in one picker
        types = [t for t in kind.split(":", 1)[1].split(",") if t]
        return [{"value": a["id"], "label": f"#{a['id']} {a['name']}" + (f" [{a['type']}]" if len(types) > 1 else "")}
                for t in types for a in db.list_artifacts(t)]
    if kind == "parts":
        return [{"value": p["id"], "label": f"{p['title']} ({p['n']})"} for p in SESSION.info().get("parts", [])]
    if kind == "layers":
        if SESSION.has_units:
            return [{"value": i, "label": f"{i} {u['label']}"} for i, u in enumerate(SESSION.unet_units())]
        return [{"value": i, "label": str(i)} for i in range(SESSION.n_layers)] if SESSION.model else []
    if kind == "wdirs":
        out = [{"value": "random:0", "label": "random (seed 0)"}, {"value": "random:1", "label": "random (seed 1)"},
               {"value": "model:Qwen/Qwen3-0.6B-Base", "label": "model: Qwen3-0.6B-Base minus loaded (edit id)"},
               {"value": "grad:probe_words", "label": "grad: probe_words (edit dataset)"}]
        out += [{"value": f"wdir:{a['id']}", "label": f"wdir #{a['id']} {a['name']}"} for a in db.list_artifacts("wdir")]
        return out
    if kind == "sites":
        if SESSION.kind == "image_vae":                  # no skip connections
            return [{"value": s, "label": s} for s in UNET_SITES if s != "skip_in"]
        sites = UNET_SITES + (TEXT_SITES if SESSION.is_text else ()) if SESSION.kind == "unet" else ("resid_post", "resid_pre", "attn_out", "mlp_out", "attn_heads", "mlp_neurons")
        return [{"value": s, "label": s} for s in sites]
    if kind == "sites:transcoder":
        sites = ["resid_pre", "attn_out", "mlp_in", "mlp_out", "resid_post"]
        if SESSION.model is not None and SESSION.is_vlm:        # vision-language model: the vision-encoder block sites too
            sites += ["vis_resid_pre", "vis_attn_out", "vis_mlp_in", "vis_mlp_out", "vis_resid_post"]
        return [{"value": s, "label": s + (" (vision block)" if s.startswith("vis_") else "")} for s in sites]
    if kind == "directions":
        out = [{"value": "random", "label": "random"}, {"value": "paste", "label": "paste numbers"}]
        out += [{"value": f"vector:{a['id']}", "label": f"vector #{a['id']} {a['name']}"} for a in db.list_artifacts("vector")]
        out += [{"value": f"sae:{a['id']}:0", "label": f"SAE #{a['id']} {a['name']} (edit :feature)"} for a in db.list_artifacts("sae")]
        return out
    raise HTTPException(404, kind)


def _saved_vae(aid: int):
    """(artifact, folder) of a VAE. No model is involved."""
    try:
        a = db.get_artifact(aid, "vae")
    except KeyError as e:
        raise HTTPException(404, e.args[0])
    return a, Path(a["path"])


@app.get("/api/artifacts/{aid}/vae")
def artifact_vae(aid: int):
    """A saved VAE as a small network: facts (cfg.json), metrics, the parts in order and the weight matrices between them.
    Reads cfg.json and the safetensors header only."""
    from safetensors import safe_open

    from .core.vae import METRICS
    a, folder = _saved_vae(aid)
    cfg = _json.loads((folder / "cfg.json").read_text(encoding="utf-8"))
    d_in, d_out, d_lat, h = (int(cfg[k]) for k in ("d_in", "d_out", "d_lat", "hidden"))
    parts = [("in", "input", d_in), ("enc", "encoder", h), ("latent", "latent", d_lat), ("dec", "decoder", h), ("out", "output", d_out)]
    enc = "enc" if h else "in"
    links = ([("enc.0.weight", "in", "enc")] if h else []) + [("mu.weight", enc, "latent"), ("logvar.weight", enc, "latent")]
    links += [("dec.0.weight", "latent", "dec"), ("dec.2.weight", "dec", "out")] if h else [("dec.weight", "latent", "out")]
    with safe_open(str(folder / "vae_weights.safetensors"), framework="pt") as f:
        weights = [{"name": n, "shape": f.get_slice(n).get_shape(), "from": x, "to": y} for n, x, y in links]
    metrics = {k: v for k, v in {**cfg, **a["meta"]}.items() if k in METRICS}
    return {"id": aid, "name": a["name"], "model": a["model"], "facts": {k: v for k, v in cfg.items() if k not in METRICS},
            "metrics": metrics, "parts": [{"key": k, "label": t, "width": w} for k, t, w in parts if w], "weights": weights}


@app.get("/api/artifacts/{aid}/vae/tensor")
def artifact_vae_tensor(aid: int, name: str, side: int = Query(512, alias="max")):
    """One saved tensor of a VAE, block-averaged to at most max x max (float16, base64), with its statistics. A vector is one row."""
    import numpy as np
    from safetensors import safe_open
    _, folder = _saved_vae(aid)
    with safe_open(str(folder / "vae_weights.safetensors"), framework="pt") as f:
        if name not in f.keys():
            raise HTTPException(404, f"this VAE has no tensor {name!r}")
        t = f.get_tensor(name).float()
    t2 = t if t.dim() == 2 else t.reshape(1, -1)
    side = max(1, min(side, 1024))
    v = _pool_mean(t2, -(-t2.shape[0] // side), -(-t2.shape[1] // side))[0].numpy()
    counts, edges = np.histogram(t.numpy(), bins=50)
    return {"name": name, "shape": list(t.shape), "rows": int(v.shape[0]), "cols": int(v.shape[1]), "data": _b64(v, np.float16),
            "vmax": float(t.abs().max()), "mean": float(t.mean()), "std": float(t.std(unbiased=False)),
            "hist": {"edges": edges.tolist(), "counts": counts.tolist()}}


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
    """Read-only: a graph artifact's nodes + weighted edges (for drawing it on the model in the 3D scene)."""
    a = db.get_artifact(aid)
    if a["type"] != "graph":
        raise HTTPException(400, f"artifact {aid} is a {a['type']}, not a graph")
    return FileResponse(Path(a["path"]) / "graph.json", media_type="application/json")


@app.get("/api/artifacts/{aid}/trajectory")
def artifact_trajectory(aid: int):
    """Read-only: a saved trajectory set (lines drawn above the model in the 3D scene)."""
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
    persist.enable()                     # the Stack, image and LoRAs survive a restart (WB_RESTORE=0: off)
    if os.environ.get("WB_AUTOLOAD", "1") == "1":
        try:
            SESSION.load(os.environ.get("WB_MODEL", "Qwen/Qwen3-0.6B"))
            print("loaded", SESSION.info())
            persist.restore_on_start()
        except Exception as e:
            print("autoload failed:", e)
    try:
        uvicorn.run(app, host=_host(), port=port)
    finally:
        persist.flush()


if __name__ == "__main__":
    main()
