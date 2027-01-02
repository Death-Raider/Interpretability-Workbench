"""Keeps the user's Stack, image and applied LoRAs across a server restart.

One file per model source under data/session/. It mirrors the live Stack: saved shortly after every change (debounced),
never while a tool is running another stack for a comparison. Off unless enable() is called (only the server does), and
off altogether with WB_RESTORE=0.
"""
from __future__ import annotations

import atexit
import hashlib
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from . import db
from . import lora as LR
from .hooks import STACK, Intervention
from .session import SESSION

DELAY = 0.5
STARTED = time.time()
RESTORED: dict | None = None        # what was brought back at server start (shown by /api/status)

_on = False
_pending: str | None = None         # model source with a change that is not on disk yet
_timer: threading.Timer | None = None
_guard = threading.Lock()           # protects the timer
_local = threading.local()          # .quiet > 0: changes made by this thread are not the user's
_saved_image: tuple | None = None   # (png path, image_version) already written


# ---------- one Stack item <-> plain data (also used by stack_save / stack_load) ----------
def pack_item(iv: Intervention) -> dict:
    """Loaded SAE / transcoder / CLT objects become artifact ids, a shared tap/edge buffer becomes a group number."""
    from . import sae as S
    params = {}
    for k, v in iv.params.items():
        if k in ("sae", "tc"):
            aid = next((a for a, o in S._CACHE.items() if o is v), None)
            if aid is None:
                what = "an sae_clamp whose SAE" if k == "sae" else "a transcoder edit whose transcoder"
                raise ValueError(f"cannot save {what} is not a loaded artifact")
            params[f"{k}_artifact"] = aid
        elif k == "clt":
            from . import clt as K
            aid = next((a for a, o in K._CACHE.items() if o is v), None)
            if aid is None:
                raise ValueError("cannot save a CLT edit whose CLT is not a loaded artifact")
            params["clt_artifact"] = aid
        elif k == "buf":
            params["buf_group"] = id(v)
        elif isinstance(v, torch.Tensor):
            params[k] = v.detach().cpu()
        else:
            params[k] = v
    return {"kind": iv.kind, "layer": iv.layer, "site": iv.site, "positions": iv.positions,
            "params": params, "label": iv.label, "enabled": iv.enabled,
            **({} if iv.steps is None else {"steps": list(iv.steps)}), **({"part": iv.part} if iv.part else {})}


def unpack_item(it: dict, bufs: dict) -> Intervention:
    """The reverse of pack_item. `bufs` is shared by the items of one stack, so taps and edges stay linked."""
    from .sae import load_artifact
    p = dict(it["params"])
    for k in ("sae", "tc"):
        if f"{k}_artifact" in p:
            aid = int(p.pop(f"{k}_artifact"))
            types = ("sae", "transcoder", "vae") if k == "tc" else ("sae", "transcoder")
            db.get_artifact(aid, *types)                     # a deleted one may still be cached
            p[k] = load_artifact(aid, types=types)
    if "clt_artifact" in p:
        from .clt import load_clt
        aid = int(p.pop("clt_artifact"))
        db.get_artifact(aid)
        p["clt"] = load_clt(aid)
    if "buf_group" in p:
        p["buf"] = bufs.setdefault(p.pop("buf_group"), {})
    return Intervention(it["kind"], it["layer"], it["site"], it["positions"], p, it["label"], it.get("enabled", True),
                        steps=it.get("steps"), part=it.get("part", ""))


def _plain(v):
    """Only what torch.load(weights_only=True) reads back."""
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().clone()
    if v is None or type(v) in (bool, int, float, str):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {_plain(k): _plain(x) for k, x in v.items()}
    if hasattr(v, "item") and getattr(v, "ndim", None) == 0:      # numpy scalar
        return v.item()
    raise TypeError(f"cannot store a {type(v).__name__}")


# ---------- on / off ----------
def enable() -> bool:
    global _on
    if os.environ.get("WB_RESTORE", "1") == "0":
        return False
    if not _on:
        _on = True
        STACK.on_change = LR.on_change = changed
        atexit.register(flush)
    return True


def disable():
    global _on, _pending, _saved_image, RESTORED
    _on, _pending, _saved_image, RESTORED = False, None, None, None
    STACK.on_change = LR.on_change = None
    _schedule(None)
    atexit.unregister(flush)


@contextmanager
def quiet():
    _local.quiet = getattr(_local, "quiet", 0) + 1
    try:
        yield
    finally:
        _local.quiet -= 1


def drop_for_new_model():
    """A newly loaded model starts with no edits and no adapters. That is not the user's doing: the file is kept."""
    global _pending
    with quiet():
        STACK.clear()
        LR.remove()
    _pending = None


# ---------- saving ----------
def path_for(source: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", source).strip("_.")[-60:]
    return db.DATA / "session" / f"{name}-{hashlib.sha1(source.encode()).hexdigest()[:8]}.pt"


def changed():
    """Call after the user changed the Stack, the image or the applied LoRAs."""
    global _pending
    if not _on or getattr(_local, "quiet", 0) or SESSION.model is None or SESSION.kind == "file":
        return
    _pending = SESSION.source
    _schedule(DELAY)


def _schedule(delay: float | None):
    global _timer
    with _guard:
        if _timer is not None:
            _timer.cancel()
            _timer = None
        if delay is not None:
            _timer = threading.Timer(delay, flush)
            _timer.daemon = True
            _timer.start()


def flush():
    """Write a pending change now. Waits for the model lock, so a tool's temporary stack is never what gets saved."""
    global _pending
    if not _on:
        return
    if not SESSION.lock.acquire(timeout=5):     # also when nothing is pending: the timer may be writing right now
        if _pending is not None:
            _schedule(DELAY)
        return
    try:
        if _pending is None:
            return
        if STACK.hidden_stack is not None:      # inside condition(): try again later
            _schedule(DELAY)
            return
        source, _pending = _pending, None
        if source is not None and source == SESSION.source:
            _write(source)
    except Exception as e:
        print(f"could not save the session state: {type(e).__name__}: {e}")
    finally:
        SESSION.lock.release()


def _write(source: str):
    global _saved_image
    path = path_for(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for iv in STACK.stack:
        try:
            items.append(_plain(pack_item(iv)))
        except Exception as e:
            print(f"stack item {iv.label or iv.kind!r} will not survive a restart: {e}")
    png, image = path.with_suffix(".png"), None
    if SESSION.image is not None:
        key = (png, SESSION.image_version)
        if key != _saved_image or not png.exists():
            tmp = png.with_name(png.name + ".tmp")
            SESSION.image.save(tmp, format="PNG")
            os.replace(tmp, png)
            _saved_image = key
        image = {"name": str(SESSION.image_name), "png": png.name}
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"source": source, "items": items, "image": image, "loras": [int(a) for a in LR.ACTIVE],
                "lora_state": {int(a): [bool(v.enabled), float(v.strength)] for a, v in LR.ACTIVE.items()}}, str(tmp))
    os.replace(tmp, path)
    if image is None:
        png.unlink(missing_ok=True)


# ---------- restoring ----------
def is_on() -> bool:
    return _on


def _read(source: str) -> dict | None:
    path = path_for(source)
    return torch.load(str(path), map_location="cpu", weights_only=True) if path.exists() else None


def has_state() -> bool:
    """Is there something saved for the loaded model?"""
    if not _on:
        return False
    try:
        s = _read(SESSION.source)
        return bool(s and (s["items"] or s["image"] or s["loras"]))
    except Exception:
        return False


def restore() -> dict | None:
    """Bring back what was saved for the loaded model: {"n", "image", "loras", "skipped"}, or None. Never raises."""
    if not _on or SESSION.kind == "file":      # nothing is kept for a view-only model
        return None
    flush()
    skipped: list[str] = []
    n, image, loras = 0, None, 0
    with SESSION.lock, quiet():
        try:
            s = _read(SESSION.source)
            if s is None:
                return None
            STACK.clear()
            bufs: dict = {}
            for it in s["items"]:
                try:
                    if not 0 <= int(it["layer"]) < SESSION.n_layers and not str(it["site"]).startswith(("vis_", "proj")):
                        raise ValueError(f"the model has no layer {it['layer']}")
                    STACK.add(unpack_item(it, bufs))
                    n += 1
                except Exception as e:
                    skipped.append(f"stack item {it.get('label') or it.get('kind')!r}: {e}")
            if s["image"]:
                try:
                    from PIL import Image
                    if not SESSION.is_vlm:
                        raise ValueError("the model takes no images")
                    with Image.open(path_for(SESSION.source).with_name(s["image"]["png"])) as im:
                        SESSION.set_image(im.convert("RGB"), name=s["image"]["name"])
                    image = s["image"]["name"]
                except Exception as e:
                    skipped.append(f"image {s['image'].get('name')!r}: {e}")
            for aid in s["loras"]:
                try:
                    lora = LR.apply(aid)
                    lora.enabled, lora.strength = (s.get("lora_state") or {}).get(aid, (True, 1.0))   # files before 1.1 have ids only
                    loras += 1
                except Exception as e:
                    skipped.append(f"LoRA #{aid}: {e}")
        except Exception as e:
            skipped.append(f"the saved file could not be read ({type(e).__name__}: {e})")
    for line in skipped:
        print("not brought back:", line)
    return {"n": n, "image": image, "loras": loras, "skipped": skipped}


def restore_on_start():
    """For the server: restore, and remember it so the page can say so once."""
    global RESTORED
    try:
        r = restore()
        if r and (r["n"] or r["image"] or r["loras"] or r["skipped"]):
            RESTORED = dict(r, at=STARTED)
            print(f"brought back from last time: {r['n']} Stack item(s), image {r['image']}, {r['loras']} LoRA(s)")
    except Exception as e:
        print(f"could not bring back the last session: {type(e).__name__}: {e}")
