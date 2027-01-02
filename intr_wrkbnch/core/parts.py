"""The two parts of a text-to-image model beside its UNet / transformer (docs/PLAN_2.0.md): "text", the layers of the text
encoder, and "vae", the decoder units of the VAE in running order. Stack items with a `part` are applied here, never on the
main model; the edit maths is HookManager._apply. Both parts run on whatever device their owner moved them to."""
from __future__ import annotations

import base64
import math
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from .hooks import STACK, Intervention
from .session import SESSION

PARTS = ("text", "vae")
SITES = {"text": ("resid_post", "attn_out", "mlp_out"), "vae": ("block_out",)}
KINDS = ("add", "scale", "zero", "set_dims", "bypass")
BYPASS = {"text": ("layer", "block", "attn", "mlp"), "vae": ("layer", "block")}
NAMES = {"text": "Text encoder", "vae": "VAE decoder"}
MAP = 64                        # the largest side of a unit's map
_MAPS: dict = {}                # (kind, run version, which, the edits) -> vae_maps()


# ---------------------------------------------------------------- which model
def require():
    """A ValueError unless the loaded model has a text encoder and a VAE that can be viewed and edited."""
    if SESSION.model is not None and SESSION.kind == "unet" and SESSION.is_text:
        return
    if SESSION.model is not None and SESSION.kind == "dit":
        if getattr(SESSION._dit["family"], "has_parts", False):
            return
        raise ValueError("the text encoder and VAE of this video model: view and edits are not yet possible")
    raise ValueError("the loaded model has no text encoder and VAE: these are parts of text-to-image models")


def _vae():
    """The VAE of the loaded model (on the CPU between calls)."""
    if SESSION.kind == "unet":
        return SESSION._pipe.vae
    from . import dit
    return dit.load_vae()


def vae_units(vae) -> list:
    """The decoder's units, as image_vae.build_units names them; shapes are measured once."""
    units = getattr(vae, "_wb_units", None)
    if units is None:
        from . import image_vae
        units = vae._wb_units = [u for u in image_vae.build_units(vae) if u.meta["stage"] == "dec"]
    return units


def _clip_layers():
    te = SESSION._pipe.text_encoder
    return getattr(te, "text_model", te).encoder.layers


def _file():
    """(the dit text encoder's open file, the prefix of its tensor names)"""
    from .modelfile import ModelFile
    path = SESSION._dit["parts"]["text_encoder"]
    mf = ModelFile(path)
    pre = SESSION._dit["family"].text_prefix(mf, SESSION.model)
    if pre is None:
        mf.close()
        raise ValueError(f"{Path(path).name} is not the text encoder of this model")
    return mf, pre


def _text_size() -> tuple[int, int]:
    """(layers, width)"""
    if SESSION.kind == "unet":
        return len(_clip_layers()), SESSION._pipe.text_encoder.config.hidden_size
    from .dit_models import _layers
    mf, pre = _file()
    out = _layers(set(mf.names()), pre), mf.shape(pre + "layers.0.input_layernorm.weight")[0]
    mf.close()
    return out


def n_layers(part: str) -> int:
    require()
    return _text_size()[0] if part == "text" else len(vae_units(_vae()))


def width(part: str, layer: int) -> int:
    return _text_size()[1] if part == "text" else vae_units(_vae())[layer].meta["ch_out"]


def check(iv: Intervention):
    """A plain ValueError for an item a part cannot run, when it is added."""
    part = iv.part
    if part not in PARTS:
        raise ValueError(f"part must be text or vae (or empty for the model itself), got {part!r}")
    require()
    what = NAMES[part]
    if iv.steps is not None:
        raise ValueError(f"steps does not apply to the {what}: it runs once")
    if iv.kind not in KINDS:
        raise ValueError(f"{iv.kind} does not work on the {what}: use {', '.join(KINDS)}")
    n = n_layers(part)
    if not 0 <= iv.layer < n:
        raise ValueError(f"the {what} has layers 0..{n - 1}, got {iv.layer}")
    if iv.site not in SITES[part]:
        raise ValueError(f"the {what} has no site {iv.site!r}: use {', '.join(SITES[part])}")
    pos = iv.positions
    if pos != "all" and (isinstance(pos, str) or not all(isinstance(p, int) for p in pos)):
        raise ValueError(f"positions on the {what}: all or " + ("token numbers of the prompt" if part == "text"
                                                               else "flat positions (row * width + col)"))
    p, d = iv.params, width(part, iv.layer)
    if iv.kind == "bypass":
        skip = p.get("part", "block")
        if skip not in BYPASS[part]:
            raise ValueError(f"bypass on the {what}: {', '.join(BYPASS[part])}, got {skip!r}")
        if part == "vae":
            u = vae_units(_vae())[iv.layer]
            if u.meta["ch_in"] != u.meta["ch_out"] or u.base_in != u.base:
                raise ValueError(f"VAE unit {iv.layer} ({u.meta['label']}) cannot be bypassed: it changes the shape")
        return
    if iv.kind == "add" and p["vector"].numel() != d:
        raise ValueError(f"the vector has {p['vector'].numel()} numbers, but layer {iv.layer} of the {what} is {d} wide")
    dims = p.get("dims")
    if dims and not all(-d <= i < d for i in dims):
        raise ValueError(f"dims must be inside the {d} channels of layer {iv.layer} of the {what}")
    if iv.kind == "set_dims" and (not dims or len(p["values"]) not in (1, len(dims))):
        raise ValueError("set_dims needs dims and one value per dim")


# ---------------------------------------------------------------- the edits of a run
def active(part: str, use_stack: bool = True, extra=None, negative: bool = False) -> list[Intervention]:
    """The enabled items of a part. The negative prompt has other tokens: items with token numbers are left out."""
    ivs = [i for i in (STACK.stack if use_stack else []) if i.enabled] + list(extra or [])
    return [i for i in ivs if i.part == part and not (negative and i.positions != "all")]


def key(part: str, use_stack: bool = True, extra=None, negative: bool = False) -> str:
    """"" without edits; else what tells one set of edits from another (ids are unique)."""
    ivs = active(part, use_stack, extra, negative)
    return str([i.describe() for i in ivs]) if ivs else ""


def only_vae(edits: list[dict]) -> bool:
    """These described items leave the latents as they are without a Stack."""
    return all(e.get("part") == "vae" for e in edits)


def plain_latents(run):
    """The finished latents of a run without the Stack; None: they were not made."""
    if run.plain is not None:
        return run.plain
    return run.xs[-1] if not run.use_stack or only_vae(run.edits) else None


def _where(spec, offset: int = 0, count: int | None = None):
    """positions -> mask(T, device); token numbers count from `offset` (a system prompt comes before it)."""
    def mask(T: int, device):
        if spec == "all":
            return torch.ones(T, dtype=torch.bool, device=device)
        n = T - offset if count is None else count
        idx = [offset + (p if p >= 0 else n + p) for p in spec if -n <= p < n]
        return torch.isin(torch.arange(T, device=device), torch.tensor(idx, device=device, dtype=torch.long))
    return mask


def _edit(mod, iv: Intervention, where):
    return mod.register_forward_hook(STACK._post_hook(STACK._one_frame(lambda h: STACK._apply(iv, h, where))))


@contextmanager
def text_layer(layer, index: int, ivs: list, offset: int = 0, count: int | None = None, added: list | None = None,
               states: list | None = None):
    """Hooks on one encoder layer for one prompt. added: gets the RMS of what the layer adds to each prompt token; states: the
    layer's output at each of them."""
    handles = []
    attn = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
    mods = {"resid_post": layer, "attn_out": attn, "mlp_out": layer.mlp}

    def entering(args, kwargs):
        return args[0] if args else kwargs["hidden_states"]

    try:
        for iv in ivs:
            if iv.layer != index:
                continue
            if iv.kind != "bypass":
                handles.append(_edit(mods[iv.site], iv, _where(iv.positions, offset, count)))
                continue
            skip = iv.params.get("part", "block")

            def bypass(mod, args, kwargs, out, skip=skip):
                h, rebuild = STACK._split(out)
                return rebuild(torch.zeros_like(h) if skip in ("attn", "mlp") else entering(args, kwargs))
            handles.append({"attn": attn, "mlp": layer.mlp}.get(skip, layer).register_forward_hook(bypass, with_kwargs=True))
        if added is not None:
            def watch(mod, args, kwargs, out):
                d = STACK._split(out)[0].float() - entering(args, kwargs).float()
                rms = d.pow(2).mean(-1).sqrt()[0]
                added.append(rms[offset:None if count is None else offset + count].cpu())
                if states is not None:
                    states.append(STACK._split(out)[0][0, offset:None if count is None else offset + count].float().cpu())
            handles.append(layer.register_forward_hook(watch, with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def vae_hooks(vae, use_stack: bool = True, extra=None, maps: list | None = None):
    """The VAE's edits around one decode. maps: gets the RMS over channels of every unit's output."""
    ivs = active("vae", use_stack, extra)
    handles = []
    try:
        if ivs or maps is not None:
            units = vae_units(vae)
            for iv in ivs:
                if iv.layer >= len(units):
                    continue
                u = units[iv.layer]
                if iv.kind != "bypass":
                    handles.append(_edit(u.last, iv, _where(iv.positions)))
                    continue
                cell: dict = {}
                handles.append(u.first.register_forward_pre_hook(lambda mod, args, cell=cell: cell.update(x=args[0])))
                handles.append(u.last.register_forward_hook(lambda mod, args, out, cell=cell: cell["x"]))
            if maps is not None:
                def watch(mod, args, out):
                    x = out[0] if isinstance(out, tuple) else out
                    x = x.squeeze(2) if x.dim() == 5 else x
                    maps.append(x[0].float().pow(2).mean(0).sqrt().cpu())
                handles += [u.last.register_forward_hook(watch) for u in units]
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------- what the front end reads
def _modules(mod: torch.nn.Module, pre: str = "") -> list[dict]:
    """The modules with a weight of their own."""
    return [{"name": pre + name if name else pre[:-1], "shape": list(m.weight.shape),
             "params": sum(p.numel() for p in m.parameters(recurse=False))}
            for name, m in mod.named_modules() if isinstance(getattr(m, "weight", None), torch.Tensor)]


def _text_structure() -> dict:
    n, w = _text_size()
    note = "runs once for the prompt (and once for the negative prompt)"
    if SESSION.kind == "unet":
        cls = type(SESSION._pipe.text_encoder).__name__
        layers = [{"type": type(l).__name__, "modules": _modules(l)} for l in _clip_layers()]
    else:
        cls = SESSION._dit["family"].text_class
        mf, pre = _file()
        names = set(mf.names())
        layers = []
        for i in range(n):
            head = f"{pre}layers.{i}."
            mods = [{"name": t[len(head):-7], "shape": list(mf.shape(t)),
                     "params": math.prod(mf.shape(t)) + (math.prod(mf.shape(t[:-6] + "bias")) if t[:-6] + "bias" in names else 0)}
                    for t in sorted(names) if t.startswith(head) and t.endswith(".weight")]
            hybrid = any(m["name"].startswith("linear_attn.") for m in mods)
            layers.append({"type": "linear_attention" if hybrid else "full_attention", "modules": mods})
        mf.close()
    layers = [{"index": i, "label": f"T{i}", "width": w, **l} for i, l in enumerate(layers)]
    return {"name": NAMES["text"], "class": cls, "n": n, "width": w, "sites": list(SITES["text"]), "layers": layers, "note": note}


def _picture_size() -> int:
    if SESSION.kind == "unet":
        from . import diffusion
        r = diffusion.LAST
        return r.size if r is not None and r.size else diffusion.native_size()
    from . import dit
    return dit.LAST.size if dit.LAST is not None else dit.SIZES.start


def _vae_structure() -> dict:
    from . import image_vae
    vae = _vae()
    units = vae_units(vae)
    image_vae.set_size(units, _picture_size())
    layers = [{"index": i, "label": u.meta["label"], "width": u.meta["ch_out"], "h": u.meta["hw"][0], "w": u.meta["hw"][1],
               "type": u.meta["type"],
               "modules": [m for name, child in u.named_children() for m in _modules(child, name + ".")]}
              for i, u in enumerate(units)]
    return {"name": NAMES["vae"], "class": type(vae).__name__, "n": len(units), "width": units[0].first.in_channels,
            "sites": list(SITES["vae"]), "layers": layers, "note": "the decoder only: it turns the finished latents into the picture"}


def structure() -> dict:
    require()
    return {"text": _text_structure(), "vae": _vae_structure()}


def _run():
    require()
    if SESSION.kind == "unet":
        from . import diffusion
        run = diffusion.LAST
    else:
        from . import dit
        run = dit.LAST
    if run is None:
        raise ValueError("no picture yet: make one first")
    return run


def _which(which: str):
    if which not in ("x", "plain"):
        raise ValueError("which must be x or plain")


def _text(which: str):
    """(tokens, (layers, tokens) RMS or None) of the kept run's prompt; the RMS tensor carries the layer outputs as .resid."""
    _which(which)
    run = _run()
    if which == "plain" and run.text_key:
        if SESSION.kind == "unet":
            from . import text_unet
            text_unet.encode([run.prompt], use_stack=False)
            return text_unet.added(run.prompt, use_stack=False)
        from . import dit
        tokens = dit.encode([run.prompt], use_stack=False)[0][1]
        return tokens, dit.added(run.prompt, use_stack=False)
    return run.text_added


CACHED = "this prompt came from the cache on disk: what each layer does is measured only while encoding"


def text_added(which: str = "x") -> dict:
    """{tokens, layers: [[float per token]] | None, lo, hi} of the kept run's prompt."""
    tokens, rows = _text(which)
    if rows is None:
        return {"tokens": tokens, "layers": None, "note": CACHED}
    return {"tokens": tokens, "layers": rows.tolist(), "lo": float(rows.min()), "hi": float(rows.max())}


def _last_word(tokens: list[str], prompt: str) -> int:
    """The token that ends the last word of the user's prompt: not a chat template's marker or role, not white space."""
    bare = [t.strip().lower() for t in tokens]
    want = ((prompt or "").split() or [""])[-1].lower()
    want = want.rstrip(".,;:!?\"')]") or want
    for j in range(len(tokens) - 1, -1, -1):                  # a word may be several tokens: its last one
        got = ""
        for i in range(j, -1, -1):
            if not want or len(got) >= len(want):
                break
            got = bare[i] + got
            if got == want:
                return j
    return next((i for i in range(len(tokens) - 1, -1, -1) if bare[i] and not (bare[i].startswith("<") and bare[i].endswith(">"))),
                len(tokens) - 1)


def text_resid(which: str = "x", word: int = -1) -> dict:
    """{tokens, word, layers: [{n, norm, p99, b64}] | None}: the residual stream after every encoder layer at one token of the
    kept run's prompt, as /api/model/resid_img sends it. word: a token number; -1 = the last word of the user's prompt."""
    tokens, rows = _text(which)
    resid = getattr(rows, "resid", None)
    if not 0 <= word < len(tokens):
        word = _last_word(tokens, _run().prompt)
    if resid is None:
        return {"tokens": tokens, "word": word, "layers": None, "note": CACHED}
    layers = []
    for v in resid[:, word]:
        a = v.numpy()
        layers.append({"n": int(a.shape[0]), "norm": float(v.norm()), "p99": float(v.abs().quantile(.99)) or 1.0,
                       "b64": base64.b64encode(a.astype("float16").tobytes()).decode()})
    return {"tokens": tokens, "word": word, "layers": layers}


def vae_maps(which: str = "x") -> dict:
    """{units: [{index, h, w, lo, hi, data}]}: one decode of the finished picture, then remembered."""
    _which(which)
    run = _run()
    use = which == "x" and run.use_stack
    latent = run.xs[-1] if which == "x" else plain_latents(run)
    if latent is None:
        raise ValueError("no picture without the Stack was made for this run")
    if SESSION.kind == "unet":
        from . import diffusion as D
        latent = latent[:1]
    else:
        from . import dit as D
    k = (SESSION.kind, D.VERSION, which, key("vae", use))
    if k not in _MAPS:
        maps: list = []
        if SESSION.kind == "unet":
            from . import text_unet
            text_unet.decode(latent, use_stack=use, maps=maps)
        else:
            D.decode(latent, use_stack=use, maps=maps)
        units = []
        for i, a in enumerate(maps):
            if max(a.shape) > MAP:
                a = torch.nn.functional.interpolate(a[None, None], size=(MAP, MAP), mode="area")[0, 0]
            lo, hi = float(a.min()), float(a.quantile(.99))          # a few hot pixels would darken the rest
            u8 = ((a - lo) / max(hi - lo, 1e-12) * 255).round().clamp(0, 255).byte()
            units.append({"index": i, "h": a.shape[0], "w": a.shape[1], "lo": lo, "hi": hi,
                          "data": base64.b64encode(u8.contiguous().numpy().tobytes()).decode()})
        while len(_MAPS) > 7:
            _MAPS.pop(next(iter(_MAPS)))
        z = latent[0] if SESSION.kind == "unet" else latent
        c, z = z.shape[0], z[:4].float().cpu()
        if z.dim() == 3:                                            # the latent itself, its first channels, signed
            if max(z.shape[1:]) > MAP:
                z = torch.nn.functional.interpolate(z[None], size=(MAP, MAP), mode="area")[0]
            peak = float(z.abs().max()) or 1.0
            seen = {"c": c, "n": z.shape[0], "h": z.shape[1], "w": z.shape[2],
                    "data": base64.b64encode((z / peak * 127).round().char().contiguous().numpy().tobytes()).decode()}
        _MAPS[k] = {"units": units, **({"latent": seen} if z.dim() == 3 else {})}
    return _MAPS[k]


def reset():
    _MAPS.clear()
    _LAST.clear()


_LAST: dict = {}                # the last weight read from a text encoder's file: the views ask for it several times


def weight(part: str, layer: int, name: str) -> torch.Tensor:
    """One stored weight of a part, for the weight views (server._param calls it for names like part:text:5:mlp.fc1.weight)."""
    if part not in PARTS:
        raise ValueError("part must be text or vae")
    n = n_layers(part)
    if not 0 <= layer < n:
        raise ValueError(f"the {NAMES[part]} has layers 0..{n - 1}, got {layer}")
    name = name.removesuffix(".weight")
    gone = f"no weight {name!r} in layer {layer} of the {NAMES[part]}"
    if part == "text" and SESSION.kind == "dit":
        from . import stream
        key = (SESSION._dit["parts"]["text_encoder"], layer, name)
        if key not in _LAST:
            mf, pre = _file()
            try:
                full = f"{pre}layers.{layer}.{name}.weight"
                if full not in mf.names():
                    raise ValueError(gone)
                t = stream.load_tensor(mf, full, "cpu", torch.float32)
            finally:
                mf.close()
            t.cache_id = key
            _LAST.clear()
            _LAST[key] = t
        return _LAST[key]
    if part == "text":
        mod = dict(_clip_layers()[layer].named_modules()).get(name)
    else:
        child, _, rest = name.partition(".")
        top = dict(vae_units(_vae())[layer].named_children()).get(child)
        mod = None if top is None else dict(top.named_modules()).get(rest)
    if getattr(mod, "weight", None) is None:
        raise ValueError(gone)
    return mod.weight
