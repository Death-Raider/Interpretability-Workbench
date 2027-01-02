"""The loaded model's real architecture, for the 3D workspace.

Nothing here is assumed from the model family: module names, types, weight shapes and the ORDER in which modules run
come from the live model. Order is measured by running one short forward pass with hooks on layer 0 (declaration
order is not execution order: Qwen3 declares self_attn before input_layernorm). Every layer is assumed to have the
same structure as layer 0 only if its module names match; otherwise each layer is traced separately.
"""
from __future__ import annotations

import torch

from .session import SESSION
from .stream import StreamLinear

_CACHE: dict = {}

KIND = {"norm": ("norm",), "attn": ("attn", "attention"), "mlp": ("mlp", "feed_forward", "ffn", "moe"),
        "proj": ("proj", "fc", "dense", "linear"), "act": ("act",), "rotary": ("rotary", "rope")}


def _kind(name: str, mod: torch.nn.Module) -> str:
    return _kind_of(name, type(mod).__name__)


def _kind_of(name: str, type_name: str) -> str:
    n = f"{name.rsplit('.', 1)[-1]} {type_name}".lower()
    for k, keys in KIND.items():
        if any(s in n for s in keys):
            return k
    return "other"


def moe_info(mod: torch.nn.Module, cfg=None) -> dict | None:
    """If `mod` is a mixture-of-experts block (a router/gate plus experts), describe it; else None.

    Router: a child named router/gate/gate_proj-less 'gate' that is a Linear or holds a (E, d) weight.
    Experts: a ModuleList of E expert MLPs, or one module whose params are stacked with E as the first dim.
    Also covers a shared expert (Qwen/DeepSeek style) when present."""
    kids = dict(mod.named_children())
    router = next((n for n in ("router", "gate") if n in kids), None)
    exp = kids.get("experts")
    if router is None or exp is None:
        return None
    w = getattr(kids[router], "weight", None)
    if w is None or w.dim() != 2:
        return None
    E = w.shape[0]
    cfg = cfg or SESSION.cfg
    top_k = next((getattr(cfg, k) for k in ("num_experts_per_tok", "top_k", "moe_top_k") if getattr(cfg, k, None)), None)
    if isinstance(exp, torch.nn.ModuleList):
        fused, eparams = False, {k: list(p.shape) for k, p in exp[0].named_parameters()}
    else:
        fused = True
        eparams = {k: list(p.shape)[1:] for k, p in exp.named_parameters(recurse=False) if p.dim() == 3 and p.shape[0] == E}
        if not eparams:
            return None
    shared = next((n for n in kids if "shared" in n and n != router), None)
    return {"router": router, "experts": "experts", "num_experts": E, "top_k": top_k, "fused": fused,
            "expert_params": eparams, "shared": shared}


def moe_router(layer: int):
    """(router module, moe_info) of this layer's mixture-of-experts block, whatever the block and router are called
    (mlp.gate, block_sparse_moe.gate, mlp.router, ...); (None, None) for a dense layer."""
    for _, mod in SESSION.layers[layer].named_children():
        mi = moe_info(mod)
        if mi:
            return getattr(mod, mi["router"]), mi
    return None, None


def _node(name: str, mod: torch.nn.Module) -> dict:
    node = {"name": name, "type": type(mod).__name__, "kind": _kind(name, mod),
            "params": {k: list(p.shape) for k, p in mod.named_parameters(recurse=False)}}
    if isinstance(mod, StreamLinear):                   # a Linear whose weight stays compressed
        node.update(type="Linear", kind=_kind_of(name, "Linear"), params={"weight": [mod.out_features, mod.in_features]})
    if not node["params"]:                              # a thin wrapper around one Linear (Gemma 4's clipped projections): show
        kids = list(mod.named_children())               # the weight under its real relative name, "linear.weight"
        if len(kids) == 1 and isinstance(kids[0][1], torch.nn.Linear):
            node["params"] = {f"{kids[0][0]}.{k}": list(p.shape) for k, p in kids[0][1].named_parameters(recurse=False)}
    mi = moe_info(mod)
    if mi:
        node["kind"], node["moe"] = "mlp", mi
    return node


def _order(layer: torch.nn.Module) -> list[str]:
    """Names of the layer's submodules in the order their forward() starts (measured)."""
    seen, hooks = [], []
    for n, m in layer.named_modules():
        if n:
            hooks.append(m.register_forward_pre_hook(lambda _m, _a, n=n: seen.append(n) if n not in seen else None))
    try:
        with torch.no_grad():
            SESSION.model(**SESSION.encode("Hi"))
    finally:
        for h in hooks:
            h.remove()
    return seen


def _tree(layer: torch.nn.Module, order: list[str]) -> list[dict]:
    """Top-level children of a layer in execution order, each with its own children in execution order."""
    rank = {n: i for i, n in enumerate(order)}
    mods = dict(layer.named_modules())
    out = []
    for name, child in sorted(layer.named_children(), key=lambda c: rank.get(c[0], 1e9)):
        node = _node(name, child)
        subs = [n for n in mods if n.startswith(name + ".") and n.count(".") == 1]
        node["children"] = [_node(n, mods[n]) for n in sorted(subs, key=lambda n: rank.get(n, 1e9))]
        node["ran"] = name in rank            # False = declared but not called in this forward (e.g. a shared rotary)
        out.append(node)
    return out


def _adds_after(modules: list[dict]) -> list[str]:
    """Top-level modules of a block whose output is added back to the residual stream, in execution order.
    Pre-norm blocks add what attention and the MLP return. Blocks with a norm AFTER the MLP (Gemma 2/3/4, OLMo 2/3,
    GLM-4) add the post-norms' outputs; Gemma 4's per-layer input is a third addition, after its own post-norm."""
    names = [m["name"] for m in modules if m["ran"]]

    def first(*cands):
        return next((n for n in cands if n in names), None)

    if first("post_feedforward_layernorm", "post_mlp_layernorm"):
        picks = [first("post_attention_layernorm", "post_self_attn_layernorm"),
                 first("post_feedforward_layernorm", "post_mlp_layernorm")]
    else:                                                               # OPT has no MLP module: fc2 writes
        picks = [first("self_attn", "attn", "attention"),
                 first("mlp", "img_mlp", "feed_forward", "block_sparse_moe", "moe", "fc2")]
    picks.append(first("post_per_layer_input_norm"))
    return sorted((p for p in picks if p), key=names.index)


# used only when the vision tower cannot be traced: the usual order of a block's parts
_FALLBACK_ORDER = ("input_layernorm", "layer_norm1", "layernorm_before", "norm1", "self_attn", "attn", "attention",
                   "post_attention_layernorm", "pre_feedforward_layernorm", "layer_norm2", "layernorm_after", "norm2", "mlp",
                   "post_feedforward_layernorm")


def _vision_order(block: torch.nn.Module) -> list[str]:
    """Names of a vision block's submodules in execution order, measured with one pass of a small blank picture through the
    vision tower (+ projector); a by-name fallback if that pass is not possible."""
    seen, hooks = [], []
    for n, m in block.named_modules():
        if n:
            hooks.append(m.register_forward_pre_hook(lambda _m, _a, n=n: seen.append(n) if n not in seen else None))
    try:
        from PIL import Image
        ip = SESSION.processor.image_processor
        enc = ip(images=[Image.new("RGB", (224, 224), "gray")], return_tensors="pt")
        kw = {k: enc[k].to(SESSION.device) for k in ("image_position_ids", "image_grid_thw") if k in enc}
        kw["pixel_values"] = enc["pixel_values"].to(SESSION.device, SESSION.dtype)
        with torch.no_grad():
            SESSION.model.get_image_features(**kw)
    except Exception as e:
        print(f"vision block trace failed, ordering modules by name: {type(e).__name__}: {e}")
    finally:
        for h in hooks:
            h.remove()
        for k, v in (("vis", None), ("proj", False), ("phase", "lm"), ("vforwards", 0)):   # this was not a real image pass
            if k in SESSION.ACT:
                SESSION.ACT[k] = v
    names = [n for n, _ in block.named_children()]
    if not all(n in seen for n in names if n in _FALLBACK_ORDER):
        return sorted(names, key=lambda n: _FALLBACK_ORDER.index(n) if n in _FALLBACK_ORDER else len(_FALLBACK_ORDER))
    return seen


def _vision() -> dict | None:
    """Vision-language models: the vision encoder's blocks and the projector, by their real parameter paths (for the 3D scene).
    Blocks of one encoder are identical, so block 0's module tree stands for all of them. None for text-only models."""
    if not SESSION.is_vlm:
        return None
    try:
        vl, proj, vt = SESSION.vision_layers, SESSION.projector, SESSION.vision_tower
        names = {id(m): n for n, m in SESSION.model.named_modules()}
        lp, pp = names.get(id(vl)), names.get(id(proj))
        if lp is None or pp is None:
            return None
        vinfo = SESSION.vision_info() or {}
        pnode = _node(pp, proj)
        pnode["children"] = [_node(n, c) for n, c in proj.named_children()]
        emb = getattr(vt, "embeddings", None)
        modules = _tree(vl[0], _vision_order(vl[0]))
        return {"n_layers": len(vl), "d": vinfo.get("d"), "type": type(vt).__name__, "layers_path": lp,
                "feature_layers": vinfo.get("feature_layers"), "n_heads": getattr(SESSION.vision_cfg, "num_attention_heads", None) or getattr(SESSION.vision_cfg, "num_heads", None), "head_dim": SESSION.vision_heads()[1], "grid": vinfo.get("grid"), "image_version": SESSION.image_version, "image": SESSION.image_name,
                "modules": modules, "adds_after": _adds_after(modules),
                "embed": _node(names.get(id(emb), "embeddings"), emb) if emb is not None else None,
                "projector": pnode, "projector_weight": next((f"{pp}.{n}" for n, q in proj.named_parameters() if q.dim() == 2), None)}
    except ValueError:
        return None


# ---------------------------------------------------------------- image UNets (docs/PLAN_1.2.md)
UNET_SITE_HELP = {"block_in": "input of the unit (up units: hidden + skip)", "block_out": "output of the unit, after its attention",
                  "res_out": "what the resnet adds to its shortcut", "res_neurons": "channels after norm2 + activation",
                  "attn_out": "what the attention adds", "attn_heads": "attention heads before the output projection",
                  "skip_in": "the skip part of an up unit's input"}


TEXT_SITE_HELP = {"attn_out": "what self-attention (attn1) adds", "cross_out": "what cross-attention on the prompt (attn2) adds",
                  "ff_out": "what the feed-forward adds"}


def _unet_part(name: str, mod: torch.nn.Module, order: list) -> dict:
    """The node of one child of a unit (resnet / attn / sampler) with its own modules in execution order."""
    rank = {m: i for i, m in reversed(list(enumerate(order)))}
    node = _node(name, mod)
    kids = []
    for n, child in mod.named_children():
        if isinstance(child, torch.nn.ModuleList):                 # attn.to_out: show the Linear itself
            kids += [(f"{n}.{j}", c) for j, c in enumerate(child)]
        else:
            kids.append((n, child))
    kids.sort(key=lambda k: rank.get(k[1], 1e9))
    node["children"] = [_unet_part(f"{name}.{n}", c, order) if ".transformer_blocks." in f"{name}.{n}." else
                        dict(_node(f"{name}.{n}", c), ran=c in rank) for n, c in kids]
    node["ran"] = mod in rank
    return node


def _trace_unet() -> dict:
    m, cfg, units = SESSION.model, SESSION.model.config, SESSION.layers
    order, hooks = [], []
    for mod in m.modules():
        hooks.append(mod.register_forward_pre_hook(lambda mod, _a: order.append(mod)))
    try:
        with torch.no_grad():
            from .diffusion import dummy_text, sample_hw
            m(torch.zeros(1, cfg.in_channels, *sample_hw(m), device=SESSION.device, dtype=SESSION.dtype), 0, **dummy_text(m))
    finally:
        for h in hooks:
            h.remove()
    layers = [{"index": i, "same_as_0": False, "modules": [_unet_part(n, c, order) for n, c in u.named_children()],
               "adds_after": [], "unit": dict(u.meta)} for i, u in enumerate(units)]
    time = []
    for n in ("time_proj", "time_embedding"):
        mod = getattr(m, n)
        time.append(dict(_node(n, mod), children=[_node(f"{n}.{k}", c) for k, c in mod.named_children()]))
    return {"kind": "unet", "model": SESSION.info(),
            "embed": _node("conv_in", m.conv_in), "final_norm": _node("conv_norm_out", m.conv_norm_out),
            "unembed": _node("conv_out", m.conv_out),
            "sites": {**UNET_SITE_HELP, **(TEXT_SITE_HELP if SESSION.is_text else {})}, "layers": layers,
            "unet": {"time": time, "skips": [dict(s) for s in SESSION._skips], "sample_size": cfg.sample_size,
                     "in_channels": cfg.in_channels, "time_scale_shift": cfg.resnet_time_scale_shift, "out_channels": cfg.out_channels,
                     "train_steps": (SESSION.scheduler_config or {}).get("num_train_timesteps", 1000),
                     "scheduler": SESSION.info()["scheduler"], "levels": len(cfg.block_out_channels)}}


# ---------------------------------------------------------------- image VAEs (docs/PLAN_1.3.1.md)
def _trace_image_vae() -> dict:
    from . import image_vae as V
    m, units = SESSION.model, SESSION.layers
    order, hooks = [], []
    for mod in m.modules():
        hooks.append(mod.register_forward_pre_hook(lambda mod, _a: order.append(mod)))
    try:
        V.roundtrip(m, 64)
    finally:
        for h in hooks:
            h.remove()
    layers = [{"index": i, "same_as_0": False, "modules": [_unet_part(n, c, order) for n, c in u.named_children()],
               "adds_after": [], "unit": dict(u.meta)} for i, u in enumerate(units)]
    norm = "conv_norm_out" if hasattr(m.decoder, "conv_norm_out") else "norm_out"
    size = V.LAST.x.shape[-1] if V.LAST is not None else V.SIZE
    return {"kind": "image_vae", "model": SESSION.info(), "embed": _node("encoder.conv_in", m.encoder.conv_in),
            "final_norm": _node(f"decoder.{norm}", getattr(m.decoder, norm)), "unembed": _node("decoder.conv_out", m.decoder.conv_out),
            "sites": {k: v for k, v in UNET_SITE_HELP.items() if k != "skip_in"}, "layers": layers,
            "image_vae": {"latent": V.latent_shape(), "latent_after": V.latent_after(), "sample_size": size,
                          "class": type(m).__name__}}


# ---------------------------------------------------------------- image and video transformers (docs/PLAN_1.4.md, 1.5)
def _trace_dit() -> dict:
    """The same shape as a text model. The order is measured with one small call of block 0 alone: the whole model with
    its compressed weights takes seconds."""
    m, layers = SESSION.model, SESSION.layers
    d, order = SESSION.d_model, []
    family = SESSION._dit["family"]
    if family.groups:
        per_layer = [_grouped_block(i, block, family.groups, getattr(family, "adds", None)) for i, block in enumerate(layers)]
        return _dit_structure(m, family, per_layer)
    hooks = [mod.register_forward_pre_hook(lambda mod, _a: order.append(mod)) for mod in layers[0].modules()]
    try:
        with torch.no_grad():
            zeros = torch.zeros(1, 2, d, device=SESSION.device, dtype=SESSION.dtype)
            layers[0](zeros, torch.zeros(1, 4 * d, device=SESSION.device, dtype=SESSION.dtype))
    finally:
        for h in hooks:
            h.remove()
    per_layer = []
    for i, block in enumerate(layers):                      # the blocks are alike: block 0's order, on each block's modules
        twin = dict(zip(layers[0].modules(), block.modules()))
        ran = [twin[x] for x in order]
        parts = sorted(block.named_children(), key=lambda c: ran.index(c[1]) if c[1] in ran else len(ran))
        modules = [_unet_part(n, part, ran) for n, part in parts]
        per_layer.append({"index": i, "same_as_0": True, "modules": modules, "adds_after": _adds_after(modules)})
    return _dit_structure(m, family, per_layer)


def _grouped_block(i: int, block: torch.nn.Module, groups, adds=None) -> dict:
    """A block shown as the family's groups of its real modules: (name, module paths), None = the module `name` itself."""
    modules = []
    for name, paths in groups:
        if paths is None:
            modules.append(dict(_node(name, block.get_submodule(name)), ran=True))
            continue
        kids = [dict(_node(p, block.get_submodule(p)), ran=True) for p in paths]
        kind = "attn" if name.startswith("attn") else "mlp"
        modules.append({"name": name, "type": "Attention" if kind == "attn" else "MLP", "kind": kind, "params": {},
                        "children": kids, "ran": True})
    return {"index": i, "same_as_0": True, "modules": modules, "adds_after": adds or _adds_after(modules)}


def _dit_structure(m: torch.nn.Module, family, per_layer: list) -> dict:
    d = SESSION.d_model
    note = "every layer reads from and adds to it"
    if family.picture_first:
        note += "; before the layers, 2 small text refiner blocks work on the prompt alone"
    ends = {k: _node(n, m.get_submodule(n)) for k, n in (("embed", family.embed), ("final_norm", family.norm),
                                                        ("unembed", family.head))}
    return {"model": SESSION.info(), **ends, "tied_embeddings": False,
            "residual_stream": {"d_model": d, "note": note},
            "sites": {"resid_pre": "the stream entering the block", "resid_post": "the stream after the block",
                      "attn_out": "what attention returns, before its time gate",
                      **({"cross_out": "what cross-attention on the prompt adds, before its gate"} if family.cross else {}),
                      "mlp_out": "what the MLP returns, before its time gate",
                      "attn_heads": "input of the attention output projection", "mlp_neurons": "MLP gated neurons"},
            "head_dim": SESSION.head_dim, "layers": per_layer,
            "dit": {"grid": list(SESSION._dit["grid"]), "patch": family.patch, "heads": SESSION.n_heads,
                    **({"video": True} if family.video else {})}}


# ---------------------------------------------------------------- model files, view only (docs/PLAN_1.2.1.md)
_GROUPS = {"attn": ("Attention", "attn"), "cross_attn": ("Cross-attention", "attn"), "mlp": ("MLP", "mlp"),
           "conv": ("Convolutions", "other"), "mod": ("Modulation", "other"), "norm": ("Norms", "norm"), "act": ("Activations", "act"),
           "other": ("Other", "other")}


def _leaves(modules: list[str]) -> dict:
    """module path inside a block -> a short name that is unique in the block (parents are added on a clash or a bare number)."""
    def last(m, k):
        return ".".join(m.split(".")[-k:])
    depth = {m: 2 if m.rsplit(".", 1)[-1].isdigit() else 1 for m in modules}
    while True:
        names = [last(m, depth[m]) for m in modules]
        clash = [m for m, n in zip(modules, names) if names.count(n) > 1 and depth[m] < len(m.split("."))]
        if not clash:
            return dict(zip(modules, names))
        for m in clash:
            depth[m] += 1


def _file_block(mf, block: dict) -> list[dict]:
    """The group nodes of one block, in the node format of text models."""
    groups = []
    for g in block["groups"]:
        mods: dict = {}
        for full in g["tensors"]:
            rel = full.removeprefix(block["prefix"] + ".")
            mod, _, short = rel.rpartition(".")
            if not mod:
                mod, short = rel, "weight"
            mods.setdefault(mod, {})[short] = full
        groups.append((g["name"], mods))
    leaf = _leaves([m for _, mods in groups for m in mods])
    out = []
    for name, mods in groups:
        title, kind = _GROUPS.get(name, (name, "other"))
        kids = []
        for mod, tensors in mods.items():
            shapes = {s: list(mf.shape(n)) for s, n in tensors.items()}
            nd = len(shapes.get("weight", next(iter(shapes.values()))))
            typ = "Norm" if name == "norm" else {2: "Linear", 4: "Conv2d", 5: "Conv3d"}.get(nd, "Parameter")
            kids.append({"name": f"{name}.{leaf[mod]}", "type": typ, "kind": "norm" if name == "norm" else _kind_of(leaf[mod], typ),
                         "params": shapes, "tensors": tensors, "fmt": {s: mf.fmt(n) for s, n in tensors.items()},
                         "children": [], "ran": True})
        out.append({"name": name, "type": title, "kind": kind, "params": {}, "children": kids, "ran": True})
    return out


def _trace_file() -> dict:
    mf, part = SESSION.model, SESSION.part
    layers = []
    for i, b in enumerate(mf.blocks(part) if part else []):
        layers.append({"index": i, "label": str(b.get("label", i)), **({"side": b["side"]} if b.get("side") else {}),
                       "modules": _file_block(mf, b)})
    rest = [{"name": n, "shape": list(mf.shape(n)), "fmt": mf.fmt(n)} for n in (mf.rest(part) if part else mf.names())]
    return {"kind": "file", "model": SESSION.info(), "part": part, "layers": layers, "rest": rest}


def file_names() -> dict:
    """'model.layers.N.group.leaf.weight' (how the weight view asks) -> the tensor's name in the open file."""
    return {f"model.layers.{L['index']}.{c['name']}.{s}": full for L in structure()["layers"] for g in L["modules"]
            for c in g["children"] for s, full in c["tensors"].items()}


def structure() -> dict:
    if SESSION.kind == "file":
        with SESSION.lock:
            key = (SESSION.source, id(SESSION.model), SESSION.part, SESSION.image_version)
            if key not in _CACHE:
                out = _trace_file()
                _CACHE.clear()
                _CACHE[key] = out
            return _CACHE[key]
    SESSION.require()
    key = (SESSION.source, id(SESSION.model))
    if key in _CACHE:
        return _CACHE[key]
    # Tracing runs the model. Hooks are global to the model, so without the lock this forward lands in the captures
    # of a tool running on another thread (and that tool's edit hooks see it).
    with SESSION.lock:
        return _trace()


def _trace() -> dict:
    key = (SESSION.source, id(SESSION.model))
    if key in _CACHE:                       # another thread traced it while this one waited for the lock
        return _CACHE[key]
    if SESSION.has_units or SESSION.kind == "dit":
        out = {"unet": _trace_unet, "image_vae": _trace_image_vae, "dit": _trace_dit}[SESSION.kind]()
        _CACHE.clear()
        _CACHE[key] = out
        return out
    layers = SESSION.layers
    names0 = [n for n, _ in layers[0].named_modules()]
    order0 = _order(layers[0])
    per_layer = []
    for i, L in enumerate(layers):
        same = [n for n, _ in L.named_modules()] == names0
        modules = _tree(L, order0 if same else _order(L))
        per_layer.append({"index": i, "same_as_0": same, "modules": modules, "adds_after": _adds_after(modules)})
    info = SESSION.info()
    out = {"model": info,
           "embed": _node(SESSION._paths[2], SESSION.embed),
           "final_norm": _node(SESSION._paths[1], SESSION.final_norm),
           "unembed": _node("lm_head", SESSION.unembed),
           "tied_embeddings": SESSION.unembed.weight.data_ptr() == SESSION.embed.weight.data_ptr(),
           "residual_stream": {"d_model": SESSION.d_model, "note": "every layer reads from and adds to it"},
           "sites": {"resid_pre": "residual entering the layer", "resid_post": "residual after the layer",
                     "attn_out": "what attention adds", "mlp_out": "what the MLP adds", "mlp_in": "MLP's normalised input",
                     "attn_heads": "input of the attention output projection", "mlp_neurons": "MLP hidden neurons"},
           "head_dim": SESSION.head_dim, "layers": per_layer}
    vis = _vision()
    if vis:                                  # only for vision-language models: text models get exactly the structure they always had
        out["vision"] = vis
    _CACHE.clear()
    _CACHE[key] = out
    return out
