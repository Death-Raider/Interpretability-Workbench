"""Generic intervention-stack tool. Any edit, any layer(s), any site; it stacks
with everything else. Viewing/removing/toggling is via /api/stack in the page."""
from __future__ import annotations

import math
import re

from typing import Literal, get_args

import torch
from pydantic import BaseModel, Field, field_validator, model_validator

from ..core import parts
from ..core import picture_acts as PA
from ..core.clt import load_clt
from ..core.experts import check_dims, expert_unit
from ..core.gen import forward
from ..core.hooks import DIT_KINDS, Intervention, NO_TEXT_POSITIONS, tc_sites
from ..core.registry import tool
from ..core.sae import load_artifact
from ..core.session import SESSION, TEXT_SITES, UNET_SITES
from ..core.vectors import load_vector, parse_numbers, resolve_direction

Site = Literal["resid_post", "resid_pre", "attn_out", "mlp_out", "attn_heads", "mlp_neurons",
               # video transformers: what cross-attention on the prompt adds
               "cross_out",
               # vision-language models: the same sites on vision-encoder blocks, and the projector's output
               "vis_resid_post", "vis_resid_pre", "vis_attn_out", "vis_mlp_in", "vis_mlp_out", "vis_mlp_neurons", "vis_attn_heads", "proj_out"]
UNET_KINDS = ("add", "set_proj", "ablate_dir", "scale", "zero", "set_dims", "ablate_heads", "sae_clamp")


def _weight_shape(mod_path: str) -> tuple[int, int]:
    """(rows, cols) of a module's 2-D weight: Linear layers, and plain-weight modules such as MoE routers.
    On a UNet a 4-D conv weight counts as out x (in*kh*kw)."""
    w = getattr(SESSION.model.get_submodule(mod_path), "weight", None)
    if w is not None and w.dim() == 4 and SESSION.has_units:
        return w.shape[0], w[0].numel()
    if w is None or w.dim() != 2:
        raise ValueError(f"{mod_path} has no 2-D weight to edit")
    return w.shape[0], w.shape[1]


def site_layers(site: str) -> int:
    """How many layers a site has: the decoder's, the vision encoder's (vis_*), or 1 for the projector."""
    if site in SESSION.PROJ_SITES or site in SESSION.VIS_SITES:
        if not SESSION.is_vlm:
            raise ValueError(f"site {site!r} needs a vision-language model (e.g. LLaVA)")
        return 1 if site in SESSION.PROJ_SITES else len(SESSION.vision_layers)
    return SESSION.n_layers


def parse_layers(s: str, n: int | None = None) -> list[int]:
    """'20-33' | '3,10,12' | 'all' | '-1' (negative = from the end). n = layer count (default: the decoder's)."""
    s = (s or "").strip().lower()
    n = n or SESSION.n_layers
    if s in ("", "all"):
        return list(range(n))
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part[1:]:
            a, b = part.split("-", 1) if not part.startswith("-") else part[1:].split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            v = int(part)
            out.append(v % n if v < 0 else v)
    bad = [l for l in out if not 0 <= l < n]
    if bad:
        raise ValueError(f"layers {bad} out of range 0..{n - 1}")
    return out


def parse_positions(s: str, roles: bool = True):
    """all | last | prompt | gen | image | text | 3,4,-1. image / text (all image-token positions / all the others) are resolved
    against the prompt when the edit runs; roles=False refuses them (for tools that need real indices up front)."""
    s = (s or "all").strip().lower()
    if s in ("all", "last", "prompt", "gen"):
        return s
    if s in ("image", "text"):
        if not roles:
            raise ValueError(f"positions {s!r} is not supported here: use all | last | prompt | gen | indices")
        return s
    return [int(x) for x in s.replace(" ", "").split(",") if x]


def parse_curve(s: str, n: int) -> list[float]:
    """One number (used for every layer) or exactly n numbers."""
    v = parse_numbers(s).tolist()
    if len(v) == 1:
        return v * n
    if len(v) != n:
        raise ValueError(f"curve has {len(v)} values for {n} layers")
    return v


PART_HELP = ("model: the UNet or transformer. text: the layers of the text encoder (sites resid_post, attn_out, mlp_out; "
             "positions are token numbers of the prompt). vae: the units of the VAE decoder, in running order (positions "
             "row * width + col). text and vae: text-to-image models only.")


class AddIn(BaseModel):
    # show_if: the form shows a field only when these inputs match (list = any of; "x*" = prefix); the rest fold away
    kind: Literal["add", "set_proj", "ablate_dir", "scale", "zero", "set_dims", "patch", "sae_clamp",
                  "ablate_heads", "sae_edge", "clt_replace", "clt_clamp", "expert_scale", "tc_replace"] = Field("add", json_schema_extra={"option_help": {
        "add": "adds coef x a direction to the activations. Fill: direction (+ coef).",
        "set_proj": "sets the activations' projection on a direction to a target. Fill: direction + value.",
        "ablate_dir": "removes the component along a direction. Fill: direction.",
        "scale": "multiplies the activations (or chosen dims) by a factor. Fill: factor (+ dims), or factors (one per dim).",
        "zero": "zeroes the activations (or chosen dims). Fill: dims (blank = all).",
        "set_dims": "sets chosen residual dims to fixed values. Fill: dims + dim_values.",
        "patch": "copies activations from another (clean) prompt. Fill: patch_prompt.",
        "sae_clamp": "clamps one SAE feature to a value. Fill: sae + feature + value; set layers + site to where that SAE was trained.",
        "ablate_heads": "zeroes attention heads (site attn_heads). Fill: heads.",
        "sae_edge": "adds weight x a source SAE feature into a target SAE feature. Fill: sae/feature (source), sae2/feature2 (target), weight. Layers come from the SAEs.",
        "clt_replace": "replaces every MLP output in the CLT's range by its reconstruction. Fill: clt.",
        "clt_clamp": "sets one CLT feature at the source layer. Fill: clt + feature + value, layers = source layer.",
        "tc_replace": "replaces what a transcoder predicts (that MLP's output) by the transcoder. Fill: transcoder; its own layers are used.",
        "expert_scale": "mixture of experts: multiplies hidden neurons of one expert of one layer. Fill: layers (one), expert, factor (+ dims = neurons), or factors."}})
    part: Literal["model", "text", "vae"] = Field("model", description=PART_HELP)
    layers: str = Field("14", description="'14' | '20-27' | '3,10' | 'all'",
                        json_schema_extra={"show_if": {"kind": ["add", "set_proj", "ablate_dir", "scale", "zero", "set_dims", "patch",
                                                                "sae_clamp", "ablate_heads", "clt_clamp", "expert_scale"]}})
    # the listed choices are the language-model ones (a UNet also takes them as aliases); "unet_enum" lists a UNet's own
    site: str = Field("resid_post", json_schema_extra={"enum": list(get_args(Site)), "unet_enum": list(UNET_SITES + TEXT_SITES),      # cross_out, ff_out: text-guided only
                                                       "show_if": {"kind": ["add", "set_proj", "ablate_dir", "scale", "zero",
                                                                            "set_dims", "patch", "sae_clamp", "ablate_heads"]}})
    positions: str = Field("all", description="all | last | prompt | gen | image | text | 3,4,-1 (image / text: the image tokens / every other token, vision-language models)")
    direction: str = Field("random", description="vector:<id> | sae:<id>:<feature> (an SAE feature's decoder direction) | random[:seed] | dim:<i> | paste",
                           json_schema_extra={"choices": "directions", "show_if": {"kind": ["add", "set_proj", "ablate_dir"]}})
    pasted: str = Field("", description="numbers when direction = paste",
                        json_schema_extra={"multiline": True, "show_if": {"kind": ["add", "set_proj", "ablate_dir"], "direction": ["paste"]}})
    coef: str = Field("8", description="one value, or one per layer (a curve)", json_schema_extra={"show_if": {"kind": ["add"]}})
    value: str = Field("0", description="target value (or one per layer)", json_schema_extra={"show_if": {"kind": ["set_proj", "sae_clamp", "clt_clamp"]}})
    expert: int = Field(0, description="expert index in that mixture-of-experts layer", json_schema_extra={"show_if": {"kind": ["expert_scale"]}})
    factor: float = Field(0.0, description="multiply by this", json_schema_extra={"show_if": {"kind": ["scale", "expert_scale"]}})
    dims: str = Field("", description="residual dims (expert_scale: the expert's neurons), e.g. 5,99 (blank = all)",
                      json_schema_extra={"show_if": {"kind": ["scale", "zero", "set_dims", "expert_scale"]}})
    factors: str = Field("", description="instead of factor: one multiplier per entry of dims, e.g. 0,0.5 (or one value for all of them)",
                         json_schema_extra={"show_if": {"kind": ["scale", "expert_scale"]}})
    dim_values: str = Field("", description="values for dims", json_schema_extra={"show_if": {"kind": ["set_dims"]}})
    patch_prompt: str = Field("", description="take activations from this prompt (clean run)", json_schema_extra={"show_if": {"kind": ["patch"]}})
    sae: int = Field(0, description="SAE artifact id (sae_edge: the source SAE)",
                     json_schema_extra={"choices": "artifacts:sae", "show_if": {"kind": ["sae_clamp", "sae_edge"]}})
    feature: int = Field(0, description="feature index (sae_edge: source feature)", json_schema_extra={"show_if": {"kind": ["sae_clamp", "sae_edge", "clt_clamp"]}})
    heads: str = Field("", description="head indices, e.g. 0,5,11 (site attn_heads)", json_schema_extra={"show_if": {"kind": ["ablate_heads"]}})
    sae2: int = Field(0, description="target (dst) SAE id",
                      json_schema_extra={"choices": "artifacts:sae", "show_if": {"kind": ["sae_edge"]}})
    feature2: int = Field(0, description="target feature", json_schema_extra={"show_if": {"kind": ["sae_edge"]}})
    weight: float = Field(1.0, description="dst feature += weight * src feature activation (negative cuts)", json_schema_extra={"show_if": {"kind": ["sae_edge"]}})
    clt: int = Field(0, description="CLT artifact id. clt_replace: the MLP outputs of every layer in its "
                                    "range := its reconstruction. clt_clamp: 'layers' = the source layer, 'feature' set to 'value' "
                                    "(its writes to every later layer change by (value - z) * decoder)",
                     json_schema_extra={"choices": "artifacts:clt", "show_if": {"kind": ["clt_replace", "clt_clamp"]}})
    transcoder: int = Field(0, description="transcoder artifact id: its output point := the transcoder of its input point",
                            json_schema_extra={"choices": "artifacts:transcoder", "show_if": {"kind": ["tc_replace"]}})
    steps: str = Field("", description="denoising steps it applies to, e.g. 0-4 or 3,7 (blank = every step)",
                       json_schema_extra={"only_kind": "unet"})
    label: str = ""

    @field_validator("site")
    @classmethod
    def _known_site(cls, v: str) -> str:
        known = tuple(dict.fromkeys(get_args(Site) + UNET_SITES + TEXT_SITES))
        if v not in known:
            raise ValueError(f"unknown site {v!r}: one of {', '.join(known)}")
        return v


def parse_steps(s: str) -> list[int] | None:
    """'' = every step (None) | '0-4' | '3,7' | '0-2,9'."""
    out = set()
    for part in s.replace(" ", "").split(","):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m or int(m.group(2) or m.group(1)) < int(m.group(1)):
            raise ValueError(f"steps must look like 0-4 or 3,7 (blank = every step), got {s!r}")
        out |= set(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    return sorted(out) or None


def scale_params(factor: float, factors: str, dims: list[int] | None) -> dict:
    """Params of a 'scale' item: {factor, dims}, or {dims, factors} (one per dim) when `factors` is filled."""
    if not factors.strip():
        return {"factor": factor, "dims": dims}
    try:
        f = [float(x) for x in re.split(r"[,\s\[\]]+", factors.strip()) if x]
    except ValueError:
        raise ValueError(f"factors must be numbers, got {factors!r}") from None
    if not dims:
        raise ValueError("factors needs dims: one factor per listed dim (to scale everything, use factor)")
    if len(f) == 1:
        f *= len(dims)
    if len(f) != len(dims):
        raise ValueError(f"got {len(f)} factors for {len(dims)} dims: give one per dim, or one value")
    if not all(math.isfinite(x) and abs(x) <= 3.4e38 for x in f):       # 3.4e38: the float32 limit the edit runs in
        raise ValueError("factors must be finite numbers")
    if min(dims) < 0:
        raise ValueError("dims must be 0 or larger when factors is used")
    if len(set(dims)) != len(dims):
        twice = sorted({d for d in dims if dims.count(d) > 1})
        raise ValueError(f"dim(s) {','.join(map(str, twice[:10]))} listed more than once: one factor per dim")
    return {"dims": dims, "factors": f}


def _heads(text: str) -> list[int]:
    """Head numbers of ablate_heads: a head outside the layer would silently remove nothing."""
    heads = [int(x) for x in parse_numbers(text).tolist()]
    n = SESSION.n_heads
    if not heads or not all(0 <= h < n for h in heads):
        raise ValueError(f"ablate_heads needs heads 0..{n - 1}, got {heads}")
    return heads


def expert_item(inp: AddIn) -> Intervention:
    """The one Stack item of an expert_scale: one MoE layer, one expert; inp.site is not used."""
    SESSION.require()
    layers = parse_layers(inp.layers)
    if len(layers) != 1:
        raise ValueError(f"expert_scale takes exactly one layer (an expert belongs to one layer), got {inp.layers!r}")
    L = layers[0]
    n = expert_unit(L, inp.expert).n
    dims = [int(x) for x in parse_numbers(inp.dims).tolist()] if inp.dims.strip() else None
    check_dims(dims, n)
    p = {"expert": inp.expert, **scale_params(inp.factor, inp.factors, dims)}
    what = "all neurons" if not dims else f"{len(dims)} neuron(s)"
    how = "x per neuron" if "factors" in p else f"x{inp.factor:g}"
    return Intervention("expert_scale", L, "mlp_out", parse_positions(inp.positions), p,
                        inp.label or f"L{L} expert {inp.expert}: {what} {how}")


def _image_kind() -> str:
    return "VAE" if SESSION.kind == "image_vae" else "UNet"


def _image_sae(aid: int, layer: int, site: str):
    """An SAE artifact for an image model, used where it was trained."""
    PA.require()
    sae = load_artifact(aid)
    PA.check_sae(sae, layer, site, f"SAE {aid}")
    return sae


def _unet_direction(spec: str, pasted: str, width: int, layer: int | None = None, site: str | None = None) -> torch.Tensor:
    """A direction at a unit's width. random / dim / paste are built for it; saved ones must already have it. An SAE feature
    (sae:<id>:<feature>) is its decoder direction, at the layer and site the SAE was trained on."""
    spec = (spec or "").strip()
    if spec.startswith("random"):
        seed = int(spec.split(":")[1]) if ":" in spec else 0
        v = torch.randn(width, generator=torch.Generator().manual_seed(seed))
        return v / v.norm()
    if spec.startswith("dim:"):
        i = int(spec.split(":")[1])
        if not 0 <= i < width:
            raise ValueError(f"dim:{i} is outside this site's {width} channels")
        v = torch.zeros(width)
        v[i] = 1.0
        return v
    if spec == "paste":
        v = parse_numbers(pasted)
    elif spec.startswith("vector:"):
        v = load_vector(int(spec.split(":")[1]))
    elif spec.startswith("sae:") and layer is not None:
        _, aid, f = spec.split(":")
        v = _image_sae(int(aid), layer, site).decoder_dir(int(f), model_space=True).cpu()
    else:
        raise ValueError(f"direction {spec!r} is not available on an image {_image_kind()}: use random[:seed], dim:<channel>, paste, "
                         "a saved vector:<id> of the site's width or sae:<id>:<feature>")
    v = v.float().flatten()
    if v.numel() != width:
        raise ValueError(f"direction {spec!r} has {v.numel()} numbers, but this site has {width} channels")
    return v


def _check_feature(sae, f: int):
    if not 0 <= f < sae.cfg["d_sae"]:
        raise ValueError(f"feature {f} out of range 0..{sae.cfg['d_sae'] - 1}")


def _unet_add(inp: AddIn, ctx) -> dict:
    """stack_add on a UNet or image VAE: every unit is checked before the first item is added."""
    if inp.kind not in UNET_KINDS:
        raise ValueError(f"{inp.kind} works on language models; on an image {_image_kind()} use {', '.join(UNET_KINDS)}")
    if inp.steps.strip() and SESSION.kind != "unet":
        raise ValueError("steps only applies to image UNets (denoising steps)")
    layers = parse_layers(inp.layers)
    site, pos, steps = SESSION.canon_site(inp.site), parse_positions(inp.positions), parse_steps(inp.steps)
    if isinstance(pos, str) and pos != "all":
        raise ValueError(f"positions {pos!r} is for language models: on an image {_image_kind()} use all or flat positions (row * width + col)")
    dims = [int(x) for x in parse_numbers(inp.dims).tolist()] if inp.dims.strip() else None
    coefs, values = parse_curve(inp.coef, len(layers)), parse_curve(inp.value, len(layers))
    if inp.kind == "sae_clamp" and SESSION.kind != "unet":
        PA.require()                                      # refuses: no SAE can be made on an image VAE
    ivs = []
    for i, L in enumerate(layers):
        width = SESSION.site_dim(site, L)
        if inp.kind in ("scale", "zero", "set_dims") and dims and not all(-width <= d < width for d in dims):
            raise ValueError(f"dims must be inside the {width} channels of unit {L} {site}")
        if inp.kind in ("add", "set_proj", "ablate_dir"):
            p = {"vector": _unet_direction(inp.direction, inp.pasted, width, L, site), "direction": inp.direction}
            if inp.kind == "add":
                p["coef"] = coefs[i]
            elif inp.kind == "set_proj":
                p["value"] = values[i]
        elif inp.kind == "scale":
            p = scale_params(inp.factor, inp.factors, dims)
        elif inp.kind == "zero":
            p = {"dims": dims}
        elif inp.kind == "set_dims":
            vals = parse_numbers(inp.dim_values).tolist()
            if not dims or len(vals) not in (1, len(dims)):
                raise ValueError("set_dims needs dims and one value per dim")
            p = {"dims": dims, "values": vals}
        elif inp.kind == "sae_clamp":
            p = {"sae": _image_sae(inp.sae, L, site), "feature": inp.feature, "value": values[i]}
            _check_feature(p["sae"], inp.feature)
        else:                                             # ablate_heads
            if site != "attn_heads":
                raise ValueError("ablate_heads needs site attn_heads")
            heads = [int(x) for x in parse_numbers(inp.heads).tolist()]
            n = SESSION.layers[L].meta["heads"]
            if not heads or not all(0 <= h < n for h in heads):
                raise ValueError(f"unit {L} has heads 0..{n - 1}, got {heads}")
            p = {"heads": heads, "mode": "zero"}
        ivs.append(Intervention(inp.kind, L, site, pos, p, inp.label or f"{inp.kind}@{L}", steps=steps))
    added = [ctx.stack.add(iv).describe() for iv in ivs]
    return {"text": f"added {len(added)} intervention(s)", "data": added}


CODER_KINDS = ("tc_replace", "clt_replace", "clt_clamp")


def _coder_add(inp: AddIn, ctx) -> dict:
    """stack_add of a trained transcoder or CLT, on every kind of model. On an image transformer `all` means the picture
    tokens, which is what an image model's dictionary learned from."""
    SESSION.require()
    image = SESSION.has_units or SESSION.kind == "dit"
    if image:
        PA.require()
    steps = parse_steps(inp.steps) if image else None
    if inp.steps.strip() and not image:
        raise ValueError("steps only applies to image UNets (denoising steps)")
    pos = parse_positions(inp.positions)
    if image and isinstance(pos, str) and pos != "all" and not (SESSION.kind == "dit" and pos in ("text", "image")):
        raise ValueError(f"positions {pos!r} is for language models: on an image model use all or numbers")
    if SESSION.kind == "dit" and pos == "all":
        pos = "image"

    def fits(layer, site, width, what):
        have = SESSION.site_dim(PA.check_point(layer, site)[1], layer)
        if have != width:
            raise ValueError(f"{what} has {width} numbers at layer {layer} {site}, the loaded model {have}: trained on another model")

    if inp.kind == "tc_replace":
        tc = load_artifact(inp.transcoder, types=("transcoder",))
        li, si, lo, so = tc_sites(tc)
        if image:
            fits(li, si, tc.cfg["d_in"], f"transcoder {inp.transcoder}")
            fits(lo, so, tc.W_dec.shape[1], f"transcoder {inp.transcoder}")
        iv = ctx.stack.add(Intervention(inp.kind, lo, so, pos, {"tc": tc}, inp.label or f"tc_replace tc{inp.transcoder} L{lo}", steps=steps))
        return {"text": f"added tc_replace (transcoder {inp.transcoder}: layer {li} {si} -> layer {lo} {so})", "data": [iv.describe()]}
    clt = load_clt(inp.clt)
    if image:
        for l in clt.layers:
            fits(l, clt.sites(l)[0], clt.cfg["d"], f"CLT {inp.clt}")
    p, at = {"clt": clt}, clt.layers[0]
    if inp.kind == "clt_clamp":
        at = parse_layers(inp.layers)[0]
        clt._i(at)
        if image and not 0 <= inp.feature < clt.cfg["d_sae"]:
            raise ValueError(f"feature {inp.feature} out of range 0..{clt.cfg['d_sae'] - 1}")
        p |= {"feature": inp.feature, "value": parse_curve(inp.value, 1)[0] if image else
              parse_curve(inp.value, len(parse_layers(inp.layers)))[0], "source_layer": at}
    iv = ctx.stack.add(Intervention(inp.kind, at, clt.sites(at)[1], pos, p,
                                    inp.label or (f"{inp.kind} clt{inp.clt}" + (f" L{at}:{inp.feature}" if p.get("feature") is not None else "")),
                                    steps=steps))
    return {"text": f"added {inp.kind} (CLT {inp.clt}, layers {clt.layers[0]}-{clt.layers[-1]})", "data": [iv.describe()]}


def _part_add(inp: AddIn, ctx) -> dict:
    """stack_add on the text encoder or the VAE: every layer is checked before the first item is added."""
    SESSION.require()
    parts.require()
    if inp.kind not in parts.KINDS:
        raise ValueError(f"{inp.kind} does not work on the {parts.NAMES[inp.part]}: use {', '.join(parts.KINDS[:-1])}, "
                         "or stack_bypass")
    layers = parse_layers(inp.layers, parts.n_layers(inp.part))
    site = "block_out" if inp.part == "vae" and inp.site == "resid_post" else inp.site    # the VAE's only site
    if site not in parts.SITES[inp.part]:
        raise ValueError(f"the {parts.NAMES[inp.part]} has no site {site!r}: use {', '.join(parts.SITES[inp.part])}")
    pos, steps = parse_positions(inp.positions), parse_steps(inp.steps)
    dims = [int(x) for x in parse_numbers(inp.dims).tolist()] if inp.dims.strip() else None
    coefs = parse_curve(inp.coef, len(layers))
    ivs = []
    for i, L in enumerate(layers):
        if inp.kind == "add":
            p = {"vector": _unet_direction(inp.direction, inp.pasted, parts.width(inp.part, L)),
                 "direction": inp.direction, "coef": coefs[i]}
        elif inp.kind == "scale":
            p = scale_params(inp.factor, inp.factors, dims)
        elif inp.kind == "zero":
            p = {"dims": dims}
        else:
            p = {"dims": dims, "values": parse_numbers(inp.dim_values).tolist()}
        name = f"{'T' if inp.part == 'text' else 'VAE '}{L}"
        ivs.append(Intervention(inp.kind, L, site, pos, p, inp.label or f"{inp.kind}@{name}", steps=steps, part=inp.part))
        parts.check(ivs[-1])
    added = [ctx.stack.add(iv).describe() for iv in ivs]
    return {"text": f"added {len(added)} intervention(s) to the {parts.NAMES[inp.part]}", "data": added}


@tool("stack_add", "Stack", "Add intervention", "Push an edit onto the stack; every later run uses it until removed.", AddIn,
      kinds=("lm", "unet", "image_vae", "dit"))
def stack_add(inp: AddIn, ctx):
    if inp.part != "model":
        return _part_add(inp, ctx)
    if inp.kind in CODER_KINDS:
        return _coder_add(inp, ctx)
    if SESSION.has_units:
        return _unet_add(inp, ctx)
    dit = SESSION.kind == "dit"
    steps = parse_steps(inp.steps) if dit else None
    if dit:
        if inp.kind not in DIT_KINDS:
            raise ValueError(f"{inp.kind} does not work on a {SESSION.dit_name}: use {', '.join(DIT_KINDS[:8])}")
        if inp.positions.strip().lower() in ("last", "prompt", "gen"):
            raise ValueError(f"positions {inp.positions!r} is for language models: use all, text, image or token numbers")
    if inp.steps.strip() and not dit:
        raise ValueError("steps only applies to image UNets (denoising steps)")
    if inp.site not in get_args(Site):
        raise ValueError(f"site {inp.site!r} is a site of an image UNet or VAE")
    if inp.kind == "expert_scale":
        iv = ctx.stack.add(expert_item(inp))
        return {"text": f"added 1 intervention(s): expert {inp.expert} of layer {iv.layer}", "data": [iv.describe()]}
    layers = parse_layers(inp.layers, site_layers(inp.site)) if inp.site in SESSION.PROJ_SITES + SESSION.VIS_SITES \
        else parse_layers(inp.layers)
    if inp.site == "cross_out":
        SESSION.module_for(layers[0], inp.site)                  # a clear error on a model without cross-attention
    pos = parse_positions(inp.positions)
    if dit and pos == "text" and SESSION._dit["family"].cross:
        raise ValueError(NO_TEXT_POSITIONS)
    dims = [int(x) for x in parse_numbers(inp.dims).tolist()] if inp.dims.strip() else None
    coefs = parse_curve(inp.coef, len(layers))
    values = parse_curve(inp.value, len(layers))
    if inp.kind == "sae_edge":
        src, dst = load_artifact(inp.sae), load_artifact(inp.sae2)
        (ls, ss), (ld, sd) = (src.cfg["layer"], src.cfg["site"]), (dst.cfg["layer"], dst.cfg["site"])
        if (ld, sd) < (ls, ss) and ld < ls:
            raise ValueError(f"target SAE (L{ld}) is before source SAE (L{ls})")
        buf = {}
        lab = inp.label or f"edge s{inp.sae}:{inp.feature}->s{inp.sae2}:{inp.feature2} x{inp.weight}"
        tap = ctx.stack.add(Intervention("sae_tap", ls, ss, pos, {"sae": src, "feature": inp.feature, "buf": buf}, lab + " (tap)"))
        edge = ctx.stack.add(Intervention("sae_edge", ld, sd, pos, {"sae": dst, "feature": inp.feature2, "buf": buf,
                                                                   "weight": inp.weight}, lab))
        return {"text": "added edge edit (tap + edge)", "data": [tap.describe(), edge.describe()]}
    vec = resolve_direction(inp.direction, inp.pasted) if inp.kind in ("add", "set_proj", "ablate_dir") else None
    if dit and vec is not None and inp.direction.strip().startswith("sae:"):
        for L in layers:
            _image_sae(int(inp.direction.split(":")[1]), L, inp.site)
    if dit and inp.kind == "sae_clamp":
        for L in layers:                                  # every layer is checked before the first item is added
            _check_feature(_image_sae(inp.sae, L, inp.site), inp.feature)
        pos = "image" if pos == "all" else pos            # the SAE was trained on picture tokens only
    added = []
    for i, L in enumerate(layers):
        p = {}
        if inp.kind == "add":
            p = {"vector": vec, "coef": coefs[i], "direction": inp.direction}
        elif inp.kind == "set_proj":
            p = {"vector": vec, "value": values[i], "direction": inp.direction}
        elif inp.kind == "ablate_dir":
            p = {"vector": vec, "direction": inp.direction}
        elif inp.kind == "scale":
            p = scale_params(inp.factor, inp.factors, dims)
        elif inp.kind == "zero":
            p = {"dims": dims}
        elif inp.kind == "set_dims":
            p = {"dims": dims, "values": parse_numbers(inp.dim_values).tolist()}
        elif inp.kind == "patch":
            _, cap, _ = forward(inp.patch_prompt, use_stack=False, capture=[(L, inp.site)])
            p = {"source": cap[(L, inp.site)], "patch_prompt": inp.patch_prompt}
        elif inp.kind == "sae_clamp":
            p = {"sae": load_artifact(inp.sae), "feature": inp.feature, "value": values[i]}
        elif inp.kind == "ablate_heads":
            if inp.site != "attn_heads":
                raise ValueError("ablate_heads needs site attn_heads")
            p = {"heads": _heads(inp.heads), "mode": "zero"}
        iv = ctx.stack.add(Intervention(inp.kind, L, inp.site, pos, p, inp.label or f"{inp.kind}@{L}", steps=steps))
        added.append(iv.describe())
    return {"text": f"added {len(added)} intervention(s)", "data": added}


class WeightEditIn(BaseModel):
    param: str = Field(..., description="parameter name, e.g. model.layers.12.self_attn.q_proj.weight")
    edits: str = Field(..., description='what to change: "row,col,delta; row,col,delta" (the weight at [row, col] changes BY delta)')
    label: str = ""


@tool("stack_weight_edit", "Stack", "Edit weights (as a stack item)",
      "Change individual weights of one Linear layer. Stored as a stack item (a hook adds delta * input[col] to output[row]), so the model's "
      "weights stay untouched and the edit can be toggled, saved, diffed and removed like any other stack item.", WeightEditIn,
      kinds=("lm", "unet", "image_vae", "dit"))
def stack_weight_edit(inp: WeightEditIn, ctx):
    import re
    inp.param = SESSION.real_name(inp.param.strip())
    if not inp.param.endswith(".weight"):
        raise ValueError("param must end in .weight")
    mod_path = inp.param[:-len(".weight")]
    n_out, n_in = _weight_shape(mod_path)
    edits = []
    for part in inp.edits.replace("\n", ";").split(";"):
        if not part.strip():
            continue
        r, c, d = [x.strip() for x in part.split(",")]
        r, c, d = int(r), int(c), float(d)
        if not (0 <= r < n_out and 0 <= c < n_in):
            raise ValueError(f"[{r}, {c}] is outside {n_out} x {n_in}")
        edits.append([r, c, d])
    if not edits:
        raise ValueError("no edits given")
    m = re.search(r"(?:\.layers?|transformer_blocks)\.(\d+)\.|\.h\.(\d+)\.", inp.param)
    L = int(next(g for g in m.groups() if g)) if m else 0
    if SESSION.has_units:
        L = SESSION.unit_of(mod_path)
    iv = ctx.stack.add(Intervention("weight_edit", L, "weights", "all", {"module": mod_path, "param": inp.param, "edits": edits},
                                    inp.label or f"weights {mod_path.split('.', 3)[-1]} x{len(edits)}"))
    return {"text": f"added a weight edit with {len(edits)} change(s) to {inp.param} (stored weights untouched)", "data": [iv.describe()]}


class HeadCurveIn(BaseModel):
    layer: int = Field(..., description="the layer whose attention heads to scale")
    factors: str = Field(..., description="one factor per head, e.g. '1,1,0.5,0,...' (1 = unchanged, 0 = off, 2 = doubled). Heads left at 1 add nothing.")
    positions: str = Field("all", description="all | last | prompt | gen | image | text | 3,4,-1 (image / text: the image tokens / every other token, vision-language models)")
    label: str = ""


@tool("stack_head_curve", "Stack", "Scale each attention head of one layer",
      "The second level of the layer curve: one factor per head of one layer (scales that head's output before o_proj). Each head whose factor is not 1 "
      "becomes one Stack item.", HeadCurveIn, kinds=("lm", "unet", "dit"))
def stack_head_curve(inp: HeadCurveIn, ctx):
    if SESSION.kind == "unet":
        if not 0 <= inp.layer < SESSION.n_layers:
            raise ValueError("layer out of range")
        SESSION.module_for(inp.layer, "attn_heads")            # a clear error on a unit without attention
        hd, nh = SESSION.head_dim_at(inp.layer), SESSION.layers[inp.layer].meta["heads"]
    else:
        hd, nh = SESSION.head_dim, SESSION.n_heads
    f = [float(x) for x in re.split(r"[,\s;]+", inp.factors.strip()) if x]
    if len(f) != nh:
        raise ValueError(f"need {nh} factors (one per head), got {len(f)}")
    if not 0 <= inp.layer < SESSION.n_layers:
        raise ValueError("layer out of range")
    pos = parse_positions(inp.positions)
    added = []
    for h, v in enumerate(f):
        if abs(v - 1.0) < 1e-9:
            continue
        iv = ctx.stack.add(Intervention("scale", inp.layer, "attn_heads", pos, {"factor": v, "dims": list(range(h * hd, (h + 1) * hd))},
                                        inp.label or f"head L{inp.layer}.H{h} x{v:g}"))
        added.append(iv.describe())
    return {"text": f"added {len(added)} head scale(s) at L{inp.layer}", "data": added}


class WeightMaskIn(BaseModel):
    param: str = Field(..., description="parameter name, e.g. model.layers.23.mlp.down_proj.weight")
    threshold: float = Field(..., description="absolute weight size |w| the mask is cut at")
    invert: bool = Field(False, description="off: zero the weights with |w| < threshold (keep the big ones). on: zero the weights with |w| >= threshold (keep only the small ones)")
    rows: str = Field("", description="optional row range 'a-b' (end exclusive); empty = all rows (e.g. one attention head of q_proj = its 128 rows)")
    cols: str = Field("", description="optional column range 'a-b' (end exclusive); empty = all columns (one head of o_proj = its 128 columns)")
    label: str = ""


def _rng(txt, n):
    if not txt.strip():
        return 0, n
    a, b = [int(x) for x in txt.replace(":", "-").split("-")]
    if not 0 <= a < b <= n:
        raise ValueError(f"range {txt} is outside 0-{n}")
    return a, b


@tool("stack_weight_mask", "Stack", "Prune weights by size (as a stack item)",
      "Zero every weight of one Linear (or one block of it, e.g. one attention head) below a size threshold, or only keep the small ones. "
      "Stored as a stack item. A forward hook applies the mask without changing the stored weights.", WeightMaskIn,
      kinds=("lm", "unet", "image_vae", "dit"))
def stack_weight_mask(inp: WeightMaskIn, ctx):
    import re
    inp.param = SESSION.real_name(inp.param.strip())
    if not inp.param.endswith(".weight"):
        raise ValueError("param must end in .weight")
    mod_path = inp.param[:-len(".weight")]
    n_out, n_in = _weight_shape(mod_path)
    mod = SESSION.model.get_submodule(mod_path)
    r0, r1 = _rng(inp.rows, n_out)
    c0, c1 = _rng(inp.cols, n_in)
    w = mod.weight.detach()
    a = (w.flatten(1) if w.dim() == 4 else w)[r0:r1, c0:c1].float().abs()
    z = (a >= inp.threshold) if inp.invert else (a < inp.threshold)
    n, tot = int(z.sum()), int(a.numel())
    m = re.search(r"(?:\.layers?|transformer_blocks)\.(\d+)\.|\.h\.(\d+)\.", inp.param)
    L = int(next(g for g in m.groups() if g)) if m else 0
    if SESSION.has_units:
        L = SESSION.unit_of(mod_path)
    scope = "" if (r0, r1, c0, c1) == (0, n_out, 0, n_in) else f" [{r0}:{r1},{c0}:{c1}]"
    iv = ctx.stack.add(Intervention("weight_mask", L, "weights", "all", {"module": mod_path, "param": inp.param, "threshold": inp.threshold, "invert": inp.invert,
                                                                       "r0": r0, "r1": r1, "c0": c0, "c1": c1, "zeroed": n},
                                    inp.label or f"prune {mod_path.split('.', 3)[-1]}{scope} |w|{'>=' if inp.invert else '<'}{inp.threshold:.3g}"))
    return {"text": f"zeroes {n} of {tot} weights ({100 * n / max(tot, 1):.1f}%) in {inp.param}{scope} (stored weights untouched)", "data": [iv.describe()]}


class BypassIn(BaseModel):
    part: Literal["model", "text", "vae"] = Field("model", description=PART_HELP)
    layers: str = Field("0", description="layers, e.g. 5 | 3,7 | 10-14")
    skip: Literal["block", "attn", "mlp"] = Field("block", description="block: the whole decoder layer becomes an identity (its output = its input). "
                                                  "attn / mlp: that sub-block outputs zeros, so it adds nothing to the residual stream (mlp includes MoE blocks).")
    label: str = ""

    @model_validator(mode="before")
    @classmethod
    def _old_part(cls, d):
        """Before 2.0 `part` said what is skipped."""
        if isinstance(d, dict) and d.get("part") in ("block", "attn", "mlp"):
            d = {**d, "skip": d["part"], "part": "model"}
        return d


@tool("stack_bypass", "Stack", "Skip a block (identity)", "Switch a layer (or just its attention / MLP / MoE block) off so it acts as an identity. "
      "Stored as a stack item: toggle, diff and remove it like any other.", BypassIn, kinds=("lm", "unet", "image_vae", "dit"))
def stack_bypass(inp: BypassIn, ctx):
    SESSION.require()
    sites = {"block": "resid_post", "attn": "attn_out", "mlp": "mlp_out"}
    if inp.part != "model":
        parts.require()
        ivs = [Intervention("bypass", L, "block_out" if inp.part == "vae" else sites[inp.skip], "all", {"part": inp.skip},
                            inp.label or f"skip {'T' if inp.part == 'text' else 'VAE '}{L}", part=inp.part)
               for L in parse_layers(inp.layers, parts.n_layers(inp.part))]
        for iv in ivs:
            parts.check(iv)
        out = [ctx.stack.add(iv).describe() for iv in ivs]
        return {"text": f"added {len(out)} bypass item(s) to the {parts.NAMES[inp.part]}", "data": out}
    ls = parse_layers(inp.layers)
    if SESSION.has_units:                           # check every unit before the first item is added
        for L in ls:
            SESSION.module_for(L, "res_out" if inp.skip != "attn" else "attn_out")
    out = []
    for L in ls:
        what = {"block": "layer", "attn": "attention", "mlp": "MLP"}[inp.skip]
        out.append(ctx.stack.add(Intervention("bypass", L, SESSION.canon_site(sites[inp.skip]), "all",
                                              {"part": inp.skip}, inp.label or f"skip {what} L{L}")).describe())
    return {"text": f"added {len(out)} bypass item(s): {inp.skip} of layers {inp.layers} now act as an identity", "data": out}
