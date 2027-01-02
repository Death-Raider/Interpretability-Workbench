"""Hook manager: a STACK of interventions applied together in one forward pass,
plus activation capture. Nothing is baked into the model; hooks attach on
entry and detach on exit, so no reload is ever needed.

Sites: resid_pre | resid_post | attn_out | mlp_out (per decoder layer).

Video transformers (docs/PLAN_1.5.md): LTX 2.5 holds picture tokens only ("image" = "all", "text" is refused) and has
the site cross_out, what cross-attention adds. MiniMax H3 holds [prompt | audio | picture]: the audio rows are taken out
at the hooks, so nothing outside sees or edits them.

Positions (absolute token indices, so they stay correct with a KV cache):
  "all"    every token, prompt and generated
  "last"   the last token of every forward call (= every generated token)
  "prompt" only prompt tokens        "gen" only generated tokens
  [i, j]   explicit absolute indices (negative = from end of prompt)

Image UNets (docs/PLAN_1.2.md): a feature map (B, C, H, W) is edited as (B, H*W, C), positions are flat indices
(row * W + col) or "all", and Intervention.steps limits an item to some denoising steps.
Image VAEs (docs/PLAN_1.3.1.md) use the same, without steps; a one-frame map (B, C, 1, H, W) is treated as (B, C, H, W).
Text-to-image transformers (docs/PLAN_1.4.md): tokens are [prompt | picture] (a model that holds them the other way
round is reordered at the hooks, so nothing outside sees it); positions are "all", "text", "image" or
numbers in the joined sequence of the cond call (in the uncond call a picture number means the same picture token and
prompt numbers are skipped). Intervention.steps applies.

Kinds and params:
  add        vector (d,), coef          h += coef * vector
  set_proj   vector, value              h += (value - h.d) d          (d = unit vector)
  ablate_dir vector                     h -= (h.d) d
  scale      factor, dims?              h[..., dims] *= factor
             factors, dims              h[..., dims[i]] *= factors[i]   (instead of factor; dims unique)
  zero       dims?                      h[..., dims] = 0
  set_dims   dims, values               h[..., dims] = values
  patch      source (T_src, d)          h[pos] = source[pos]  (positions present in source)
             picture                    on a transformer: source holds the picture tokens only
  set_vec    vector (d,)                h[pos] = vector   (REPLACE the state at the positions, e.g. positions=[7] with a vector
                                        from another model; used by fit_rotation's patch test)
  sae_clamp  sae (SAE object), feature, value   set one SAE feature to value, edit h by decoder diff
  ablate_heads heads [h...], mode zero|mean, mean? (d,)   site attn_heads only: per-head slices
  expert_mask  experts [e...]        MoE: the layer's router cannot pick these experts (all tokens)
  expert_scale expert, factor, dims?  MoE: that expert's hidden units (all, or `dims`) times factor (or `factors`, one per
                                     dim), wherever the router sent a token to it. `layer` = the MoE layer; site is
                                     descriptive. Items on one expert multiply.
  sae_tap    sae, feature, buf (dict)    read-only: store feature activation in buf["z"]
  sae_edge   sae (dst), feature (dst), buf (shared with a sae_tap), weight
                                       dst feature += weight * tapped src activation (an edge edit)

Transcoder kinds (registered on the MLP block, they see its input AND output; layer = the MLP's layer):
  tc_replace tc (Transcoder)             MLP output := transcoder(MLP input)   (replacement model at that layer)
  tc_clamp   tc, feature, value          set one transcoder feature to value: out += (value - z_f) * W_dec[f]
  tc_tap     tc, feature, buf            read-only: store transcoder feature activation in buf["z"]
  tc_edge    tc (dst), feature, buf, weight   out += weight * tapped activation * W_dec[f]   (an edge edit;
                                        the tap can be a sae_tap or a tc_tap at an earlier point)

VAE kind (same hooks; layer / site = the point it writes):
  vae_replace tc (core.vae.VAE)          output point := VAE(input point), the same point or a later one. Position 0 (not on a UNet)
                                        and tokens whose input norm is above cfg outlier_norm are left as they are
  vae_steer  tc (VAE, same point), direction (d_lat,), coef     h += decode(mu(h) + coef * direction) - decode(mu(h)). coef = 0
                                        changes nothing; position 0 and the same large-norm tokens are left as they are

A SPAN transcoder reads (layer, in_site) and writes (out_layer, out_site) (a later layer, or a later site of the same
layer): its tc_* edits capture the input at the first point and edit the output at the second, in the same forward pass.
The Intervention's layer/site are the output point (the input point for tc_tap).

Cross-layer transcoder kinds (param "clt" = CLT; layer/site on the Intervention are descriptive: its MLP inputs are read
at mlp_in of every layer in its range, its outputs written at mlp_out of every layer):
  clt_replace clt                         MLP output of every layer in the CLT's range := CLT reconstruction
  clt_clamp   clt, feature, value, source_layer   feature `feature` of source_layer set to value: at every l' >= source_layer
                                         out += (value - z) * W_dec[source_layer -> l'][feature]

Extra sites: mlp_in (input of the MLP block, after its norm; pre-hook). attn_heads (input of o_proj, n_heads*head_dim wide) and mlp_neurons
(input of down_proj, d_mlp wide); both are forward PRE-hooks on that projection.
"""
from __future__ import annotations

import itertools
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from .session import SESSION, ModelSession
from .stream import StreamLinear

_ids = itertools.count(1)
TC_KINDS = ("tc_replace", "tc_clamp", "tc_tap", "tc_edge", "vae_replace", "vae_steer")
CLT_KINDS = ("clt_replace", "clt_clamp")
UNET_KINDS = ("add", "set_proj", "ablate_dir", "scale", "zero", "set_dims", "patch", "set_vec", "ablate_heads",
              "weight_edit", "weight_mask", "bypass", "vae_replace", "vae_steer", "sae_clamp",
    "tc_replace", "tc_clamp", "clt_replace", "clt_clamp")
# text-to-image transformers (docs/PLAN_1.4.md)
DIT_KINDS = ("add", "set_proj", "ablate_dir", "scale", "zero", "set_dims", "set_vec", "ablate_heads", "weight_edit",
             "weight_mask", "bypass", "sae_clamp", "vae_replace", "vae_steer",
    "tc_replace", "tc_clamp", "clt_replace", "clt_clamp")
# what tools put on an image model themselves (patching, graph edges); stack_add does not offer them there
TOOL_KINDS = ("patch", "sae_tap", "sae_edge", "tc_tap", "tc_edge")
# where each site sits inside a layer (mlp_in = between attn_out and mlp_out)
SITE_ORDER = {"resid_pre": 0, "attn_out": 2, "cross_out": 2.5, "mlp_in": 3, "mlp_out": 4, "resid_post": 5}


NO_TEXT_POSITIONS = ("positions 'text' does not exist on this video transformer: the prompt is not in the stream, it enters "
                     "every block through cross-attention (site cross_out)")


def site_order(layer: int, site: str) -> tuple[int, int]:
    return (int(layer), SITE_ORDER.get(site, 5))


def tc_sites(tc) -> tuple[int, str, int, str]:
    """(in_layer, in_site, out_layer, out_site) of a transcoder."""
    c = tc.cfg
    return int(c["layer"]), c["in_site"], int(c.get("out_layer", c["layer"])), c["out_site"]


@dataclass
class Intervention:
    kind: str
    layer: int
    site: str = "resid_post"
    positions: Any = "all"
    params: dict = field(default_factory=dict)   # tensors allowed (vector, source, sae)
    label: str = ""
    enabled: bool = True
    id: int = field(default_factory=lambda: next(_ids))
    steps: list[int] | None = None        # denoising steps it applies to; None = every run
    part: str = ""                        # "" = the model itself; "text" / "vae" (core/parts.py)

    def describe(self) -> dict:
        """JSON-safe description for the run log and the UI."""
        p = {}
        for k, v in self.params.items():
            if isinstance(v, torch.Tensor):
                p[k] = f"tensor{tuple(v.shape)}"
            elif hasattr(v, "describe"):
                p[k] = v.describe()
            elif k == "buf":
                p[k] = f"shared buffer #{id(v) % 10000}"      # tap/edge link; holds live tensors
            else:
                try:
                    json.dumps(v)
                    p[k] = v
                except (TypeError, ValueError):
                    p[k] = repr(v)[:80]
        return {"id": self.id, "kind": self.kind, "layer": self.layer, "site": self.site,
                "positions": self.positions, "params": p, "label": self.label, "enabled": self.enabled,
                **({} if self.steps is None else {"steps": list(self.steps)}),
                **({"part": self.part} if self.part else {})}


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp(min=1e-8)


class HookManager:
    def __init__(self, session: ModelSession):
        self.s = session
        self.stack: list[Intervention] = []
        self.hidden_stack: list[Intervention] | None = None   # the user's stack while condition() swaps self.stack
        self.on_change = None    # called after add/remove/toggle/clear (core/persist.py saves the Stack)
        self._own_hooks: set[int] = set()     # ids of the output hooks registered here (torch never reuses an id)
        self._auto_len = False
        self._prompt_len = 0
        self._offset = 0      # absolute index of the first token in the current forward call
        self._batch = 1       # rows of the current forward call
        self._sink = None     # (B,) absolute index of each row's first real token (left padding); None = 0
        self._text = 0        # text-to-image transformers: prompt tokens of the current call
        self._cond_len = None # and, in an uncond call, those of the cond call
        self._hidden = 0      # rows after the prompt that nothing outside sees (MiniMax H3's audio)
        self._img = None      # (T0,) bool: which tokens of the prompt (first forward call) are image tokens; for positions "image"/"text"

    # ---------- stack management ----------
    def add(self, iv: Intervention) -> Intervention:
        if self.s.kind == "file":
            raise self.s.view_only("A Stack edit")
        if iv.part:
            from . import parts
            parts.check(iv)
        self.stack.append(iv)
        self._changed()
        return iv

    def remove(self, iv_id: int):
        self.stack = [i for i in self.stack if i.id != iv_id]
        self._changed()

    def toggle(self, iv_id: int, enabled: bool | None = None):
        for i in self.stack:
            if i.id == iv_id:
                i.enabled = (not i.enabled) if enabled is None else enabled
        self._changed()

    def clear(self):
        self.stack = []
        self._changed()

    def _changed(self):
        if self.on_change:
            self.on_change()

    def describe(self) -> list[dict]:
        return [i.describe() for i in self.stack]

    def user_view(self) -> list[dict]:
        """The stack the user built, even while a tool is running another one for a comparison."""
        return [i.describe() for i in (self.stack if self.hidden_stack is None else self.hidden_stack)]

    # ---------- position mask ----------
    def _role_mask(self, spec: str, absolute: torch.Tensor, site: str) -> torch.Tensor:
        """positions "image" / "text": image-token positions of the prompt, or everything else (generated tokens are text)."""
        if site in self.s.PROJ_SITES or site in self.s.VIS_SITES:      # these sites hold only image patches
            return torch.full(absolute.shape, spec == "image", dtype=torch.bool, device=absolute.device)
        if self._img is None:
            raise ValueError(f"positions {spec!r} needs a prompt with image tokens (a vision-language model with an image set)")
        if spec == "image" and not bool(self._img.any()):
            raise ValueError("positions 'image' needs a prompt with image tokens: this prompt has none")
        img = torch.zeros(absolute.shape, dtype=torch.bool, device=absolute.device)
        inside = absolute < self._img.shape[0]
        img[inside] = self._img.to(absolute.device)[absolute[inside]]
        return img if spec == "image" else ~img

    def _positions(self, spec, T: int, device, site: str = "resid_post") -> torch.Tensor:
        absolute = torch.arange(self._offset, self._offset + T, device=device)
        if self.s.has_units:
            if isinstance(spec, str):
                if spec != "all":
                    raise ValueError(f"positions {spec!r} is for language models: on an image UNet or VAE use all or flat "
                                     "positions (row * width + col)")
                return torch.ones(T, dtype=torch.bool, device=device)
            return torch.isin(absolute, torch.tensor([p if p >= 0 else T + p for p in spec], device=device))
        if self.s.kind == "dit":
            return self._dit_positions(spec, T, device)
        if spec in ("image", "text"):
            return self._role_mask(spec, absolute, site)
        if spec == "all":
            return torch.ones(T, dtype=torch.bool, device=device)
        if spec == "last":
            m = torch.zeros(T, dtype=torch.bool, device=device)
            m[-1] = True
            return m
        if spec == "prompt":
            return absolute < self._prompt_len
        if spec == "gen":
            return absolute >= self._prompt_len
        idx = [p if p >= 0 else self._prompt_len + p for p in spec]
        return torch.isin(absolute, torch.tensor(idx, device=device))

    def _dit_positions(self, spec, T: int, device) -> torch.Tensor:
        text = self._text
        if spec == "text" and self.s._dit["family"].cross:
            raise ValueError(NO_TEXT_POSITIONS)
        if isinstance(spec, str):
            if spec not in ("all", "text", "image"):
                raise ValueError(f"positions {spec!r} is for language models: on a {self.s.dit_name} use all, "
                                 "text, image or token numbers")
            at = torch.arange(T, device=device)
            return torch.ones(T, dtype=torch.bool, device=device) if spec == "all" else (at < text if spec == "text" else at >= text)
        cond = text if self._cond_len is None else self._cond_len
        idx = [p if p >= 0 else cond + (T - text) + p for p in spec]          # numbers of the cond call
        if self._cond_len is not None:
            idx = [text + p - cond for p in idx if p >= cond]
        return torch.isin(torch.arange(T, device=device), torch.tensor(idx, device=device, dtype=torch.long))

    # ---------- the edit itself ----------
    def _apply(self, iv: Intervention, h: torch.Tensor, where=None) -> torch.Tensor:
        """h: (B, T, d). Returns edited copy. where(T, device): the positions of a text encoder or VAE edit."""
        if h.dim() == 2:                                  # Qwen-VL's vision blocks are unbatched: (patches, d)
            return self._apply(iv, h[None], where)[0]
        if h.dim() == 4:                                  # UNet feature map: every pixel is a "token"
            B, C, H, W = h.shape
            flat = h.permute(0, 2, 3, 1).reshape(B, H * W, C)
            new = self._apply(iv, flat, where)
            if new is flat:
                return h
            # clone keeps h's memory layout (attention outputs are channels-last): another one changes later rounding
            return h.clone().copy_(new.reshape(B, H, W, C).permute(0, 3, 1, 2))
        B, T, d = h.shape
        mask = self._positions(iv.positions, T, h.device, iv.site) if where is None else where(T, h.device)
        if not mask.any():
            return h
        h_in, h = h, h.clone()
        x = h[:, mask].float()                            # (B, t, d)
        p = iv.params
        k = iv.kind
        if k == "add":
            x = x + float(p.get("coef", 1.0)) * p["vector"].to(x.device, torch.float32)
        elif k == "set_proj":
            u = _unit(p["vector"].to(x.device, torch.float32))
            x = x + (float(p["value"]) - x @ u)[..., None] * u
        elif k == "ablate_dir":
            u = _unit(p["vector"].to(x.device, torch.float32))
            x = x - (x @ u)[..., None] * u
        elif k == "scale":
            dims = p.get("dims")
            if "factors" in p:                            # one per dim
                x[..., dims] *= torch.tensor(p["factors"], device=x.device, dtype=x.dtype)
            elif dims:
                x[..., dims] *= float(p["factor"])
            else:
                x = x * float(p["factor"])
        elif k == "zero":
            dims = p.get("dims")
            if dims:
                x[..., dims] = 0
            else:
                x = torch.zeros_like(x)
        elif k == "set_dims":
            x[..., p["dims"]] = torch.tensor(p["values"], device=x.device, dtype=x.dtype)
        elif k == "patch":
            src = p["source"].to(x.device, torch.float32)  # (T_src, d) absolute positions
            absolute = torch.arange(self._offset, self._offset + T, device=h.device)[mask]
            if p.get("picture") and self.s.kind == "dit":  # source holds the picture tokens only: the same in both calls
                absolute = absolute - self._text
            ok = (absolute >= 0) & (absolute < src.shape[0])
            x[:, ok] = src[absolute[ok]]
        elif k == "set_vec":
            x[:] = p["vector"].to(x.device, torch.float32)          # replace (not add) the state at the selected positions
        elif k == "sae_clamp":
            sae, f, val = p["sae"], int(p["feature"]), float(p["value"])
            z = sae.encode(x)                              # (B, t, n_feat), in model space input
            delta = (val - z[..., f])[..., None] * sae.decoder_dir(f, model_space=True).to(x.device)
            x = x + delta
        elif k == "ablate_heads":
            hd = self.s.head_dim_at(iv.layer)
            mean = p.get("mean")
            for hh in p["heads"]:
                sl = slice(int(hh) * hd, (int(hh) + 1) * hd)
                if p.get("mode", "zero") == "mean" and mean is not None:
                    x[..., sl] = mean.to(x.device, torch.float32)[sl]
                else:
                    x[..., sl] = 0
        elif k == "sae_tap":
            p["buf"]["z"] = p["sae"].encode(x)[..., int(p["feature"])].detach()
            return h                                       # read-only
        elif k == "sae_edge":
            z_src = p["buf"].get("z")
            if z_src is None or z_src.shape != x.shape[:-1]:
                return h                                   # tap didn't fire for this call
            d = p["sae"].decoder_dir(int(p["feature"]), model_space=True).to(x.device)
            x = x + (float(p.get("weight", 1.0)) * z_src.to(x.device))[..., None] * d
        else:
            raise ValueError(f"unknown intervention kind {k!r}")
        h[:, mask] = x.to(h.dtype)
        return self._restore_sink(iv, h, h_in)

    def _restore_sink(self, iv: Intervention, h: torch.Tensor, h_in: torch.Tensor, force: bool = False) -> torch.Tensor:
        """keep_sink: leave each row's first real token (the attention sink) as it was. h is edited in place."""
        if force or iv.params.get("keep_sink"):
            B, T = h.shape[:2]
            first = self._sink if self._sink is not None else torch.zeros(B, dtype=torch.long)
            rel = first.to(h.device).long() - self._offset
            rows = torch.nonzero((rel >= 0) & (rel < T)).squeeze(-1)
            if len(rows):
                h[rows, rel[rows]] = h_in[rows, rel[rows]]
        return h

    def _apply_tc(self, iv: Intervention, x_in: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Transcoder edits on one MLP: x_in = MLP input, h = MLP output, both (B, T, d)."""
        if h.dim() == 2:                                  # Qwen-VL's vision blocks are unbatched
            return self._apply_tc(iv, x_in[None], h[None])[0]
        if h.dim() == 4:                                  # UNet feature maps: every pixel is a "token"
            B, C, H, W = h.shape
            flat = h.permute(0, 2, 3, 1).reshape(B, H * W, C)
            new = self._apply_tc(iv, x_in.permute(0, 2, 3, 1).reshape(B, H * W, x_in.shape[1]), flat)
            return h if new is flat else h.clone().copy_(new.reshape(B, H, W, C).permute(0, 3, 1, 2))
        T = h.shape[1]
        mask = self._positions(iv.positions, T, h.device, iv.site)
        if not mask.any():
            return h
        p, k = iv.params, iv.kind
        if k == "vae_steer" and not float(p["coef"]):
            return h
        tc = p["tc"]
        z = tc.encode(x_in[:, mask].float())
        if k == "tc_tap":
            p["buf"]["z"] = z[..., int(p["feature"])].detach()
            return h
        h_in = h
        h = h.clone()
        y = h[:, mask].float()
        if k == "vae_replace":
            new, lim = tc.decode(z).to(y.device), tc.cfg.get("outlier_norm")
            if lim:                                       # attention-sink tokens stay as they are
                new = torch.where(x_in[:, mask].float().norm(dim=-1, keepdim=True).to(y.device) > lim, y, new)
            y = new
        elif k == "vae_steer":                            # only what moving the latent changes: no reconstruction error is added
            delta = (tc.decode(z + float(p["coef"]) * p["direction"].to(z.device, z.dtype)) - tc.decode(z)).to(y.device)
            lim = tc.cfg.get("outlier_norm")
            if lim:
                delta = torch.where(x_in[:, mask].float().norm(dim=-1, keepdim=True).to(y.device) > lim, 0.0, delta)
            y = y + delta
        elif k == "tc_replace":
            y = tc.decode(z, x_in[:, mask].float()).to(y.device)
        elif k == "tc_clamp":
            f = int(p["feature"])
            y = y + ((float(p["value"]) - z[..., f])[..., None] * tc.decoder_dir(f)).to(y.device)
        elif k == "tc_edge":
            z_src = p["buf"].get("z")
            if z_src is None or z_src.shape != y.shape[:-1]:
                return h
            d = tc.decoder_dir(int(p["feature"])).to(y.device)
            y = y + (float(p.get("weight", 1.0)) * z_src.to(y.device))[..., None] * d
        else:
            raise ValueError(f"unknown transcoder kind {k!r}")
        h[:, mask] = y.to(h.dtype)
        return self._restore_sink(iv, h, h_in, force=k in ("vae_replace", "vae_steer") and not self.s.has_units)

    def _register_mlp_io(self, layer: int, fn, site: str = "mlp_out") -> torch.utils.hooks.RemovableHandle:
        mod = self.s.module_for(layer, site)

        def hook(module, args, kwargs, out):
            x_in = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
            h, rebuild = self._split(out)
            return rebuild(fn(x_in, h))
        return self._output_hook(mod, hook, with_kwargs=True)

    def _register_tc(self, iv: Intervention) -> list:
        li, si, lo, so = tc_sites(iv.params["tc"])
        if iv.kind == "vae_steer" and (li, si) != (lo, so):
            raise ValueError("vae_steer needs a VAE that reads and writes the same point")
        if (li, si, lo, so) == (li, "mlp_in", li, "mlp_out") and self.s.module_for(li, si) is self.s.module_for(li, so):
            # same MLP block: one hook sees both (not so with a post-MLP norm, or OPT's fc1 -> fc2)
            return [self._register_mlp_io(iv.layer, lambda xi, h: self._apply_tc(iv, xi, h))]
        if (li, si, lo, so) == (li, "vis_mlp_in", li, "vis_mlp_out") and self.s.module_for(li, si) is self.s.module_for(li, so):
            # a vision block's MLP (vision-encoder transcoder); Gemma 4 has a post-MLP norm and goes through the two hooks below
            return [self._register_mlp_io(iv.layer, lambda xi, h: self._apply_tc(iv, xi, h), "vis_mlp_out")]
        if iv.kind == "tc_tap":                                          # read-only: the input point is enough
            return [self._register(li, si, lambda h: self._apply_tc(iv, h, h))]
        cell: dict = {}

        def grab(h):
            cell["x"] = h.detach()
            return None

        def edit(h):
            x = cell.get("x")
            if x is None:
                return None
            tokens = (lambda t: (t.shape[0], t.shape[2:])) if h.dim() == 4 else (lambda t: t.shape[:2])
            return None if tokens(x) != tokens(h) else self._apply_tc(iv, x, h)
        return [self._register(li, si, grab), self._register(lo, so, edit)]

    def _register_clt(self, iv: Intervention, handles: list) -> None:
        """CLT edits: capture MLP inputs layer by layer, add the CLT's contribution to each MLP output. The hooks go into
        `handles` one by one, so that a failure half way still removes the ones already attached."""
        clt = iv.params["clt"]
        cell: dict = {"x": {}, "z": {}}

        def flat(t):                                      # a UNet feature map: every pixel is a "token"
            return t.flatten(2).transpose(1, 2) if t.dim() == 4 else t

        for L in clt.layers:
            def grab(h, L=L):
                cell["x"][L] = flat(h.detach())
                return None

            def edit(h, L=L):
                x, y = cell["x"].get(L), flat(h)
                if x is None or x.shape[:2] != y.shape[:2]:
                    return None
                new = self._apply_clt(iv, cell, L, x, y)
                if new is y:
                    return None
                return new if h.dim() != 4 else h.clone().copy_(new.transpose(1, 2).reshape(h.shape))
            si, so = clt.sites(L)
            for site, fn in ((si, grab), (so, edit)):
                handles.append(self._register(L, site, fn))

    def _apply_clt(self, iv: Intervention, cell: dict, L: int, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        p, clt = iv.params, iv.params["clt"]
        mask = self._positions(iv.positions, h.shape[1], h.device)
        replace = iv.kind == "clt_replace"
        src = None if replace else int(p["source_layer"])
        if not replace and L < src:
            return h
        cell["z"][L] = clt.encode(L, x.float())                         # (B, T, n); later layers need the earlier codes
        if not mask.any():
            return h
        y = h.clone()
        if replace:
            y[:, mask] = clt.decode_to(L, {l: z[:, mask] for l, z in cell["z"].items()}).to(h.dtype)
        else:
            f = int(p["feature"])
            dz = (float(p["value"]) - cell["z"][src][:, mask, f])[..., None]
            y[:, mask] = (y[:, mask].float() + dz * clt.decoder_dir(src, f, L).to(h.device)).to(h.dtype)
        return self._restore_sink(iv, y, h)

    # ---------- hook factories ----------
    @staticmethod
    def _split(out):
        if isinstance(out, tuple):
            return out[0], lambda new: (new,) + tuple(out[1:])
        return out, lambda new: new

    def _post_hook(self, fn):
        def hook(module, inp, out):
            h, rebuild = self._split(out)
            new = fn(h)
            return None if new is None else rebuild(new)
        return hook

    def _pre_hook(self, fn):
        def hook(module, args, kwargs):
            if args:
                new = fn(args[0])
                return None if new is None else ((new,) + tuple(args[1:]), kwargs)
            if "hidden_states" in kwargs:
                new = fn(kwargs["hidden_states"])
                return None if new is None else (args, dict(kwargs, hidden_states=new))
            return None
        return hook

    def _batched(self, fn):
        """OPT runs its MLP on (B*T, d): give fn (B, T, d) and hand the result back in the module's own shape."""
        def wrapped(h):
            if h.dim() != 2:
                return fn(h)
            new = fn(h.view(self._batch, -1, h.shape[-1]))
            return None if new is None else new.reshape(h.shape)
        return wrapped

    def _register(self, layer: int, site: str, fn) -> torch.utils.hooks.RemovableHandle:
        mod = self.s.module_for(layer, site)
        site = self.s.canon_site(site)
        if site == "skip_in":                             # only the skip part of the input (its last channels)
            fn = self._skip_part(fn, self.s.layers[layer].meta["skip_ch"])
        if site not in self.s.VIS_SITES and site not in self.s.PROJ_SITES:
            fn = self._batched(fn)
        if self.s.kind == "dit" and self.s._dit["family"].picture_first:
            fn = self._prompt_first(fn)
        elif self.s.kind == "dit" and getattr(self.s._dit["family"], "audio_inside", False):
            fn = self._without_hidden(fn)
        if self.s.has_units:
            fn = self._one_frame(fn)
        if site in ("block_in", "res_neurons", "skip_in", "ff_in", "resid_pre", "attn_heads", "mlp_neurons", "mlp_in", "vis_resid_pre", "vis_mlp_in", "vis_mlp_neurons", "vis_attn_heads"):
            return mod.register_forward_pre_hook(self._pre_hook(fn), with_kwargs=True)
        return self._output_hook(mod, self._post_hook(fn))

    def _prompt_first(self, fn):
        """A model whose tokens are [picture | prompt]: give fn (B, T, d) as [prompt | picture] and put the result back."""
        def wrapped(h):
            new = fn(torch.roll(h, self._text, 1))
            return None if new is None else torch.roll(new, -self._text, 1)
        return wrapped

    def _without_hidden(self, fn):
        """A model whose rows are [prompt | audio | picture]: give fn (B, T, d) as [prompt | picture] and put the result
        back; the audio rows stay as they were."""
        def wrapped(h):
            a, b = self._text, self._text + self._hidden
            shown = torch.cat([h[:, :a], h[:, b:]], 1)
            new = fn(shown)
            if new is None or new is shown:
                return None
            return torch.cat([new[:, :a], h[:, a:b], new[:, a:]], 1)
        return wrapped

    @staticmethod
    def _one_frame(fn):
        """Qwen-Image's image VAE works on (B, C, 1, H, W): give fn (B, C, H, W) and put the frame back."""
        def wrapped(h):
            if h.dim() != 5:
                return fn(h)
            new = fn(h.squeeze(2))
            return None if new is None else new.unsqueeze(2)
        return wrapped

    @staticmethod
    def _skip_part(fn, k: int):
        def wrapped(h):
            part = h[:, -k:]
            new = fn(part)
            if new is None or new is part:
                return None
            out = h.clone()
            out[:, -k:] = new
            return out
        return wrapped

    def _output_hook(self, mod, hook, **kw) -> torch.utils.hooks.RemovableHandle:
        """Forward hook that runs before everybody else's but after the ones registered here earlier. Before: transformers' own
        hidden-state recorders (vision towers feed hidden_states[k] to the projector) are forward hooks too, and an edit must reach
        what they record. After: edits apply in Stack order and a capture sees them (a plain prepend=True runs ours backwards)."""
        hs = mod._forward_hooks
        mine = [i for i in hs if i in self._own_hooks]
        handle = mod.register_forward_hook(hook, prepend=True, **kw)
        for i in reversed(mine):
            hs.move_to_end(i, last=False)
        self._own_hooks.add(handle.id)
        return handle

    def adapter_hook(self, mod, hook) -> torch.utils.hooks.RemovableHandle:
        """A forward hook that counts as part of the model (an image LoRA): it runs before every edit and capture of the
        Stack. The caller removes the handle."""
        handle = mod.register_forward_hook(hook, prepend=True)
        self._own_hooks.add(handle.id)
        return handle

    @torch.no_grad()
    def _weight_inplace(self, iv: Intervention):
        """weight_edit / weight_mask on a weight that is not an nn.Linear (e.g. an MoE router, whose output is not W x): change it
        in place for this run and return undo() that restores the exact original values."""
        p = iv.params
        w = self.s.model.get_submodule(p["module"]).weight
        if w.dim() == 4:                                   # conv: a VIEW as out x (in*kh*kw), so edits land in the weight
            w = w.view(w.shape[0], -1)
        old = w.detach().clone()
        if iv.kind == "weight_edit":
            for r, c, d in p["edits"]:
                w[int(r), int(c)] += float(d)
        else:
            block = w[int(p["r0"]):int(p["r1"]), int(p["c0"]):int(p["c1"])]
            a = block.float().abs()
            block[(a >= float(p["threshold"])) if p.get("invert") else (a < float(p["threshold"]))] = 0

        def undo():
            with torch.no_grad():
                w.copy_(old)
        return undo

    def _low_precision(self, mod) -> bool:
        """A standard Linear whose output is rounded before a hook could correct it: recompute it instead."""
        return isinstance(mod, StreamLinear) or (mod.weight.dtype in (torch.bfloat16, torch.float16)
                                                 and getattr(mod.forward, "__func__", None) is torch.nn.Linear.forward)

    def _weight_hook(self, iv: Intervention, changes_by_module: dict):
        """weight_edit: W[row, col] += delta for every (row, col, delta) in params['edits'], done as a hook on the Linear module:
        out[..., row] += delta * x[..., col]. Mathematically the same as editing the weight; the stored weights stay untouched,
        so the edit can be toggled, saved, diffed and removed like any other stack item."""
        mod = self.s.model.get_submodule(iv.params["module"])
        if self._low_precision(mod):
            return self._recompute(mod, changes_by_module, edits=iv.params["edits"])
        by_row: dict = {}
        for r, c, d in iv.params["edits"]:
            by_row.setdefault(int(r), []).append((int(c), float(d)))

        def hook(module, args, output):
            x = args[0]
            out = output.clone()
            for r, cd in by_row.items():
                cols = torch.tensor([c for c, _ in cd], device=x.device)
                dl = torch.tensor([d for _, d in cd], device=x.device, dtype=torch.float32)
                add = (x.index_select(-1, cols).float() * dl).sum(-1)
                out[..., r] = (out[..., r].float() + add).to(out.dtype)
            return out
        # a changed weight is part of the module: ahead of every activation edit, also one added earlier
        return self.adapter_hook(mod, hook)

    def _recompute(self, mod, changes_by_module: dict, mask=None, edits=()):
        """Collect the masks and weight edits of one low-precision Linear; the first of them registers the hook."""
        new = mod not in changes_by_module
        masks, by_row = changes_by_module.setdefault(mod, ([], {}))
        if mask:
            masks.append(mask)
        for r, c, d in edits:
            by_row.setdefault(int(r), []).append((int(c), float(d)))
        return self._recompute_hook(mod, masks, by_row) if new else None

    def _recompute_hook(self, mod, masks, by_row):
        """Recompute the base projection before other hooks add adapters. Rows with weight edits are summed in float32
        and rounded once."""
        cache = None

        def hook(module, args, kwargs, output):
            nonlocal cache
            weight = module.weight
            # Never reuse a detached copy for training or across a weight swap.
            cacheable = not torch.is_grad_enabled() and not weight.is_inference()
            if cacheable and cache is not None and cache[0] is weight and cache[1] == weight._version:
                masked = cache[2]
            else:
                masked = weight.clone()
                for r0, r1, c0, c1, thr, inv in masks:
                    a = weight.detach()[r0:r1, c0:c1].float().abs()
                    masked[r0:r1, c0:c1].masked_fill_((a >= thr) if inv else (a < thr), 0)
                if cacheable:
                    cache = weight, weight._version, masked
            x = args[0] if args else kwargs["input"]
            out = torch.nn.functional.linear(x, masked, module.bias)
            for r, cd in by_row.items():
                cols = torch.tensor([c for c, _ in cd], device=x.device)
                dl = torch.tensor([d for _, d in cd], device=x.device, dtype=torch.float32)
                value = x.float() @ masked[r].float() + (x.index_select(-1, cols).float() * dl).sum(-1)
                if module.bias is not None:
                    value = value + module.bias[r].float()
                out[..., r] = value.to(out.dtype)
            return out

        # This hook replaces the output. Put it before existing edits and let
        # _output_hook keep it ahead of later edits and captures as well.
        handle = mod.register_forward_hook(hook, prepend=True, with_kwargs=True)
        self._own_hooks.add(handle.id)
        return handle

    def _mask_hook(self, iv: Intervention, masks_by_module, changes_by_module):
        """Prune a block by magnitude without modifying stored weights."""
        p = iv.params
        mod = self.s.model.get_submodule(p["module"])
        r0, r1, c0, c1 = int(p["r0"]), int(p["r1"]), int(p["c0"]), int(p["c1"])
        thr, inv = float(p["threshold"]), bool(p.get("invert"))
        # Subtracting from an already rounded output can lose the entire retained signal.
        # For a standard low-precision Linear, apply all masks before rounding once.
        if self._low_precision(mod):
            return self._recompute(mod, changes_by_module, mask=(r0, r1, c0, c1, thr, inv))
        previous = masks_by_module.setdefault(mod, [])

        # Each hook subtracts from the output using the original weights. Only subtract
        # entries that earlier masks on this module have not already removed.
        overlaps = []
        for top, bottom, left, right, cutoff, inverted in previous:
            row0, row1 = max(r0, top), min(r1, bottom)
            col0, col1 = max(c0, left), min(c1, right)
            if row0 >= row1 or col0 >= col1:
                continue
            covers_block = (row0, row1, col0, col1) == (r0, r1, c0, c1)
            if covers_block and inv == inverted and (thr >= cutoff if inv else thr <= cutoff):
                return None  # No additional weights to remove.
            overlaps.append((slice(row0 - r0, row1 - r0), slice(col0 - c0, col1 - c0), cutoff, inverted))
        previous.append((r0, r1, c0, c1, thr, inv))
        cache = {}

        def hook(module, args, output):
            x = args[0]
            if "Wz" not in cache:
                W = module.weight.detach()[r0:r1, c0:c1].float()
                a = W.abs()
                selected = (a >= thr) if inv else (a < thr)
                for rows, cols, cutoff, inverted in overlaps:
                    block = a[rows, cols]
                    removed = (block >= cutoff) if inverted else (block < cutoff)
                    selected[rows, cols].masked_fill_(removed, False)
                cache["Wz"] = W * selected
            d = torch.nn.functional.linear(x[..., c0:c1].float(), cache["Wz"].to(x.device))
            out = output.clone()
            out[..., r0:r1] = (out[..., r0:r1].float() - d).to(out.dtype)
            return out
        return self.adapter_hook(mod, hook)

    BYPASS_SITE = {"block": "resid_post", "attn": "attn_out", "mlp": "mlp_out"}

    def _bypass_hook(self, iv: Intervention):
        """bypass: the whole decoder layer returns its own input (identity), or the attention / MLP-MoE block returns zeros (it adds
        nothing to the residual stream). The block still runs (KV cache, hooks upstream stay valid); only its output is replaced."""
        part = iv.params.get("part", "block")
        if self.s.has_units:
            return self._unet_bypass(iv.layer, part)
        mod = self.s.module_for(iv.layer, self.BYPASS_SITE[part])

        def hook(module, args, kwargs, out):
            h, rebuild = self._split(out)
            if part == "block":
                new = args[0] if args else kwargs.get("hidden_states")
                if new is None:
                    return None
            else:
                new = torch.zeros_like(h)
            if self._hidden:                              # the audio rows are left as the block made them
                new, a, b = new.clone(), self._text, self._text + self._hidden
                new[:, a:b] = h[:, a:b]
            return rebuild(new)
        return [self._output_hook(mod, hook, with_kwargs=True)]

    def _unet_bypass(self, layer: int, part: str) -> list:
        """block = resnet and attention add nothing (the shortcut still runs); mlp = the resnet part; attn."""
        u = self.s.layers[layer]
        res = u.resnet.conv2 if hasattr(u, "resnet") else None
        att = (u.attn_proj if part == "attn" else u.all_attn_proj) if hasattr(u, "attn") else None      # attn: attn1 only
        mods = {"block": [res, att], "attn": [att], "mlp": [res]}[part]
        mods = [m for m in mods if m is not None]
        if not mods:
            what = ("a sampler cannot be skipped" if hasattr(u, "sampler") else "only resnet and attention parts can be skipped"
                    ) if res is None else "it has no attention"
            raise ValueError(f"cannot bypass {part} of unit {layer} ({u.meta['label']}): {what}")
        return [self._output_hook(m, self._post_hook(torch.zeros_like)) for m in mods]

    def _expert_mask_hook(self, iv: Intervention):
        """expert_mask: the MoE router of one layer may not pick these experts; the others share the weight. All tokens."""
        from .structure import moe_router
        gate = moe_router(iv.layer)[0]
        if gate is None:
            raise ValueError(f"layer {iv.layer} has no MoE router: expert_mask needs a mixture-of-experts model")
        gone = sorted({int(e) for e in iv.params["experts"]})
        n = gate.weight.shape[0]
        if not gone or gone[0] < 0 or gone[-1] >= n or len(gone) >= n:
            raise ValueError(f"expert_mask needs some but not all of the experts 0..{n - 1}, got {gone}")

        def hook(module, args, out):
            if not isinstance(out, tuple):                     # plain linear router: top-k happens after this module
                out = out.clone()
                out[..., gone] = float("-inf")
                return out
            logits = out[0].clone()
            logits[..., gone] = float("-inf")
            probs = torch.softmax(logits.float(), -1)
            val, idx = probs.topk(int(getattr(module, "top_k", out[2].shape[-1])), dim=-1)
            if getattr(module, "norm_topk_prob", True):
                val = val / val.sum(-1, keepdim=True)
            return (out[0], val.to(out[1].dtype), idx)
        return gate.register_forward_hook(hook)

    def expert_factors(self, ivs: list[Intervention], n: int, N: int, device) -> torch.Tensor:
        """(N, n) multiplier of each token's expert units from these expert_scale items (all on one expert). N = the
        flattened (rows x tokens) length of the current forward call. Items multiply."""
        B = self._batch
        if N % B:
            raise ValueError(f"expert_scale: {N} token states do not split into {B} rows")
        T = N // B
        F = torch.ones(N, n, device=device)
        for iv in ivs:
            p = iv.params
            f = torch.ones(n, device=device)
            dims = p.get("dims")
            if "factors" in p:
                f[dims] *= torch.tensor(p["factors"], device=device, dtype=torch.float32)
            elif dims:
                f[dims] *= float(p["factor"])
            else:
                f *= float(p["factor"])
            mask = self._positions(iv.positions, T, device).repeat(B)
            if p.get("keep_sink"):
                first = self._sink if self._sink is not None else torch.zeros(B, dtype=torch.long)
                rel = first.to(device).long() - self._offset
                rows = torch.nonzero((rel >= 0) & (rel < T)).squeeze(-1)
                mask[rows * T + rel[rows]] = False
            F[mask] *= f
        return F

    def _expert_scale_hook(self, layer: int, expert: int, ivs: list[Intervention]):
        """expert_scale: all items on one expert of one layer in ONE hook, so that factors on a unit multiply. The experts
        module returns the sum over experts of routing weight * down_e a_e, so scaling units of a by F adds
        weight * down_e ((F - 1) a_e) for the tokens sent to e. Stored weights stay untouched."""
        from .experts import check_dims, expert_unit, experts_of
        unit = expert_unit(layer, expert)
        for iv in ivs:
            check_dims(iv.params.get("dims"), unit.n)

        def hook(module, args, kwargs, out):
            x, idx, weight = (list(args) + list(kwargs.values()))[:3]
            h, rebuild = self._split(out)
            flat = h.reshape(-1, h.shape[-1])
            hit = idx.reshape(flat.shape[0], -1) == expert                     # (N, top_k)
            F = self.expert_factors(ivs, unit.n, flat.shape[0], flat.device)
            rows = hit.any(-1).to(flat.device) & (F != 1).any(-1)
            if not rows.any():
                return None
            share = (weight.reshape(hit.shape).float() * hit).sum(-1).to(flat.device)[rows]
            a = unit.hidden(x.reshape(-1, x.shape[-1])[rows.to(x.device)])
            add = unit.write((F[rows].to(a.device) - 1) * a).to(flat.device)
            new = flat.clone()
            new[rows] = (new[rows].float() + add * share[:, None]).to(new.dtype)
            return rebuild(new.reshape(h.shape))
        return self._output_hook(experts_of(layer)[0], hook, with_kwargs=True)

    def _offset_hook(self):
        if self.s.kind == "dit":                           # hidden_states are picture latents, not token ids
            def dit_hook(module, args, kwargs):
                self._offset, self._batch, self._img = 0, 1, None
                family = self.s._dit["family"]
                self._text = family.text_len(args, kwargs)
                self._hidden = family.hidden_len(args, kwargs) if hasattr(family, "hidden_len") else 0
                return None
            return dit_hook
        if self.s.has_units:                               # args[0] is a picture or latent, not token ids
            def unet_hook(module, args, kwargs):
                x = args[0] if args else kwargs["sample"]
                self._offset, self._batch, self._img = 0, x.shape[0], None
                return None
            return unet_hook

        def hook(module, args, kwargs):
            cp = kwargs.get("cache_position")
            if cp is not None and cp.numel():
                self._offset = int(cp[0])
            else:
                pkv = kwargs.get("past_key_values", kwargs.get("cache"))     # transformers 5.x passes "cache"
                try:
                    self._offset = int(pkv.get_seq_length()) if pkv is not None else 0
                except Exception:
                    am, ids = kwargs.get("attention_mask"), kwargs.get("input_ids")
                    self._offset = int(am.shape[-1] - ids.shape[-1]) if am is not None and ids is not None and am.dim() == 2 else 0
            ids = kwargs.get("input_ids", args[0] if args else None)
            self._batch = ids.shape[0] if torch.is_tensor(ids) else 1
            # caller gave no prompt length (teacher forcing): the whole first call is the prompt, so -1 = its last token
            if self._auto_len and self._offset == 0:
                ids = kwargs.get("input_ids")
                ids = ids if ids is not None else (args[0] if args else kwargs.get("inputs_embeds"))
                if ids is not None:
                    self._prompt_len = ids.shape[1]
            if self._offset == 0:                  # first call of a run: remember which tokens are image tokens
                ids = kwargs.get("input_ids")
                tid = self.s.image_token_id if self.s.is_vlm else None
                self._img = (ids[0] == tid).cpu() if (tid is not None and torch.is_tensor(ids) and ids.dim() == 2) else None
            return None
        return hook

    # ---------- public context managers ----------
    @contextmanager
    def run(self, use_stack: bool = True, extra: list[Intervention] | None = None,
            capture: list[tuple[int, str]] | None = None, prompt_len: int | None = None,
            capture_last_only: bool = False, sink=None, step: int | None = None, cond_len: int | None = None):
        """Apply the stack (+extra) and optionally capture activations.

        Yields a dict {(layer, site): [tensor per forward call]}; captures are taken
        AFTER the interventions at the same site (i.e. what the model actually saw).
        sink: (B,) index of each row's first real token, for left-padded batches (edits with keep_sink skip it).
        step: the denoising step; items limited to other steps are left out.
        cond_len: this is the uncond call of a text-to-image transformer; the cond call had this many prompt tokens.
        """
        self.s.require()
        ivs = [i for i in (self.stack if use_stack else []) if i.enabled] + list(extra or [])
        ivs = [i for i in ivs if not i.part and (i.steps is None or step in i.steps)]    # parts: core/parts.py
        if self.s.has_units:
            other = sorted({i.kind for i in ivs if i.kind not in UNET_KINDS + TOOL_KINDS})
            if other:
                what = "VAE" if self.s.kind == "image_vae" else "UNet"
                raise ValueError(f"{', '.join(other)} works on language models; the loaded model is an image {what}")
        if self.s.kind == "dit":
            other = sorted({i.kind for i in ivs if i.kind not in DIT_KINDS + TOOL_KINDS})
            if other:
                raise ValueError(f"{', '.join(other)} does not work on a {self.s.dit_name}")
        self._cond_len, self._hidden = cond_len, 0
        handles = [self.s.model.register_forward_pre_hook(self._offset_hook(), with_kwargs=True)]
        self._prompt_len = prompt_len if prompt_len is not None else 10 ** 9
        self._auto_len = prompt_len is None
        self._offset = 0
        self._sink = sink
        self._img = None
        captured: dict = {}
        undo = []
        experts: dict = {}                         # (layer, expert) -> its expert_scale items, hooked together below
        masks_by_module, changes_by_module = {}, {}
        gone: dict = {}                            # layer -> its expert_mask items: one hook, or the last would undo the others
        try:
            for iv in ivs:
                if iv.kind in TC_KINDS:
                    handles += self._register_tc(iv)
                elif iv.kind in CLT_KINDS:
                    self._register_clt(iv, handles)
                elif iv.kind in ("weight_edit", "weight_mask") and not hasattr(self.s.model.get_submodule(iv.params["module"]), "in_features"):
                    undo.append(self._weight_inplace(iv))
                elif iv.kind == "weight_edit":
                    handle = self._weight_hook(iv, changes_by_module)
                    if handle is not None:
                        handles.append(handle)
                elif iv.kind == "weight_mask":
                    handle = self._mask_hook(iv, masks_by_module, changes_by_module)
                    if handle is not None:
                        handles.append(handle)
                elif iv.kind == "moe_patch":
                    from .moe_train import apply_patch
                    undo.append(apply_patch(int(iv.params["artifact"])))
                elif iv.kind == "bypass":
                    handles += self._bypass_hook(iv)
                elif iv.kind == "expert_mask":
                    gone.setdefault(int(iv.layer), []).append(iv)
                elif iv.kind == "expert_scale":
                    experts.setdefault((int(iv.layer), int(iv.params["expert"])), []).append(iv)
                else:
                    handles.append(self._register(iv.layer, iv.site, lambda h, iv=iv: self._apply(iv, h)))
            for layer, group in gone.items():
                banned = [e for iv in group for e in iv.params["experts"]]
                handles.append(self._expert_mask_hook(Intervention("expert_mask", layer, params={"experts": banned})))
            for (layer, expert), group in experts.items():
                handles.append(self._expert_scale_hook(layer, expert, group))
            for (layer, site, *tap) in (capture or []):
                if tap:                                   # (layer, site, fn): fn sees the activation as it passes (after the edits), nothing is kept
                    handles.append(self._register(layer, site, tap[0]))
                    continue
                captured[(layer, site)] = []

                def grab(h, key=(layer, site)):
                    h = h[None] if h.dim() == 2 else h        # unbatched Qwen-VL vision blocks
                    captured[key].append((h[:, -1:] if capture_last_only else h).detach().float().cpu())
                    return None
                handles.append(self._register(layer, site, grab))
            yield captured
        finally:
            self._sink = None
            self._cond_len = None
            for h in handles:
                h.remove()
                self._own_hooks.discard(h.id)
            for u in reversed(undo):
                u()


STACK = HookManager(SESSION)
