"""What differs between the transformers core/dit.py runs: one object per family (QWEN, MOSS; the video families are in
core/ltx.py and core/h3.py).
Whatever a family does inside, the workbench outside sees tokens as [prompt | picture]. diffusers and transformers are
imported only when used."""
from __future__ import annotations

import gc
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from . import moss, stream
from .modelfile import ModelFile

_NO_CROSS = "cross_out is the output of cross-attention, which only a video transformer's blocks have"


def _layers(names, pre: str) -> int:
    n = 0
    while f"{pre}layers.{n}.input_layernorm.weight" in names:
        n += 1
    return n


def _qwen_encoder_prefix(mf: ModelFile, width: int) -> str | None:
    """The name prefix of a Qwen3 text encoder of that width, from names and shapes."""
    tail = "layers.0.self_attn.q_proj.weight"
    names = {n for n in mf.names() if "visual" not in n}
    pre = next((n[:-len(tail)] for n in sorted(names) if n.endswith(tail)), None)
    if pre is None or not {pre + "embed_tokens.weight", pre + "layers.0.self_attn.q_norm.weight",
                           pre + "layers.0.input_layernorm.weight"} <= names:
        return None
    if mf.shape(pre + "layers.0.input_layernorm.weight")[0] != width:
        return None
    if width == 4096 and _layers(names, pre) != 36:                     # other 4096-wide models have other depths
        return None
    return pre


def _read_encoder(mf: ModelFile, pre: str, ids: list[list[int]], n_layers: int, make, run, device, dtype,
                  keep_f32: bool = False, watch=None) -> list[torch.Tensor]:
    """The text encoder, one layer at a time: `make(n)` an empty layer, `run(layer, hidden)` one call. -> the hidden
    states of each prompt after the last layer, (1, T, width). watch(layer, n, i): hooks around layer n for prompt i."""
    rows = {i: mf.rows(pre + "embed_tokens.weight", i, i + 1)[0] for i in sorted({i for x in ids for i in x})}
    hidden = [torch.stack([rows[i] for i in x])[None].to(device, dtype) for x in ids]
    for n in range(n_layers):
        with torch.device("meta"):
            layer = make(n)
        names = {k: f"{pre}layers.{n}.{k}" for k in layer.state_dict()}
        layer.load_state_dict({k: stream.load_tensor(mf, v, device, torch.float32 if keep_f32 and mf.fmt(v) == "f32" else dtype)
                               for k, v in names.items()}, assign=True)
        layer.eval()
        for i, h in enumerate(hidden):
            with watch(layer, n, i) if watch else nullcontext():
                out = run(layer, h)
            hidden[i] = out[0] if isinstance(out, tuple) else out
        del layer
    return hidden


def _causal(h: torch.Tensor) -> torch.Tensor:
    T = h.shape[1]
    return torch.full((T, T), float("-inf"), device=h.device, dtype=h.dtype).triu(1)[None, None]


def _look(q: torch.Tensor, k: torch.Tensor, columns: list[int]) -> torch.Tensor:
    """q (heads, picture tokens, d), k (heads, all tokens, d) -> the weight each picture token puts on the tokens at
    `columns`, mean over heads: (picture tokens, len(columns))."""
    part = 0
    for a in range(0, len(q), 8):
        p = torch.softmax(q[a:a + 8] @ k[a:a + 8].transpose(1, 2) / math.sqrt(q.shape[-1]), -1)
        part = part + p[:, :, columns].sum(0)
    return (part / len(q)).cpu()


def _row(q: torch.Tensor, k: torch.Tensor, pictures: slice) -> tuple[torch.Tensor, torch.Tensor]:
    """q (heads, 1, d) of one picture token, k (heads, all tokens, d) -> (its weights on the picture tokens at `pictures`
    (heads, n), its weight on all the others (heads,))."""
    p = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(q.shape[-1]), -1)[:, 0]
    part = p[:, pictures]
    return part.cpu(), (p.sum(-1) - part.sum(-1)).cpu()


# ---------------------------------------------------------------- Qwen-Image 2.1
class Qwen:
    name = "Qwen-Image 2.1"
    marks = ("transformer_blocks.0.attn.to_q.weight", "txt_in.in_layer.weight", "img_in.weight")
    blocks, embed, norm, head = "transformer_blocks", "img_in", "norm_out", "proj_out"
    picture_first, cross = False, False
    has_parts, text_class = True, "Qwen3"                   # core/parts.py can view and edit the text encoder and VAE
    video, patch = False, 16                                # pixels per picture token, one side
    steps, guidance = 12, 4.0
    tokenizer = "Qwen/Qwen3-VL-2B-Instruct"                 # the 8B encoder uses the same one
    system = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"   # cut off after encoding
    template = system + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    groups = None                                           # the parts of a block are its children

    # ---- files
    def widths(self, mf, names) -> tuple[int, int]:
        """(width of the text states, latent channels of the VAE)"""
        return mf.shape(names["txt_in.text_norm.weight"])[0], mf.shape(names["img_in.weight"])[1]

    def is_encoder(self, mf, width: int) -> bool:
        return _qwen_encoder_prefix(mf, width) is not None

    def is_vae(self, mf, channels: int) -> bool:
        names = set(mf.names())
        for conv, mark in (("decoder.conv1.weight", "decoder.middle.0.residual.0.gamma"),
                           ("decoder.conv_in.weight", "decoder.mid_block.resnets.0.norm1.gamma")):
            if conv in names and mark in names:
                s = mf.shape(conv)
                return s[1] == channels and (len(s) == 4 or s[2] == 1)       # a video VAE has wider time kernels
        return False

    def parts(self, width: int, channels: int) -> dict:
        return {"text_encoder": f"text encoder (Qwen3-VL 8B .safetensors, width {width}" + (", 36 layers)" if width == 4096 else ")"),
                "vae": f"VAE (Qwen-Image 2.1 .safetensors, {channels} latent channels)"}

    # ---- the model
    def names(self, mf, names) -> dict[str, str]:
        return names

    def empty(self, names, shape) -> torch.nn.Module:
        from diffusers import QwenImage21Transformer2DModel
        inner, channels = shape("img_in.weight")
        head_dim = shape("transformer_blocks.0.attn.norm_q.weight")[0]
        n_layers = 0
        while f"transformer_blocks.{n_layers}.attn.to_q.weight" in names:
            n_layers += 1
        side = 7 * head_dim // 32 * 2                                       # 128 -> (16, 56, 56)
        return QwenImage21Transformer2DModel(
            in_channels=channels, out_channels=shape("proj_out.weight")[0], num_layers=n_layers,
            attention_head_dim=head_dim, num_attention_heads=inner // head_dim,
            context_in_dim=shape("txt_in.text_norm.weight")[0], mlp_ratio=shape("transformer_blocks.0.img_mlp.proj.weight")[0] // inner,
            axes_dims_rope=(head_dim - 2 * side, side, side))

    def finish(self, model):
        """Made on the meta device, so these hold nothing: build them again."""
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Rope, QwenImage21TemporalTimesteps
        model.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(model.config.axes_dims_rope))
        model.time_text_embed.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256)

    def heads(self, model) -> tuple[int, int]:
        return model.config.num_attention_heads, model.config.attention_head_dim

    def module(self, block, site: str) -> torch.nn.Module | None:
        """The module of a site where the usual names do not find it."""
        if site == "cross_out":
            raise ValueError(_NO_CROSS)
        if site == "attn_heads":
            return block.attn.to_out[0]
        return block.img_mlp.out if site == "mlp_neurons" else None

    # ---- text
    def text_prefix(self, mf, model) -> str | None:
        return _qwen_encoder_prefix(mf, model.config.context_in_dim)

    def run_encoder(self, path: str, prompts: list[str], model, device, dtype,
                    watch=None) -> list[tuple[torch.Tensor, list[str]]]:
        from transformers import AutoTokenizer, Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
        tok = AutoTokenizer.from_pretrained(self.tokenizer)
        drop = len(tok(self.system)["input_ids"])
        mf = ModelFile(path)
        pre = _qwen_encoder_prefix(mf, model.config.context_in_dim)
        if pre is None:
            raise ValueError(f"{Path(path).name} is not the text encoder of this model")

        def shape(n):
            return mf.shape(pre + n)

        head_dim = shape("layers.0.self_attn.q_norm.weight")[0]
        config = Qwen3Config(
            hidden_size=shape("layers.0.input_layernorm.weight")[0], num_hidden_layers=_layers(set(mf.names()), pre),
            num_attention_heads=shape("layers.0.self_attn.q_proj.weight")[0] // head_dim, head_dim=head_dim,
            num_key_value_heads=shape("layers.0.self_attn.k_proj.weight")[0] // head_dim,
            intermediate_size=shape("layers.0.mlp.up_proj.weight")[0], vocab_size=shape("embed_tokens.weight")[0],
            rope_parameters={"rope_type": "default", "rope_theta": 5000000.0}, rms_norm_eps=1e-6)
        config._attn_implementation = "sdpa"
        rotary = Qwen3RotaryEmbedding(config).to(device)
        ids = [tok(self.template.format(p))["input_ids"] for p in prompts]

        def run(layer, h):
            where = rotary(h, torch.arange(h.shape[1], device=device)[None])
            return layer(h, attention_mask=_causal(h), position_embeddings=where)

        hidden = _read_encoder(mf, pre, ids, config.num_hidden_layers, lambda n: Qwen3DecoderLayer(config, n), run, device, dtype,
                               watch=watch and (lambda layer, n, i: watch(layer, n, i, drop)))
        mf.close()
        # the transformer was trained on the last layer's output BEFORE the final norm
        return [(h[0, drop:].cpu(), [tok.decode([j]) for j in x[drop:]]) for h, x in zip(hidden, ids)]

    # ---- sampling
    def noise(self, model, grid, seed: int, dtype) -> torch.Tensor:
        """(1, picture tokens, channels)"""
        channels = model.config.in_channels
        x = torch.randn((1, 1, channels, *grid), generator=torch.Generator().manual_seed(seed), dtype=dtype)
        return x.reshape(1, channels, -1).transpose(1, 2)

    def latent_dtype(self, dtype):
        return dtype

    def scheduler(self, steps: int, n: int):
        from diffusers import FlowMatchEulerDiscreteScheduler
        sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, base_shift=.5, max_shift=1.15,
                                                base_image_seq_len=256, max_image_seq_len=4096)
        sched.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=.5 + (n - 256) * (.65 / 3840))
        sched.set_begin_index(0)
        return sched

    def call(self, model, x, t, emb, grid, uncond: bool, device, dtype) -> torch.Tensor:
        """One call of the transformer. x: (1, picture tokens, channels); t as the scheduler gives it."""
        h, w = grid
        emb = emb[None].to(device, dtype)
        mask = torch.cat([torch.zeros(1, emb.shape[1], dtype=torch.bool), torch.ones(1, h * w // 4, dtype=torch.bool)], 1)
        return model(hidden_states=x, encoder_hidden_states=emb, timestep=t.to(device).expand(1).to(dtype) / 1000,
                     img_shapes=[[(1, h, w)]], img_mask=mask.to(device), return_dict=False)[0][:, -h * w:]

    def text_len(self, args, kwargs) -> int:
        """Prompt tokens of a model call."""
        emb = kwargs.get("encoder_hidden_states")
        return (emb if emb is not None else args[1]).shape[1]

    # ---- VAE
    def vae_input(self, vae, latent: torch.Tensor, dtype) -> torch.Tensor:
        c = latent.shape[0]
        mean, std = (torch.tensor(v if len(v) == c else [d] * c, dtype=torch.float32).view(c, 1, 1)
                     for v, d in ((vae.config.latents_mean, 0.0), (vae.config.latents_std, 1.0)))
        return (latent.float() * std + mean)[None, :, None].to(dtype=dtype)

    def vae_output(self, y: torch.Tensor) -> torch.Tensor:
        return y[0, :3, 0]

    # ---- views
    def watch_attention(self, block, grid, tokens: list[int], keep, place: int | None = None) -> list:
        """Hooks for one call that give keep() this block's (picture tokens, len(tokens)) attention, mean over heads; with
        `place`, what that picture token puts on every picture token per head (_row) instead."""
        from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen

        def look(attn, args, kwargs):
            h, rope = kwargs["hidden_states"], kwargs["rotary_emb"]
            T = h.shape[1] - grid[0] * grid[1]

            def heads(x, norm, where):
                x = norm(x.unflatten(-1, (attn.heads, -1))).to(x.dtype)
                return apply_rotary_emb_qwen(x, where, use_real=False)[0].transpose(0, 1).float()     # (heads, tokens, d)

            # picture tokens see the whole sequence, so no mask is needed
            who = slice(T, None) if place is None else slice(T + place, T + place + 1)
            q, k = heads(attn.to_q(h[:, who]), attn.norm_q, rope[who]), heads(attn.to_k(h), attn.norm_k, rope)
            keep(_look(q, k, tokens) if place is None else _row(q, k, slice(T, None)))

        return [block.attn.register_forward_pre_hook(look, with_kwargs=True)]


# ---------------------------------------------------------------- MOSS-Image
def _moss_encoder_prefix(mf: ModelFile, width: int) -> str | None:
    """The name prefix of a Qwen3.5 text model (hybrid layers) of that width."""
    tail = "layers.0.linear_attn.in_proj_qkv.weight"
    names = {n for n in mf.names() if "visual" not in n}
    pre = next((n[:-len(tail)] for n in sorted(names) if n.endswith(tail)), None)
    if pre is None or not {pre + "embed_tokens.weight", pre + "norm.weight", pre + "layers.0.input_layernorm.weight"} <= names:
        return None
    if mf.shape(pre + "layers.0.input_layernorm.weight")[0] != width:
        return None
    if width == 4096 and _layers(names, pre) != 32:
        return None
    return pre


class _Euler:
    """moss.sigmas with the step of the official sampler, shaped like a diffusers scheduler."""

    def __init__(self, steps: int):
        self.sigmas = moss.sigmas(steps)
        self.timesteps = self.sigmas[:-1]
        self._i = 0

    def step(self, v, t, x, return_dict=False):
        a, b = self.sigmas[self._i], self.sigmas[self._i + 1]
        self._i += 1
        return (x + float(b - a) * v,)


class Moss:
    name = "MOSS-Image"
    marks = ("video_embedder.weight", "layers.0.proj.qkv.weight", "shared_block_modulation.weight")
    blocks, embed, norm, head = "layers", "video_embedder", "final_norm_video", "final_linear_video"
    picture_first = True                                    # the model's own order is [picture | text]
    has_parts, text_class = True, "Qwen3.5"
    cross = False
    video, patch = False, 16
    steps, guidance = moss.STEPS, moss.CFG
    tokenizer = "Qwen/Qwen3.5-9B"
    template = moss.template("{}")
    # attention and MLP share one submodule, `proj`: the parts a block is shown as
    groups = (("norm1", None), ("attn", ("q_norm", "k_norm", "proj.qkv", "proj.o")), ("norm2", None),
              ("mlp", ("proj.ffn_up_gate", "proj.ffn_down")))

    # ---- files
    def widths(self, mf, names) -> tuple[int, int]:
        """(width of the text states, latent channels of the VAE): the model takes 2 x 2 VAE cells as one token."""
        return mf.shape(names["text_embedder.proj.weight"])[1], mf.shape(names["video_embedder.weight"])[1] // 4

    def is_encoder(self, mf, width: int) -> bool:
        return _moss_encoder_prefix(mf, width) is not None

    def is_vae(self, mf, channels: int) -> bool:
        names = set(mf.names())
        return {"bn.running_mean", "bn.running_var", "decoder.conv_in.weight"} <= names \
            and mf.shape("bn.running_mean")[0] == 4 * channels and mf.shape("decoder.conv_in.weight")[1] == channels

    def parts(self, width: int, channels: int) -> dict:
        return {"text_encoder": f"text encoder (Qwen3.5 9B .safetensors, width {width}" + (", 32 layers)" if width == 4096 else ")"),
                "vae": f"VAE (FLUX.2 .safetensors, {channels} latent channels)"}

    # ---- the model
    def names(self, mf, names) -> dict[str, str]:
        return names

    def empty(self, names, shape) -> torch.nn.Module:
        return moss.MossImageTransformer(moss.config_from_shapes(names, shape))

    def finish(self, model):
        pass

    def heads(self, model) -> tuple[int, int]:
        return model.config.dim // model.config.head_dim, model.config.head_dim

    def module(self, block, site: str) -> torch.nn.Module | None:
        if site == "cross_out":
            raise ValueError(_NO_CROSS)
        name = {"attn_out": "o", "attn_heads": "o", "mlp_out": "ffn_down", "mlp_neurons": "ffn_down",
                "mlp_in": "ffn_up_gate"}.get(site)
        return None if name is None else block.proj[name]

    # ---- text
    def text_prefix(self, mf, model) -> str | None:
        return _moss_encoder_prefix(mf, model.config.text_dim)

    def run_encoder(self, path: str, prompts: list[str], model, device, dtype,
                    watch=None) -> list[tuple[torch.Tensor, list[str]]]:
        from transformers import AutoTokenizer
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (Qwen3_5DecoderLayer, Qwen3_5RMSNorm,
                                                                  Qwen3_5TextRotaryEmbedding)
        tok = AutoTokenizer.from_pretrained(self.tokenizer)
        if len(tok) < 1000:                                 # only config.json cached: transformers returns an empty one
            raise ValueError(f"the tokenizer {self.tokenizer} is not in the Hugging Face cache: download it once")
        mf = ModelFile(path)
        pre = _moss_encoder_prefix(mf, model.config.text_dim)
        if pre is None:
            raise ValueError(f"{Path(path).name} is not the text encoder of this model")
        names = set(mf.names())

        def shape(n):
            return mf.shape(pre + n)

        n_layers = _layers(names, pre)
        full = [f"{pre}layers.{n}.self_attn.q_proj.weight" in names for n in range(n_layers)]
        first = f"layers.{full.index(True)}.self_attn."
        head_dim = shape(first + "q_norm.weight")[0]
        value_dim = shape("layers.0.linear_attn.out_proj.weight")[1]
        value_head = shape("layers.0.linear_attn.norm.weight")[0]
        key_dim = (shape("layers.0.linear_attn.in_proj_qkv.weight")[0] - value_dim) // 2
        config = Qwen3_5TextConfig(
            hidden_size=shape("layers.0.input_layernorm.weight")[0], num_hidden_layers=n_layers,
            layer_types=["full_attention" if f else "linear_attention" for f in full], head_dim=head_dim,
            num_attention_heads=shape(first + "o_proj.weight")[1] // head_dim,           # q_proj also holds a gate
            num_key_value_heads=shape(first + "k_proj.weight")[0] // head_dim,
            intermediate_size=shape("layers.0.mlp.up_proj.weight")[0], vocab_size=shape("embed_tokens.weight")[0],
            linear_conv_kernel_dim=shape("layers.0.linear_attn.conv1d.weight")[-1],
            linear_value_head_dim=value_head, linear_num_value_heads=value_dim // value_head,
            linear_key_head_dim=value_head, linear_num_key_heads=key_dim // value_head,      # both heads are as wide
            rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": .25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True}, rms_norm_eps=1e-6)
        config._attn_implementation = "sdpa"
        rotary = Qwen3_5TextRotaryEmbedding(config).to(device)
        ids = [tok(self.template.format(p.strip()))["input_ids"][:moss.MAX_TEXT_TOKENS] for p in prompts]

        def run(layer, h):
            at = torch.arange(h.shape[1], device=device)[None]
            mask = _causal(h) if layer.block_type == "full_attention" else None
            return layer(h, position_embeddings=rotary(h, at), attention_mask=mask, position_ids=at)

        hidden = _read_encoder(mf, pre, ids, n_layers, lambda n: Qwen3_5DecoderLayer(config, n), run, device, dtype,
                               keep_f32=True, watch=watch and (lambda layer, n, i: watch(layer, n, i, 0)))
        with torch.device("meta"):
            norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.load_state_dict({"weight": stream.load_tensor(mf, pre + "norm.weight", device, dtype)}, assign=True)
        out = [(norm(h)[0].cpu(), [tok.decode([j]) for j in x]) for h, x in zip(hidden, ids)]
        mf.close()
        return out

    # ---- sampling
    def noise(self, model, grid, seed: int, dtype) -> torch.Tensor:
        x = torch.randn((1, model.config.latent, *grid), generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
        return x.flatten(2).transpose(1, 2)

    def latent_dtype(self, dtype):
        return torch.float32                                # as the official sampler: only the model runs in bf16

    def scheduler(self, steps: int, n: int):
        return _Euler(steps)

    def call(self, model, x, t, emb, grid, uncond: bool, device, dtype) -> torch.Tensor:
        return model(x, t.to(device), text=emb[None].to(device, dtype), grid=grid,
                     skip=moss.UNCOND_SKIP if uncond else ()).float()

    def text_len(self, args, kwargs) -> int:
        return (kwargs["text"] if "text" in kwargs else args[2]).shape[1]

    # ---- VAE
    def vae_input(self, vae, latent: torch.Tensor, dtype) -> torch.Tensor:
        z = moss.unpack(latent.float().flatten(1).T[None], latent.shape[1:], vae.bn.running_mean, vae.bn.running_var)
        return z.to(dtype=next(vae.parameters()).dtype)         # diffusers loads this VAE in float32

    def vae_output(self, y: torch.Tensor) -> torch.Tensor:
        return y[0, :3]

    # ---- views
    def watch_attention(self, block, grid, tokens: list[int], keep, place: int | None = None) -> list:
        n, seen = grid[0] * grid[1], {}

        def rope(mod, args):
            seen["rope"] = args[1]

        def look(mod, args, qkv):
            q, k, _ = qkv.chunk(3, -1)

            def heads(x, norm, where):
                x = norm(x.unflatten(-1, (-1, block.head_dim)))
                return moss._rotate(x, where)[0].transpose(0, 1).float()        # (heads, tokens, d)

            who = slice(0, n) if place is None else slice(place, place + 1)
            q, k = heads(q[:, who], block.q_norm, seen["rope"][who]), heads(k, block.k_norm, seen["rope"])
            keep(_look(q, k, [n + t for t in tokens]) if place is None else _row(q, k, slice(0, n)))

        return [block.register_forward_pre_hook(rope), block.proj["qkv"].register_forward_hook(look)]


QWEN, MOSS = Qwen(), Moss()


def free():
    """After the text encoder: give its memory back."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
