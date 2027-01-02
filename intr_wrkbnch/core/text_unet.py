"""The text side of Stable-Diffusion-1.x-style UNets (a diffusers folder or HF id): prompt encoding and the VAE that turns
latents into pictures. Both stay on the CPU and visit the GPU only while they work, so the UNet has it to itself. The
sampling loop is core/diffusion.py's. diffusers and transformers are imported only when used."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch

from . import lora as LR
from . import parts
from .session import SESSION

PROMPT = "a red apple on a wooden table"
STEPS, GUIDANCE = 20, 7.5


def check_config(cfg: dict):
    """Refuse the conditional UNets that need more than a prompt, from the config alone (before any weights are read)."""
    what = None
    if cfg.get("addition_embed_type") == "text_time":
        what = "an SDXL-like UNet (text_time added embeddings)"
    elif cfg.get("class_embed_type") or cfg.get("num_class_embeds"):
        what = "a class-conditional UNet"
    elif cfg.get("in_channels") == 9:
        what = "an inpainting UNet (9 input channels)"
    elif cfg.get("addition_embed_type") or cfg.get("encoder_hid_dim") or cfg.get("time_cond_proj_dim"):
        what = "a UNet that needs conditioning besides the prompt"
    elif not isinstance(cfg.get("cross_attention_dim", 1280), int):
        what = "a UNet with a different cross-attention width per block"
    if what:
        raise ValueError(f"this is {what}, which is not supported. Supported: Stable-Diffusion-1.x-style text-guided UNets "
                         "and unconditional UNets")


@dataclass
class Pipe:
    tokenizer: object
    text_encoder: torch.nn.Module       # on the CPU between calls
    vae: torch.nn.Module                # on the CPU between calls
    cache: dict = field(default_factory=dict)           # _key() -> encode()'s entry, the last few
    added: dict = field(default_factory=dict)           # _key() -> (tokens, (layers, tokens) RMS of what each adds)

    @property
    def factor(self) -> int:
        """Pixels per latent cell, one side."""
        return 2 ** (len(self.vae.config.block_out_channels) - 1)


def load(ref: str, dtype: torch.dtype) -> Pipe:
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer
    return Pipe(CLIPTokenizer.from_pretrained(ref, subfolder="tokenizer"),
                CLIPTextModel.from_pretrained(ref, subfolder="text_encoder", dtype=dtype).eval(),
                AutoencoderKL.from_pretrained(ref, subfolder="vae", torch_dtype=dtype, low_cpu_mem_usage=False).eval())


def _words(tok, ids: list[int]) -> tuple[list[str], list[list[int]]]:
    """(the prompt's words, each word's token positions); the start and end tokens are left out."""
    words, spans, open_ = [], [], False
    for i, t in enumerate(tok.convert_ids_to_tokens(ids[1:-1]), start=1):
        if not open_:
            words.append("")
            spans.append([])
        words[-1] += t.removesuffix("</w>")
        spans[-1].append(i)
        open_ = not t.endswith("</w>")
    return words, spans


def _key(prompt: str, use_stack: bool, extra, negative: bool) -> tuple:
    edits = parts.key("text", use_stack, extra, negative)
    return (prompt, LR.effective_key(), *([edits] if edits else []))     # a LoRA may change the text encoder


def added(prompt: str, use_stack: bool = True, extra=None) -> tuple[list[str], torch.Tensor]:
    """What each encoder layer added to the tokens of a prompt encode() has just seen."""
    return SESSION._pipe.added[_key(prompt, use_stack, extra, False)]


@torch.no_grad()
def encode(prompts: list[str], use_stack: bool = True, extra=None) -> list[tuple[torch.Tensor, list[str], list[list[int]]]]:
    """[(embeddings (1, T, width) on the CPU, words, token positions of each word)], as StableDiffusionPipeline encodes, under
    the Stack's text edits. prompts[0] is the prompt; any others are negative prompts."""
    pipe = SESSION._pipe
    keys = [_key(p, use_stack, extra, i > 0) for i, p in enumerate(prompts)]
    todo = {k: (p, i > 0) for i, (k, p) in enumerate(zip(keys, prompts)) if k not in pipe.cache}
    if todo:
        te, tok = pipe.text_encoder, pipe.tokenizer
        layers = getattr(te, "text_model", te).encoder.layers
        try:
            te.to(SESSION.device)
            for k, (p, negative) in todo.items():
                got = tok(p, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
                mask = got.attention_mask.to(SESSION.device) if getattr(te.config, "use_attention_mask", False) else None
                ids = tok(p, truncation=True, max_length=tok.model_max_length).input_ids
                ivs, rows, states = parts.active("text", use_stack, extra, negative), [], []
                with contextlib.ExitStack() as hooked:
                    for n, layer in enumerate(layers):
                        hooked.enter_context(parts.text_layer(layer, n, ivs, count=len(ids), added=rows, states=states))
                    emb = te(got.input_ids.to(SESSION.device), attention_mask=mask)[0].cpu()
                pipe.cache[k] = (emb, *_words(tok, ids))
                seen = torch.stack(rows)
                seen.resid = torch.stack(states)       # kept with it, so a run carries both
                pipe.added[k] = [t.removesuffix("</w>") for t in tok.convert_ids_to_tokens(ids)], seen
        finally:
            te.to("cpu")
            _free()
    out = [pipe.cache[k] for k in keys]
    while len(pipe.cache) > 8:
        old = next(iter(pipe.cache))
        pipe.cache.pop(old)
        pipe.added.pop(old, None)
    return out


@torch.no_grad()
def decode(latents: torch.Tensor, use_stack: bool = True, extra=None, maps: list | None = None) -> torch.Tensor:
    """(n, 4, h, w) latents -> (n, 3, H, W) pictures in [-1, 1] on the CPU, one at a time, under the Stack's VAE edits."""
    with SESSION.lock:
        vae = SESSION._pipe.vae
        try:
            vae.to(SESSION.device)
            with parts.vae_hooks(vae, use_stack, extra, maps):
                out = [vae.decode(z[None].to(SESSION.device, SESSION.dtype) / vae.config.scaling_factor).sample.float().cpu()
                       for z in latents]
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            raise RuntimeError("out of memory in the VAE: lower the size or free GPU memory") from e
        finally:
            vae.to("cpu")
            _free()
        return torch.cat(out).clamp(-1, 1)


def _free():
    if str(SESSION.device).startswith("cuda"):
        torch.cuda.empty_cache()
