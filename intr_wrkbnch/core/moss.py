"""MOSS-Image (OpenMOSS, 5B single-stream DiT, text to image) as a plain torch module with the file's tensor names.

Order of tokens: picture (row by row), then text. Two small "refiner" blocks (text_embedder.blocks) first work on the text
alone; the main blocks then attend over everything with no mask, so there the text states do depend on the picture.

The main block is SERIAL, not parallel:   x = x + gate_a * attn(mod(norm1(x)));  x = x + gate_f * ffn(mod(norm2(x)))
Hook points of layers.N:
  module input / output                  block input / output
  proj.o output                          attention output before its gate
  proj.o input                           heads (the head outputs, side by side)
  proj.ffn_down output                   FFN output before its gate
  proj.ffn_down input                    neurons (the gated product)
The Linear layers may be swapped for compressed ones: forward only calls them and never reads their weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-6                       # RMS norms
TIME_SCALE = 1000.0              # the sinusoid sees sigma * 1000
SHIFT, STEPS, CFG = 5.0, 50, 3.0
UNCOND_SKIP = (22,)              # the official sampler leaves this block out of the negative-prompt pass
NEGATIVE = ""
TEXT_STATE = "last_hidden_state"  # Qwen3.5-9B after all layers and its final norm; no leading tokens are dropped
MAX_TEXT_TOKENS = 4096
VAE_EPS = 1e-4                   # batch_norm_eps of the FLUX.2 VAE


@dataclass
class MossConfig:
    dim: int = 3072
    ffn_dim: int = 8192
    head_dim: int = 128
    layers: int = 42
    text_layers: int = 2
    text_dim: int = 4096
    latent: int = 128
    freq_dim: int = 256
    rope_base: float = 10000.0


def config_from_shapes(names, shape) -> MossConfig:
    """Config of a file from its tensor names and `shape(name)`, e.g. ModelFile.names() and ModelFile.shape."""
    names = list(names)

    def count(prefix):
        return len({n[len(prefix):].split(".")[0] for n in names if n.startswith(prefix)})

    dim, latent = shape("video_embedder.weight")
    return MossConfig(dim=dim, latent=latent, ffn_dim=shape("layers.0.proj.ffn_down.weight")[1],
                      head_dim=shape("layers.0.q_norm.weight")[0], layers=count("layers."),
                      text_layers=count("text_embedder.blocks."), text_dim=shape("text_embedder.proj.weight")[1],
                      freq_dim=shape("time_embedding.0.weight")[1])


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)
        return y.to(x.dtype) * self.weight


def situ(hidden, gate):
    return 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * (25.0 * torch.tanh(hidden / 25.0))


def _rotate(x, rope):
    """x [B, tokens, heads, head_dim]; rope [tokens, head_dim] = sines of the first half, then cosines."""
    sin, cos = (v.repeat(1, 2)[:, None] for v in rope.chunk(2, -1))
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _attend(qkv, q_norm, k_norm, rope, head_dim):
    q, k, v = (t.unflatten(-1, (-1, head_dim)) for t in qkv.chunk(3, -1))
    q, k = _rotate(q_norm(q), rope), _rotate(k_norm(k), rope)
    out = F.scaled_dot_product_attention(q.transpose(1, 2).to(v.dtype), k.transpose(1, 2).to(v.dtype), v.transpose(1, 2))
    return out.transpose(1, 2).flatten(2)


class Rope(nn.Module):
    """Four axes (unused, f, h, w) of head_dim / 8 bands each, the same bands for all."""

    def __init__(self, head_dim: int, base: float):
        super().__init__()
        self.n, self.base = head_dim // 8, base
        self.register_buffer("bands", self._bands())

    def _bands(self, device=None):
        return 1.0 / self.base ** (torch.arange(self.n, dtype=torch.float32, device=device) / self.n)

    def forward(self, grid, text_len: int, device=None):
        """[h * w + text_len, head_dim]. Picture: f = text_len, h and w centred. Text: f = 0, 1, ..."""
        h, w = grid
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        image = torch.stack((torch.zeros_like(y), torch.full_like(y, text_len), y, x), -1).flatten(0, 1).float()
        image[:, 2] -= (h - 1) / 2
        image[:, 3] -= (w - 1) / 2
        text = torch.zeros(text_len, 4, device=device)
        text[:, 1] = torch.arange(text_len, device=device)
        # recomputed on every call: the stored buffer loses digits when the module is cast to bf16
        phase = torch.cat((image, text))[:, :, None] * self._bands(device)
        return torch.cat((phase.sin(), phase.cos()), 1).flatten(1)


class TextBlock(nn.Module):
    def __init__(self, c: MossConfig):
        super().__init__()
        self.head_dim = c.head_dim
        self.norm1, self.norm2 = RMSNorm(c.dim), RMSNorm(c.dim)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim), RMSNorm(c.head_dim)
        self.qkv = nn.Linear(c.dim, 3 * c.dim)
        self.proj = nn.Linear(c.dim, c.dim)
        self.ffn_gate, self.ffn_up = nn.Linear(c.dim, c.ffn_dim), nn.Linear(c.dim, c.ffn_dim)
        self.ffn_down = nn.Linear(c.ffn_dim, c.dim)

    def forward(self, x, rope):
        x = x + self.proj(_attend(self.qkv(self.norm1(x)), self.q_norm, self.k_norm, rope, self.head_dim))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextEmbedder(nn.Module):
    def __init__(self, c: MossConfig):
        super().__init__()
        self.proj = nn.Linear(c.text_dim, c.dim)
        self.blocks = nn.ModuleList(TextBlock(c) for _ in range(c.text_layers))

    def forward(self, x, rope):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, rope)
        return x


class Block(nn.Module):
    def __init__(self, c: MossConfig):
        super().__init__()
        self.head_dim = c.head_dim
        self.norm1, self.norm2 = RMSNorm(c.dim), RMSNorm(c.dim)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim), RMSNorm(c.head_dim)
        self.proj = nn.ModuleDict({"qkv": nn.Linear(c.dim, 3 * c.dim, bias=False),
                                   "o": nn.Linear(c.dim, c.dim, bias=False),
                                   "ffn_up_gate": nn.Linear(c.dim, 2 * c.ffn_dim, bias=False),
                                   "ffn_down": nn.Linear(c.ffn_dim, c.dim, bias=False)})

    def forward(self, x, rope, mod):
        """mod [B, 6, dim]: shift, scale, gate of the attention, then the same of the FFN."""
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod[:, :, None].unbind(1)
        y = self.norm1(x) * (1 + scale_a) + shift_a
        a = _attend(self.proj["qkv"](y), self.q_norm, self.k_norm, rope, self.head_dim)
        x = x + self.proj["o"](a) * gate_a
        y = self.norm2(x) * (1 + scale_f) + shift_f
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](situ(hidden, gate)) * gate_f


class MossImageTransformer(nn.Module):
    """Load with load_state_dict(file tensors, strict=True); the names are the file's. fp32 or bf16 (`.to(dtype)`)."""

    def __init__(self, config: MossConfig | None = None):
        super().__init__()
        c = self.config = config or MossConfig()
        self.video_embedder = nn.Linear(c.latent, c.dim)
        self.text_embedder = TextEmbedder(c)
        self.rope = Rope(c.head_dim, c.rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(c.freq_dim, c.dim), nn.SiLU(), nn.Linear(c.dim, c.dim))
        self.shared_block_modulation = nn.Linear(c.dim, 6 * c.dim)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.final_norm_video = RMSNorm(c.dim)
        self.final_linear_video = nn.Linear(c.dim, c.latent, bias=False)
        self.video_head_modulation = nn.Linear(c.dim, 2 * c.dim)

    def forward(self, x, t, text, grid, skip=()):
        """x [B, h * w, 128] latent tokens; t sigma in [0, 1] (scalar or [B]); text [B, S, 4096], no padding (encode
        prompts of different lengths one at a time); grid (h, w); skip: main blocks to leave out.
        Returns the velocity [B, h * w, 128]: x_next = x + (sigma_next - sigma) * velocity."""
        c, n = self.config, grid[0] * grid[1]
        if x.shape[1] != n:
            raise ValueError(f"x has {x.shape[1]} tokens, grid {tuple(grid)} needs {n}")
        dtype = self.final_norm_video.weight.dtype          # a norm, so still there after compression
        t = torch.as_tensor(t, device=x.device, dtype=torch.float32).reshape(-1).expand(x.shape[0]) * TIME_SCALE
        half = c.freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float64) / half)
        phase = t.double()[:, None] * freq
        time = self.time_embedding(torch.cat((phase.cos(), phase.sin()), -1).to(dtype))
        mod = self.shared_block_modulation(time).unflatten(-1, (6, c.dim))
        shift, scale = self.video_head_modulation(time)[:, None].chunk(2, -1)

        rope = self.rope(grid, text.shape[1], x.device).to(dtype)
        h = torch.cat((self.video_embedder(x.to(dtype)), self.text_embedder(text.to(dtype), rope[n:])), 1)
        for i, layer in enumerate(self.layers):
            if i not in skip:
                h = layer(h, rope, mod)
        return self.final_linear_video(self.final_norm_video(h[:, :n]) * (1 + scale) + shift)


# ---------------------------------------------------------------- around the transformer
def template(prompt: str) -> str:
    """The text the tokenizer gets (Qwen's chat template with thinking on). All its tokens are used."""
    return f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def pack(z, mean, var):
    """VAE latents [B, 32, 2h, 2w] -> normalised tokens [B, h * w, 128]; mean, var = the VAE's bn.running_*."""
    z = F.pixel_unshuffle(z, 2)                             # channel = c * 4 + row * 2 + column
    z = (z - mean.view(1, -1, 1, 1).to(z)) / (var.view(1, -1, 1, 1).to(z) + VAE_EPS).sqrt()
    return z.flatten(2).transpose(1, 2)


def unpack(tokens, grid, mean, var):
    """Inverse of pack: tokens [B, h * w, 128] -> VAE latents [B, 32, 2h, 2w]."""
    z = tokens.transpose(1, 2).unflatten(2, tuple(grid))
    z = z * (var.view(1, -1, 1, 1).to(z) + VAE_EPS).sqrt() + mean.view(1, -1, 1, 1).to(z)
    return F.pixel_shuffle(z, 2)


def sigmas(steps: int = STEPS, tokens: int | None = None, shift: float = SHIFT) -> torch.Tensor:
    """Noise levels for Euler steps, high to low, ending in 0. `tokens` is ignored: the shift does not depend on the
    size. Each level is moved to the nearest of the 1000 training levels (ties downwards), so a very large step count
    gives fewer than `steps` steps."""
    v = torch.linspace(1.0, shift / (1000 + shift - 1), steps)
    s = shift * v / (1 + (shift - 1) * v)
    grid = torch.linspace(1.0, 0.001, 1000).flip(0)
    hi = torch.searchsorted(grid, s).clamp(max=999)
    lo = (hi - 1).clamp(min=0)
    s = torch.unique_consecutive(grid[torch.where((s - grid[lo]).abs() <= (grid[hi] - s).abs(), lo, hi)])
    return torch.cat((s, s.new_zeros(1)))
