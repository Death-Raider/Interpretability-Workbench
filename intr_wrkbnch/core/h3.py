"""MiniMax H3, the second video family of core/dit.py (docs/PLAN_1.5.md): the fourth object beside QWEN, MOSS and LTX25.

One joint stream, no cross-attention: inside the model the rows are [prompt | audio | video]. The audio runs along and is
thrown away; the workbench outside sees [prompt | video], latent frame by latent frame, row by row (core/hooks.py takes
the audio rows out). The prompt's embedding is the token refiner's output, made once per prompt. The file is the pruned
checkpoint: a table over t takes the place of the time embedder, and each AdaLN projection reads it without an activation.
The 8-step turbo LoRA is part of the model. diffusers and transformers are imported only when used."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import stream
from .dit_models import _causal, _layers, _look, _qwen_encoder_prefix, _read_encoder
from .modelfile import ModelFile

FPS = 24.0
AUDIO_RATE, AUDIO_CHANNELS = 40, 2                      # audio latents per second, of each of the two channels
SHIFT, AUDIO_SHIFT = 12.0, 3.0
TEXT_LAYERS = 50                                        # the prompt states are the output of layer 50, no final norm
TEXT_WIDTH_32B = 5120
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # the decoder's pictures are ImageNet-normalised
DECODER: dict = {}                                      # changes to the video decoder's shape (tests)
LORA_MARK = "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"

_STARTS = (("video_patch_proj.", "proj_in."), ("audio_patch_proj.", "audio_proj_in."), ("condition_proj.", "context_embedder."),
           ("final_layer.norm.", "norm_out.norm."), ("final_layer.adaln_proj.linear.", "norm_out.linear."),
           ("final_layer.audio_out.", "audio_proj_out."), ("final_layer.video_out.", "proj_out."),
           ("token_refiner.blocks.", "token_refiner.refiner_blocks."), ("blocks.", "transformer_blocks."))
_PARTS = ((".attn.q_norm.", ".attn.norm_q."), (".attn.k_norm.", ".attn.norm_k."), (".attn.qkv_proj.", ".attn.to_qkv."),
          (".attn.out_proj.", ".attn.to_out.0."), (".mlp.fc1.", ".ff.net.0.proj."), (".mlp.fc2.", ".ff.net.2."))
_TEXT_SIDE = ("context_embedder.", "token_refiner.")    # built apart, when a prompt is encoded


def _ours(name: str) -> str:
    """The module name of a tensor of the file."""
    for a, b in _STARTS:
        if name.startswith(a):
            name = b + name[len(a):]
            break
    for a, b in _PARTS:
        name = name.replace(a, b)
    return name


def audio_rows(grid: tuple) -> int:
    return AUDIO_CHANNELS * round(frames_of(grid) / FPS * AUDIO_RATE)


def frames_of(grid: tuple) -> int:
    return (grid[0] - 2) // 5 * 17 + 5


def _sigmas(shift: float, base: torch.Tensor) -> torch.Tensor:
    return shift * base / (1 + (shift - 1) * base)


def _audio_sigma(sigma):
    """The audio's noise level when the video's is `sigma`: the same point of the unshifted schedule."""
    return _sigmas(AUDIO_SHIFT, sigma / (SHIFT - (SHIFT - 1) * sigma))


class _Sampler:
    """Euler steps, the first n rows on the video's schedule and the rest on the audio's; shaped like a diffusers scheduler."""

    def __init__(self, steps: int, n: int):
        base = torch.linspace(1.0, 0.0, steps + 1)
        self.sigmas, self.audio, self.n = _sigmas(SHIFT, base), _sigmas(AUDIO_SHIFT, base), n
        self.timesteps = self.sigmas[:-1] * 1000
        self._i = 0

    def step(self, v, t, x, return_dict=False):
        i, n = self._i, self.n
        self._i += 1
        x = x.clone()
        x[:, :n] += float(self.sigmas[i + 1] - self.sigmas[i]) * v[:, :n]
        x[:, n:] += float(self.audio[i + 1] - self.audio[i]) * v[:, n:]
        return (x,)


# ---------------------------------------------------------------- the transformer
class _GateFirst(torch.nn.Module):
    """SwiGLU as the file holds it: the projection's first half is the gate, the second the value."""

    def __init__(self, proj):
        super().__init__()
        self.proj = proj

    def forward(self, x):
        gate, value = self.proj(x).chunk(2, -1)
        return value * F.silu(gate)


class _Modulation(torch.nn.Module):
    """An AdaLN projection of the pruned file: a Linear straight on the row of the timestep table."""

    def __init__(self, width: int, out: int, parts: int):
        super().__init__()
        self.linear = torch.nn.Linear(width, out)
        self.size = out // parts

    def forward(self, temb):
        return self.linear(temb.to(self.linear.bias.dtype)).view(-1, self.size)


class _BlockModulation(_Modulation):
    def forward(self, temb):
        return super().forward(temb).chunk(6, -1)       # shift, scale, gate of attention, then of the MLP


class _FinalNorm(torch.nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.norm = torch.nn.RMSNorm(hidden, eps=1e-5)
        self.linear = torch.nn.Linear(width, 2 * hidden)

    def forward(self, h, temb, index):
        shift, scale = self.linear(temb.to(self.linear.bias.dtype)).chunk(2, -1)
        return self.norm(h) * (1.0 + scale.index_select(0, index)) + shift.index_select(0, index)


def _fuse(block):
    """q, k and v as one matrix (rows [q; k; v]) and the MLP's gate first, as the files hold them."""
    attn = block.attn
    attn.to_qkv = torch.nn.Linear(attn.to_q.in_features, 3 * attn.inner_dim, bias=False)
    del attn.to_q, attn.to_k, attn.to_v
    attn.fused_projections = True
    block.ff.net[0] = _GateFirst(block.ff.net[0].proj)


class MiniMaxH3Transformer(torch.nn.Module):
    """The blocks of diffusers' model over the packed rows [prompt | audio | video], the prompt already refined."""

    def __init__(self, c: SimpleNamespace):
        super().__init__()
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed, MiniMaxH3TransformerBlock
        self.config = c
        self.proj_in = torch.nn.Linear(c.latent * 4, c.hidden)
        self.audio_proj_in = torch.nn.Linear(c.audio, c.hidden)
        self.rope = MiniMaxH3RotaryPosEmbed(c.rope_dim)
        del self.rope.inv_freq
        self.rope.register_buffer("inv_freq", torch.zeros(c.rope_dim))       # read from the file
        self.register_buffer("adaln_t_table", torch.zeros(c.table, c.time))
        self.transformer_blocks = torch.nn.ModuleList()
        for _ in range(c.layers):
            block = MiniMaxH3TransformerBlock(c.hidden, c.heads, c.head_dim, c.ffn, c.time, 1e-5, 1e-5)
            _fuse(block)
            block.adaln_proj = _BlockModulation(c.time, 18 * c.hidden, 3)    # 6 numbers for video, text and audio rows
            self.transformer_blocks.append(block)
        self.norm_out = _FinalNorm(c.hidden, c.time)
        self.proj_out = torch.nn.Linear(c.hidden, c.latent * 4)
        self.audio_proj_out = torch.nn.Linear(c.hidden, c.audio)

    def table(self, t: torch.Tensor) -> torch.Tensor:
        """The table's row at t in [0, 1], between two rows in a straight line."""
        rows = self.adaln_t_table
        u = t.float().clamp(0, 1) * (len(rows) - 1)
        i = u.floor().long().clamp(max=len(rows) - 2)
        return torch.lerp(rows[i], rows[i + 1], (u - i)[:, None])

    def forward(self, video, audio, text, timestep, timestep_indices, token_tags, position_ids):
        dtype = text.dtype
        h = torch.cat([text, self.audio_proj_in(audio.to(dtype)), self.proj_in(video.to(dtype))], 1)
        temb = self.table(timestep)
        adaln = timestep_indices * 3 + token_tags
        rotary = self.rope(position_ids)
        for block in self.transformer_blocks:
            h = block(h, temb, adaln, rotary)
        h = self.norm_out(h, temb, timestep_indices)
        start = text.shape[1] + audio.shape[1]
        return self.proj_out(h[:, start:]), self.audio_proj_out(h[:, text.shape[1]:start])


class _Refiner(torch.nn.Module):
    """The prompt's way into the stream: a projection and 2 blocks that see the prompt alone."""

    def __init__(self, c: SimpleNamespace, layers: int, text_width: int, ffn: int):
        super().__init__()
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TokenRefiner
        self.context_embedder = torch.nn.Linear(text_width, c.hidden)
        self.token_refiner = MiniMaxH3TokenRefiner(c.hidden, c.heads, c.head_dim, ffn, layers, 1e-5, 1e-5, 1e-5)
        for block in self.token_refiner.refiner_blocks:
            _fuse(block)

    def forward(self, h):
        return self.token_refiner(self.context_embedder(h))


def _count(names, form: str) -> int:
    n = 0
    while form.format(n) in names:
        n += 1
    return n


# ---------------------------------------------------------------- the video decoder
class _VaeAttention:
    """diffusers' decoder attention with the file's one q, k, v matrix: its rows are [q | k | v] for each head in turn."""

    def __call__(self, attn, h, rotary_emb=None):
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
        q, k, v = attn.to_qkv(h).unflatten(2, (attn.heads, 3, -1)).unbind(3)
        q, k = attn.norm_q(q.float()).to(q.dtype), attn.norm_k(k.float()).to(k.dtype)
        if rotary_emb is not None:                      # (B, T, 1, channels): the same for every head
            cos, sin = (x[0, :, 0] for x in rotary_emb)
            q, k = _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return attn.to_out[0](out.transpose(1, 2).flatten(2))


class _VaeBlock(torch.nn.Module):
    """diffusers' decoder block, which asks a separate to_q for the dtype it computes in."""

    def __init__(self, block):
        super().__init__()
        for name in ("norm1", "attn", "scale1", "norm2", "ff", "scale2"):
            setattr(self, name, getattr(block, name))

    def forward(self, h, rotary_emb=None):
        dtype = self.attn.to_qkv.bias.dtype
        h = h + self.attn(self.norm1(h.float()).to(dtype), rotary_emb) * self.scale1
        return h + self.ff(self.norm2(h.float()).to(dtype)) * self.scale2


def _vae_name(name: str) -> str:
    return (name.replace("decoder.proj_in.", "decoder.x_embedder.").replace(".to_out.0.", ".to_out.")
            .replace(".ff.net.0.proj.", ".ff.w1.").replace(".ff.net.2.", ".ff.w2."))


# ---------------------------------------------------------------- the family
class H3:
    name = "MiniMax H3"
    marks = ("adaln_t_table", "blocks.0.attn.qkv_proj.weight", "video_patch_proj.weight")
    blocks, embed, norm, head = "transformer_blocks", "proj_in", "norm_out", "proj_out"
    picture_first = False
    audio_inside = True                                     # [prompt | audio | video]: the hooks hide the audio rows
    cross = False
    video = True
    steps, guidance, patch = 8, 1.0, 32
    # frame rules: core/dit.py and the routes take them from here
    frames, fps, frame_counts = 22, FPS, range(22, 57, 17)
    frame_rule = "17n + 5"
    latent_note = "5 latent frames hold 17 frames, the first of them frame 0 alone and each further one 4 frames"
    reserve = 1.4 * 2 ** 30                                 # GPU memory left free of blocks
    ram_spare = 7.5 * 2 ** 30                               # blocks are held in RAM only while this much stays free
    from_file = True                                        # a block is on the GPU, in RAM, or read at every step
    template = "MiniMax H3: Qwen3-VL-32B layer 50, token refiner"
    text_uses_model = True                                  # the refiner sits in the transformer file, and takes the LoRA
    tokenizer = "Qwen/Qwen3-VL-2B-Instruct"                 # the 32B encoder uses the same one
    groups = (("norm1", None), ("attn", ("attn.norm_q", "attn.norm_k", "attn.to_qkv", "attn.to_out.0")),
              ("norm2", None), ("ff", ("ff.net.0.proj", "ff.net.2")))
    adds = ["attn", "ff"]

    # ---- files
    def names(self, mf, names) -> dict[str, str]:
        """The model's name -> the file's (the text side is not part of the model)."""
        return {k: v for k, v in ((_ours(n), f) for n, f in names.items()) if not k.startswith(_TEXT_SIDE)}

    def widths(self, mf, names) -> tuple[int, int]:
        """(width of the text states, latent channels of the video decoder)"""
        return mf.shape(names["condition_proj.weight"])[1], mf.shape(names["video_patch_proj.weight"])[1] // 4

    def is_encoder(self, mf, width: int) -> bool:
        pre = _qwen_encoder_prefix(mf, width)
        return pre is not None and (width != TEXT_WIDTH_32B or _layers(set(mf.names()), pre) >= TEXT_LAYERS)

    def is_vae(self, mf, channels: int) -> bool:
        names = set(mf.names())
        return {"decoder.register_tokens", "decoder.x_embedder.weight", "decoder.transformer_blocks.0.attn.to_qkv.weight",
                "latents_mean"} <= names and mf.shape("decoder.x_embedder.weight")[1] == channels

    def is_lora(self, other, mf, names) -> bool:
        hidden = mf.shape(names["video_patch_proj.weight"])[0]
        last = _count(names, "blocks.{}.attn.qkv_proj.weight") - 1
        return {LORA_MARK, f"diffusion_model.blocks.{last}.mlp.fc2.lora_B.weight"} <= set(other.names()) \
            and other.shape(LORA_MARK)[1] == hidden

    def parts(self, width: int, channels: int) -> dict:
        return {"text_encoder": f"text encoder (Qwen3-VL 32B .safetensors, width {width})",
                "vae": f"video VAE (MiniMax H3 .safetensors, {channels} latent channels)",
                "lora": "8-step turbo LoRA for MiniMax H3 (.safetensors; running without it is not supported in this version)"}

    # ---- the model
    def _config(self, names, shape) -> SimpleNamespace:
        block = "transformer_blocks.0."
        head_dim = shape(block + "attn.norm_q.weight")[0]
        hidden = shape("proj_in.weight")[0]
        table, time = shape("adaln_t_table")
        return SimpleNamespace(
            hidden=hidden, latent=shape("proj_in.weight")[1] // 4, audio=shape("audio_proj_in.weight")[1], head_dim=head_dim,
            heads=shape(block + "attn.to_qkv.weight")[0] // 3 // head_dim, ffn=shape(block + "ff.net.0.proj.weight")[0] // 2,
            layers=_count(names, "transformer_blocks.{}.attn.to_qkv.weight"), rope_dim=shape("rope.inv_freq")[0],
            table=table, time=time)

    def empty(self, names, shape) -> torch.nn.Module:
        return MiniMaxH3Transformer(self._config(names, shape))

    def finish(self, model):
        pass

    def d_model(self, model) -> int:
        return model.config.hidden                          # the heads together are wider than the stream

    def heads(self, model) -> tuple[int, int]:
        return model.config.heads, model.config.head_dim

    def module(self, block, site: str) -> torch.nn.Module | None:
        if site == "cross_out":
            raise ValueError(f"cross_out is the output of cross-attention, which {self.name} does not have: the prompt is "
                             "in the stream (positions 'text')")
        if site == "attn_heads":
            return block.attn.to_out[0]
        if site == "mlp_neurons":
            return block.ff.net[2]
        name = {"attn_out": "attn", "mlp_out": "ff", "mlp_in": "ff"}.get(site)
        return None if name is None else getattr(block, name)

    # ---- text
    def run_encoder(self, path: str, prompts: list[str], model, device, dtype) -> list[tuple[torch.Tensor, list[str]]]:
        """Qwen3-VL one layer at a time on the plain prompt, no template; then the model file's projection and refiner."""
        from transformers import AutoTokenizer
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer, Qwen3VLTextRotaryEmbedding
        tok = AutoTokenizer.from_pretrained(self.tokenizer)
        if len(tok) < 5:                                    # only config.json cached: transformers returns an empty one
            raise ValueError(f"the tokenizer {self.tokenizer} is not in the Hugging Face cache: download it once")
        mf = ModelFile(path)
        width = mf.shape((_qwen_encoder_prefix(mf, TEXT_WIDTH_32B) or "model.") + "layers.0.input_layernorm.weight")[0]
        pre = _qwen_encoder_prefix(mf, width)

        def shape(n):
            return mf.shape(pre + n)

        head_dim = shape("layers.0.self_attn.q_norm.weight")[0]
        a = head_dim // 2 * 24 // 64                        # how the three position axes share a head: 24, 20, 20
        b = (head_dim // 2 - a) // 2
        config = Qwen3VLTextConfig(
            hidden_size=width, num_hidden_layers=min(TEXT_LAYERS, _layers(set(mf.names()), pre)),
            num_attention_heads=shape("layers.0.self_attn.q_proj.weight")[0] // head_dim, head_dim=head_dim,
            num_key_value_heads=shape("layers.0.self_attn.k_proj.weight")[0] // head_dim,
            intermediate_size=shape("layers.0.mlp.up_proj.weight")[0], vocab_size=shape("embed_tokens.weight")[0],
            rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_interleaved": True,
                             "mrope_section": [a, b, head_dim // 2 - a - b]}, rms_norm_eps=1e-6)
        config._attn_implementation = "sdpa"
        rotary = Qwen3VLTextRotaryEmbedding(config).to(device)
        ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]

        def run(layer, h):
            at = torch.arange(h.shape[1], device=device)[None]
            return layer(h, position_embeddings=rotary(h, at[None].expand(3, 1, -1)), attention_mask=_causal(h), position_ids=at)

        hidden = _read_encoder(mf, pre, ids, config.num_hidden_layers, lambda n: Qwen3VLTextDecoderLayer(config, n), run,
                               device, dtype)
        mf.close()
        hidden = [h.cpu() for h in hidden]
        refiner = self._refiner(model.config, device, dtype)
        return [(refiner(h.to(device, dtype))[0].cpu(), [tok.decode([j]) for j in x]) for h, x in zip(hidden, ids)]

    def _refiner(self, config, device, dtype) -> torch.nn.Module:
        from .session import SESSION
        dit = ModelFile(SESSION.source)
        names = {_ours(n.removeprefix("model.diffusion_model.")): n for n in dit.names()}
        names = {k: v for k, v in names.items() if k.startswith(_TEXT_SIDE)}
        layers = _count(names, "token_refiner.refiner_blocks.{}.attn.to_qkv.weight")
        with torch.device("meta"):
            refiner = _Refiner(config, layers, dit.shape(names["context_embedder.weight"])[1],
                               dit.shape(names["token_refiner.refiner_blocks.0.ff.net.0.proj.weight"])[0] // 2)
        stream.fill(refiner, dit, names, device, dtype)
        lora = ModelFile(SESSION._dit["parts"]["lora"])
        stream.add_lora(refiner, names, lora, dtype)
        lora.close()
        return refiner.to(device).eval()

    # ---- sampling
    def latent_of(self, t: int) -> int:
        """The latent frame that holds frame t: every 17 frames are 1 + 4 + 4 + 4 + 4."""
        chunk, r = divmod(t, 17)
        return 5 * chunk + (r + 3) // 4

    def grid(self, size: int, frames: int) -> tuple[int, int, int]:
        return (frames - 5) // 17 * 5 + 2, size // 32, size // 32

    def noise(self, model, grid, seed: int, dtype) -> torch.Tensor:
        """(1, video tokens + audio rows, channels * 4): the video's noise is drawn first; the audio's narrower rows are
        filled up with zeros."""
        c, gen = model.config, torch.Generator().manual_seed(seed)
        f, h, w = grid
        video = torch.randn((c.latent, f, 2 * h, 2 * w), generator=gen, dtype=torch.float32)
        video = video.reshape(c.latent, f, h, 2, w, 2).permute(1, 2, 4, 0, 3, 5).reshape(f * h * w, -1)      # 2 x 2 cells
        audio = torch.randn((audio_rows(grid), c.audio), generator=gen, dtype=torch.float32)
        return torch.cat([video, F.pad(audio, (0, video.shape[1] - c.audio))])[None]

    def latent_dtype(self, dtype):
        return torch.float32

    def scheduler(self, steps: int, n: int):
        return _Sampler(steps, n)

    def _layout(self, grid, text: int):
        """(position_ids, token_tags, which rows are audio) of the packed rows."""
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
        f, h, w = grid
        pos, tags, _, audio, *_ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.ones(text, dtype=torch.long), f, 2 * h, 2 * w, audio_rows(grid) // AUDIO_CHANNELS, (1, 2, 2), AUDIO_CHANNELS,
            2, 0)
        return pos, tags, audio

    def call(self, model, x, t, emb, grid, uncond: bool, device, dtype) -> torch.Tensor:
        """x: (1, video tokens + audio rows, channels * 4). The model predicts the way to the data, the loop wants the way
        to the noise: the sign is turned."""
        n, c = math.prod(grid), model.config
        pos, tags, audio_at = self._layout(grid, len(emb))
        sigma = t.float().cpu() / 1000
        times = torch.stack([1 - sigma, 1 - _audio_sigma(sigma)])      # text rows follow the video's
        index = torch.zeros(len(tags), dtype=torch.long)
        index[audio_at] = 1
        video, audio = model(video=x[:, :n], audio=x[:, n:, :c.audio], text=emb[None].to(device, dtype),
                             timestep=times.to(device), timestep_indices=index.to(device), token_tags=tags.to(device),
                             position_ids=pos.to(device))
        return -torch.cat([video.float(), F.pad(audio.float(), (0, x.shape[2] - c.audio))], 1)

    def text_len(self, args, kwargs) -> int:
        return kwargs["text"].shape[1]

    def hidden_len(self, args, kwargs) -> int:
        """Rows between the prompt and the picture that nothing outside sees."""
        return kwargs["audio"].shape[1]

    # ---- video decoder
    def load_vae(self, path: str, dtype: torch.dtype) -> torch.nn.Module:
        """The ViT decoder of the VAE file (the encoder is not needed). The blocks' matrices stay in the file and are read
        for each use."""
        from diffusers import AutoencoderKLMiniMaxH3
        mf = ModelFile(str(path))
        have = set(mf.names())
        dim = mf.shape("decoder.x_embedder.weight")[0]
        config = {"latent_channels": mf.shape("decoder.x_embedder.weight")[1],
                  "decoder_num_layers": _count(have, "decoder.transformer_blocks.{}.norm1.weight"),
                  "decoder_num_attention_heads": dim // 64, "decoder_attention_head_dim": 64,
                  "latents_mean": mf.tensor("latents_mean").tolist(), "latents_std": mf.tensor("latents_std").tolist(), **DECODER}
        with torch.device("meta"):
            vae = AutoencoderKLMiniMaxH3(**config)
        del vae.encoder, vae.quant_conv
        vae.decoder.transformer_blocks = torch.nn.ModuleList(_VaeBlock(b) for b in vae.decoder.transformer_blocks)
        for block in vae.decoder.transformer_blocks:
            attn = block.attn
            attn.to_qkv = torch.nn.Linear(attn.to_q.in_features, 3 * attn.to_q.out_features)
            del attn.to_q, attn.to_k, attn.to_v
            attn.set_processor(_VaeAttention())
            block.ff.net[0] = _GateFirst(block.ff.net[0].proj)

        def value(name, as_type):
            file = _vae_name(name)
            if file not in have:
                raise ValueError(f"{Path(path).name} lacks the tensor {file}")
            return stream.load_tensor(mf, file, "cpu", as_type)

        for name, module in list(vae.named_modules()):
            if isinstance(module, torch.nn.Linear) and ".transformer_blocks." in name:
                lin = stream.read_linear(mf, _vae_name(name + ".weight"), (module.out_features, module.in_features), "cpu",
                                         dtype, hold=False)
                lin.bias = torch.nn.Parameter(value(name + ".bias", dtype), requires_grad=False)
                above, _, child = name.rpartition(".")
                setattr(vae.get_submodule(above), child, lin)
        for name, p in list(vae.named_parameters()):
            if p.is_meta:                                   # norms and the blocks' scales work in float32
                parent, _, leaf = name.rpartition(".")
                as_type = torch.float32 if "norm" in name or "scale" in leaf else dtype
                vae.get_submodule(parent)._parameters[leaf] = torch.nn.Parameter(value(name, as_type), requires_grad=False)
        head = config["decoder_attention_head_dim"]
        rotated = int(head * vae.config.decoder_rope_dim_ratio)  # a computed buffer, lost on the meta device
        vae.decoder.rope.inv_freq = 1.0 / vae.config.decoder_rope_theta ** torch.arange(0, 1, 6 / rotated, dtype=torch.float32)
        mf.close()
        return vae.eval()

    def run_vae(self, vae, latent: torch.Tensor, device, dtype) -> torch.Tensor:
        """(channels * 4, F, h, w) of picture tokens, normalised -> (frames, 3, 32h, 32w) in [-1, 1] on the CPU."""
        f, h, w = latent.shape[1:]
        c = latent.shape[0] // 4
        z = latent.to(device).float().reshape(c, 2, 2, f, h, w).permute(0, 3, 4, 1, 5, 2).reshape(1, c, f, 2 * h, 2 * w)
        mean, std = (torch.tensor(v, device=device).view(1, -1, 1, 1, 1)
                     for v in (vae.config.latents_mean, vae.config.latents_std))
        video = vae._decode((z * std + mean).to(vae.post_quant_conv.weight.dtype))[0].float().cpu()
        mean, std = (torch.tensor(v).view(3, 1, 1, 1) for v in (MEAN, STD))
        return ((video * std + mean).clamp(0, 1) * 2 - 1).transpose(0, 1)

    # ---- views
    def _look_at(self, attn, h, rope, rows: slice, columns: list[int]) -> torch.Tensor:
        """The weight the tokens at `rows` put on those at `columns`, mean over heads: (rows, len(columns))."""
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
        q, k, _ = attn.to_qkv(h).chunk(3, -1)

        def heads(x, norm):
            x = _apply_rotary_emb(norm(x.unflatten(-1, (-1, attn.head_dim))), *rope)
            return x[0].transpose(0, 1).float()             # (heads, tokens, d)

        return _look(heads(q, attn.norm_q)[:, rows], heads(k, attn.norm_k), columns)

    def watch_attention(self, block, grid, tokens: list[int], keep) -> list:
        """For one call: keep() gets this block's (video tokens, len(tokens)) weights on the prompt."""
        n = math.prod(grid)

        def look(attn, args):
            h, rope = args[0], args[1]
            keep(self._look_at(attn, h, rope, slice(h.shape[1] - n, None), tokens))

        return [block.attn.register_forward_pre_hook(look)]

    def watch_frames(self, block, grid, keep) -> list:
        """For one call: keep() gets (F, F), how much the tokens of each latent frame look at each latent frame, counted
        over the video tokens alone so that each row adds up to 1."""
        frames, n = grid[0], math.prod(grid)

        def look(attn, args):
            h, rope = args[0], args[1]
            start = h.shape[1] - n
            p = self._look_at(attn, h, rope, slice(start, None), list(range(start, h.shape[1])))
            p = p.reshape(n, frames, -1).sum(-1).reshape(frames, -1, frames).mean(1)
            keep(p / p.sum(-1, keepdim=True))

        return [block.attn.register_forward_pre_hook(look)]


MINIMAX_H3 = H3()
