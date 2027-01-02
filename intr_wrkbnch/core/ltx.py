"""LTX 2.5, the text-to-video family of core/dit.py (docs/PLAN_1.5.md): the third object beside QWEN and MOSS.

The stream a block works on holds video tokens only, latent frame by latent frame, row by row; the prompt enters through
attn2. An audio stream runs along and is thrown away: its tokens follow the video's in the state the sampling loop holds.
The prompt's embedding is the video connector's output and the audio connector's side by side: (registers x 8, both widths),
the real tokens first. diffusers, transformers and tokenizers are imported only when used."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from . import stream
from .dit_models import _layers, _look
from .modelfile import ModelFile

PREFIX = "model.diffusion_model."
FPS = 24.0
SIGMAS = (1.0, .99375, .9875, .98125, .975, .909375, .725, .421875, 0.0)        # the distilled model's 8 steps
DECODER = {"decoder_keyframe_type_embedding": True}     # where the video decoder differs from diffusers' defaults
BRICK = (4, 8, 8)                                       # decoder queries that share one key window
GPU_FOR_TEXT = 1.6 * 2 ** 30                            # free GPU memory the text encoder needs, one layer at a time


def _stripped(mf: ModelFile) -> dict[str, str]:
    return {n.removeprefix(PREFIX): n for n in mf.names()}


def _audio_tokens(grid: tuple) -> int:
    return round(((grid[0] - 1) * 8 + 1) / FPS * 25)    # 25 audio latents per second


class _Sampler:
    """The distilled sigmas with an Euler step, shaped like a diffusers scheduler. Other step counts take evenly spaced
    points of the same curve."""

    def __init__(self, steps: int):
        at = [i * (len(SIGMAS) - 1) / steps for i in range(steps + 1)]
        low = [min(int(a), len(SIGMAS) - 2) for a in at]
        self.sigmas = [SIGMAS[j] + (a - j) * (SIGMAS[j + 1] - SIGMAS[j]) for a, j in zip(at, low)]
        self.timesteps = torch.tensor(self.sigmas[:-1], dtype=torch.float32) * 1000
        self._i = 0

    def step(self, v, t, x, return_dict=False):
        a, b = self.sigmas[self._i], self.sigmas[self._i + 1]
        self._i += 1
        return (x + (b - a) * v,)


# ---------------------------------------------------------------- the video decoder
class _Windowed:
    """The decoder's 3-D neighbourhood attention (a window of fixed size around each query, shifted inward at the
    borders), brick by brick: diffusers' own processor does not fit a small GPU."""
    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, block_mask=None):
        q, k, v = attn.project_qkv(hidden_states)           # (B, T, H, W, heads, head_dim), query already scaled
        sizes, dev = q.shape[1:4], q.device
        starts = [(torch.arange(n, device=dev) - ks // 2).clamp(0, n - ks) for n, ks in zip(sizes, attn.kernel_size)]
        out = torch.empty_like(v)
        for corner in ((t, h, w) for t in range(0, sizes[0], BRICK[0]) for h in range(0, sizes[1], BRICK[1])
                       for w in range(0, sizes[2], BRICK[2])):
            cut, member = [slice(None)], []
            for o, start, b, ks in zip(corner, starts, BRICK, attn.kernel_size):
                st = start[o:o + b]
                lo, hi = int(st[0]), int(st[-1]) + ks
                cut.append(slice(lo, hi))
                keys = torch.arange(lo, hi, device=dev)
                member.append((keys[None] >= st[:, None]) & (keys[None] < st[:, None] + ks))
            mt, mh, mw = member                             # (queries, keys) along each axis
            mask = (mt[:, None, None, :, None, None] & mh[None, :, None, None, :, None]
                    & mw[None, None, :, None, None, :]).reshape(len(mt) * len(mh) * len(mw), -1)
            at = (slice(None), *(slice(o, o + b) for o, b in zip(corner, BRICK)))
            part = F.scaled_dot_product_attention(*(x.flatten(1, 3).transpose(1, 2) for x in (q[at], k[tuple(cut)], v[tuple(cut)])),
                                                  attn_mask=mask, scale=1.0)
            out[at] = part.transpose(1, 2).reshape(out[at].shape)
        return attn.to_out[0](out.flatten(-2))


# ---------------------------------------------------------------- the family
class LTX:
    name = "LTX 2.5"
    marks = ("patchify_proj.weight", "transformer_blocks.0.attn2.to_q.weight", "video_embeddings_connector.learnable_registers")
    blocks, embed, norm, head = "transformer_blocks", "proj_in", "norm_out", "proj_out"
    picture_first = False
    cross = True                                            # the prompt enters through cross-attention
    video = True
    steps, guidance, patch = 8, 1.0, 32
    # frame rules: core/dit.py and the routes take them from here
    frames, fps, frame_counts = 17, FPS, range(9, 50, 8)    # the default, the rate, what can be asked for
    frame_rule = "1 + 8k"
    latent_note = "the first latent frame holds frame 0, each further one 8 frames"
    reserve = 1.1 * 2 ** 30                                 # GPU memory left free of blocks
    template = "LTX 2.5: gemma states, video and audio connector"
    text_uses_model = True                                  # the connectors sit in the transformer file
    groups = (("norm1", None),
              ("attn1", ("attn1.norm_q", "attn1.norm_k", "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_gate_logits",
                         "attn1.to_out.0")),
              ("norm2", None),
              ("attn2", ("attn2.norm_q", "attn2.norm_k", "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_gate_logits",
                         "attn2.to_out.0")),
              ("norm3", None), ("ff", ("ff.net.0.proj", "ff.net.2")))
    adds = ["attn1", "attn2", "ff"]

    # ---- files
    def names(self, mf, names) -> dict[str, str]:
        """diffusers' name -> the file's (the connectors are not part of the model)."""
        from diffusers.loaders.single_file_utils import convert_ltx2_transformer_to_diffusers
        converted = convert_ltx2_transformer_to_diffusers({n: n for n in mf.names()})
        return {k.replace("audio_prompt_adaln_single.", "audio_prompt_adaln.").replace("prompt_adaln_single.", "prompt_adaln."): v
                for k, v in converted.items()}

    def widths(self, mf, names) -> tuple[int, int]:
        """(width of the prompt states the blocks read, latent channels of the video decoder)"""
        return mf.shape(names["video_embeddings_connector.learnable_registers"])[1], mf.shape(names["patchify_proj.weight"])[1]

    def is_encoder(self, mf, width: int) -> bool:
        names = set(mf.names())
        proj = "text_embedding_projection.video_aggregate_embed.weight"
        return {proj, "model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.norm.weight"} <= names \
            and "tokenizer_json" in mf._all and mf.shape(proj)[0] == width     # the tokenizer is stored in the file

    def is_vae(self, mf, channels: int) -> bool:
        names = set(mf.names())
        return {"decoder.conv_in.weight", "decoder.conv_in_x_t.weight", "per_channel_statistics.mean-of-means"} <= names \
            and mf.shape("decoder.conv_in.weight")[1] == channels

    def parts(self, width: int, channels: int) -> dict:
        return {"text_encoder": f"text encoder (Gemma 4 12B with the LTX 2.5 projections .safetensors, width {width})",
                "vae": f"video VAE (LTX 2.5 .safetensors, {channels} latent channels)"}

    # ---- the model
    def empty(self, names, shape) -> torch.nn.Module:
        from diffusers import LTX2VideoTransformer3DModel
        inner, channels = shape("proj_in.weight")
        audio, audio_channels = shape("audio_proj_in.weight")
        if channels != audio_channels:
            raise ValueError("this file's video and audio latents have different widths, which is not supported")
        block = "transformer_blocks.0."
        heads, audio_heads = (shape(block + a + ".to_gate_logits.weight")[0] for a in ("attn1", "audio_attn1"))
        layers = 0
        while f"transformer_blocks.{layers}.attn1.to_q.weight" in names:
            layers += 1
        cross_mod = shape(block + "scale_shift_table")[0] == 9
        return LTX2VideoTransformer3DModel(
            in_channels=channels, out_channels=shape("proj_out.weight")[0], audio_in_channels=audio_channels,
            audio_out_channels=shape("audio_proj_out.weight")[0], num_layers=layers, num_attention_heads=heads,
            attention_head_dim=inner // heads, cross_attention_dim=shape(block + "attn2.to_k.weight")[1],
            audio_num_attention_heads=audio_heads, audio_attention_head_dim=audio // audio_heads,
            audio_cross_attention_dim=shape(block + "audio_attn2.to_k.weight")[1], vae_scale_factors=(8, 32, 32),
            gated_attn=True, audio_gated_attn=True, cross_attn_mod=cross_mod, audio_cross_attn_mod=cross_mod,
            rope_type="split", use_prompt_embeddings=False, ff_bias=block + "ff.net.0.proj.bias" in names,
            audio_ff_bias=block + "audio_ff.net.0.proj.bias" in names, use_keyframes_abs_pos_embedding=True)

    def finish(self, model):
        pass

    def heads(self, model) -> tuple[int, int]:
        return model.config.num_attention_heads, model.config.attention_head_dim

    def module(self, block, site: str) -> torch.nn.Module | None:
        if site == "attn_heads":
            return block.attn1.to_out[0]
        if site == "mlp_neurons":
            return block.ff.net[2]
        name = {"attn_out": "attn1", "cross_out": "attn2", "mlp_out": "ff", "mlp_in": "ff"}.get(site)
        return None if name is None else getattr(block, name)

    # ---- text
    def run_encoder(self, path: str, prompts: list[str], model, device, dtype) -> list[tuple[torch.Tensor, list[str]]]:
        """Gemma one layer at a time, every layer's state kept; then the projections and the connectors."""
        from tokenizers import Tokenizer

        from .session import SESSION
        te, dit = ModelFile(path), ModelFile(SESSION.source)
        names = _stripped(dit)
        length = 8 * dit.shape(names["video_embeddings_connector.learnable_registers"])[0]
        tok = Tokenizer.from_str(bytes(te._bytes("tokenizer_json")).decode())
        bos = tok.token_to_id("<bos>")
        ids = [[2 if bos is None else bos, *tok.encode(p.strip(), add_special_tokens=False).ids][:length] for p in prompts]
        cuda = str(device).startswith("cuda") and torch.cuda.mem_get_info()[0] > GPU_FOR_TEXT
        where, work = (device, dtype) if cuda else ("cpu", torch.float32)
        states = self._gemma(te, ids, where, work)
        connected = self._connect(te, dit, names, states, length, where, work)
        out = [(emb.to(dtype), [tok.decode([j], skip_special_tokens=False) for j in x]) for emb, x in zip(connected, ids)]
        te.close()
        dit.close()
        return out

    def _gemma(self, mf: ModelFile, ids: list[list[int]], device, dtype) -> list[torch.Tensor]:
        """[(T, width, layers + 1)]: the scaled embeddings, the output of all layers but the last, and the final norm's."""
        from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (Gemma4UnifiedTextDecoderLayer,
                                                                                Gemma4UnifiedTextRotaryEmbedding)
        pre, names = "model.", set(mf.names())
        n_layers = _layers(names, pre)
        vocab, width = mf.shape(pre + "embed_tokens.weight")

        def attention(n: int, part: str):
            return mf.shape(f"{pre}layers.{n}.self_attn.{part}.weight")

        kinds = Gemma4UnifiedTextConfig(num_hidden_layers=n_layers).layer_types
        full = kinds.index("full_attention") if "full_attention" in kinds else 0
        head_dim, global_dim = attention(0, "q_norm")[0], attention(full, "q_norm")[0]
        config = Gemma4UnifiedTextConfig(
            vocab_size=vocab, hidden_size=width, num_hidden_layers=n_layers, head_dim=head_dim, global_head_dim=global_dim,
            intermediate_size=mf.shape(pre + "layers.0.mlp.up_proj.weight")[0],
            num_attention_heads=attention(0, "q_proj")[0] // head_dim,
            num_key_value_heads=attention(0, "k_proj")[0] // head_dim,
            num_global_key_value_heads=attention(full, "k_proj")[0] // global_dim,
            attention_k_eq_v=f"{pre}layers.{full}.self_attn.v_proj.weight" not in names)
        config._attn_implementation = "sdpa"
        hidden = [(torch.cat([mf.rows(pre + "embed_tokens.weight", i, i + 1) for i in x]) * width ** .5)[None].to(device, dtype)
                  for x in ids]
        keep = [[h[0].cpu()] for h in hidden]
        rotary = Gemma4UnifiedTextRotaryEmbedding(config).to(device)
        for n in range(n_layers):
            with torch.device("meta"):
                layer = Gemma4UnifiedTextDecoderLayer(config, n)
            layer.load_state_dict({k: stream.load_tensor(mf, f"{pre}layers.{n}.{k}", device, dtype)
                                   for k in layer.state_dict()}, assign=True)
            layer.eval()
            for i, h in enumerate(hidden):
                at = torch.arange(h.shape[1], device=device)[None]
                out = layer(h, shared_kv_states={}, position_embeddings=rotary(h, at, config.layer_types[n]),
                            attention_mask=None, position_ids=at)
                hidden[i] = out[0] if isinstance(out, tuple) else out
                if n < n_layers - 1:
                    keep[i].append(hidden[i][0].cpu())
            del layer
        norm = stream.load_tensor(mf, pre + "norm.weight", device, torch.float32)
        for i, h in enumerate(hidden):
            keep[i].append(F.rms_norm(h.float(), norm.shape, norm, 1e-6)[0].to(dtype).cpu())
        return [torch.stack(k, -1) for k in keep]

    def _connect(self, te: ModelFile, dit: ModelFile, names: dict, states: list, length: int, device, dtype) -> list[torch.Tensor]:
        """What diffusers' LTX2TextConnectors does with left padding, the projection seeing the real tokens only."""
        from diffusers import LTX2TextConnectors
        from diffusers.models.condition_embedders.condition_embedder_ltx2 import per_token_rms_norm
        hidden, layers = states[0].shape[1:]
        config = dict(caption_channels=hidden, text_proj_in_factor=layers, connector_rope_base_seq_len=4096,
                      rope_type="split", per_modality_projections=True, proj_bias=True)
        for m in ("video", "audio"):
            base = f"{m}_embeddings_connector."
            registers, width = dit.shape(names[base + "learnable_registers"])
            heads = dit.shape(names[base + "transformer_1d_blocks.0.attn1.to_gate_logits.weight"])[0]
            n = 0
            while f"{base}transformer_1d_blocks.{n}.attn1.to_q.weight" in names:
                n += 1
            config.update({f"{m}_hidden_dim": width, f"{m}_connector_num_attention_heads": heads,
                           f"{m}_connector_attention_head_dim": width // heads, f"{m}_connector_num_layers": n,
                           f"{m}_connector_num_learnable_registers": registers, f"{m}_gated_attn": True})
        with torch.device("meta"):
            connectors = LTX2TextConnectors(**config)
        connectors.video_text_proj_in = torch.nn.Identity()
        connectors.audio_text_proj_in = torch.nn.Identity()
        renamed = {}
        for stripped, n in names.items():
            if "embeddings_connector" in stripped:
                k = stripped.replace("_embeddings_connector", "_connector").replace("transformer_1d_blocks", "transformer_blocks")
                renamed[k.replace("q_norm", "norm_q").replace("k_norm", "norm_k")] = n
        stream.fill(connectors, dit, renamed, device, dtype)
        connectors.to(device).eval()
        out: list[list] = [[] for _ in states]
        for m in ("video", "audio"):
            name = f"text_embedding_projection.{m}_aggregate_embed."
            width, connector = config[f"{m}_hidden_dim"], getattr(connectors, f"{m}_connector")
            xs = [per_token_rms_norm(s.to(device).float()[None]).flatten(2, 3)[0] * (width / hidden) ** .5 for s in states]
            # a very wide Linear (width x 188160 in the real file): 256 rows at a time
            parts = [[] for _ in xs]
            for a in range(0, width, 256):
                w = te.rows(name + "weight", a, min(a + 256, width)).to(device)
                for x, p in zip(xs, parts):
                    p.append(x @ w.T)
            bias = te.tensor(name + "bias").to(device)
            for i, p in enumerate(parts):
                y = (torch.cat(p, -1) + bias).to(dtype)[None]
                T = y.shape[1]
                y = torch.cat([y.new_zeros(1, length - T, width), y], 1)
                mask = torch.zeros(1, 1, 1, length, device=device, dtype=dtype)
                mask[..., :length - T] = -torch.finfo(dtype).max
                out[i].append(connector(y, mask)[0][0].cpu())      # with registers every position is valid afterwards
        return [torch.cat(pair, -1) for pair in out]

    # ---- sampling
    def latent_of(self, t: int) -> int:
        """The latent frame that holds frame t."""
        return (t + 7) // 8

    def grid(self, size: int, frames: int) -> tuple[int, int, int]:
        return (frames - 1) // 8 + 1, size // 32, size // 32

    def noise(self, model, grid, seed: int, dtype) -> torch.Tensor:
        """(1, video tokens + audio tokens, channels): the video's noise is drawn first."""
        gen = torch.Generator().manual_seed(seed)
        video = torch.randn((1, model.config.in_channels, *grid), generator=gen, dtype=torch.float32).flatten(2).transpose(1, 2)
        audio = torch.randn((1, _audio_tokens(grid), model.config.audio_in_channels), generator=gen, dtype=torch.float32)
        return torch.cat([video, audio], 1)

    def latent_dtype(self, dtype):
        return torch.float32

    def scheduler(self, steps: int, n: int):
        return _Sampler(steps)

    def call(self, model, x, t, emb, grid, uncond: bool, device, dtype) -> torch.Tensor:
        """x: (1, video + audio tokens, channels); the velocity comes back in the same shape."""
        f, h, w = grid
        n, n_audio = f * h * w, x.shape[1] - f * h * w
        text = emb[None].to(device, dtype)
        width = model.config.cross_attention_dim
        mask = torch.ones(1, text.shape[1], dtype=torch.int64, device=device)
        t = t.to(device, torch.float32).expand(1)
        video, audio = model(
            hidden_states=x[:, :n].to(device, dtype), audio_hidden_states=x[:, n:].to(device, dtype),
            encoder_hidden_states=text[..., :width], audio_encoder_hidden_states=text[..., width:], timestep=t, sigma=t,
            encoder_attention_mask=mask, audio_encoder_attention_mask=mask, num_frames=f, height=h, width=w, fps=FPS,
            audio_num_frames=n_audio, video_coords=model.rope.prepare_video_coords(1, f, h, w, device, fps=FPS),
            audio_coords=model.audio_rope.prepare_audio_coords(1, n_audio, device), use_cross_timestep=True,
            return_dict=False)
        return torch.cat([video, audio], 1).float()

    def text_len(self, args, kwargs) -> int:
        return 0                                            # no prompt tokens in the stream

    # ---- video decoder
    def load_vae(self, path: str, dtype: torch.dtype) -> torch.nn.Module:
        """The diffusion decoder of the VAE file, on the CPU (the encoder is not needed)."""
        from diffusers import LTX2VideoDiffusionDecoderModel
        mf = ModelFile(str(path))
        have = set(mf.names())
        with torch.device("meta"):
            vae = LTX2VideoDiffusionDecoderModel(latent_channels=mf.shape("decoder.conv_in.weight")[1], **DECODER)
        stats = {"latents_mean": "per_channel_statistics.mean-of-means", "latents_std": "per_channel_statistics.std-of-means"}
        sd = {}
        for key in vae.state_dict():
            name, third = stats.get(key, key), None
            for i, q in enumerate("qkv"):                   # the file stores q, k and v as one matrix
                if f".attn.to_{q}." in name:
                    name, third = name.replace(f".to_{q}.", ".qkv."), i
            name = (name.replace(".to_out.0.", ".proj.").replace("norm_q", "q_norm").replace("norm_k", "k_norm")
                    .replace("t_embedder.timestep_embedder.linear_1", "t_embedder.mlp.0")
                    .replace("t_embedder.timestep_embedder.linear_2", "t_embedder.mlp.2"))
            if name not in have:
                raise ValueError(f"{Path(path).name} lacks the tensor {name}")
            v = stream.load_tensor(mf, name, "cpu", dtype)
            sd[key] = v if third is None else v.chunk(3, 0)[third].clone()
        vae.load_state_dict(sd, assign=True)
        mf.close()
        for m in vae.modules():
            if type(m).__name__ == "LTX2VideoVaeNeighborhoodAttention":
                m.processor = _Windowed()
        return vae.eval()

    def run_vae(self, vae, latent: torch.Tensor, device, dtype) -> torch.Tensor:
        """(channels, F, h, w), normalised -> (frames, 3, 32h, 32w) in about [-1, 1] on the CPU."""
        mean, std = (v.float().to(device).view(-1, 1, 1, 1) for v in (vae.latents_mean, vae.latents_std))
        z = (latent.to(device).float() * std + mean)[None].to(next(vae.parameters()).dtype)
        frames = (z.shape[2] - 1) * 8 + 1
        while z.shape[2] < 3:                               # the decoder needs 11 frames: repeat the end, then crop
            z = torch.cat([z, z[:, :, -1:]], 2)
        video = vae.decoder(z, generator=torch.Generator().manual_seed(0), num_inference_steps=1)[0, :, :frames]
        return video.transpose(0, 1).float().cpu()

    # ---- views
    def watch_attention(self, block, grid, tokens: list[int], keep) -> list:
        """attn2 for one call: keep() gets this block's (video tokens, len(tokens)) weights on the prompt."""
        def look(attn, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]

            def heads(x, norm):
                return norm(x).to(x.dtype).unflatten(-1, (attn.heads, -1))[0].transpose(0, 1).float()   # (heads, tokens, d)

            keep(_look(heads(attn.to_q(h), attn.norm_q), heads(attn.to_k(kwargs["encoder_hidden_states"]), attn.norm_k), tokens))

        return [block.attn2.register_forward_pre_hook(look, with_kwargs=True)]

    def watch_frames(self, block, grid, keep) -> list:
        """attn1 for one call: keep() gets (F, F), how much the tokens of each latent frame look at each latent frame
        (mean over heads and tokens)."""
        from diffusers.models.transformers.transformer_ltx2 import apply_split_rotary_emb
        frames, n = grid[0], grid[0] * grid[1] * grid[2]

        def look(attn, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            rope = kwargs["query_rotary_emb"]

            def heads(x, norm):
                x = apply_split_rotary_emb(norm(x), rope)
                return x.unflatten(-1, (attn.heads, -1))[0].transpose(0, 1).float()

            p = _look(heads(attn.to_q(h), attn.norm_q), heads(attn.to_k(h), attn.norm_k), list(range(n)))
            keep(p.reshape(n, frames, -1).sum(-1).reshape(frames, -1, frames).mean(1))

        return [block.attn1.register_forward_pre_hook(look, with_kwargs=True)]


LTX25 = LTX()
