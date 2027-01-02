"""MiniMax H3, text to video (core/dit.py + core/h3.py): the text path against transformers, the loop against a plain loop
over diffusers' transformer, the video decoder against diffusers', the Stack, positions, views, weights (int8 rotated with
the LoRA, blocks read from the file), tools. A tiny random model made on the spot, CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_dit_h3.py -q
"""
import json

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")
pytest.importorskip("transformers.models.qwen3_vl")

from safetensors.torch import save_file  # noqa: E402

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import dit, h3, registry, stream  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.modelfile import ModelFile  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.core.structure import structure  # noqa: E402

HIDDEN, HEADS, HEAD_DIM, FFN, LAYERS, LATENT, AUDIO, TIME, TEXT, GROUP = 64, 2, 48, 96, 3, 4, 8, 8, 32, 16
PROMPT = "a red fox"
N = 7 * 8 * 8                           # video tokens of 22 frames at 256 px
NA = 74                                 # audio rows of 22 frames
TINY_VAE = dict(decoder_num_layers=2, decoder_num_attention_heads=2, decoder_attention_head_dim=16,
                block_out_channels=(8,) * 6, norm_num_groups=4)


def _randomise(model, std=.1):
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, std)
    return model.eval().requires_grad_(False)


class _Table(torch.nn.Module):
    """What the pruned file has instead of a time embedder."""

    def __init__(self, rows):
        super().__init__()
        self.rows = torch.nn.Parameter(rows, requires_grad=False)

    def forward(self, t):
        u = t.float().clamp(0, 1) * (len(self.rows) - 1)
        i = u.floor().long().clamp(max=len(self.rows) - 2)
        return torch.lerp(self.rows[i], self.rows[i + 1], (u - i)[:, None])


def _reference(table):
    """diffusers' model, its AdaLN projections reading the table without an activation."""
    from diffusers import MiniMaxH3Transformer3DModel
    torch.manual_seed(0)
    model = _randomise(MiniMaxH3Transformer3DModel(
        num_attention_heads=HEADS, attention_head_dim=HEAD_DIM, hidden_size=HIDDEN, num_layers=LAYERS, num_refiner_layers=2,
        ffn_dim=FFN, in_channels=LATENT, audio_in_channels=AUDIO, text_dim=TEXT, freq_dim=16, time_embed_hidden_dim=16,
        time_embed_dim=TIME, rope_freq_dim=4))
    model.time_proj, model.time_embedder = torch.nn.Identity(), _Table(table)
    for block in model.transformer_blocks:
        block.adaln_proj.forward = lambda t, m=block.adaln_proj: m.linear(t).view(-1, 6 * HIDDEN).chunk(6, -1)

    def final(h, temb, index, m=model.norm_out):
        shift, scale = m.linear(temb).chunk(2, -1)
        return m.norm(h) * (1 + scale[index]) + shift[index]

    model.norm_out.forward = final
    return model


def _file_name(name):
    for a, b in h3._PARTS:
        name = name.replace(b, a)
    for a, b in h3._STARTS:
        if name.startswith(b):
            return a + name[len(b):]
    return name


def _transformer_files(root, ref):
    """The transformer file (blocks int8 rotated, the rest bf16 / f32), the LoRA file, and `ref` given the weights both
    stand for."""
    gen = torch.Generator().manual_seed(5)
    sd = {k: v.clone() for k, v in ref.state_dict().items() if not k.startswith(("time_embedder", "rope"))}
    # the file's layout: qkv in one, the MLP's gate first
    for k in [k for k in sd if k.endswith("attn.to_q.weight")]:
        pre = k[:-len("to_q.weight")]
        sd[pre + "to_qkv.weight"] = torch.cat([sd.pop(pre + f"to_{x}.weight") for x in "qkv"])
    for k in [k for k in sd if k.endswith("ff.net.0.proj.weight")]:
        sd[k] = torch.cat(sd[k].chunk(2)[::-1])
    out, lora, merged = {}, {}, {}
    linear = (".to_qkv.weight", ".to_out.0.weight", ".ff.net.0.proj.weight", ".ff.net.2.weight")
    for k, v in sd.items():
        name = _file_name(k)
        if k.endswith(linear):
            stem = name[:-len(".weight")]
            rows, cols = v.shape
            rank = 2
            a, b = (torch.randn(s, generator=gen) * .1 for s in ((rank, cols), (rows, rank)))
            a, b = a.to(torch.bfloat16), b.to(torch.bfloat16)
            lora[f"diffusion_model.{stem}.lora_A.weight"], lora[f"diffusion_model.{stem}.lora_B.weight"] = a, b
            lora[f"diffusion_model.{stem}.alpha"] = torch.tensor(1.0)
            if k.startswith("transformer_blocks"):
                q = torch.randint(-127, 128, v.shape, generator=gen, dtype=torch.int8)
                scale = (torch.rand(rows, generator=gen) + .5) * .002
                out[name], out[stem + ".weight_scale"] = q, scale
                conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP}
                out[stem + ".comfy_quant"] = torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)
                base = ((q.float() * scale[:, None]).reshape(-1, GROUP) @ stream.hadamard(GROUP)).reshape(v.shape)
            else:
                out[name] = v.to(torch.bfloat16)
                base = out[name].float()
            merged[k] = base + b.float() @ a.float() * (1.0 / rank)
        else:
            out[name] = v
            merged[k] = v
    out["adaln_t_table"] = ref.time_embedder.rows.detach().clone()
    out["rope.inv_freq"] = ref.rope.inv_freq.clone()
    save_file({k: v.contiguous() for k, v in out.items()}, str(root / "diffusion_models" / "tiny.safetensors"))
    save_file(lora, str(root / "loras" / "turbo.safetensors"))
    for k in [k for k in merged if k.endswith("to_qkv.weight")]:
        pre = k[:-len("to_qkv.weight")]
        for x, part in zip("qkv", merged.pop(k).chunk(3)):
            merged[pre + f"to_{x}.weight"] = part
    for k in [k for k in merged if k.endswith("ff.net.0.proj.weight")]:
        merged[k] = torch.cat(merged[k].chunk(2)[::-1])
    ref.load_state_dict(merged, strict=False)


def _encoder(root):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    torch.manual_seed(2)
    config = Qwen3VLTextConfig(vocab_size=16, hidden_size=TEXT, intermediate_size=48, num_hidden_layers=3,
                               num_attention_heads=2, num_key_value_heads=1, head_dim=16, rms_norm_eps=1e-6,
                               rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_interleaved": True,
                                                "mrope_section": [3, 2, 3]})
    config._attn_implementation = "sdpa"
    model = _randomise(Qwen3VLTextModel(config))
    model.norm = torch.nn.Identity()                            # the prompt states are taken before it
    save_file({"model." + k: v.contiguous() for k, v in model.state_dict().items()},
              str(root / "text_encoders" / "enc.safetensors"))
    return model


def _tokenizer(folder):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    words = ["<unk>", "a", "red", "fox", "snow", "dog"]
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>").save_pretrained(str(folder))


def _vae(root):
    from diffusers import AutoencoderKLMiniMaxH3
    torch.manual_seed(3)
    vae = _randomise(AutoencoderKLMiniMaxH3(latent_channels=LATENT, latents_mean=(.1,) * LATENT, latents_std=(1.5,) * LATENT,
                                            **TINY_VAE), .1)
    sd = vae.state_dict()
    out = {"latents_mean": torch.full((LATENT,), .1), "latents_std": torch.full((LATENT,), 1.5)}
    for key, v in sd.items():
        if not key.startswith(("decoder.", "post_quant_conv.")) or ".attn.to_k." in key or ".attn.to_v." in key:
            continue
        if ".attn.to_q." in key:                                # [q; k; v] for each head in turn
            three = torch.stack([sd[key.replace(".to_q.", f".to_{x}.")] for x in "qkv"])
            v = three.unflatten(1, (2, 16)).transpose(0, 1).flatten(0, 2)
            key = key.replace(".to_q.", ".to_qkv.")
        if ".ff.net.0.proj." in key:
            v = torch.cat(v.chunk(2)[::-1])
        out[h3._vae_name(key)] = v
    save_file({k: v.contiguous() for k, v in out.items()}, str(root / "vae" / "vae.safetensors"))
    return vae


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        (root / sub).mkdir()
    ref = _reference(torch.randn(17, TIME, generator=torch.Generator().manual_seed(4)))
    _transformer_files(root, ref)
    encoder, vae = _encoder(root), _vae(root)
    tok = tmp_path_factory.mktemp("tokenizer")
    _tokenizer(tok)
    old = h3.MINIMAX_H3.tokenizer, h3.TEXT_LAYERS, dict(h3.DECODER)
    h3.MINIMAX_H3.tokenizer, h3.TEXT_LAYERS = str(tok), 3
    h3.DECODER.update(TINY_VAE)
    yield {"root": root, "model": str(root / "diffusion_models" / "tiny.safetensors"), "ref": ref, "encoder": encoder, "vae": vae}
    h3.MINIMAX_H3.tokenizer, h3.TEXT_LAYERS = old[:2]
    h3.DECODER.clear()
    h3.DECODER.update(old[2])


@pytest.fixture(scope="module")
def loaded(files):
    SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    yield files
    SESSION.unload()


@pytest.fixture(autouse=True)
def clean():
    STACK.clear()
    yield
    STACK.clear()


def make(**kw):
    return dit.sample(PROMPT, **{"size": 256, "steps": 3, "seed": 0, "keep": True, **kw})


def tool(tool_name, **inputs):
    spec = registry.TOOLS[tool_name]
    spec.check_kind()
    res = spec.fn(spec.Inputs(**inputs), registry.Ctx()) or {}
    json.dumps(res, allow_nan=False)
    return res


def hooks_left():
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in SESSION.model.modules())


# ---------------------------------------------------------------- files, text, sampling, decoder
def test_files_info_and_structure(loaded, tmp_path):
    parts = dit.find_parts(loaded["model"])
    assert parts["missing"] == [] and parts["lora"].endswith("turbo.safetensors")
    info = SESSION.info()
    assert info["video"] and (info["frames"], info["fps"], info["frame_counts"]) == (22, 24, [22, 39, 56])
    assert (info["n_layers"], info["d_model"], info["n_heads"], info["steps"]) == (LAYERS, HIDDEN, HEADS, 8)
    assert (info["blocks_on_gpu"], info["blocks_in_ram"] + info["blocks_from_file"], info["lora"]) == (0, LAYERS, "turbo.safetensors")
    s = structure()
    assert "cross_out" not in s["sites"] and s["dit"] == {"grid": [7, 8, 8], "patch": 32, "heads": HEADS, "video": True}
    assert [m["name"] for m in s["layers"][1]["modules"]] == ["norm1", "attn", "norm2", "ff"]
    assert {x: SESSION.site_dim(x) for x in ("attn_out", "attn_heads", "mlp_neurons")} == \
        {"attn_out": HIDDEN, "attn_heads": HEADS * HEAD_DIM, "mlp_neurons": FFN}
    # without the LoRA: one clear sentence
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (tmp_path / sub).mkdir()
        for f in (loaded["root"] / sub).iterdir():
            (tmp_path / sub / f.name).write_bytes(f.read_bytes())
    parts = dit.find_parts(tmp_path / "diffusion_models" / "tiny.safetensors")
    assert parts["lora"] is None and len(parts["missing"]) == 1 and "8-step turbo LoRA" in parts["missing"][0]
    with pytest.raises(ValueError, match="without it is not supported"):
        SESSION.load(str(tmp_path / "diffusion_models" / "tiny.safetensors"), device="cpu", dtype="float32", run=True)


def raw_states(encoder):
    with torch.no_grad():
        return encoder(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False).last_hidden_state


def test_text_path(loaded):
    emb, tokens = dit.encode([PROMPT])[0]
    ref = loaded["ref"]
    with torch.no_grad():
        want = ref.token_refiner(ref.context_embedder(raw_states(loaded["encoder"])))[0]
    assert tokens == ["a", "red", "fox"] and torch.allclose(emb, want, atol=1e-4)


def plain_loop(model, text, steps=3, seed=0):
    from diffusers import MiniMaxH3Scheduler
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as bd
    gen = torch.Generator().manual_seed(seed)
    pos, tags, vi, ai, ti, *_ = bd.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(text.shape[1], dtype=torch.long), 7, 16, 16, NA // 2, (1, 2, 2), 2, 2, 0)
    x = bd.patchify_video_latents(torch.randn((1, LATENT, 7, 16, 16), generator=gen), (1, 2, 2))[None]
    a = torch.randn((1, NA, AUDIO), generator=gen)
    video, audio = MiniMaxH3Scheduler(shift=12.0), MiniMaxH3Scheduler(shift=3.0)
    video.set_timesteps(steps + 1)
    audio.set_timesteps(steps + 1)
    with torch.no_grad():
        for t, ta in zip(video.timesteps, audio.timesteps):
            times, index = bd.MiniMaxH3SetTimestepsStep.build_row_timesteps(vi, ai, 0, 0, text.shape[1], float(t), float(ta),
                                                                           float(t), 1.0)
            v, va = model(hidden_states=x, audio_hidden_states=a, encoder_hidden_states=text, timestep=times,
                          timestep_indices=index, token_tags=tags, position_ids=pos, video_indices=vi, audio_indices=ai,
                          text_indices=ti, return_dict=False)
            x = video.step(v, t, x, return_dict=False)[0]
            a = audio.step(va, ta, a, return_dict=False)[0]
    return x[0].T.reshape(LATENT * 4, 7, 8, 8), a[0]


def test_equals_a_plain_loop(loaded):
    run = make()
    x, a = plain_loop(loaded["ref"], raw_states(loaded["encoder"]))
    assert run.xs.shape == (4, LATENT * 4, 7, 8, 8) and run.grid == (7, 8, 8) and (run.frames, run.fps) == (22, 24)
    assert torch.allclose(run.xs[-1], x, atol=2e-4) and torch.allclose(run.aux[-1][:, :AUDIO], a, atol=2e-4)
    assert (run.aux[..., AUDIO:] == 0).all() and torch.allclose(run.x0s[-1], run.xs[-1], atol=1e-4)
    assert make(frames=39, steps=1).grid == (12, 8, 8) and make(size=288, steps=1).grid == (7, 9, 9)


def test_decoder_equals_diffusers(loaded):
    z = make(steps=1).xs[-1]
    ref = loaded["vae"]
    latent = z.reshape(LATENT, 2, 2, 7, 8, 8).permute(0, 3, 4, 1, 5, 2).reshape(1, LATENT, 7, 16, 16)
    with torch.no_grad():
        want = ref._decode(latent * 1.5 + .1)[0]
    want = want * torch.tensor(h3.STD).view(3, 1, 1, 1) + torch.tensor(h3.MEAN).view(3, 1, 1, 1)
    got = dit.decode(z)
    assert got.shape == (22, 3, 256, 256)
    assert torch.allclose(got, (want.clamp(0, 1) * 2 - 1).transpose(0, 1), atol=1e-3)
    assert [h3.MINIMAX_H3.latent_of(t) for t in (0, 1, 4, 5, 16, 17, 18, 21)] == [0, 1, 1, 2, 4, 5, 6, 6]


def test_refused_inputs(loaded):
    for kw, msg in (({"frames": 17}, "frames must be 17n"), ({"frames": 73}, "frames must be"), ({"size": 300}, "size must be"),
                    ({"guidance": 4.0}, "without guidance")):
        with pytest.raises(ValueError, match=msg):
            make(**kw)
    for bad in ({"site": "cross_out"}, {"positions": "last"}):
        with pytest.raises(ValueError, match="cross-attention|language models"):
            tool("stack_add", layers="0", **{"kind": "zero", **bad})
    assert not STACK.stack


# ---------------------------------------------------------------- the Stack
def test_stack_leaves_no_trace(loaded):
    plain, before = make(), hooks_left()
    STACK.add(Intervention("scale", 1, "resid_post", "all", {"factor": 1.0}))
    assert torch.equal(make().xs, plain.xs)
    STACK.clear()
    STACK.add(Intervention("zero", 1, "mlp_out", "all", {}, steps=[2]))
    edited = make(plain=True)
    assert torch.equal(edited.xs[:3], plain.xs[:3]) and not torch.equal(edited.xs[3], plain.xs[3])
    assert torch.equal(edited.plain, plain.xs[-1])
    STACK.clear()
    assert torch.equal(make().xs, plain.xs) and hooks_left() == before


@pytest.mark.parametrize("site", ["resid_pre", "resid_post", "attn_out", "mlp_out", "attn_heads", "mlp_neurons"])
def test_every_site_edits_and_is_captured(loaded, site):
    plain = make(steps=1)
    STACK.add(Intervention("zero", 1, site, "image", {}))
    assert not torch.equal(make(steps=1).xs, plain.xs)
    got = dit.features(0, [(1, site)])[(1, site)]
    assert got.shape == (3 + N, SESSION.site_dim(site)) and (got[3:] == 0).all() and (got[:3] != 0).any()


def test_positions_never_reach_audio_rows(loaded):
    """[prompt 3 | audio 74 | video 448] inside, [prompt | video] outside."""
    make(steps=1)
    block = SESSION.layers[1]
    seen = {}

    def raw(m, a, out):
        seen["h"] = out.clone()

    handle = block.register_forward_hook(raw)
    try:
        def run():
            dit.features(0, [(1, "resid_post")])
            return seen["h"][0]

        plain = run()
        assert plain.shape[0] == 3 + NA + N
        for positions, hit in (("all", [*range(3), *range(3 + NA, 3 + NA + N)]), ("text", [0, 1, 2]),
                               ([1, 3 + 2 * 64 + 3 * 8 + 5, -1], [1, 3 + NA + 157, 3 + NA + N - 1])):
            STACK.clear()
            STACK.add(Intervention("zero", 1, "resid_post", positions, {}))
            assert torch.nonzero((run() != plain).any(-1)).flatten().tolist() == hit
        STACK.clear()
        STACK.add(Intervention("bypass", 1, "resid_post", "all", {"part": "block"}))
        got = run()
        assert torch.equal(got[3:3 + NA], plain[3:3 + NA]) and not torch.equal(got[3 + NA:], plain[3 + NA:])
    finally:
        handle.remove()


# ---------------------------------------------------------------- views
def test_maps_features_and_attention(loaded):
    run = make(steps=2)
    added, text = dit.maps(1)
    assert added.shape == (LAYERS, 7, 8, 8) and text.shape == (LAYERS, 3)
    got = dit.attention(0, [0, 1])
    assert got["maps"].shape == (3, 7, 8, 8) and got["tokens"] == run.tokens and (got["maps"].sum(0) <= 1).all()
    frames = dit.frame_attention(0, [0, 2])
    assert frames.shape == (2, 7, 7) and torch.allclose(frames.sum(-1), torch.ones(2, 7), atol=1e-5)
    # the weights of block 0, from the captured states
    block = SESSION.layers[0]
    seen = {}
    handle = block.attn.register_forward_pre_hook(lambda m, a: seen.update(h=a[0], rope=a[1]))
    try:
        dit.features(0, [(0, "resid_post")])
    finally:
        handle.remove()
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    q, k, _ = block.attn.to_qkv(seen["h"]).chunk(3, -1)
    q, k = (_apply_rotary_emb(norm(x.unflatten(-1, (-1, HEAD_DIM))), *seen["rope"])[0].transpose(0, 1)
            for x, norm in ((q, block.attn.norm_q), (k, block.attn.norm_k)))
    p = torch.softmax(q @ k.transpose(1, 2) / HEAD_DIM ** .5, -1).mean(0)[3 + NA:]
    assert torch.allclose(dit.attention(0, [0])["maps"].flatten(1).T, p[:, :3], atol=1e-5)


# ---------------------------------------------------------------- weights
def test_int8_rotated_and_lora_equal_the_unpacked_sum(loaded):
    lin = SESSION.layers[0].attn.to_qkv
    assert lin.fmt == "int8 rotated" and lin.lora is not None
    x = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(0))
    ref = loaded["ref"].transformer_blocks[0].attn
    want = torch.cat([ref.to_q.weight, ref.to_k.weight, ref.to_v.weight])
    assert torch.allclose(lin.weight, want, atol=1e-5)
    assert torch.allclose(lin(x), F.linear(x, lin.weight), atol=1e-4)
    # a weight mask acts on base + LoRA
    STACK.add(Intervention("weight_mask", 0, "resid_post", "all",
                           {"module": "transformer_blocks.0.attn.to_qkv", "r0": 0, "r1": 4, "c0": 0, "c1": HIDDEN,
                            "threshold": 1e9}))
    masked = lin.weight.clone()
    masked[:4] = 0
    with STACK.run():
        assert torch.allclose(lin(x), F.linear(x, masked), atol=1e-4)


def test_blocks_from_the_file_equal_blocks_in_ram(files, monkeypatch):
    SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    monkeypatch.setattr(h3.MINIMAX_H3, "ram_spare", 0)
    SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    assert SESSION.info()["blocks_in_ram"] == LAYERS
    held = make()
    monkeypatch.setattr(h3.MINIMAX_H3, "ram_spare", 1 << 62)
    SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    assert SESSION.info()["blocks_from_file"] == LAYERS
    assert torch.equal(make().xs, held.xs) and torch.equal(make().xs, held.xs)
    parts = stream.linears(SESSION.model.transformer_blocks)
    assert all(m.raw is None and m.lent is None and m.gpu is None for m in parts)
    assert torch.equal(parts[-1].weight, parts[-1].weight)                      # read from the file for a look


def test_nvfp4_unpacks_as_the_file_reader_does(tmp_path):
    rows, half = 40, 24
    gen = torch.Generator().manual_seed(0)
    sd = {"l.weight": torch.randint(0, 256, (rows, half), generator=gen, dtype=torch.uint8),
          "l.weight_scale": torch.randint(1, 100, (1, 512 * 1), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn),
          "l.weight_scale_2": torch.tensor(.25), "l.pre_quant_scale": torch.rand(half * 2, generator=gen),
          "l.comfy_quant": torch.tensor(list(b'{"format": "nvfp4"}'), dtype=torch.uint8)}
    save_file(sd, str(tmp_path / "w.safetensors"))
    mf = ModelFile(str(tmp_path / "w.safetensors"))
    assert mf.fmt("l.weight") == "nvfp4"
    assert torch.equal(stream.load_tensor(mf, "l.weight", "cpu", torch.float32), mf.tensor("l.weight"))


# ---------------------------------------------------------------- tools
def test_tools(loaded):
    SESSION.load(loaded["model"], device="cpu", dtype="float32", run=True)
    assert "read from the file" in tool("load_model", source=loaded["model"], device="cpu", dtype="float32", run=True, restore=False)["text"]
    plain = tool("text_to_video", prompt=PROMPT, steps=2)
    assert plain["data"]["frames"] == 22 and len(plain["plots"]) == 1
    STACK.add(Intervention("bypass", 1, "resid_post", "all", {"part": "block"}))
    res = tool("text_to_video", prompt=PROMPT, steps=2)
    assert res["data"]["rms_difference"] > 0 and len(res["data"]["rms_per_frame"]) == 22
    STACK.clear()
    tool("text_to_video", prompt=PROMPT, steps=2)
    words = tool("word_maps", words="fox", at="0")
    assert words["data"]["words"] == ["fox"] and torch.tensor(words["data"]["maps"]).shape == (1, 7, 8, 8)
    assert torch.tensor(tool("frame_maps", at="0")["data"]["maps"]).shape == (LAYERS, 7, 7)
    state = dit.state()["run"]
    assert (state["latent_frames"], state["cross"], len(state["latent_of"])) == (7, False, 22)
