"""LTX 2.5, text to video (core/dit.py + core/ltx.py, docs/PLAN_1.5.md): the text path against transformers and diffusers,
the loop against a plain loop over diffusers' transformer, the Stack, positions, views, the video decoder, tools and routes.
A tiny random model made on the spot, CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_dit_video.py -q
"""
import io
import json

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_ltx2")
pytest.importorskip("transformers.models.gemma4_unified")
gguf = pytest.importorskip("gguf")

from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import dit, ltx, registry, stream  # noqa: E402
from intr_wrkbnch.core.modelfile import ModelFile  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.core.structure import structure  # noqa: E402

CHANNELS, WIDTH, BLOCKS, REGISTERS = 8, 64, 2, 4
PROMPT = "a red fox"
N = 3 * 8 * 8                           # video tokens of 17 frames at 256 px
TINY_DECODER = dict(decoder_keyframe_type_embedding=True, decoder_stage_channels=(64, 32, 16, 16, 8),
                    decoder_stage_depths=(1, 1, 1, 1, 1), decoder_stage_kernels=((3, 3, 3),) * 4,
                    decoder_stage5_kernel=(3, 3, 3), decoder_head_dim=8, decoder_t_emb_dim=16)


def _write_gguf(path, tensors: dict, bf16: set):
    w = gguf.GGUFWriter(str(path), "ltxv")
    for name, value in tensors.items():
        qtype = gguf.GGMLQuantizationType.BF16 if name in bf16 else gguf.GGMLQuantizationType.F32
        a = value.float().numpy()
        w.add_tensor(name, gguf.quants.quantize(a, qtype) if name in bf16 else a, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _file_name(name: str) -> str:
    """The official name of a diffusers tensor (what the converter maps back)."""
    for a, b in (("audio_proj_in", "audio_patchify_proj"), ("proj_in", "patchify_proj"), ("norm_q", "q_norm"),
                 ("norm_k", "k_norm"), ("audio_time_embed.", "audio_adaln_single."), ("time_embed.", "adaln_single."),
                 ("av_cross_attn_video_scale_shift", "av_ca_video_scale_shift_adaln_single"),
                 ("av_cross_attn_video_a2v_gate", "av_ca_a2v_gate_adaln_single"),
                 ("av_cross_attn_audio_scale_shift", "av_ca_audio_scale_shift_adaln_single"),
                 ("av_cross_attn_audio_v2a_gate", "av_ca_v2a_gate_adaln_single"),
                 ("video_a2v_cross_attn_scale_shift_table", "scale_shift_table_a2v_ca_video"),
                 ("audio_a2v_cross_attn_scale_shift_table", "scale_shift_table_a2v_ca_audio"),
                 ("audio_prompt_adaln.", "audio_prompt_adaln_single."), ("prompt_adaln.", "prompt_adaln_single.")):
        if b not in name:
            name = name.replace(a, b)
    return name


def _randomise(model, std=.1):
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, std)
    return model.eval().requires_grad_(False)


def _transformer():
    from diffusers import LTX2VideoTransformer3DModel
    torch.manual_seed(0)
    return _randomise(LTX2VideoTransformer3DModel(
        in_channels=CHANNELS, out_channels=CHANNELS, audio_in_channels=CHANNELS, audio_out_channels=CHANNELS,
        num_layers=BLOCKS, num_attention_heads=2, attention_head_dim=32, cross_attention_dim=WIDTH,
        audio_num_attention_heads=2, audio_attention_head_dim=16, audio_cross_attention_dim=32,
        vae_scale_factors=(8, 32, 32), gated_attn=True, audio_gated_attn=True, cross_attn_mod=True, audio_cross_attn_mod=True,
        rope_type="split", use_prompt_embeddings=False, ff_bias=False, audio_ff_bias=True,
        use_keyframes_abs_pos_embedding=True))


def _connectors():
    from diffusers import LTX2TextConnectors
    torch.manual_seed(1)
    per = {k: v for m, heads, dim in (("video", 2, 32), ("audio", 2, 16)) for k, v in (
        (f"{m}_connector_num_attention_heads", heads), (f"{m}_connector_attention_head_dim", dim),
        (f"{m}_connector_num_layers", 1), (f"{m}_connector_num_learnable_registers", REGISTERS), (f"{m}_gated_attn", True))}
    return _randomise(LTX2TextConnectors(caption_channels=16, text_proj_in_factor=7, video_hidden_dim=WIDTH,
                                         audio_hidden_dim=32, connector_rope_base_seq_len=4096, rope_type="split",
                                         per_modality_projections=True, proj_bias=True, **per))


def _encoder():
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextModel
    torch.manual_seed(2)
    config = Gemma4UnifiedTextConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=6,
                                     num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=16,
                                     num_global_key_value_heads=1, attention_k_eq_v=True)
    config._attn_implementation = "sdpa"
    return Gemma4UnifiedTextModel(config).eval().requires_grad_(False)


def _tokenizer() -> torch.Tensor:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    words = ["<pad>", "<eos>", "<bos>", "<unk>", "a", "red", "fox", "snow", "dog"]
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.add_special_tokens(["<bos>"])
    tok.pre_tokenizer = Whitespace()
    return torch.frombuffer(bytearray(tok.to_str().encode()), dtype=torch.uint8).clone()


def _vae_file(path):
    from diffusers import LTX2VideoDiffusionDecoderModel
    torch.manual_seed(3)
    vae = LTX2VideoDiffusionDecoderModel(latent_channels=CHANNELS, **TINY_DECODER)
    _randomise(vae, .05)
    sd = dict(vae.state_dict())
    out = {"per_channel_statistics.mean-of-means": torch.zeros(CHANNELS),
           "per_channel_statistics.std-of-means": torch.ones(CHANNELS)}
    for key, v in sd.items():
        if key.startswith("latents_") or ".attn.to_k." in key or ".attn.to_v." in key:
            continue
        if ".attn.to_q." in key:
            v = torch.cat([sd[key.replace(".to_q.", f".to_{x}.")] for x in "qkv"])
            key = key.replace(".to_q.", ".qkv.")
        key = (key.replace(".to_out.0.", ".proj.").replace("norm_q", "q_norm").replace("norm_k", "k_norm")
               .replace("t_embedder.timestep_embedder.linear_1", "t_embedder.mlp.0")
               .replace("t_embedder.timestep_embedder.linear_2", "t_embedder.mlp.2"))
        out[key] = v
    save_file({k: v.contiguous() for k, v in out.items()}, str(path))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """models/diffusion_models, text_encoders and vae, as an image app lays them out."""
    root = tmp_path_factory.mktemp("models")
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (root / sub).mkdir()
    ref, connectors, encoder = _transformer(), _connectors(), _encoder()
    linear = {n + ".weight" for n, m in ref.named_modules() if isinstance(m, torch.nn.Linear)}
    sd = {_file_name(k): v for k, v in ref.state_dict().items()}
    bf16 = {_file_name(k) for k in linear}
    for k, v in connectors.state_dict().items():
        if "_connector." in k:
            name = k.replace("_connector.", "_embeddings_connector.").replace("transformer_blocks", "transformer_1d_blocks")
            sd[name.replace("norm_q", "q_norm").replace("norm_k", "k_norm")] = v
    path = root / "diffusion_models" / "tiny.gguf"
    _write_gguf(path, sd, bf16)
    text = {"model." + k: v.contiguous() for k, v in encoder.state_dict().items()}
    text["tokenizer_json"] = _tokenizer()
    for m in ("video", "audio"):
        proj = getattr(connectors, f"{m}_text_proj_in")
        text[f"text_embedding_projection.{m}_aggregate_embed.weight"] = proj.weight.detach().contiguous()
        text[f"text_embedding_projection.{m}_aggregate_embed.bias"] = proj.bias.detach().contiguous()
    save_file(text, str(root / "text_encoders" / "enc.safetensors"))
    old = ltx.DECODER
    ltx.DECODER = TINY_DECODER
    _vae_file(root / "vae" / "vae.safetensors")
    # the reference computes with the weights as the file holds them
    ref.load_state_dict({k: (v.to(torch.bfloat16).float() if k in linear else v) for k, v in ref.state_dict().items()})
    yield {"root": root, "model": str(path), "ref": ref, "encoder": encoder, "connectors": connectors}
    ltx.DECODER = old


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
    return dit.sample(PROMPT, **{"size": 256, "steps": 4, "seed": 0, "keep": True, **kw})


def tool(tool_name, **inputs):
    spec = registry.TOOLS[tool_name]
    spec.check_kind()
    res = spec.fn(spec.Inputs(**inputs), registry.Ctx()) or {}
    json.dumps(res, allow_nan=False)
    return res


# ---------------------------------------------------------------- the files and the text
def test_files_info_and_structure(loaded):
    parts = dit.find_parts(loaded["model"])
    assert parts["missing"] == [] and parts["text_encoder"].endswith("enc.safetensors") and parts["vae"].endswith("vae.safetensors")
    info = SESSION.info()
    assert info["kind"] == "dit" and info["video"] and (info["frames"], info["fps"]) == (17, 24)
    assert (info["n_layers"], info["d_model"], info["n_heads"], info["steps"], info["guidance"]) == (BLOCKS, WIDTH, 2, 8, 1)
    s = structure()
    assert s["dit"] == {"grid": [3, 8, 8], "patch": 32, "heads": 2, "video": True} and "cross_out" in s["sites"]
    block = s["layers"][1]
    assert [m["name"] for m in block["modules"]] == ["norm1", "attn1", "norm2", "attn2", "norm3", "ff"]
    assert block["adds_after"] == ["attn1", "attn2", "ff"]
    widths = {"cross_out": WIDTH, "attn_out": WIDTH, "attn_heads": WIDTH, "mlp_neurons": 4 * WIDTH}
    assert {s: SESSION.site_dim(s) for s in widths} == widths


def test_text_path(loaded):
    """Gemma layer by layer and the connectors give what transformers and diffusers give with left padding."""
    emb, tokens = dit.encode([PROMPT])[0]
    ids = [2, 4, 5, 6]
    assert tokens == ["<bos>", "a", "red", "fox"] and emb.shape == (8 * REGISTERS, WIDTH + 32)
    with torch.no_grad():
        states = loaded["encoder"](input_ids=torch.tensor([ids]), output_hidden_states=True, use_cache=False).hidden_states
        stacked = torch.stack(states, -1)
        pad = 8 * REGISTERS - len(ids)
        stacked = torch.cat([stacked.new_zeros(1, pad, *stacked.shape[2:]), stacked], 1)
        mask = torch.cat([torch.zeros(1, pad), torch.ones(1, len(ids))], 1).long()
        video, audio, _ = loaded["connectors"](stacked, mask)
    assert torch.allclose(emb, torch.cat([video[0], audio[0]], -1), atol=1e-5)


# ---------------------------------------------------------------- sampling
def plain_loop(model, emb, steps=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((1, CHANNELS, 3, 8, 8), generator=gen).flatten(2).transpose(1, 2)
    n_audio = round(17 / 24 * 25)
    a = torch.randn((1, n_audio, CHANNELS), generator=gen)
    sigmas = list(ltx.SIGMAS)
    mask = torch.ones(1, len(emb), dtype=torch.int64)
    with torch.no_grad():
        for s, s_next in zip(sigmas[:-1], sigmas[1:]):
            t = torch.tensor([s * 1000], dtype=torch.float32)
            v, va = model(hidden_states=x, audio_hidden_states=a, encoder_hidden_states=emb[None, :, :WIDTH],
                          audio_encoder_hidden_states=emb[None, :, WIDTH:], timestep=t, sigma=t, encoder_attention_mask=mask,
                          audio_encoder_attention_mask=mask, num_frames=3, height=8, width=8, fps=24.0, audio_num_frames=n_audio,
                          use_cross_timestep=True, return_dict=False)
            x = x + (s_next - s) * v
            a = a + (s_next - s) * va
    return x[0].T.reshape(CHANNELS, 3, 8, 8)


def test_equals_a_plain_loop(loaded):
    run = make(steps=8)
    assert torch.allclose(run.xs[-1], plain_loop(loaded["ref"], run.emb), atol=1e-5)
    assert run.xs.shape == (9, CHANNELS, 3, 8, 8) and run.x0s.shape == (8, CHANNELS, 3, 8, 8) and run.grid == (3, 8, 8)
    assert (run.frames, run.fps, run.guidance, run.neg) == (17, 24, 1.0, None) and run.aux.shape == (9, 18, CHANNELS)
    assert torch.allclose(run.x0s[-1], run.xs[-1], atol=1e-4)
    assert ltx._Sampler(8).sigmas == list(ltx.SIGMAS)
    four = ltx._Sampler(4).sigmas
    assert four == [ltx.SIGMAS[i] for i in (0, 2, 4, 6, 8)] and len(ltx._Sampler(16).sigmas) == 17
    assert make(frames=9, steps=2).grid == (2, 8, 8) and make(size=288, steps=2).grid == (3, 9, 9)


def test_refused_inputs(loaded):
    for kw, msg in (({"frames": 10}, "frames must be"), ({"frames": 57}, "frames must be"), ({"size": 300}, "size must be"),
                    ({"guidance": 4.0}, "without guidance"), ({"steps": 0}, "steps must be")):
        with pytest.raises(ValueError, match=msg):
            make(**kw)
    with pytest.raises(ValueError, match="makes pictures.*makes videos"):
        registry.TOOLS["text_to_image"].check_kind()
    registry.TOOLS["text_to_video"].check_kind()
    assert registry.TOOLS["text_to_video"].schema()["video"] and "video" not in registry.TOOLS["word_maps"].schema()
    for bad in ({"kind": "zero", "positions": "text"}, {"kind": "zero", "positions": "last"}):
        with pytest.raises(ValueError, match="cross-attention|language models"):
            tool("stack_add", layers="0", **bad)
    assert not STACK.stack
    make(steps=2)
    STACK.add(Intervention("zero", 0, "resid_post", "text", {}))
    with pytest.raises(ValueError, match="cross_out"):
        dit.features(0, [(0, "resid_post")])


# ---------------------------------------------------------------- the Stack
def test_stack(loaded):
    plain = make()
    STACK.add(Intervention("scale", 1, "resid_post", "all", {"factor": 1.0}))
    assert torch.equal(make().xs, plain.xs)
    STACK.clear()
    STACK.add(Intervention("zero", 1, "mlp_out", "all", {}, steps=[2, 3]))
    edited = make(plain=True)
    assert torch.equal(edited.xs[:3], plain.xs[:3]) and not torch.equal(edited.xs[3], plain.xs[3])
    assert torch.equal(edited.plain, plain.xs[-1]) and len(edited.edits) == 1
    STACK.clear()
    assert torch.equal(make().xs, plain.xs)                                 # nothing is left behind


@pytest.mark.parametrize("site", ["resid_pre", "resid_post", "attn_out", "cross_out", "mlp_out", "attn_heads", "mlp_neurons"])
def test_every_site_edits_and_is_captured(loaded, site):
    plain = make(steps=2)
    STACK.add(Intervention("zero", 1, site, "image", {}))
    assert not torch.equal(make(steps=2).xs, plain.xs)
    got = dit.features(0, [(1, site)])[(1, site)]
    assert got.shape == (N, SESSION.site_dim(site)) and (got == 0).all()


def test_positions_follow_the_grid(loaded):
    """Token f * h * w + row * w + col is latent frame f, that row and column."""
    make(steps=2)
    at = 2 * 64 + 3 * 8 + 5
    STACK.add(Intervention("zero", 0, "resid_post", [at, -1], {}))
    got = dit.features(0, [(0, "resid_post")])[(0, "resid_post")]
    assert torch.nonzero((got == 0).all(-1)).flatten().tolist() == [at, N - 1]
    STACK.clear()
    before = dit.maps(0)[0]
    STACK.add(Intervention("zero", 0, "resid_pre", [at], {}))
    changed = (dit.maps(0)[0][0] - before[0]).abs()
    assert changed.shape == (3, 8, 8)
    got = dit.features(0, [(0, "resid_pre")])[(0, "resid_pre")]
    assert (got.T.reshape(WIDTH, 3, 8, 8)[:, 2, 3, 5] == 0).all()


# ---------------------------------------------------------------- views
def test_maps_and_attention(loaded):
    run = make(steps=2)
    added, text = dit.maps(1)
    assert added.shape == (BLOCKS, 3, 8, 8) and text.shape == (BLOCKS, 0)
    got = dit.attention(0, [0, 1])
    assert got["maps"].shape == (len(run.tokens), 3, 8, 8) and (got["h"], got["w"]) == (8, 8)
    assert (got["maps"] >= 0).all() and (got["maps"].sum(0) <= 1 + 1e-5).all()
    frames = dit.frame_attention(0, [0, 1])
    assert frames.shape == (BLOCKS, 3, 3) and torch.allclose(frames.sum(-1), torch.ones(BLOCKS, 3), atol=1e-5)
    with pytest.raises(ValueError, match="blocks are"):
        dit.frame_attention(0, [5])


def test_decode_frames_and_clip(loaded):
    STACK.add(Intervention("zero", 0, "cross_out", "all", {}))
    run = make(steps=2, plain=True)
    assert dit.decode(run.xs[-1]).shape == (17, 3, 256, 256)
    assert dit.video().shape == (17, 256, 256, 3) and dit.video(0, "x0").shape == (17, 256, 256, 3)
    assert not np.array_equal(dit.video(), dit.video(-1, "plain"))
    for step, which in ((-1, "x"), (0, "x"), (1, "x0"), (-1, "plain")):
        assert Image.open(io.BytesIO(dit.frame(step, which, 16))).size == (256, 256)
    assert dit.frame(2, "x", 3) == dit.frame(-1, "x", 3) != dit.frame(0, "x", 3)       # a noisy step is only a preview
    for kw, msg in (({"t": 17}, "t must be"), ({"step": 3}, "step must be"), ({"which": "y"}, "which must be")):
        with pytest.raises(ValueError, match=msg):
            dit.frame(**kw)
    clip = Image.open(io.BytesIO(dit.clip()))
    assert clip.format == "WEBP" and clip.n_frames == 17
    assert dit.decode(make(frames=9, steps=1).xs[-1]).shape == (9, 3, 256, 256)
    assert dit.clip("plain") is None


# ---------------------------------------------------------------- tools and routes
def test_tools(loaded):
    plain = tool("text_to_video", prompt=PROMPT, steps=2)
    assert len(plain["plots"]) == 1 and plain["data"]["frames"] == 17
    notes = [a["text"] for a in plain["plots"][0]["layout"]["annotations"]]
    assert notes[0] == "frame 0" and notes[-1] == "frame 16" and len(notes) == 9
    STACK.add(Intervention("zero", 1, "mlp_out", "all", {}))
    res = tool("text_to_video", prompt=PROMPT, steps=2, frames=9)
    assert res["data"]["rms_difference"] > 0 and len(res["data"]["rms_per_frame"]) == 9 and len(res["plots"]) == 3
    STACK.clear()
    tool("text_to_video", prompt=PROMPT, steps=2)
    maps = tool("frame_maps")
    assert torch.tensor(maps["data"]["maps"]).shape == (BLOCKS, 3, 3) and len(maps["table"]["rows"]) == BLOCKS
    assert tool("dit_step_lens", at="0-1")["data"]["steps_shown"] == [0, 1]
    words = tool("word_maps", words="fox", at="0")
    assert words["data"]["words"] == ["fox"] and torch.tensor(words["data"]["maps"]).shape == (1, 3, 8, 8)
    scan = tool("dit_block_scan", stride=1, steps=3, confirm=True)
    assert len(scan["data"]["scan"]["values"]) == BLOCKS and "videos" in scan["text"]
    assert tool("model_info")["table"]["rows"]


def test_routes(loaded):
    from fastapi.testclient import TestClient

    from intr_wrkbnch.server import app
    web = TestClient(app, raise_server_exceptions=False)
    dit.LAST = None
    empty = web.get("/api/dit/state").json()
    assert empty["run"] is None and empty["video"]
    assert web.get("/api/dit/clip").status_code == 404
    make(steps=2)
    run = web.get("/api/dit/state").json()["run"]
    assert (run["video"], run["frames"], run["fps"], run["latent_frames"], run["grid"]) == (True, 17, 24, 3, [3, 8, 8])
    assert web.get("/api/dit/frame?step=-1&which=x&t=4").content[:4] == b"\x89PNG"
    assert web.get("/api/dit/frame?step=0&which=x").content[:4] == b"\x89PNG"
    assert web.get("/api/dit/frame?t=99").status_code >= 400
    maps = web.get("/api/dit/maps?step=1&f=2").json()
    assert len(maps["blocks"]) == BLOCKS and (maps["blocks"][0]["h"], maps["blocks"][0]["w"]) == (8, 8)
    assert maps["text"] == [[]] * BLOCKS and web.get("/api/dit/maps?f=3").status_code == 400
    words = web.get("/api/dit/words?step=0&layers=0-1&f=1").json()
    assert len(words["maps"]) == len(words["tokens"]) == 4 and (words["h"], words["w"]) == (8, 8)
    clip = web.get("/api/dit/clip?which=x")
    assert clip.headers["content-type"] == "image/webp" and Image.open(io.BytesIO(clip.content)).n_frames == 17
    assert web.get("/api/dit/clip?which=plain").status_code == 404
    assert web.get("/api/model/tensor?name=model.layers.0.attn2.to_q.weight&rows=2&cols=3").json()["shape"] == [WIDTH, WIDTH]
    listed = {t["name"]: t for t in web.get("/api/tools").json()}
    assert listed["frame_maps"]["video"] and listed["text_to_image"]["video"] is False


# ---------------------------------------------------------------- compressed weights
def test_q4_k_matches_the_gguf_package(tmp_path):
    """The gguf package reads Q4_K but does not write it: random blocks of 144 bytes per 256 values."""
    rng = np.random.default_rng(0)
    b = rng.integers(0, 256, (3, 2, 144), dtype=np.uint8)
    b[:, :, :4] = rng.random((3, 2, 2)).astype(np.float16).view(np.uint8)
    w = gguf.GGUFWriter(str(tmp_path / "w.gguf"), "ltxv")
    w.add_tensor("w.weight", b.reshape(3, -1), raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    mf = ModelFile(str(tmp_path / "w.gguf"))
    raw, fmt = stream.read_raw(mf, "w.weight")
    assert fmt == "Q4_K" and torch.equal(stream.unpack(raw, fmt, (3, 512), torch.float32), mf.tensor("w.weight"))


def test_mapped_weights_give_the_same_video(files, monkeypatch):
    SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    plain = make(steps=2)
    monkeypatch.setattr(stream.psutil, "virtual_memory", lambda: type("V", (), {"available": 0})())
    SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    assert stream.mapping(ModelFile(files["model"])) is not None and torch.equal(make(steps=2).xs, plain.xs)


def test_views_come_from_one_call_and_follow_the_stack(loaded, monkeypatch):
    make()
    calls, real = [], dit._call
    monkeypatch.setattr(dit, "_call", lambda *a, **k: calls.append(1) or real(*a, **k))
    got = dit.views(1)
    assert dit.views(1) is got and len(calls) == 1
    added, words = dit.maps(1)[0], dit.attention(1, list(range(SESSION.n_layers)))
    assert torch.equal(got["maps"][0], added)
    assert torch.allclose(got["words"]["maps"], words["maps"], atol=1e-6) and got["words"]["tokens"] == words["tokens"]
    STACK.add(Intervention("scale", 1, "mlp_out", "all", {"factor": 0.0}))
    assert not torch.equal(dit.views(1)["maps"][0], added)
