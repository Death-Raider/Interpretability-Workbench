"""Text-to-image transformers (docs/PLAN_1.4.md): compressed weights, the file search, sampling against diffusers, the Stack,
positions, weight views and routes. A tiny random model made on the spot, CPU only, no downloads (the Qwen3-VL tokenizer
must be in the HF cache).
Run:  .venv\\Scripts\\python -m pytest tests/test_dit.py -q
"""
import json

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
gguf = pytest.importorskip("gguf")

from safetensors.torch import save_file  # noqa: E402

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import db, dit, registry, stream  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.modelfile import ModelFile  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.core.structure import structure  # noqa: E402

QTYPES = ("Q4_0", "Q4_1", "Q8_0", "Q6_K", "BF16", "F16", "F32")
WIDTH, CHANNELS, BLOCKS = 64, 32, 3
PROMPT = "a red fox"


def _q6_bytes(shape):
    """Random Q6_K blocks (the gguf package can read this format but not write it): 210 bytes per 256 values."""
    rng = np.random.default_rng(0)
    b = rng.integers(0, 256, (shape[0], shape[1] // 256, 210), dtype=np.uint8)
    b[:, :, 208:] = rng.random((shape[0], shape[1] // 256, 1)).astype(np.float16).view(np.uint8)
    return b.reshape(shape[0], -1)


def _write_gguf(path, tensors: dict, qtype_of):
    w = gguf.GGUFWriter(str(path), "qwen_image")
    for name, value in tensors.items():
        qtype = gguf.GGMLQuantizationType[qtype_of(name, value)]
        a = value.float().numpy()
        data = _q6_bytes(a.shape) if qtype.name == "Q6_K" else a if qtype.name == "F32" else gguf.quants.quantize(a, qtype)
        w.add_tensor(name, data, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _transformer():
    from diffusers import QwenImage21Transformer2DModel
    torch.manual_seed(0)
    return QwenImage21Transformer2DModel(in_channels=CHANNELS, out_channels=CHANNELS, num_layers=BLOCKS, attention_head_dim=32,
                                         num_attention_heads=2, context_in_dim=WIDTH, axes_dims_rope=(4, 14, 14)).eval()


def _encoder_config():
    from transformers import Qwen3Config
    return Qwen3Config(hidden_size=WIDTH, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                       intermediate_size=96, vocab_size=151700, rope_parameters={"rope_type": "default", "rope_theta": 5000000.0},
                       rms_norm_eps=1e-6, attn_implementation="sdpa")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """models/diffusion_models, text_encoders and vae, as an image app lays them out."""
    from diffusers import AutoencoderKLQwenImage21
    from transformers import AutoTokenizer, Qwen3Model
    try:
        AutoTokenizer.from_pretrained(dit.TOKENIZER, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{dit.TOKENIZER} tokenizer is not in the local HF cache ({type(e).__name__})")
    root = tmp_path_factory.mktemp("models")
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (root / sub).mkdir()
    ref = _transformer()
    linear = {n + ".weight" for n, m in ref.named_modules() if isinstance(m, torch.nn.Linear)}
    path = root / "diffusion_models" / "tiny.gguf"
    _write_gguf(path, ref.state_dict(), lambda n, v: "BF16" if n in linear else "F32")
    torch.manual_seed(1)
    enc = Qwen3Model(_encoder_config()).eval()
    save_file({**{"model." + k: v.contiguous() for k, v in enc.state_dict().items()}, "model.visual.weight": torch.zeros(2, 2)},
              str(root / "text_encoders" / "enc.safetensors"))
    torch.manual_seed(2)
    vae = AutoencoderKLQwenImage21(base_dim=4, decoder_base_dim=4, z_dim=CHANNELS, dim_mult=[1, 2, 2], num_res_blocks=1,
                                   temperal_downsample=[False, True], latents_mean=[0.0] * CHANNELS,
                                   latents_std=[1.0] * CHANNELS, scale_factor_spatial=4)
    save_file({k: v.contiguous() for k, v in vae.state_dict().items()}, str(root / "vae" / "vae.safetensors"))
    # the reference computes with the weights as the file holds them
    sd = {k: (v.to(torch.bfloat16).float() if k in linear else v) for k, v in ref.state_dict().items()}
    ref.load_state_dict(sd)
    return {"root": root, "model": str(path), "ref": ref, "encoder": enc}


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
    return dit.sample(PROMPT, "", **{"size": 256, "steps": 4, "guidance": 4.0, "seed": 0, "keep": True, **kw})


def tool(tool_name, **inputs):
    spec = registry.TOOLS[tool_name]
    spec.check_kind()
    res = spec.fn(spec.Inputs(**inputs), registry.Ctx()) or {}
    json.dumps(res, allow_nan=False)
    return res


# ---------------------------------------------------------------- compressed weights
@pytest.mark.parametrize("qtype", QTYPES)
def test_formats_match_the_gguf_package(tmp_path, qtype):
    torch.manual_seed(0)
    w = torch.randn(3, 512)
    w[1] = 0
    _write_gguf(tmp_path / "w.gguf", {"w.weight": w}, lambda n, v: qtype)
    mf = ModelFile(str(tmp_path / "w.gguf"))
    raw, fmt = stream.read_raw(mf, "w.weight")
    lin = stream.StreamLinear(raw, fmt, (3, 512), "cpu", torch.float32)
    want = mf.tensor("w.weight")
    assert fmt == qtype and torch.equal(lin.weight, want)
    x = torch.randn(2, 512)
    assert torch.allclose(lin(x), torch.nn.functional.linear(x, want), atol=1e-4) and lin.bias is None   # Q4 sums in another order
    x3 = torch.randn(1, 2, 512)
    assert torch.allclose(lin(x3), torch.nn.functional.linear(x3, want), atol=1e-4)
    assert (lin.in_features, lin.out_features) == (512, 3)
    low = lin._unpack("cpu", torch.bfloat16)                             # what a model call uses
    assert low.dtype == torch.bfloat16 and torch.allclose(low.float(), want, rtol=1e-2, atol=5e-3)


def test_unsupported_format(tmp_path):
    save_file({"a.weight": torch.zeros(2, 2, dtype=torch.int8)}, str(tmp_path / "a.safetensors"))
    with pytest.raises(ValueError, match="cannot run"):
        stream.read_raw(ModelFile(str(tmp_path / "a.safetensors")), "a.weight")


@pytest.mark.parametrize("rotated", [False, True])
def test_int8_unpacks_like_the_file_reader(tmp_path, rotated):
    torch.manual_seed(0)
    path = tmp_path / "q.safetensors"
    conf = {"layers": {"a": {"format": "int8_tensorwise", "convrot": rotated, "convrot_groupsize": 16}}}
    save_file({"a.weight": torch.randint(-127, 128, (4, 32), dtype=torch.int8), "a.weight_scale": torch.rand(4, 1)}, str(path),
              metadata={"_quantization_metadata": json.dumps(conf)})
    mf = ModelFile(str(path))
    assert mf.fmt("a.weight") == ("int8 rotated" if rotated else "int8")
    assert torch.equal(stream.load_tensor(mf, "a.weight", "cpu", torch.float32), mf.tensor("a.weight"))


def test_place_keeps_the_first_blocks():
    lin = lambda: stream.StreamLinear(torch.zeros(16, dtype=torch.uint8), "F32", (2, 2), "cpu", torch.float32)
    assert stream.place([torch.nn.Sequential(lin())], 1e9) == 0              # no GPU: everything stays in RAM


# ---------------------------------------------------------------- files
def test_find_parts(files, tmp_path, monkeypatch):
    monkeypatch.delenv("WB_MODEL_DIRS", raising=False)
    parts = dit.find_parts(files["model"])
    assert parts["missing"] == [] and parts["text_encoder"].endswith("enc.safetensors") and parts["vae"].endswith("vae.safetensors")
    alone = tmp_path / "only" / "diffusion_models"
    alone.mkdir(parents=True)
    copy = alone / "m.gguf"
    copy.write_bytes(open(files["model"], "rb").read())
    parts = dit.find_parts(copy)
    assert parts["text_encoder"] is None and len(parts["missing"]) == 2 and "text encoder" in parts["missing"][0]
    with pytest.raises(ValueError, match="no text encoder"):
        SESSION.load(str(copy), device="cpu", run=True)
    monkeypatch.setenv("WB_MODEL_DIRS", str(files["root"] / "vae"))
    parts = dit.find_parts(copy)
    assert parts["vae"] and parts["text_encoder"] is None and len(parts["missing"]) == 1


# ---------------------------------------------------------------- the model
def test_info_and_structure(loaded):
    info = SESSION.info()
    assert SESSION.kind == "dit" and info["kind"] == "dit" and not SESSION.has_units and info["vocab"] is None
    assert (info["n_layers"], info["d_model"], info["n_heads"]) == (BLOCKS, WIDTH, 2)
    assert info["text_encoder"] == "enc.safetensors" and info["vae"] == "vae.safetensors" and info["blocks_on_gpu"] == 0
    assert info["params_M"] == round(sum(p.numel() for p in loaded["ref"].parameters()) / 1e6, 1)
    s = structure()
    block = s["layers"][1]
    assert [m["name"] for m in block["modules"]] == ["img_norm1", "attn", "img_norm2", "img_mlp"]
    assert block["adds_after"] == ["attn", "img_mlp"] and s["dit"] == {"grid": [16, 16], "patch": 16, "heads": 2}
    attn = next(m for m in block["modules"] if m["name"] == "attn")
    q = next(c for c in attn["children"] if c["name"] == "attn.to_q")
    assert q["params"] == {"weight": [WIDTH, WIDTH]} and q["type"] == "Linear"
    assert SESSION.real_name("model.layers.2.attn.to_q.weight") == "transformer_blocks.2.attn.to_q.weight"
    widths = {"attn_heads": WIDTH, "mlp_neurons": 3 * WIDTH, "resid_post": WIDTH, "mlp_out": WIDTH}
    assert {s: SESSION.site_dim(s) for s in widths} == widths


def test_text_encoding(loaded):
    from transformers import AutoTokenizer
    emb, tokens = dit.encode([PROMPT])[0]
    tok = AutoTokenizer.from_pretrained(dit.TOKENIZER)
    ids = tok(dit.TEMPLATE.format(PROMPT), return_tensors="pt")["input_ids"]
    assert len(tok(dit.SYSTEM)["input_ids"]) == 14 and len(tokens) == ids.shape[1] - 14 and "".join(tokens).endswith("assistant\n")
    enc = loaded["encoder"]
    handle = enc.norm.register_forward_hook(lambda m, a, o: a[0])         # the output BEFORE the final norm
    try:
        with torch.no_grad():
            want = enc(input_ids=ids).last_hidden_state[0, 14:]
    finally:
        handle.remove()
    assert torch.allclose(emb, want, atol=1e-5)
    assert list((db.DATA / "text_cache").glob("*.pt"))
    dit._TEXT.clear()
    assert torch.equal(dit.encode([PROMPT])[0][0], emb)                   # from the disk cache


def test_equal_to_the_diffusers_pipeline(loaded):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline

    class Processor:                                                     # only what the constructor asks for
        tokenizer = type("T", (), {"encode": staticmethod(lambda s: [0])})

        def apply_chat_template(self, *a, **k):
            return [[0] * 14]

    sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, base_shift=.5, max_shift=1.15,
                                            base_image_seq_len=256, max_image_seq_len=4096)
    vae = type("V", (), {"config": type("C", (), {"z_dim": CHANNELS})})()
    pipe = QwenImage21Pipeline(scheduler=sched, vae=vae, text_encoder=None, processor=Processor(), transformer=loaded["ref"])
    pipe.set_progress_bar_config(disable=True)
    run = make()
    out = pipe(prompt_embeds=run.emb[None], negative_prompt_embeds=run.neg[None], true_cfg_scale=4.0, height=256, width=256,
               num_inference_steps=4, generator=torch.Generator().manual_seed(0), output_type="latent", use_kv_cache=False,
               return_dict=False)[0]
    assert torch.allclose(run.xs[-1].flatten(1).T, out[0], atol=1e-5)
    assert run.xs.shape == (5, CHANNELS, 16, 16) and run.x0s.shape == (4, CHANNELS, 16, 16) and run.grid == (16, 16)
    assert torch.allclose(run.x0s[-1], run.xs[-1], atol=1e-4)              # the last step lands on the prediction


# ---------------------------------------------------------------- the Stack
def test_stack_edits(loaded):
    plain = make()
    STACK.add(Intervention("scale", 1, "resid_post", "all", {"factor": 1.0}))
    assert torch.equal(make().xs, plain.xs)                                 # scale by 1 changes nothing
    STACK.clear()
    STACK.add(Intervention("zero", 1, "mlp_out", "all", {}, steps=[2, 3]))
    edited = make(plain=True)
    assert torch.equal(edited.xs[:3], plain.xs[:3]) and not torch.equal(edited.xs[3], plain.xs[3])
    assert torch.equal(edited.plain, plain.xs[-1]) and len(edited.edits) == 1
    STACK.clear()
    assert torch.equal(make().xs, plain.xs)                                 # no trace


@pytest.mark.parametrize("site", ["resid_pre", "resid_post", "attn_out", "mlp_out", "attn_heads", "mlp_neurons"])
def test_every_site_edits_and_is_captured(loaded, site):
    plain = make(steps=2)
    STACK.add(Intervention("zero", 1, site, "image", {}))
    assert not torch.equal(make(steps=2).xs, plain.xs)
    got = dit.features(0, [(1, site)])[(1, site)]
    T = len(dit.LAST.emb)
    assert got.shape == (T + 256, SESSION.site_dim(site)) and (got[T:] == 0).all() and got[:T].any()


def _changed(positions, which):
    """The token numbers an edit with these positions touches in the cond or uncond call."""
    STACK.clear()
    STACK.add(Intervention("zero", 0, "resid_post", positions, {}))
    got = dit.features(0, [(0, "resid_post")], which=which)[(0, "resid_post")]
    return torch.nonzero((got == 0).all(-1)).flatten().tolist()


def test_positions(loaded):
    dit.sample(PROMPT, "blurry, low quality picture", size=256, steps=2, keep=True)
    T, U = len(dit.LAST.emb), len(dit.LAST.neg)
    assert T != U
    for which, text in (("cond", T), ("uncond", U)):
        assert _changed("text", which) == list(range(text))
        assert _changed("image", which) == list(range(text, text + 256))
        assert _changed("all", which) == list(range(text + 256))
    assert _changed([1, T + 5, -1], "cond") == [1, T + 5, T + 255]
    assert _changed([1, T + 5, -1], "uncond") == [U + 5, U + 255]      # prompt numbers are skipped, picture ones follow
    for word in ("last", "prompt", "gen"):
        with pytest.raises(ValueError, match="language models"):
            _changed(word, "cond")


def test_weight_edit_and_mask_leave_no_trace(loaded):
    plain = make(steps=2)
    mod = SESSION.model.transformer_blocks[1].attn.to_q
    before = mod.raw.clone()
    for name, inputs in (("stack_weight_edit", {"edits": "0,0,5; 3,2,-4"}), ("stack_weight_mask", {"threshold": 0.5}),
                         ("stack_bypass", {})):
        STACK.clear()
        if name == "stack_bypass":
            tool(name, layers="1", part="attn")
        else:
            tool(name, param="model.layers.1.attn.to_q.weight", **inputs)
        assert STACK.stack[0].layer == 1, name
        assert not torch.equal(make(steps=2).xs, plain.xs), name
        STACK.clear()
        assert torch.equal(make(steps=2).xs, plain.xs) and torch.equal(mod.raw, before), name


def test_mask_equals_masking_the_weight(loaded):
    """The Stack mask gives what the same mask on the unpacked matrix gives."""
    mod = SESSION.model.transformer_blocks[0].img_mlp.out
    x = torch.randn(3, mod.in_features)
    w = mod.weight
    STACK.add(Intervention("weight_mask", 0, "weights", "all", {"module": "transformer_blocks.0.img_mlp.out", "threshold": 0.05,
                                                              "r0": 0, "r1": WIDTH, "c0": 0, "c1": mod.in_features}))
    with STACK.run():
        got = mod(x)
    assert torch.equal(got, torch.nn.functional.linear(x, w * (w.abs() >= 0.05))) and torch.equal(mod.weight, w)


def test_stack_tool_and_saving(loaded):
    plain = make(steps=2)
    tool("stack_add", kind="scale", layers="0-1", site="mlp_out", factor=0.5, positions="image", steps="1")
    assert [i.steps for i in STACK.stack] == [[1], [1]]
    edited = make(steps=2)
    assert torch.equal(edited.xs[1], plain.xs[1]) and not torch.equal(edited.xs[2], plain.xs[2])
    saved = tool("stack_save", name="dit_stack", safety_eval=True)
    STACK.clear()
    tool("stack_load", stack=saved["data"]["artifact"])
    assert torch.equal(make(steps=2).xs, edited.xs)
    STACK.clear()
    tool("stack_add", kind="add", layers="2", site="resid_post", direction="random", coef="3")
    assert not torch.equal(make(steps=2).xs, plain.xs)
    for bad, msg in (({"positions": "last"}, "language models"), ({"kind": "patch"}, "does not work")):
        with pytest.raises(ValueError, match=msg):
            tool("stack_add", **{"kind": "zero", "layers": "0", **bad})


def test_text_tools_refuse_it(loaded):
    for name in ("generate", "logit_lens", "token_probs"):
        with pytest.raises(ValueError, match="text-to-image transformer"):
            registry.TOOLS[name].check_kind()
    assert tool("model_info")["table"]["rows"]
    for call in (lambda: SESSION.encode("hi"), lambda: SESSION.tokens("hi"), lambda: SESSION.unembed, lambda: SESSION.embed,
                 lambda: SESSION.final_norm):
        with pytest.raises(ValueError, match="text-to-image transformer"):
            call()


# ---------------------------------------------------------------- views
def test_maps_and_words(loaded):
    run = make(steps=2)
    added, text = dit.maps(1)
    assert added.shape == (BLOCKS, 16, 16) and text.shape == (BLOCKS, len(run.emb))
    cap = dit.features(1, [(2, "resid_pre"), (2, "resid_post")])
    want = (cap[(2, "resid_post")] - cap[(2, "resid_pre")]).pow(2).mean(-1).sqrt()
    assert torch.allclose(added[2].flatten(), want[len(run.emb):]) and torch.allclose(text[2], want[:len(run.emb)])

    # the attention weights are the model's own: rebuilding its output from them gives attn_out
    seen = {}
    attn = SESSION.layers[0].attn
    h = attn.register_forward_pre_hook(lambda m, a, k: seen.update(k), with_kwargs=True)
    try:
        out = dit.features(0, [(0, "attn_heads")])[(0, "attn_heads")]
    finally:
        h.remove()
    got = dit.attention(0, [0])
    assert got["maps"].shape == (len(run.emb), 16, 16) and got["tokens"] == run.tokens
    from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen
    x = seen["hidden_states"]
    with torch.no_grad():
        q, k, v = (f(x)[0].unflatten(-1, (2, 32)) for f in (attn.to_q, attn.to_k, attn.to_v))
        q, k = (apply_rotary_emb_qwen(n(t)[None], seen["rotary_emb"], use_real=False)[0].transpose(0, 1)
                for t, n in ((q, attn.norm_q), (k, attn.norm_k)))
        p = torch.softmax(q @ k.transpose(1, 2) / 32 ** 0.5, -1)
        T = len(run.emb)
        assert torch.allclose((p @ v.transpose(0, 1)).transpose(0, 1).flatten(1)[T:], out[T:], atol=1e-5)
        assert torch.allclose(got["maps"].flatten(1).T, p[:, T:, :T].mean(0), atol=1e-6)
    assert dit.attention(0, [0, 2], tokens=[1, 2])["maps"].shape == (2, 16, 16)


def test_decode_and_frames(loaded):
    run = make(steps=2)
    picture = dit.decode(run.xs[-1])
    assert picture.shape == (3, 64, 64) and picture.abs().max() <= 1.01            # the tiny VAE scales by 4
    assert dit.frame(-1, "x")[:4] == b"\x89PNG" and dit.frame(1, "x0") == dit.frame(-1, "x0")
    assert dit.frame(-1, "plain") is None
    with pytest.raises(ValueError, match="step must be"):
        dit.frame(3, "x")


def test_bad_inputs(loaded):
    for kw, msg in (({"size": 300}, "size must be"), ({"steps": 0}, "steps must be")):
        with pytest.raises(ValueError, match=msg):
            make(**kw)
    assert make(steps=2, guidance=1.0).neg is None
    with pytest.raises(ValueError, match="no uncond"):
        dit.features(0, [(0, "resid_post")], which="uncond")


def test_routes(loaded):
    from fastapi.testclient import TestClient

    from intr_wrkbnch.server import app
    web = TestClient(app, raise_server_exceptions=False)
    dit.LAST = None
    assert web.get("/api/dit/state").json()["run"] is None
    assert web.get("/api/dit/maps?step=0").status_code == 404
    make(steps=2)
    state = web.get("/api/dit/state").json()
    assert set(state["run"]) == {"prompt", "negative", "size", "steps", "guidance", "seed", "grid", "tokens", "timesteps",
                                 "edits", "seconds", "step_seconds"} and state["run"]["grid"] == [16, 16] and "version" in state
    assert web.get("/api/dit/frame?step=-1&which=x").content[:4] == b"\x89PNG"
    assert web.get("/api/dit/frame?which=plain").status_code == 404
    maps = web.get("/api/dit/maps?step=1").json()
    assert len(maps["blocks"]) == BLOCKS and (maps["blocks"][0]["h"], maps["blocks"][0]["w"]) == (16, 16)
    assert len(maps["text"]) == BLOCKS and len(maps["text"][0]) == len(state["run"]["tokens"])
    words = web.get("/api/dit/words?step=0&layers=0-2").json()
    assert len(words["maps"]) == len(words["tokens"]) and words["maps"][0]["token"] == 0 and words["h"] == 16
    assert web.get("/api/dit/words?layers=x").status_code == 400
    assert web.get("/api/dit/words?layers=9").status_code >= 400
    t = web.get("/api/model/tensor?name=model.layers.0.attn.to_q.weight&rows=2&cols=3").json()
    assert t["shape"] == [WIDTH, WIDTH] and np.allclose(t["values"], SESSION.layers[0].attn.to_q.weight[:2, :3].numpy())
    assert web.get("/api/model/tensor_img?name=transformer_blocks.0.img_mlp.out.weight").status_code == 200
    assert web.get("/api/model/tensor_top?name=transformer_blocks.0.attn.to_q.weight").status_code == 200
    assert web.get("/api/model/structure").json()["dit"]["heads"] == 2
    for url in ("/api/model/act_img", "/api/model/resid_seq", "/api/model/site_out?layer=0", "/api/resid_norm?layer=0",
                "/api/model/moe_routing"):
        r = web.get(url)
        assert r.status_code == 400 and "language models" in r.text, url
    assert web.get("/api/choices/layers").json()[-1]["value"] == BLOCKS - 1
    assert web.get("/api/diffusion/state").status_code == 404
    assert web.get("/api/modelfile/can_run").json() == {"kind": None, "missing": [], "parts": {}}


def test_resid_route(loaded):
    """One token's stream after every block, as the scene's matrix tiles read it."""
    import base64

    from fastapi.testclient import TestClient

    from intr_wrkbnch.server import app
    web = TestClient(app, raise_server_exceptions=False)
    make(steps=2)
    run = dit.current()
    h, w, T = *run.grid, len(run.emb)
    got = web.get("/api/dit/resid?step=1").json()
    assert (got["row"], got["col"]) == (h // 2, w // 2) and len(got["layers"]) == BLOCKS
    last = dit.features(1, [(BLOCKS - 1, "resid_post")])[(BLOCKS - 1, "resid_post")]
    e = got["layers"][-1]
    assert e["n"] == last.shape[1] and np.isclose(e["norm"], float(last[T + (h // 2) * w + w // 2].float().norm()), rtol=1e-2)
    assert len(np.frombuffer(base64.b64decode(e["b64"]), np.float16)) == e["n"] and e["p99"] > 0
    word = web.get("/api/dit/resid?step=1&word=1").json()              # the same replay, another token
    assert word["token"] == run.tokens[1] and np.isclose(word["layers"][-1]["norm"], float(last[1].float().norm()), rtol=1e-2)
    for bad in (f"row={h}&col=0", "row=0&col=-1", f"word={T}", "word=-1", "step=9"):
        assert web.get(f"/api/dit/resid?{bad}").status_code == 400, bad
    keep, dit.RESID_BYTES = dit.RESID_BYTES, 0                          # too big to keep: only the asked token
    try:
        dit._RESID.clear()
        small = web.get("/api/dit/resid?step=1&word=1").json()
        assert small["layers"][-1]["norm"] == word["layers"][-1]["norm"] and not dit._RESID
    finally:
        dit.RESID_BYTES = keep


def test_can_run_and_view_only(loaded):
    from fastapi.testclient import TestClient

    from intr_wrkbnch.server import app
    web = TestClient(app)
    SESSION.load(loaded["model"])                                       # view only
    got = web.get("/api/modelfile/can_run").json()
    assert got == {"kind": "dit", "missing": [], "parts": {"text_encoder": "enc.safetensors", "vae": "vae.safetensors"}}
    SESSION.load(str(loaded["root"] / "vae" / "vae.safetensors"))
    assert web.get("/api/modelfile/can_run").json()["kind"] == "image_vae"
    SESSION.load(loaded["model"], device="cpu", dtype="float32", run=True)
    assert SESSION.kind == "dit" and dit.LAST is None
