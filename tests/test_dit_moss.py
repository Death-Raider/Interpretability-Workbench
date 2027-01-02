"""MOSS-Image in the workbench (core/dit.py + dit_models.py): the loop against a plain loop over core/moss.py, token order,
the Stack, views and int8 weights. A tiny random model made on the spot, CPU only, no downloads (the tiny text encoder
is read with the Qwen3-VL tokenizer, which must be in the HF cache).
Run:  .venv\\Scripts\\python -m pytest tests/test_dit_moss.py -q
"""
import json
import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("diffusers")
pytest.importorskip("transformers.models.qwen3_5")

from safetensors.torch import save_file  # noqa: E402

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import dit, dit_models, moss, registry, stream  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.modelfile import ModelFile, HADAMARD4  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.core.structure import structure  # noqa: E402

CFG = moss.MossConfig(dim=64, ffn_dim=96, head_dim=16, layers=3, text_dim=64, latent=8, freq_dim=32)
PROMPT = "a red fox"
N = 256                     # picture tokens at 256 px
SKIP = (1,)                 # stands for block 22 of the real model


def _model():
    torch.manual_seed(0)
    m = moss.MossImageTransformer(CFG)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
    return m.eval().requires_grad_(False)


def _int8(sd: dict, names: list[str], group: int):
    """(tensors, metadata) with these matrices as int8 with one scale per row, rotated when group > 0."""
    out, conf = dict(sd), {}
    rot = torch.ones(1, 1)
    while rot.shape[0] < max(group, 1):
        rot = torch.kron(rot, HADAMARD4)
    for n in names:
        w = sd[n].float()
        if group:
            w = (w.reshape(-1, group) @ rot).reshape(w.shape)
        scale = w.abs().amax(1, keepdim=True) / 127
        out[n] = (w / scale).round().to(torch.int8)
        out[n[:-len("weight")] + "weight_scale"] = scale
        conf[n[:-len(".weight")]] = {"format": "int8_tensorwise", "convrot": bool(group), "convrot_groupsize": group}
    return out, {"_quantization_metadata": json.dumps({"layers": conf})}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """models/diffusion_models, text_encoders and vae, as an image app lays them out."""
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    try:
        AutoTokenizer.from_pretrained(dit.TOKENIZER, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{dit.TOKENIZER} tokenizer is not in the local HF cache ({type(e).__name__})")
    root = tmp_path_factory.mktemp("models")
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (root / sub).mkdir()
    ref = _model()
    sd = {k: (v if k == "rope.bands" else v.to(torch.bfloat16)).contiguous() for k, v in ref.state_dict().items()}
    path = root / "diffusion_models" / "moss.safetensors"
    save_file(sd, str(path))
    ref.load_state_dict({k: v.float() for k, v in sd.items()})         # the reference computes with what the file holds
    torch.manual_seed(1)
    enc = Qwen3_5TextModel(Qwen3_5TextConfig(
        hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], head_dim=32,
        num_attention_heads=2, num_key_value_heads=1, intermediate_size=96, vocab_size=151700, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, attn_implementation="sdpa",
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": .25,
                         "mrope_section": [11, 11, 10], "mrope_interleaved": True})).eval()
    save_file({**{"model.language_model." + k: v.contiguous() for k, v in enc.state_dict().items()},
               "model.visual.weight": torch.zeros(2, 2)}, str(root / "text_encoders" / "enc.safetensors"))
    torch.manual_seed(2)
    vae = AutoencoderKLFlux2(latent_channels=2, block_out_channels=(32, 32), layers_per_block=1,
                             down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2).eval()
    vae.bn.running_mean.normal_()
    vae.bn.running_var.uniform_(.5, 2)
    save_file({k: v.contiguous() for k, v in vae.state_dict().items()}, str(root / "vae" / "vae.safetensors"))
    old = dit_models.MOSS.tokenizer, moss.UNCOND_SKIP
    dit_models.MOSS.tokenizer, moss.UNCOND_SKIP = dit.TOKENIZER, SKIP
    yield {"root": root, "model": str(path), "sd": sd, "ref": ref, "encoder": enc, "vae": vae}
    dit_models.MOSS.tokenizer, moss.UNCOND_SKIP = old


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


def plain_loop(model, emb, neg, steps=4):
    x = torch.randn((1, CFG.latent, 16, 16), generator=torch.Generator().manual_seed(0)).flatten(2).transpose(1, 2)
    s = moss.sigmas(steps)
    with torch.no_grad():
        for a, b in zip(s[:-1], s[1:]):
            v = model(x, a, emb[None], (16, 16))
            u = model(x, a, neg[None], (16, 16), skip=moss.UNCOND_SKIP)
            x = x + (b - a) * (u + 3.0 * (v - u))
    return x[0].T.reshape(CFG.latent, 16, 16)


def raw(layer: int, which: str = "cond", step: int = 0) -> torch.Tensor:
    """What block `layer` really gets during a replayed call, in the model's own order [picture | text]."""
    seen = {}

    def watch():
        return [SESSION.layers[layer].register_forward_pre_hook(lambda m, a: seen.update(h=a[0][0].clone()))]

    dit._replay(step, which, None, watch=watch)
    return seen["h"]


def test_files_info_and_structure(loaded):
    parts = dit.find_parts(loaded["model"])
    assert parts["missing"] == [] and parts["text_encoder"].endswith("enc.safetensors") and parts["vae"].endswith("vae.safetensors")
    info = SESSION.info()
    assert (info["kind"], info["n_layers"], info["d_model"], info["n_heads"]) == ("dit", 3, 64, 4)
    assert (info["steps"], info["guidance"]) == (50, 3.0)
    s = structure()
    block = s["layers"][1]
    assert [m["name"] for m in block["modules"]] == ["norm1", "attn", "norm2", "mlp"] and block["adds_after"] == ["attn", "mlp"]
    assert [c["name"] for c in block["modules"][1]["children"]] == ["q_norm", "k_norm", "proj.qkv", "proj.o"]
    assert s["dit"]["heads"] == 4 and SESSION.real_name("model.layers.2.proj.o.weight") == "layers.2.proj.o.weight"
    widths = {"attn_heads": 64, "mlp_neurons": 96, "resid_post": 64, "mlp_out": 64}
    assert {k: SESSION.site_dim(k) for k in widths} == widths


def test_missing_parts(files, tmp_path, monkeypatch):
    monkeypatch.delenv("WB_MODEL_DIRS", raising=False)
    alone = tmp_path / "only" / "diffusion_models"
    alone.mkdir(parents=True)
    copy = alone / "m.safetensors"
    copy.write_bytes(open(files["model"], "rb").read())
    missing = dit.find_parts(copy)["missing"]
    assert len(missing) == 2 and "Qwen3.5" in missing[0] and "FLUX.2" in missing[1]
    with pytest.raises(ValueError, match="MOSS-Image.*no text encoder"):
        SESSION.load(str(copy), device="cpu", run=True)


def test_text_encoding(loaded):
    from transformers import AutoTokenizer
    emb, tokens = dit.encode([PROMPT])[0]
    ids = AutoTokenizer.from_pretrained(dit.TOKENIZER)(moss.template(PROMPT), return_tensors="pt")["input_ids"]
    with torch.no_grad():
        want = loaded["encoder"](input_ids=ids, use_cache=False).last_hidden_state[0]
    assert len(tokens) == ids.shape[1] and "".join(tokens) == moss.template(PROMPT)
    assert torch.allclose(emb, want, atol=1e-5)


def test_equal_to_a_plain_loop(loaded):
    run = make()
    assert run.guidance == 3.0 and run.xs.shape == (5, CFG.latent, 16, 16) and len(run.timesteps) == 4
    assert torch.allclose(run.xs[-1], plain_loop(loaded["ref"], run.emb, run.neg), atol=1e-5)
    assert torch.allclose(run.x0s[-1], run.xs[-1], atol=1e-5)


def _hooks():
    return [(len(m._forward_hooks), len(m._forward_pre_hooks)) for m in SESSION.model.modules()]


def test_stack_and_no_trace(loaded):
    plain, hooks = make(), _hooks()
    for site in ("resid_pre", "resid_post", "attn_out", "mlp_out", "attn_heads", "mlp_neurons"):
        STACK.add(Intervention("scale", 2, site, "all", {"factor": 1.0}))
        STACK.add(Intervention("scale", 0, site, "text", {"factor": 1.0}))
    assert torch.equal(make().xs, plain.xs)
    STACK.clear()
    STACK.add(Intervention("zero", 1, "mlp_out", "image", {}, steps=[2, 3]))
    edited = make(plain=True)
    assert torch.equal(edited.xs[:3], plain.xs[:3]) and not torch.equal(edited.xs[3], plain.xs[3])
    assert torch.equal(edited.plain, plain.xs[-1])
    STACK.clear()
    for part in ("block", "attn", "mlp"):
        STACK.add(Intervention("bypass", 2, STACK.BYPASS_SITE[part], "all", {"part": part}))
        assert not torch.equal(make().xs, plain.xs), part
        STACK.clear()
    assert torch.equal(make().xs, plain.xs)
    assert _hooks() == hooks


@pytest.mark.parametrize("site", ["resid_pre", "resid_post", "attn_out", "mlp_out", "attn_heads", "mlp_neurons"])
def test_every_site_edits_and_is_captured(loaded, site):
    plain = make(steps=2)
    STACK.add(Intervention("zero", 2, site, "image", {}))
    assert not torch.equal(make(steps=2).xs, plain.xs)
    got = dit.features(0, [(2, site)])[(2, site)]
    T = len(dit.LAST.emb)
    assert got.shape == (T + N, SESSION.site_dim(site)) and (got[T:] == 0).all() and got[:T].any()


def test_positions_and_features_order(loaded):
    dit.sample(PROMPT, "blurry, low quality picture", size=256, steps=2, keep=True)
    T, U = len(dit.LAST.emb), len(dit.LAST.neg)
    assert T != U

    def zeroed(positions, which):
        """Model-order rows of block 2's input that are zero after an edit there."""
        STACK.clear()
        STACK.add(Intervention("zero", 2, "resid_pre", positions, {}))
        got = dit._replay(0, which, None, capture=[(2, "resid_pre")])[(2, "resid_pre")][0][0]
        seen = {}
        dit._replay(0, which, None, watch=lambda: [SESSION.layers[2].register_forward_pre_hook(
            lambda m, a: seen.update(h=a[0][0]))])
        text = U if which == "uncond" else T
        rows = torch.nonzero((seen["h"] == 0).all(-1)).flatten().tolist()
        public = torch.nonzero((got == 0).all(-1)).flatten().tolist()
        assert sorted((p - text) % (text + N) for p in public) == rows        # public = [prompt | picture]
        return rows

    for which, text in (("cond", T), ("uncond", U)):
        picture, prompt = list(range(N)), list(range(N, N + text))
        assert zeroed("text", which) == prompt
        assert zeroed("image", which) == picture
        assert zeroed("all", which) == picture + prompt
    assert zeroed([1, T + 5, -1], "cond") == [5, N - 1, N + 1]             # prompt token 1, picture tokens 5 and the last
    assert zeroed([1, T + 5, -1], "uncond") == [5, N - 1]
    STACK.clear()
    with pytest.raises(ValueError, match="left out of the uncond"):
        dit.features(0, [(SKIP[0], "resid_post")], which="uncond")


def test_maps_and_words(loaded):
    run = make(steps=2)
    T = len(run.emb)
    added, text = dit.maps(1)
    assert added.shape == (3, 16, 16) and text.shape == (3, T)
    rms = (raw(1, step=1) - raw(0, step=1)).pow(2).mean(-1).sqrt()          # what block 0 adds, in model order
    assert torch.allclose(added[0].flatten(), rms[:N]) and torch.allclose(text[0], rms[N:])

    block, seen = SESSION.layers[2], {}

    def watch():
        return [block.register_forward_pre_hook(lambda m, a: seen.update(rope=a[1])),
                block.proj["qkv"].register_forward_hook(lambda m, a, o: seen.update(qkv=o)),
                block.proj["o"].register_forward_pre_hook(lambda m, a: seen.update(out=a[0]))]

    dit._replay(0, "cond", None, watch=watch)
    q, k, v = (x.unflatten(-1, (4, 16)) for x in seen["qkv"].chunk(3, -1))
    q, k = (moss._rotate(norm(x), seen["rope"])[0].transpose(0, 1) for x, norm in ((q, block.q_norm), (k, block.k_norm)))
    p = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(16), -1)
    assert torch.allclose((p @ v[0].transpose(0, 1)).transpose(0, 1).flatten(1), seen["out"][0], atol=1e-5)
    got = dit.attention(0, [2])
    assert got["maps"].shape == (T, 16, 16) and got["tokens"] == run.tokens
    assert torch.allclose(got["maps"].flatten(1).T, p[:, :N, N:].mean(0), atol=1e-6)
    assert dit.attention(0, [0, 2], tokens=[1, 2])["maps"].shape == (2, 16, 16)


def test_decode_and_tools(loaded):
    run = make(steps=2)
    vae = loaded["vae"]
    with torch.no_grad():
        z = moss.unpack(run.xs[-1].flatten(1).T[None], (16, 16), vae.bn.running_mean, vae.bn.running_var)
        want = vae.decode(z).sample[0]
    assert torch.allclose(dit.decode(run.xs[-1]), want, atol=1e-5)
    assert dit.frame(-1, "x")[:4] == b"\x89PNG"
    for name, inputs, steps in (("text_to_image", {"prompt": PROMPT}, 50), ("text_to_image", {"prompt": PROMPT, "steps": 2}, 2),
                                ("word_maps", {"words": "fox"}, None)):
        spec = registry.TOOLS[name]
        spec.check_kind()
        res = spec.fn(spec.Inputs(**inputs), registry.Ctx())
        json.dumps(res, allow_nan=False)
        if steps:
            assert (res["data"]["steps"], res["data"]["guidance"]) == (steps, 3.0)


# ---------------------------------------------------------------- int8
@pytest.mark.parametrize("group", [0, 16])
def test_int8_layers_equal_the_unpacked_weights(tmp_path, group):
    torch.manual_seed(0)
    tensors, meta = _int8({"a.weight": torch.randn(5, 64)}, ["a.weight"], group)
    save_file(tensors, str(tmp_path / "q.safetensors"), metadata=meta)
    mf = ModelFile(str(tmp_path / "q.safetensors"))
    lin = stream.read_linear(mf, "a.weight", (5, 64), "cpu", torch.float32)
    lin.bias = torch.nn.Parameter(torch.randn(5), requires_grad=False)
    want = mf.tensor("a.weight")
    assert lin.fmt == ("int8 rotated" if group else "int8") and torch.equal(lin.weight, want)
    x = torch.randn(2, 3, 64)
    assert torch.allclose(lin(x), F.linear(x, want, lin.bias), atol=1e-5)
    lin.bias = torch.nn.Parameter(lin.bias.to(torch.bfloat16), requires_grad=False)      # as in a loaded model
    got = lin(x.to(torch.bfloat16))
    assert got.dtype == torch.bfloat16 and torch.allclose(got.float(), F.linear(x, want, lin.bias.float()), rtol=2e-2, atol=5e-2)


def test_int8_model(files):
    """The main blocks as int8 in rotated groups, as in the released file."""
    names = [f"layers.{i}.proj.{n}.weight" for i in range(3) for n in ("qkv", "o", "ffn_up_gate", "ffn_down")]
    tensors, meta = _int8(files["sd"], names, 16)
    folder = files["root"] / "diffusion_models"
    save_file(tensors, str(folder / "moss_int8.safetensors"), metadata=meta)
    mf = ModelFile(str(folder / "moss_int8.safetensors"))
    ref = moss.MossImageTransformer(CFG).eval()
    ref.load_state_dict({k: mf.tensor(k) for k in files["sd"]})
    SESSION.load(mf.path, device="cpu", dtype="float32", run=True)
    try:
        run = make()
        assert SESSION.layers[0].proj["qkv"].fmt == "int8 rotated"
        assert torch.allclose(run.xs[-1], plain_loop(ref, run.emb, run.neg), atol=1e-4)
    finally:
        SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
