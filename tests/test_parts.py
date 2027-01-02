"""The text encoder and VAE of text-to-image models (docs/PLAN_2.0.md), on the tiny models of test_text_unet, test_dit and
test_dit_moss. CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_parts.py -q
"""
import base64
import inspect

import pytest
import torch

pytest.importorskip("diffusers")

import test_dit  # noqa: E402
import test_dit_moss  # noqa: E402
import test_text_unet as T  # noqa: E402
from intr_wrkbnch.core import db, dit, parts, persist  # noqa: E402
from intr_wrkbnch.core import diffusion as D  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    STACK.clear()
    yield
    STACK.clear()


def iv(part, layer, kind="scale", params=None, site=None, positions="all", **kw):
    site = site or ("resid_post" if part == "text" else "block_out")
    return Intervention(kind, layer, site, positions, {"factor": 3.0} if params is None else params, part=part, **kw)


def client():
    from fastapi.testclient import TestClient

    from intr_wrkbnch.server import app
    return TestClient(app)


# ---------------------------------------------------------------- text UNet
@pytest.fixture(scope="module")
def pipe_dir(tmp_path_factory):
    return T.save_pipeline(tmp_path_factory.mktemp("sd") / "tiny")


@pytest.fixture
def unet(pipe_dir):
    if SESSION.source != pipe_dir:
        SESSION.load(pipe_dir, device="cpu")
    D.reset()


def picture(**kw):
    run = T.samp(keep=True, **kw)
    return D.pictures(run.xs[-1], run.use_stack)


def test_unet_identity_edits_and_removal(unet):
    base = picture()
    for part, n in (("text", 2), ("vae", 15)):
        assert parts.n_layers(part) == n
        for site in parts.SITES[part]:
            STACK.add(iv(part, 1, params={"factor": 1.0}, site=site))
        torch.testing.assert_close(picture(), base, atol=0, rtol=0)
        STACK.clear()
    for edit in (iv("text", 0), iv("text", 1, site="attn_out", positions=[1]), iv("text", 0, "zero", {}, site="mlp_out"),
                 iv("vae", 3), iv("vae", 2, positions=[0, 1]), iv("vae", 2, "bypass", {"part": "layer"})):
        STACK.add(edit)
        assert not torch.equal(picture(), base), edit.describe()
        STACK.remove(edit.id)
        assert torch.equal(picture(), base), edit.describe()


def test_unet_text_bypass_negative_and_captures(unet):
    plain = T.samp()
    for skip in ("layer", "attn", "mlp"):
        run = T.samp(extra=[iv("text", 1, "bypass", {"part": skip})])
        assert not torch.equal(run.emb, plain.emb) and not torch.equal(run.neg, plain.neg), skip
    run = T.samp(extra=[iv("text", 1, "bypass", {"part": "layer"})])
    layer = parts._clip_layers()[1]
    old = layer.forward
    layer.forward = lambda hidden_states, *a, **k: hidden_states
    try:
        SESSION._pipe.cache.clear()
        hand = T.samp()
    finally:
        layer.forward = old
        SESSION._pipe.cache.clear()
    assert torch.equal(run.emb, hand.emb)
    assert float(run.text_added[1][1].abs().max()) == 0 and float(run.text_added[1][0].max()) > 0
    assert len(run.text_added[0]) == run.text_added[1].shape[1] and run.text_added[0][0] == "<|startoftext|>"
    run = T.samp(extra=[iv("text", 0, positions=[2])])          # token numbers: the prompt only
    assert torch.equal(run.neg, plain.neg) and torch.equal(run.emb[0, :2], plain.emb[0, :2])
    assert not torch.equal(run.emb[0, 2], plain.emb[0, 2])
    STACK.add(iv("text", 0))
    assert torch.equal(T.samp(use_stack=False).xs, plain.xs)


def test_unet_vae_scale_equals_a_hand_made_hook(unet):
    latent = T.samp().xs[-1]
    unit = parts.vae_units(SESSION._pipe.vae)[4]
    handle = unit.last.register_forward_hook(lambda m, a, out: out * 3.0)
    try:
        want = D.pictures(latent)
    finally:
        handle.remove()
    STACK.add(iv("vae", 4))
    assert torch.equal(D.pictures(latent), want)
    assert torch.equal(T.samp().xs[-1], latent)                  # the latents do not depend on the VAE


def test_clear_errors(unet):
    for bad, words in ((iv("text", 5), "layers 0..1"), (iv("vae", 0, site="attn_out"), "no site"),
                       (iv("text", 0, steps=[1]), "runs once"), (iv("vae", 0, "ablate_dir", {}), "does not work"),
                       (iv("text", 0, "add", {"vector": torch.zeros(3), "coef": 1.0}), "16 wide"),
                       (iv("vae", 5, "bypass", {"part": "layer"}), "changes the shape"),
                       (iv("unet", 0), "part must be")):
        with pytest.raises(ValueError, match=words):
            STACK.add(bad)
    assert not STACK.stack


def test_tools_save_and_routes(unet):
    T.ok("stack_add", part="text", layers="1", kind="scale", factor=2.0, positions="1")
    T.ok("stack_add", part="vae", layers="3", kind="add", coef="2", direction="random")
    T.ok("stack_bypass", part="text", layers="0", skip="mlp")
    T.ok("stack_bypass", layers="0", part="attn")               # the form before 2.0: the model itself
    assert [(i.part, i.site) for i in STACK.stack] == [("text", "resid_post"), ("vae", "block_out"), ("text", "mlp_out"),
                                                       ("", "attn_out")]
    back = persist.unpack_item(persist.pack_item(STACK.stack[1]), {})
    assert back.part == "vae" and back.describe()["part"] == "vae"
    assert "part" not in persist.pack_item(STACK.stack[3])
    STACK.clear()

    web = client()
    got = web.get("/api/parts").json()
    assert got["text"]["n"] == 2 and got["vae"]["n"] == 15 and got["text"]["width"] == 16 and got["vae"]["width"] == 4
    assert got["vae"]["layers"][0]["h"] == 8 and got["vae"]["layers"][-1]["h"] == 64
    assert web.get("/api/parts/text").status_code == 404        # no picture yet
    T.samp(keep=True)
    D.state()
    t = web.get("/api/parts/text").json()
    assert len(t["layers"]) == 2 and len(t["layers"][0]) == len(t["tokens"]) and t["lo"] <= t["hi"]
    v = web.get("/api/parts/vae").json()["units"]
    assert len(v) == 15 and len(base64.b64decode(v[-1]["data"])) == v[-1]["h"] * v[-1]["w"] == 64 * 64
    before = web.get("/api/diffusion/frame?step=6").content
    version = D.state()["version"]
    STACK.add(iv("vae", 14, params={"factor": 0.2}))
    state = D.state()
    assert not state["stale"] and state["plain"] and state["version"] > version
    assert web.get("/api/diffusion/frame?step=6").content != before
    assert web.get("/api/diffusion/frame?which=plain").content == before
    assert web.get("/api/parts/vae?which=plain").json()["units"] == v
    assert web.get("/api/parts/vae").json()["units"][-1] != v[-1]
    STACK.add(iv("text", 0))
    assert D.state()["stale"]
    assert web.get("/api/parts/text?which=plain").json()["tokens"] == t["tokens"]
    for part, layer in (("text", 0), ("vae", 0)):
        m = got[part]["layers"][layer]["modules"][0]
        name = f"part:{part}:{layer}:{m['name']}.weight"
        w = web.get("/api/model/tensor", params={"name": name}).json()
        assert w["shape"] == m["shape"] and w["stats"]["norm"] > 0
        for view in ("tensor_img", "tensor_top"):
            assert web.get(f"/api/model/{view}", params={"name": name}).status_code == 200
    with pytest.raises(ValueError, match="no weight"):
        parts.weight("text", 0, "nothing")


def test_denoise_with_only_vae_edits(unet):
    STACK.add(iv("vae", 14, params={"factor": 0.2}))
    res = T.ok("denoise", steps=2)
    assert res["data"]["rms_difference"] > 0 and torch.equal(D.LAST.plain, D.LAST.xs[-1])


# ---------------------------------------------------------------- Qwen-like and MOSS-like transformers
def _files(module, tmp_path_factory):
    made = inspect.unwrap(module.files)(tmp_path_factory)
    if inspect.isgenerator(made):
        yield next(made)
        next(made, None)
    else:
        yield made


@pytest.fixture(scope="module")
def qwen_files(tmp_path_factory):
    yield from _files(test_dit, tmp_path_factory)


@pytest.fixture(scope="module")
def moss_files(tmp_path_factory):
    yield from _files(test_dit_moss, tmp_path_factory)


@pytest.fixture(params=["qwen", "moss"])
def transformer(request):
    files = request.getfixturevalue(f"{request.param}_files")
    if SESSION.source != files["model"]:
        SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    yield files


def make(**kw):
    run = dit.sample("a red fox", **{"size": 256, "steps": 2, "guidance": 3.0, "seed": 0, "keep": True, **kw})
    return run, dit.decode(run.xs[-1], run.use_stack)


def test_transformer_parts(transformer):
    (plain, base), cached = make(), len(list((db.DATA / "text_cache").glob("*.pt")))
    info = parts.structure()
    n_text, n_vae = info["text"]["n"], info["vae"]["n"]
    assert n_text == transformer["encoder"].config.num_hidden_layers and n_vae == parts.n_layers("vae")
    for part in ("text", "vae"):
        for site in parts.SITES[part]:
            STACK.add(iv(part, 0, params={"factor": 1.0}, site=site))
    run, same = make()
    assert torch.equal(run.emb, plain.emb) and torch.equal(same, base)
    assert run.text_added[1].shape == (n_text, len(run.tokens)) and float(run.text_added[1].max()) > 0
    STACK.clear()
    for edit in (iv("text", 0), iv("text", n_text - 1, "zero", {}, positions=[-1]), iv("text", 1, "bypass", {"part": "attn"}),
                 iv("vae", 1)):
        STACK.add(edit)
        changed, shown = make(plain=True)
        assert not torch.equal(shown, base), edit.describe()
        assert torch.equal(changed.plain, plain.xs[-1])
        assert (edit.part == "vae") == torch.equal(changed.xs, plain.xs)
        STACK.remove(edit.id)
        again, back = make()
        assert torch.equal(again.emb, plain.emb) and torch.equal(back, base), edit.describe()
    assert len(list((db.DATA / "text_cache").glob("*.pt"))) == cached        # edited results stay in memory

    # the last layer's bypass: the same as a pass without it
    run = make(extra=[iv("text", n_text - 1, "bypass", {"part": "layer"})])[0]
    cls = _layer_class()
    old, seen = cls.forward, []

    def skip(self, hidden_states, *a, **k):
        seen.append(self)
        attn = getattr(self, "self_attn", None) or self.linear_attn
        return hidden_states if attn.layer_idx == n_text - 1 else old(self, hidden_states, *a, **k)
    cls.forward = skip
    try:
        dit._TEXT.clear()
        for f in (db.DATA / "text_cache").glob("*.pt"):
            f.unlink()
        hand = make()[0]
    finally:
        cls.forward = old
    assert seen and torch.equal(run.emb, hand.emb) and torch.equal(run.neg, hand.neg)

    # a prompt from the disk cache keeps what each layer did; a file from before that is encoded once more
    for f in (db.DATA / "text_cache").glob("*.pt"):
        f.unlink()
    dit._TEXT.clear()
    dit._ADDED.clear()
    make()
    first, state = parts.text_added()["layers"], parts.text_resid()["layers"][-1]["norm"]
    for old_file in (False, True):
        if old_file:
            for f in (db.DATA / "text_cache").glob("*.pt"):
                d = torch.load(f, weights_only=True)
                torch.save({"emb": d["emb"], "tokens": d["tokens"]}, f)
        dit._TEXT.clear()
        dit._ADDED.clear()
        make()
        assert parts.text_added()["layers"] == first
        assert parts.text_resid()["layers"][-1]["norm"] == pytest.approx(state, rel=1e-3)
    assert len(parts.vae_maps()["units"]) == n_vae
    for part in ("text", "vae"):
        m = info[part]["layers"][0]["modules"][0]
        assert list(parts.weight(part, 0, m["name"]).shape) == m["shape"]


def _layer_class():
    if "Qwen-Image" in dit.family().name:
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
        return Qwen3DecoderLayer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
    return Qwen3_5DecoderLayer


def test_half_precision_shapes_come_from_an_empty_twin(unet):
    from intr_wrkbnch.core import image_vae
    vae = SESSION._pipe.vae.float()

    def shapes():
        return [dict(u.meta, a=u.base_in, b=u.base) for u in image_vae.build_units(vae)]
    full = shapes()
    vae.half()
    half = shapes()
    vae.float()
    assert half == full
