"""VAE on activations (docs/PLAN_1.3.md): the object, the PCA / rank-r baselines, the replacement hook and the tools.
Tiny random models only; the text and vision ones borrow the cached Qwen/Qwen3-0.6B tokenizer.
Run:  .venv\\Scripts\\python -m pytest tests/test_vae.py -q
"""
import json

import pytest
import torch

from conftest import TOK
from intr_wrkbnch import tools  # noqa: F401  registers every tool
from intr_wrkbnch.core import db, persist, registry
from intr_wrkbnch.core import vae as V
from intr_wrkbnch.core.hooks import STACK, Intervention
from intr_wrkbnch.core.sae import load_artifact
from intr_wrkbnch.core.session import SESSION

SITES = ("resid_pre", "attn_out", "mlp_in", "mlp_out", "resid_post")
PROMPT = "The capital of France is a city on a river"
D, NL = 32, 3


def run(tool, **inputs):
    """Run a tool the way the server does, but in this thread."""
    spec = registry.TOOLS[tool]
    ctx = registry.Ctx()
    try:
        res = spec.fn(spec.Inputs(**inputs), ctx) or {}
    finally:
        for done in ctx.cleanup:
            done()
    json.dumps(res, allow_nan=False)
    return res


def identity(d, layer, site, out_layer=None, out_site=None, lim=None):
    v = V.VAE({"d_in": d, "d_out": d, "d_lat": d, "layer": layer, "in_site": site, "out_site": out_site or site,
               "out_layer": layer if out_layer is None else out_layer, "outlier_norm": lim})
    with torch.no_grad():
        for p in v.parameters():
            p.zero_()
        v.mu.weight.copy_(torch.eye(d))
        v.dec.weight.copy_(torch.eye(d))
    return v.eval().requires_grad_(False)


def item(v):
    return Intervention("vae_replace", v.cfg["out_layer"], v.cfg["out_site"], "all", {"tc": v})


@torch.no_grad()
def logits(enc, extra=(), **kw):
    with STACK.run(extra=list(extra), **kw) as cap:
        out = SESSION.model(**enc).logits.float()
    return (out, cap) if "capture" in kw else out


# ---------------------------------------------------------------- maths
def _data(n=600, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g) * torch.linspace(3, .3, d) @ torch.randn(d, d, generator=g) * .4 + 1


def test_linear_vae_and_pca():
    x = _data()
    vae, hist, met = V.train_vae(x, x, 8, hidden=0, beta=0.0, free_bits=0.0, steps=1500, lr=1e-2, batch=128)
    assert met["val_explained_variance"] > 0.995 and met["n_val"] == 120 and hist["step"][-1] == 1500
    pca = V.linear_baseline(x, x, 3)
    assert pca.cfg["baseline"] == "pca"
    ti = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[120:]       # the rows the training uses
    xt = x[ti].double()
    mean = xt.mean(0)
    Vh = torch.linalg.svd(xt - mean, full_matrices=False)[2][:3]
    want = ((x.double() - mean) @ Vh.T @ Vh + mean).float()
    assert torch.allclose(pca(x)[0], want, atol=1e-4)
    assert torch.allclose(V.linear_baseline(x, x, 12)(x)[0], x, atol=1e-4)             # more units than dimensions


def test_rank_r_map():
    x = _data()
    y = x @ torch.randn(8, 5, generator=torch.Generator().manual_seed(1)) + _data(d=5, seed=2) * .5
    m = V.linear_baseline(x, y, 2)
    ti = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[120:]
    xt, yt = x[ti].double(), y[ti].double()
    mx, my = xt.mean(0), yt.mean(0)
    B = torch.linalg.lstsq(xt - mx, yt - my).solution                                   # full-rank least squares ...
    Vh = torch.linalg.svd((xt - mx) @ B, full_matrices=False)[2][:2]                    # ... cut to the 2 strongest outputs
    want = ((x.double() - mx) @ B @ Vh.T @ Vh + my).float()
    assert torch.allclose(m(x)[0], want, atol=1e-3)


def test_seed_save_load_and_collapse(tmp_path):
    x, y = _data(), _data(d=6, seed=3)
    kw = dict(d_lat=4, hidden=16, steps=60, batch=64)
    a, b = V.train_vae(x, y, seed=5, **kw)[0], V.train_vae(x, y, seed=5, **kw)[0]
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    assert not torch.equal(a.mu.weight, V.train_vae(x, y, seed=6, **kw)[0].mu.weight)
    a.save(tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {"cfg.json", "vae_weights.safetensors"}
    c = V.VAE.load(tmp_path)
    assert torch.equal(c(x)[0], a(x)[0]) and c.cfg == a.cfg and c.cfg["kind"] == "vae"
    mu, logvar = a.encode_dist(x)
    assert torch.equal(a.encode(x), mu) and logvar.shape == mu.shape and a.decode(mu, x).shape == y.shape
    met = V.train_vae(x, x, 4, hidden=16, beta=1000.0, warmup=0.0, free_bits=0.0, steps=300, lr=1e-2, batch=128)[2]
    assert met["active_units"] == 0 and met["kl_nats"] < 0.05


# ---------------------------------------------------------------- replacement in text models
@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    from transformers import AutoTokenizer, Gemma2Config, LlamaConfig, OPTConfig, AutoModelForCausalLM
    try:
        tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{TOK} tokenizer is not in the local HF cache ({type(e).__name__})")
    base = dict(vocab_size=len(tok), hidden_size=D, intermediate_size=64, num_hidden_layers=NL, num_attention_heads=4,
                num_key_value_heads=2, initializer_range=0.15, tie_word_embeddings=False)
    cfgs = {"llama": LlamaConfig(**base), "gemma2": Gemma2Config(**base, head_dim=8),
            "opt": OPTConfig(vocab_size=len(tok), hidden_size=D, ffn_dim=64, num_hidden_layers=NL, num_attention_heads=4,
                             word_embed_proj_dim=D, init_std=0.15)}
    out = {}
    for name, c in cfgs.items():
        torch.manual_seed(0)
        out[name] = str(tmp_path_factory.mktemp(name))
        AutoModelForCausalLM.from_config(c).save_pretrained(out[name])
        tok.save_pretrained(out[name])
    return out


def hooks():
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in SESSION.model.modules())


def load(path, dtype="float32"):
    STACK.clear()
    SESSION.load(path, device="cpu", dtype=dtype)


@pytest.mark.parametrize("family,dtype", [("llama", "float32"), ("llama", "bfloat16"), ("gemma2", "float32"), ("opt", "float32")])
def test_identity_changes_nothing(dirs, family, dtype):
    load(dirs[family], dtype)
    enc = SESSION.encode(PROMPT)
    plain = logits(enc)
    for site in SITES:
        assert torch.equal(logits(enc, [item(identity(D, 1, site))]), plain), site
    assert torch.equal(logits(enc, [item(identity(D, 0, "resid_post", 1, "resid_pre"))]), plain)    # the same vectors
    for pair in (("mlp_in", 1, "mlp_out"), ("resid_pre", 2, "resid_post")):                           # in -> out does reach
        assert not torch.equal(logits(enc, [item(identity(D, 1, pair[0], pair[1], pair[2]))]), plain)
    gen = SESSION.model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=0)
    with STACK.run(extra=[item(identity(D, 1, "resid_post"))]):
        assert torch.equal(SESSION.model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=0), gen)


def test_sinks_are_left_alone(dirs):
    load(dirs["llama"])
    enc = SESSION.encode(PROMPT)
    key = (1, "resid_post")
    h = logits(enc, capture=[key])[1][key][0][0]
    lim = float(h[1:].norm(dim=-1).median())
    v = V.zero_map(D, D)
    v.cfg.update(layer=1, in_site="resid_post", out_layer=1, out_site="resid_post", outlier_norm=lim)
    out = logits(enc, [item(v)], capture=[key])[1][key][0][0]
    big = h.norm(dim=-1) > lim
    big[0] = True
    assert big.any() and not big.all()
    assert torch.equal(out[big], h[big]) and not out[~big].any()
    # with the edit before it in the Stack, the VAE reads the edited value
    STACK.add(Intervention("scale", 1, "resid_post", "all", {"factor": 0.0}))
    STACK.add(item(identity(D, 1, "resid_post")))
    assert not logits(enc, capture=[key])[1][key][0].any()
    STACK.clear()


def test_tools_on_a_text_model(dirs):
    load(dirs["llama"])
    words = "river city market stone garden winter music letter bridge forest".split()
    run("dataset_paste", name="vae_corpus", kind="corpus",
        text="\n".join(f"the {a} and the {b} near the old {c} number {i}" for i, (a, b, c) in
                       enumerate(zip(words * 9, words[3:] * 12, words[7:] * 25))))
    kw = dict(layer=1, dataset="vae_corpus", n_texts=40, max_tokens=2000, hidden=24, steps=60, batch=64)
    enc = SESSION.encode(PROMPT)
    plain = logits(enc)
    before = hooks()
    est = run("train_vae", **kw)
    assert est["data"]["estimate"] and not est.get("artifacts")

    res = run("train_vae", confirm=True, d_lat=6, **kw)
    d, aid = res["data"], res["artifacts"][0]
    assert d["kl_zero"] > d["kl_replace"] > 0 and d["kl_pca"] > 0 and 0 < d["left_alone"] < .5
    assert d["pca_explained_variance"] > d["zero_explained_variance"] and d["verdict"] in ("vae", "pca", "mixed")
    assert res["table"]["columns"] == ["metric", "VAE", "PCA (6)", "zeroed"]
    a = db.get_artifact(aid, "vae")
    assert a["meta"]["heldout_explained_variance"] == d["heldout_explained_variance"] and a["meta"]["d_lat"] == 6
    assert not STACK.stack and hooks() == before
    with pytest.raises(ValueError, match="is a vae"):
        load_artifact(aid, "cpu")
    assert load_artifact(aid, "cpu", types=("vae",)).cfg["kind"] == "vae"
    with pytest.raises(ValueError, match="is a vae"):                               # also once it is cached
        load_artifact(aid, "cpu")

    same = run("train_vae", confirm=True, d_lat=4, in_site="mlp_in", out_site="mlp_out", **kw)["data"]
    assert same["kl_zero"] > 0

    # Stack: add, save, restore, empty
    run("stack_vae", vae=aid)
    edited = logits(enc)
    assert not torch.equal(edited, plain)
    packed = persist.unpack_item(persist._plain(persist.pack_item(STACK.stack[0])), {})
    STACK.clear()
    assert torch.equal(logits(enc), plain)
    assert torch.equal(logits(enc, [packed]), edited)
    run("stack_vae", vae=aid)
    sid = run("stack_save", name="with vae", safety_eval=False)["artifacts"][0]
    STACK.clear()
    run("stack_load", stack=sid)
    assert torch.equal(logits(enc), edited)

    # a saved VAE comes back from its download with no model loaded
    import shutil
    folder = db.get_artifact(aid)["path"]
    z = shutil.make_archive(str(db.DATA / "uploads" / "one_vae"), "zip", root_dir=folder)
    want = load_artifact(aid, "cpu", types=("vae",))
    SESSION.unload()
    got = run("load_vae", file="one_vae.zip", name="copy")
    assert got["data"]["heldout_explained_variance"] == d["heldout_explained_variance"] and got["data"]["d_lat"] == 6
    x = torch.randn(3, D)
    copy = got["artifacts"][0]
    assert torch.equal(load_artifact(copy, "cpu", types=("vae",))(x)[0], want(x)[0])
    assert run("load_vae", path=folder)["artifacts"] and z.endswith(".zip")
    load(dirs["gemma2"])
    assert "was trained on" in run("stack_vae", vae=copy)["text"]       # another model of the same shape: allowed, but said
    load(dirs["llama"])
    assert "was trained on" not in run("stack_vae", vae=copy)["text"]
    assert torch.equal(logits(enc), edited)
    STACK.clear()
    run("stack_vae", vae=aid)

    # trajectories, with and without the Stack
    tr = run("vae_trajectory", vae=aid, prompts="the river city\nthe stone garden", new_tokens=4)["data"]
    assert [p["stack"] for p in tr["paths"]] == [False, False, True, True] and tr["split"][0] is None and len(tr["colors"]) == 4
    p = tr["paths"][0]
    assert p["n_prompt"] == 2 and len(p["tokens"]) == len(p["latent"]) == len(p["raw"]) == len(p["dist_raw"]) >= 3
    assert not any(p["dist_latent"]) and len(p["latent"][0]) == 3 and tr["floor"] > 0
    STACK.clear()
    one = run("vae_trajectory", vae=aid, prompts="the river city", new_tokens=0)["data"]
    assert len(one["paths"][0]["tokens"]) == 2 and one["rank_correlation"] is None

    sw = run("vae_size_sweep", confirm=True, sizes="2,8", keep=8, **kw)
    assert sw["data"]["sizes"] == [2, 8] and len(sw["data"]["kl_vae"]) == len(sw["data"]["ev_pca"]) == 2
    assert sw["data"]["ev_pca"][1] > sw["data"]["ev_pca"][0] and db.get_artifact(sw["artifacts"][0], "vae")["meta"]["d_lat"] == 8
    assert not run("vae_size_sweep", confirm=True, sizes="2", **kw)["artifacts"]
    with pytest.raises(ValueError, match="not one of the sizes"):
        run("vae_size_sweep", sizes="2,4", keep=3, **kw)
    assert torch.equal(logits(enc), plain)


def test_load_vae_refuses_other_things(tmp_path):
    def refused(match, **kw):
        with pytest.raises(ValueError, match=match):
            run("load_vae", **(kw or {"path": str(tmp_path)}))
    refused("either a path or", path="", file="")
    refused("not a folder or a zip", path=str(tmp_path / "nothing"))
    refused("cfg.json is missing")
    (tmp_path / "cfg.json").write_text('{"d_in": 4}')
    (tmp_path / "sae_weights.safetensors").write_bytes(b"x")
    refused("vae_weights.safetensors is missing")                       # an SAE folder
    v = V.zero_map(4, 4)
    v.save(tmp_path)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    for bad, match in (({"d_in": 10 ** 9}, "names and sizes"), ({"d_lat": "1"}, "d_lat"), ({"kind": "sae"}, "kind")):
        (tmp_path / "cfg.json").write_text(json.dumps({**cfg, **bad}))
        refused(match)


def test_vae_endpoints_and_zip_one_folder_down(tmp_path, dirs):
    """A VAE that does not state its point: it loads, can be drawn without a model, and cannot be run."""
    import base64
    import zipfile

    import numpy as np
    from fastapi.testclient import TestClient

    from intr_wrkbnch.server import app
    client = TestClient(app, raise_server_exceptions=False)
    SESSION.unload()
    for hidden in (0, 6):
        v = V.train_vae(_data(), _data(), 3, hidden=hidden, steps=20, batch=32)[0]
        v.save(tmp_path / str(hidden))
        with zipfile.ZipFile(tmp_path / f"{hidden}.zip", "w") as z:
            for f in (tmp_path / str(hidden)).iterdir():
                z.write(f, f"inner/{f.name}")
            z.writestr("../outside.txt", "never written")
        aid = run("load_vae", path=str(tmp_path / f"{hidden}.zip"))["artifacts"][0]
        assert torch.equal(load_artifact(aid, "cpu", types=("vae",))(_data())[0], v(_data())[0])
        r = client.get(f"/api/artifacts/{aid}/vae").json()
        assert [p["key"] for p in r["parts"]] == (["in", "enc", "latent", "dec", "out"] if hidden else ["in", "latent", "out"])
        assert [w["from"] for w in r["weights"] if w["name"] in ("mu.weight", "logvar.weight")] == ["enc" if hidden else "in"] * 2
        assert r["facts"]["d_lat"] == 3 and len(r["weights"]) == (5 if hidden else 3)
        for w in r["weights"] + [{"name": "b_in", "shape": [8]}]:
            t = client.get(f"/api/artifacts/{aid}/vae/tensor", params={"name": w["name"], "max": 4}).json()
            assert t["shape"] == w["shape"] and t["rows"] <= 4 and t["cols"] <= 4 and sum(t["hist"]["counts"]) == np.prod(w["shape"])
            assert len(base64.b64decode(t["data"])) == 2 * t["rows"] * t["cols"] and t["vmax"] >= abs(t["mean"])
        full = client.get(f"/api/artifacts/{aid}/vae/tensor", params={"name": "mu.weight"}).json()
        assert np.allclose(np.frombuffer(base64.b64decode(full["data"]), np.float16), v.mu.weight.numpy().ravel(), atol=1e-2)
        assert client.get(f"/api/artifacts/{aid}/vae/tensor", params={"name": "nope"}).status_code == 404
    assert client.get("/api/artifacts/999999/vae").status_code == 404
    other = db.add_artifact("x", "sae", None, {}, "")
    assert client.get(f"/api/artifacts/{other}/vae").status_code == 400
    db.q("DELETE FROM artifacts WHERE id=?", (other,))
    load(dirs["llama"])
    with pytest.raises(ValueError, match="which layer and site"):
        run("stack_vae", vae=aid)


def test_cancel_leaves_nothing(dirs):
    load(dirs["llama"])
    logits(SESSION.encode(PROMPT))
    before = hooks()
    job = registry.Job(id="t", tool="train_vae")
    ctx = registry.Ctx(job)
    ctx.log = lambda m: setattr(job, "cancel", True)
    spec = registry.TOOLS["train_vae"]
    with pytest.raises(registry.Cancelled):
        spec.fn(spec.Inputs(layer=1, dataset="vae_corpus", n_texts=40, steps=40, batch=32, hidden=8, confirm=True), ctx)
    assert not STACK.stack and hooks() == before


# ---------------------------------------------------------------- vision blocks and UNet units
def test_vision(tiny_llava_dir, test_image, tmp_path):
    from PIL import Image
    load(str(tiny_llava_dir))
    SESSION.set_image(Image.open(test_image).convert("RGB"), name="circle.png")
    enc = SESSION.encode("<image> what is this")
    plain = logits(enc)
    for site in SITES:
        assert torch.equal(logits(enc, [item(identity(64, 0, "vis_" + site))]), plain), site
    files = []
    for i in range(6):
        files.append(str(tmp_path / f"{i}.png"))
        Image.effect_mandelbrot((56, 56), (-2 + i * .2, -1.5, 1, 1.5), 20 + i).convert("RGB").save(files[-1])
    run("dataset_images", files=",".join(files), name="vae_pics")
    res = run("train_vae", confirm=True, layer=0, in_site="vis_resid_post", dataset="vae_pics", d_lat=4, hidden=16, steps=40, batch=32)
    d = res["data"]
    assert d["rel_err_replace"] > 0 and d["rel_err_zero"] > 0 and db.get_artifact(d["artifact"])["meta"]["modality"] == "vision"
    with pytest.raises(ValueError, match="not available yet"):
        run("vae_trajectory", vae=d["artifact"])


def test_unet(tmp_path):
    pytest.importorskip("diffusers")
    from diffusers import DDPMScheduler, UNet2DModel

    from intr_wrkbnch.core import diffusion as DF
    torch.manual_seed(0)
    UNet2DModel(sample_size=16, in_channels=3, out_channels=3, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8,
                down_block_types=("DownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "UpBlock2D")).save_pretrained(tmp_path)
    DDPMScheduler().save_pretrained(tmp_path)
    load(str(tmp_path))
    kw = dict(seed=1, steps=3)
    base = DF.sample(**kw).xs[-1]
    units = SESSION.unet_units()
    d = units[0]["ch_out"]
    assert torch.equal(DF.sample(extra=[item(identity(d, 0, "block_out"))], **kw).xs[-1], base)
    twin = next((i for i, u in enumerate(units[1:], 1) if u["hw"] == units[0]["hw"]), None)
    assert twin is not None
    zero = V.zero_map(d, units[twin]["ch_out"])
    zero.cfg.update(layer=0, in_site="block_out", out_layer=twin, out_site="block_out")
    assert not torch.equal(DF.sample(extra=[item(zero)], **kw).xs[-1], base)             # in -> out across channel counts applies
    res = run("train_vae", confirm=True, layer=0, n_texts=4, max_tokens=2000, d_lat=4, hidden=16, steps=40, batch=64)
    d = res["data"]
    assert d["rel_err_replace"] > 0 and d["rel_err_zero"] > d["rel_err_pca"] and d["left_alone"] == 0
    assert run("train_vae", layer=0, n_texts=4, max_tokens=2000)["data"]["estimate"]
    run("stack_vae", vae=d["artifact"])
    assert not torch.equal(DF.sample(**kw).xs[-1], base)
    STACK.clear()
    assert torch.equal(DF.sample(**kw).xs[-1], base)
    with pytest.raises(ValueError, match="block_out"):
        run("train_vae", layer=0, in_site="mlp_out")
    with pytest.raises(ValueError, match="different sizes"):
        run("train_vae", layer=0, out_layer=next(i for i, u in enumerate(units) if u["hw"] != units[0]["hw"]))
    SESSION.unload()
