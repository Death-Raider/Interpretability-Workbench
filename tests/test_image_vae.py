"""Image VAEs: units, loading (folder and single file), the Stack, tools and server routes. Tiny random models, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_image_vae.py -q
"""
import base64
import json
import re
import time

import pytest
import torch

pytest.importorskip("diffusers")

from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import image_vae as V  # noqa: E402
from intr_wrkbnch.core import persist, registry  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.core.structure import structure  # noqa: E402

CLASSES = {"kl": "AutoencoderKL", "flux2": "AutoencoderKLFlux2", "qwen": "AutoencoderKLQwenImage21"}
SIZE = 32


def _make(kind: str) -> torch.nn.Module:
    import diffusers
    small = dict(block_out_channels=(32, 64), layers_per_block=1, latent_channels=4, norm_num_groups=32, sample_size=SIZE,
                 down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2)
    cfg = {"kl": small, "flux2": dict(small, decoder_block_out_channels=(32, 32)),
           "qwen": dict(base_dim=8, decoder_base_dim=12, z_dim=4, dim_mult=[1, 2, 2], num_res_blocks=1,
                        temperal_downsample=[False, True], latents_mean=[0.0] * 4, latents_std=[1.0] * 4,
                        scale_factor_spatial=4)}[kind]
    torch.manual_seed(0)
    return getattr(diffusers, CLASSES[kind])(**cfg).eval()


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    out = {}
    for kind in CLASSES:
        out[kind] = str(tmp_path_factory.mktemp(kind))
        _make(kind).save_pretrained(out[kind])
    return out


@pytest.fixture(scope="module")
def picture_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("pic") / "noise.png"
    torch.manual_seed(1)
    Image.fromarray(torch.randint(0, 256, (150, 200, 3), dtype=torch.uint8).numpy()).save(path)
    return str(path)


@pytest.fixture(autouse=True)
def clean():
    STACK.clear()
    yield
    STACK.clear()


def load(dirs, kind):
    if SESSION.source != dirs[kind]:
        SESSION.load(dirs[kind], device="cpu", dtype="float32")
    return SESSION.model


def pic():
    return torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(2)) * 2 - 1


def run(tool, **inputs):
    spec = registry.TOOLS[tool]
    spec.check_kind()
    res = spec.fn(spec.Inputs(**inputs), registry.Ctx()) or {}
    json.dumps(res, allow_nan=False)
    return res


# ---------------------------------------------------------------- the model itself
@pytest.mark.parametrize("kind", CLASSES)
def test_units_and_same_picture_as_diffusers(dirs, kind):
    load(dirs, kind)
    info = SESSION.info()
    assert SESSION.kind == "image_vae" and SESSION.has_units and info["kind"] == "image_vae" and info["class"] == CLASSES[kind]
    units = SESSION.unet_units()
    labels = [u["label"] for u in units]
    assert labels[0] == "E.in" and labels[-1] == "D.out" and info["n_layers"] == len(units)
    for label in ("E0.0", "E0 down", "E.mid0", "E.mid1", "E.out", "D.in", "D.mid0", "D0.0", "D0 up"):
        assert label in labels
    assert [u["stage"] for u in units] == ["enc"] * (V.latent_after() + 1) + ["dec"] * (len(units) - V.latent_after() - 1)
    assert labels[V.latent_after()] == "E.out" and info["latent_channels"] == 4

    x = pic()
    plain = type(SESSION.model).from_pretrained(dirs[kind]).eval()
    xi = torch.cat([x, torch.ones_like(x[:, :1])], 1)[:, :, None] if kind == "qwen" else x
    with torch.no_grad():
        ref = plain.decode(plain.encode(xi).latent_dist.mode()).sample
    ref = ref[:, :3, 0] if kind == "qwen" else ref
    r = V.run(x, "x")
    assert torch.equal(r.plain, ref) and torch.equal(r.edited, ref)

    for i, u in enumerate(units):
        for site in u["sites"]:
            STACK.add(Intervention("scale", i, site, "all", {"factor": 1.0}))
    same = V.run(x, "x")
    assert torch.equal(same.edited, ref) and torch.equal(same.mean, r.mean)


@pytest.mark.parametrize("kind", CLASSES)
def test_every_site_and_zero_edits(dirs, kind):
    load(dirs, kind)
    base = V.run(pic(), "x")
    units = SESSION.unet_units()
    got = V.features([(i, s) for i, u in enumerate(units) for s in u["sites"]])
    for (i, s), h in got.items():
        u = units[i]
        side = u["res_in"] if s == "block_in" else u["res"]
        assert tuple(h.shape) == (SESSION.site_dim(s, i), side, side), (u["label"], s)
    for label in ("E0.0", "D0.0"):
        STACK.clear()
        layer = next(i for i, u in enumerate(units) if u["label"] == label)
        run("stack_add", kind="zero", layers=str(layer), site="block_out")
        r = V.run(base.x, "x")
        assert not torch.equal(r.edited, base.edited) and torch.equal(r.plain, base.plain), label
        assert torch.equal(r.mean, base.mean) == label.startswith("D")
        assert V.features([(layer, "block_out")])[(layer, "block_out")].abs().max() == 0
    mid = next(i for i, u in enumerate(units) if u["label"] == "D.mid0")
    for part in ("block", "attn"):
        STACK.clear()
        run("stack_bypass", layers=str(mid), part=part)
        assert not torch.equal(V.run(base.x, "x").edited, base.edited), part
    STACK.clear()
    for bad, msg in (({"steps": "1"}, "steps only applies"), ({"positions": "last"}, "language models"),
                     ({"kind": "patch"}, "image VAE"), ({"site": "skip_in"}, "has no site")):
        with pytest.raises(ValueError, match=msg):
            run("stack_add", **{"kind": "zero", "layers": "0", **bad})
    with pytest.raises(ValueError, match="has no site 'res_out'"):
        run("stack_bypass", layers="0")
    STACK.add(Intervention("zero", 0, "block_out", "gen", {}))
    with pytest.raises(ValueError, match="language models"):
        V.run(base.x, "x")


def test_conv_weight_items_and_structure(dirs):
    load(dirs, "qwen")
    base = V.run(pic(), "x")
    w = SESSION.model.get_submodule("decoder.conv_in").weight
    before = w.detach().clone()
    layer = next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == "D.in")
    res = run("stack_weight_edit", param=f"model.layers.{layer}.conv_in.weight", edits="0,0,3")
    assert res["data"][0]["layer"] == layer
    assert not torch.equal(V.run(base.x, "x").edited, base.edited) and torch.equal(w.detach(), before)
    STACK.clear()
    run("stack_weight_mask", param="model.layers.1.resnet.conv1.weight", threshold=10.0)
    assert not torch.equal(V.run(base.x, "x").edited, base.edited)
    s = structure()
    assert s["kind"] == "image_vae" and len(s["layers"]) == SESSION.n_layers
    assert s["image_vae"] == {"latent": {"c": 4, "h": 8, "w": 8}, "latent_after": V.latent_after(), "sample_size": SIZE,
                              "class": CLASSES["qwen"]}
    assert [m["name"] for m in s["layers"][1]["modules"]] == ["resnet"] and s["layers"][1]["unit"]["hw"] == (SIZE, SIZE)
    assert run("model_info")["data"]["kind"] == "image_vae"
    with pytest.raises(ValueError, match="the loaded model is an image VAE"):
        run("generate")
    with pytest.raises(ValueError, match="the loaded model is an image VAE"):
        run("denoise")


def test_persist_and_saved_stack(dirs, tmp_path, monkeypatch):
    path = tmp_path / "vae.safetensors"
    save_file(_make("kl").state_dict(), str(path))
    SESSION.load(str(path), device="cpu", run=True)
    assert SESSION.kind == "image_vae" and SESSION.source == str(path)
    monkeypatch.delenv("WB_RESTORE", raising=False)
    real = persist.path_for
    monkeypatch.setattr(persist, "path_for", lambda src: tmp_path / real(src).name)
    assert persist.enable()
    try:
        run("stack_add", kind="scale", layers="1", factor=0.5, site="block_out")
        persist.flush()
        with persist.quiet():
            STACK.clear()
        r = persist.restore()
        assert r["n"] == 1 and not r["skipped"] and STACK.stack[0].kind == "scale", r
    finally:
        persist.disable()
    saved = run("stack_save", name="vae_stack", safety_eval=True)
    STACK.clear()
    run("stack_load", stack=saved["data"]["artifact"])
    assert len(STACK.stack) == 1


# ---------------------------------------------------------------- loading
def _to_ldm(sd: dict, n: int) -> dict:
    out = {}
    for k, v in sd.items():
        k = k.replace("conv_norm_out", "norm_out").replace("conv_shortcut", "nin_shortcut")
        k = re.sub(r"mid_block\.resnets\.(\d)", lambda m: f"mid.block_{int(m[1]) + 1}", k)
        if "mid_block.attentions.0" in k:
            k = k.replace("mid_block.attentions.0", "mid.attn_1").replace("group_norm", "norm").replace("to_out.0", "proj_out")
            k = k.replace("to_q", "q").replace("to_k", "k").replace("to_v", "v")
            if k.endswith("weight") and v.dim() == 2:
                v = v[:, :, None, None]
        k = re.sub(r"down_blocks\.(\d+)\.resnets", r"down.\1.block", k)
        k = re.sub(r"down_blocks\.(\d+)\.downsamplers\.0", r"down.\1.downsample", k)
        k = re.sub(r"up_blocks\.(\d+)\.resnets", lambda m: f"up.{n - 1 - int(m[1])}.block", k)
        k = re.sub(r"up_blocks\.(\d+)\.upsamplers\.0", lambda m: f"up.{n - 1 - int(m[1])}.upsample", k)
        out[k] = v.contiguous().clone()
    return out


def _to_qwen(sd: dict, res: int) -> dict:
    out = {}
    for k, v in sd.items():
        if v.dim() == 4 and k.endswith(".weight"):                     # a convolution: 3-D with one frame in the file
            v = v[:, :, None]
        for old, new in (("norm1", "residual.0"), ("conv1", "residual.2"), ("norm2", "residual.3"), ("conv2", "residual.6"),
                         ("conv_shortcut", "shortcut")):
            k = k.replace(f".{old}.", f".{new}.") if ".resnets." in k else k
        for name, i in (("resnets.0", 0), ("attentions.0", 1), ("resnets.1", 2)):
            k = k.replace(f"mid_block.{name}.", f"middle.{i}.")
        k = re.sub(r"(down|up)_blocks\.(\d+)\.resnets\.(\d+)", r"\1samples.\2.\1samples.\3", k)
        k = re.sub(r"(down|up)_blocks\.(\d+)\.(?:down|up)sampler",
                   lambda m: f"{m[1]}samples.{m[2]}.{m[1]}samples.{res + (m[1] == 'up')}", k)
        k = k.replace("coder.conv_in.", "coder.conv1.").replace("coder.norm_out.", "coder.head.0.")
        k = k.replace("coder.conv_out.", "coder.head.2.")
        k = re.sub(r"^post_quant_conv\.", "conv2.", k)
        k = re.sub(r"^quant_conv\.", "conv1.", k)
        out[k] = v.contiguous().clone()
    return out


def _layouts():
    flux = _make("flux2").state_dict()
    old = {k: v for k, v in flux.items() if not k.startswith("bn.")}
    old = {re.sub(r"^quant_conv", "encoder.quant_conv", re.sub(r"^post_quant_conv", "decoder.post_quant_conv", k)): v
           for k, v in _to_ldm(old, 2).items()}
    kl = _make("kl").state_dict()
    qwen = _make("qwen").state_dict()
    return {"kl_diffusers": ("kl", kl), "kl_original": ("kl", _to_ldm(kl, 2)),
            "kl_prefixed": ("kl", {"first_stage_model." + k: v for k, v in _to_ldm(kl, 2).items()}),
            "flux2_original": ("flux2", {**old, **{k: v for k, v in flux.items() if k.startswith("bn.")}}),
            "flux2_small": ("flux2", flux), "qwen_original": ("qwen", _to_qwen(qwen, 1)), "qwen_diffusers": ("qwen", qwen)}


@pytest.mark.parametrize("layout", ["kl_diffusers", "kl_original", "kl_prefixed", "flux2_original", "flux2_small",
                                    "qwen_original", "qwen_diffusers"])
def test_file_layouts(tmp_path, layout):
    kind, sd = _layouts()[layout]
    path = tmp_path / f"{layout}.safetensors"
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path))
    got = V.load_file(path, "float32")
    want = _make(kind).state_dict()
    assert type(got).__name__ == CLASSES[kind] and set(got.state_dict()) == set(want)
    for k, v in got.state_dict().items():
        assert torch.equal(v, want[k]), k


def test_bad_files_keep_the_model(dirs, tmp_path):
    model = load(dirs, "kl")
    sd = _make("kl").state_dict()
    first = "encoder.conv_out.weight"
    cases = {"lacks a tensor": ({k: v for k, v in sd.items() if k != first}, f"missing tensor.*{first}"),
             "lacks a width": ({k: v for k, v in sd.items() if k != "decoder.conv_in.weight"}, "lacks the tensor"),
             "one too many": ({**sd, "stray.weight": torch.zeros(2)}, "unexpected tensor.*stray"),
             "wrong shape": ({**sd, first: torch.zeros(3, 3)}, "wrong shape"),
             "original with a stray": ({**_to_ldm(sd, 2), "stray.weight": torch.zeros(2)}, "no place.*stray"),
             "video": ({**sd, first: sd[first][:, :, None].repeat(1, 1, 3, 1, 1)}, "video VAE"),
             "something else": ({"a.weight": torch.zeros(2, 2)}, "not a known image VAE layout")}
    for name, (tensors, msg) in cases.items():
        path = tmp_path / "bad.safetensors"
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
        with pytest.raises(ValueError, match=msg):
            SESSION.load(str(path), device="cpu", run=True)
        assert SESSION.model is model, name
        path.unlink()


def test_folders_and_view_only(tmp_path):
    (tmp_path / "pipe" / "vae").mkdir(parents=True)
    (tmp_path / "pipe" / "model_index.json").write_text("{}")
    _make("kl").save_pretrained(tmp_path / "pipe" / "vae")
    assert V.find(str(tmp_path / "pipe")) == ("vae", "AutoencoderKL")
    SESSION.load(str(tmp_path / "pipe"), device="cpu")
    assert SESSION.kind == "image_vae" and SESSION.info()["dtype"] == "float32"      # bfloat16 is the text default
    (tmp_path / "pipe" / "unet").mkdir()
    (tmp_path / "pipe" / "unet" / "config.json").write_text('{"_class_name": "UNet2DConditionModel"}')
    assert V.find(str(tmp_path / "pipe")) is None
    path = tmp_path / "vae.safetensors"
    save_file(_make("kl").state_dict(), str(path))
    SESSION.load(str(path), device="cpu")                                           # without run: view only, as before
    assert SESSION.kind == "file" and not SESSION.has_units and V.LAST is None
    with pytest.raises(RuntimeError, match="viewing only"):
        run("encode_picture")
    res = registry.run_tool("load_model", {"source": str(path), "run": True, "device": "cpu"})
    while registry.JOBS[res["job"]].status == "running":
        time.sleep(.05)
    assert registry.JOBS[res["job"]].status == "done" and SESSION.kind == "image_vae"


# ---------------------------------------------------------------- tools and routes
def test_tools(dirs, picture_file):
    load(dirs, "flux2")
    V.reset()
    for name in ("latent_edit", "latent_channels", "image_vae_scan"):
        with pytest.raises(ValueError, match="Encode picture first"):
            run(name)
    with pytest.raises(ValueError, match="choose a picture"):
        run("encode_picture")
    res = run("encode_picture", picture=picture_file, size=129)
    assert res["data"]["size"] == 128 and res["data"]["latent"] == {"c": 4, "h": 64, "w": 64} and len(res["plots"]) == 4
    assert SESSION.layers[1].meta["hw"] == (128, 128) and structure()["layers"][1]["unit"]["res"] == 128
    mean = V.LAST.plain
    assert run("encode_picture", picture=picture_file, size=128, sample=True, seed=3)["data"]["sampled"]
    assert not torch.equal(V.LAST.plain, mean)
    run("encode_picture", picture=picture_file, size=128)
    assert torch.equal(V.LAST.plain, mean)

    assert run("latent_edit", factor=1.0, channels="")["data"]["rms_difference"] == 0
    assert run("latent_edit", mode="set", channels="0,2-3", value=1.5)["data"]["rms_difference"] > 0
    assert (V.LAST.z[:, [0, 2, 3]] == 1.5).all() and torch.equal(V.LAST.z[:, 1], V.LAST.z0[:, 1])
    res = run("latent_edit", mode="blank", channels="1", rows="0-3", cols="2", add_to_last=True)
    assert len(res["data"]["edits"]) == 2 and (V.LAST.z[0, 1, :4, 2] == 0).all() and V.LAST.z[0, 1, 4, 2] != 0
    assert run("latent_edit", mode="again")["data"]["edits"] == res["data"]["edits"]
    assert run("latent_edit", mode="clear")["data"] | {"psnr": 0, "psnr_plain": 0} == {"edits": [], "rms_difference": 0, "psnr": 0, "psnr_plain": 0, "stack_edits": 0}
    assert run("latent_edit", mode="noise", channels="", strength=0.5)["data"]["rms_difference"] > 0
    with pytest.raises(ValueError, match="channels must look like"):
        run("latent_edit", channels="4")

    res = run("latent_blend", picture_a=picture_file, picture_b=picture_file, steps=3, size=128)
    assert len(res["plots"]) == 2
    res = run("latent_channels", show=2)
    assert len(res["data"]["change"]) == 4 and len(res["table"]["rows"]) == 4
    res = run("image_vae_scan")
    used = [i for i, u in enumerate(SESSION.unet_units()) if "res_out" in u["sites"]]
    assert res["data"]["units"] == used and all(v > 0 for v in res["data"]["values"])
    STACK.add(Intervention("zero", used[0], "res_out", "all", {}))
    res = run("encode_picture", picture=picture_file, size=128)
    assert res["data"]["stack_edits"] == 1 and res["data"]["psnr"] != res["data"]["psnr_plain"] and len(res["plots"]) == 5


def test_routes(dirs):
    from fastapi.testclient import TestClient
    from intr_wrkbnch.server import app
    c = TestClient(app, raise_server_exceptions=False)
    load(dirs, "kl")
    V.reset()
    st = c.get("/api/imgvae/state").json()
    assert set(st) == {"has_run", "picture", "size", "latent", "sampled", "edits", "stale", "version", "psnr", "psnr_edited"}
    assert st["has_run"] is False and c.get("/api/imgvae/picture?which=input").status_code == 404
    assert c.get("/api/diffusion/state").status_code == 404
    V.run(pic(), "x", edits=[{"mode": "scale", "channels": "0", "factor": 0.0, "text": "channels 0 x0"}])
    st = c.get("/api/imgvae/state").json()
    assert st["has_run"] and st["size"] == [SIZE, SIZE] and st["latent"] == {"c": 4, "h": 16, "w": 16}
    assert st["edits"] == [{"text": "channels 0 x0", "mode": "scale", "channels": "0"}] and not st["stale"] and st["psnr"] != st["psnr_edited"]
    for which in ("input", "plain", "edited", "diff"):
        r = c.get("/api/imgvae/picture?which=" + which)
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert c.get("/api/imgvae/picture?which=nope").status_code == 400
    for which in ("mean", "std", "edited"):
        d = c.get("/api/imgvae/latent?which=" + which).json()
        assert (d["c"], d["h"], d["w"], d["dtype"], len(d["rms"])) == (4, 16, 16, "f32", 4)
        assert len(base64.b64decode(d["data"])) == 4 * 16 * 16 * 4 and d["lo"] <= d["hi"]
    units = c.get("/api/imgvae/maps").json()["units"]
    assert len(units) == SESSION.n_layers and set(units[0]) == {"index", "h", "w", "lo", "hi", "data"}
    assert len(base64.b64decode(units[0]["data"])) == units[0]["h"] * units[0]["w"]
    mid = next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == "E.mid0")
    out = c.get(f"/api/imgvae/site_out?layer={mid}&site=attn_out&k=3").json()
    assert (out["h"], out["w"], out["n_channels"], len(out["channels"])) == (16, 16, 64, 3)
    assert len(base64.b64decode(out["channels"][0]["data"])) == 16 * 16 * 4
    assert "has no site" in c.get("/api/imgvae/site_out?layer=0&site=attn_out").json()["error"]
    s = c.get("/api/model/structure").json()
    assert s["kind"] == "image_vae" and s["image_vae"]["latent"] == {"c": 4, "h": 16, "w": 16}
    assert c.get("/api/model/tensor?name=model.layers.0.conv_in.weight").json()["shape"] == [32, 3, 3, 3]
    assert c.get("/api/choices/layers").json()[0]["label"] == "0 E.in"
    assert "skip_in" not in [d["value"] for d in c.get("/api/choices/sites").json()]
    run("stack_add", kind="zero", layers=str(mid))
    assert c.get("/api/imgvae/state").json()["stale"]
    SESSION.unload()
    assert SESSION.kind == "lm" and V.LAST is None and c.get("/api/imgvae/state").status_code == 404
