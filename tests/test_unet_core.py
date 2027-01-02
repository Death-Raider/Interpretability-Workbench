"""Image UNets: units, sites, the Stack over denoising steps, the server routes. A tiny random UNet2DModel, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_unet_core.py -q
"""
import base64

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import diffusion as D  # noqa: E402
from intr_wrkbnch.core import persist  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.registry import TOOLS, run_tool  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.core.structure import structure  # noqa: E402

LABELS = ["D0.0", "D0 down", "D1.0", "M.0", "M.1", "U0.0", "U0.1", "U0 up", "U1.0", "U1.1"]
ATTN, RES, DOWN = 2, 0, 1          # a res+attn unit, a plain one, a sampler


@pytest.fixture(scope="module")
def unet_dir(tmp_path_factory):
    from diffusers import DDPMScheduler, UNet2DModel
    out = tmp_path_factory.mktemp("tiny_unet")
    torch.manual_seed(0)
    UNet2DModel(sample_size=16, in_channels=3, out_channels=3, block_out_channels=(32, 64), layers_per_block=1,
                norm_num_groups=8, attention_head_dim=8, down_block_types=("DownBlock2D", "AttnDownBlock2D"),
                up_block_types=("AttnUpBlock2D", "UpBlock2D")).save_pretrained(out)
    DDPMScheduler().save_pretrained(out)
    return str(out)


@pytest.fixture(autouse=True)
def unet(unet_dir):
    STACK.clear()
    if SESSION.source != unet_dir:
        SESSION.load(unet_dir, device="cpu")
    yield
    STACK.clear()


def add(**inputs):
    res = run_tool("stack_add", inputs)
    assert res["status"] == "done", res.get("error")
    return res


def samp(**kw):
    return D.sample(**{"seed": 1, "steps": 10, **kw})


def test_load_and_info():
    info = SESSION.info()
    assert info["kind"] == "unet" and info["dtype"] == "float32" and info["n_layers"] == len(LABELS) and info["d_model"] == 64
    assert info["n_heads"] is None and info["vocab"] is None and info["scheduler"] == "DDPMScheduler"
    assert SESSION.kind == "unet" and SESSION.tok is None and SESSION.processor is None
    units = SESSION.unet_units()
    assert [u["label"] for u in units] == LABELS
    assert [u["type"] for u in units][:4] == ["res", "down", "res+attn", "res+attn"]
    assert units[DOWN]["res_in"] == 16 and units[DOWN]["res"] == 8 and units[DOWN]["sites"] == ["block_in", "block_out"]
    assert [u["skip_ch"] for u in units if u["stage"] == "up" and u["type"] != "up"] == [64, 32, 32, 32]
    assert units[ATTN]["heads"] == 8 and units[RES]["heads"] is None


def test_structure():
    s = structure()
    assert s["kind"] == "unet" and len(s["layers"]) == len(LABELS) and s["embed"]["name"] == "conv_in"
    L = s["layers"][ATTN]
    assert [m["name"] for m in L["modules"]] == ["resnet", "attn"] and L["adds_after"] == [] and L["unit"]["label"] == "D1.0"
    names = [c["name"] for c in L["modules"][0]["children"]]
    assert names.index("resnet.norm1") < names.index("resnet.conv1") < names.index("resnet.conv2")
    conv = next(c for c in L["modules"][0]["children"] if c["name"] == "resnet.conv1")
    assert conv["params"]["weight"] == [64, 32, 3, 3]
    assert [k["from"] for k in s["unet"]["skips"]] == [2, 1, 0, -1]
    assert s["unet"]["levels"] == 2 and s["unet"]["train_steps"] == 1000 and s["unet"]["time"]
    assert SESSION.real_name("model.layers.2.resnet.conv1.weight") == "down_blocks.1.resnets.0.conv1.weight"
    assert SESSION.real_name("model.layers.2.attn.to_q.weight") == "down_blocks.1.attentions.0.to_q.weight"


@pytest.mark.parametrize("name", ["ddim", "ddpm"])
def test_same_picture_as_diffusers(unet_dir, name):
    from diffusers import DDIMPipeline, DDPMPipeline
    from diffusers import DDPMScheduler, UNet2DModel
    pipe = {"ddim": DDIMPipeline, "ddpm": DDPMPipeline}[name](unet=UNet2DModel.from_pretrained(unet_dir).eval(),
                                                             scheduler=DDPMScheduler.from_pretrained(unet_dir))
    pipe.set_progress_bar_config(disable=True)
    ref = pipe(batch_size=2, generator=torch.Generator("cpu").manual_seed(5), num_inference_steps=8, output_type="np").images
    run = D.sample(seed=5, steps=8, n=2, scheduler=name)
    mine = (run.xs[-1] / 2 + .5).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    assert np.abs(ref - mine).max() == 0
    assert run.xs.shape == (9, 2, 3, 16, 16) and run.x0s.shape == (8, 2, 3, 16, 16) and len(run.timesteps) == 8


def test_every_site_of_every_unit():
    D.sample(steps=2, keep=True)
    units = SESSION.unet_units()
    pairs = [(i, s) for i, u in enumerate(units) for s in u["sites"]]
    out = D.features(1, pairs)
    for i, s in pairs:
        u = units[i]
        side = u["res_in"] if s in ("block_in", "skip_in") else u["res"]
        assert tuple(out[(i, s)].shape) == (SESSION.site_dim(s, i), side, side), (i, s)
    for alias, site in (("resid_pre", "block_in"), ("resid_post", "block_out"), ("mlp_out", "res_out"), ("mlp_neurons", "res_neurons")):
        assert SESSION.module_for(ATTN, alias) is SESSION.module_for(ATTN, site)
        assert torch.equal(D.features(0, [(ATTN, alias)])[(ATTN, alias)], D.features(0, [(ATTN, site)])[(ATTN, site)])
    with pytest.raises(ValueError, match="has no site 'attn_out'.*res_out"):
        SESSION.module_for(RES, "attn_out")
    with pytest.raises(ValueError, match="block_in, block_out$"):
        SESSION.module_for(DOWN, "res_out")
    with pytest.raises(ValueError, match="pass layer"):
        SESSION.site_dim("block_out")


def test_scale_one_and_zero_equal_hand_hooks():
    base = samp()
    for i, u in enumerate(SESSION.unet_units()):
        for site in u["sites"]:
            STACK.add(Intervention("scale", i, site, "all", {"factor": 1.0}))
    assert torch.equal(samp().xs, base.xs)
    STACK.clear()
    for site, layer, module in (("res_out", ATTN, lambda u: u.resnet.conv2), ("attn_out", ATTN, lambda u: u.attn.to_out[0])):
        h = module(SESSION.layers[layer]).register_forward_hook(lambda m, a, o: torch.zeros_like(o))
        hand = samp()
        h.remove()
        add(kind="zero", layers=str(layer), site=site)
        assert torch.equal(samp().xs, hand.xs) and not torch.equal(hand.xs, base.xs), site
        STACK.clear()
    up = SESSION.unet_units().index(next(u for u in SESSION.unet_units() if u["skip_ch"]))
    k = SESSION.unet_units()[up]["skip_ch"]

    def pre(m, args):
        x = args[0].clone()
        x[:, -k:] = 0
        return (x, *args[1:])
    h = SESSION.layers[up].resnet.register_forward_pre_hook(pre)
    hand = samp()
    h.remove()
    add(kind="zero", layers=str(up), site="skip_in")
    assert torch.equal(samp().xs, hand.xs) and not torch.equal(hand.xs, base.xs)


def test_steps_and_weight_edit_on_conv():
    base = samp()
    add(kind="zero", layers=str(ATTN), site="block_out", steps="5-9")
    assert STACK.describe()[0]["steps"] == [5, 6, 7, 8, 9]
    run = samp()
    assert torch.equal(run.xs[:6], base.xs[:6]) and not torch.equal(run.xs[6], base.xs[6])
    STACK.clear()
    w = SESSION.model.get_submodule("down_blocks.0.resnets.0.conv1").weight
    before = w.detach().clone()
    res = run_tool("stack_weight_edit", {"param": "model.layers.0.resnet.conv1.weight", "edits": "3,40,2.5"})
    assert res["status"] == "done", res.get("error")
    STACK.stack[-1].steps = [5, 6, 7, 8, 9]
    run = samp()
    assert torch.equal(run.xs[:6], base.xs[:6]) and not torch.equal(run.xs[6], base.xs[6])
    assert torch.equal(w.detach(), before)
    STACK.stack[-1].steps = None
    edited = samp()
    with torch.no_grad():
        w.view(w.shape[0], -1)[3, 40] += 2.5
    STACK.clear()
    assert torch.equal(samp().xs, edited.xs)
    with torch.no_grad():
        w.copy_(before)
    res = run_tool("stack_weight_mask", {"param": "model.layers.0.resnet.conv1.weight", "threshold": 10.0, "rows": "0-4"})
    assert res["status"] == "done", res.get("error")
    assert STACK.stack[-1].params["zeroed"] == 4 * before[0].numel()
    assert not torch.equal(samp().xs, base.xs) and torch.equal(w.detach(), before)


def test_positions_and_directions():
    D.sample(steps=2, keep=True)
    plain = D.features(0, [(ATTN, "block_out")])[(ATTN, "block_out")]
    add(kind="zero", layers=str(ATTN), site="block_out", positions="0,-1")
    got = D.features(0, [(ATTN, "block_out")])[(ATTN, "block_out")]
    assert got[:, 0, 0].abs().max() == 0 and got[:, -1, -1].abs().max() == 0
    assert torch.equal(got.flatten(1)[:, 1:-1], plain.flatten(1)[:, 1:-1])
    STACK.clear()
    add(kind="add", layers="0,2", direction="dim:1", coef="3", site="block_out")          # widths 32 and 64
    assert [i.params["vector"].numel() for i in STACK.stack] == [32, 64]
    STACK.clear()
    for kind, extra in (("set_proj", {"value": "2"}), ("ablate_dir", {}), ("set_dims", {"dims": "0,1", "dim_values": "1,2"}),
                        ("scale", {"factors": "0,2", "dims": "0,1"}), ("ablate_heads", {"heads": "0,3", "site": "attn_heads"})):
        add(kind=kind, layers=str(ATTN), **extra)
    assert samp(steps=2).xs.isfinite().all()
    STACK.clear()
    for bad, msg in (({"positions": "last"}, "language models"), ({"kind": "patch"}, "language models"),
                     ({"kind": "add", "direction": "paste", "pasted": "1 2"}, "32 channels"),
                     ({"kind": "add", "direction": "sae:1:0"}, "not available"), ({"site": "vis_attn_out"}, "has no site"),
                     ({"site": "attn_out", "layers": "0"}, "has no site"), ({"steps": "4-1"}, "steps must"),
                     ({"kind": "zero", "dims": "99"}, "channels")):
        res = run_tool("stack_add", {"kind": "zero", "layers": "0", **bad})
        assert res["status"] == "error" and msg in res["error"], (bad, res.get("error"))
    assert not STACK.stack
    STACK.add(Intervention("zero", 0, "block_out", "gen", {}))
    with pytest.raises(ValueError, match="language models"):
        samp(steps=2)


def test_bypass():
    base = samp()
    for part, layer, mods in (("block", ATTN, lambda u: [u.resnet.conv2, u.attn.to_out[0]]), ("attn", ATTN, lambda u: [u.attn.to_out[0]]),
                              ("mlp", RES, lambda u: [u.resnet.conv2])):
        hs = [m.register_forward_hook(lambda m, a, o: torch.zeros_like(o)) for m in mods(SESSION.layers[layer])]
        hand = samp()
        for h in hs:
            h.remove()
        res = run_tool("stack_bypass", {"layers": str(layer), "part": part})
        assert res["status"] == "done", res.get("error")
        assert torch.equal(samp().xs, hand.xs) and not torch.equal(hand.xs, base.xs), part
        STACK.clear()
    for layer, part in ((DOWN, "block"), (RES, "attn")):
        res = run_tool("stack_bypass", {"layers": str(layer), "part": part})
        assert res["status"] == "error" and "has no site" in res["error"]


def test_tool_kinds():
    assert TOOLS["generate"].schema()["kinds"] == ["lm"] and TOOLS["load_model"].schema()["kinds"] is None
    assert TOOLS["stack_add"].schema()["kinds"] == ["lm", "unet", "image_vae", "dit"]
    res = run_tool("set_image", {})
    assert res["status"] == "error" and "Set image works on language models; the loaded model is an image UNet" in res["error"]
    assert run_tool("model_info", {})["status"] == "done"


def test_persist_round_trip(tmp_path, monkeypatch):
    monkeypatch.delenv("WB_RESTORE", raising=False)
    real = persist.path_for
    monkeypatch.setattr(persist, "path_for", lambda src: tmp_path / real(src).name)
    assert persist.enable()
    try:
        add(kind="add", layers="2", direction="random:3", coef="2", steps="0,2")
        add(kind="zero", layers="0", site="res_out")
        want = [{k: v for k, v in d.items() if k != "id"} for d in STACK.describe()]
        persist.flush()
        with persist.quiet():
            STACK.clear()
        r = persist.restore()
        assert r["n"] == 2 and not r["skipped"], r
        assert [{k: v for k, v in d.items() if k != "id"} for d in STACK.describe()] == want
    finally:
        persist.disable()
    item = persist.pack_item(STACK.stack[1])
    assert "steps" not in item and persist.unpack_item(item, {}).steps is None          # the old format
    saved = run_tool("stack_save", {"name": "unet_stack", "safety_eval": True})
    assert saved["status"] == "done", saved.get("error")
    STACK.clear()
    assert run_tool("stack_load", {"stack": saved["data"]["artifact"]})["status"] == "done"
    assert STACK.stack[0].steps == [0, 2]


def test_routes_and_activity():
    from fastapi.testclient import TestClient
    from intr_wrkbnch.server import app
    c = TestClient(app, raise_server_exceptions=False)
    D.reset()
    st = c.get("/api/diffusion/state").json()
    assert st["has_run"] is False and st["stale"] is False
    assert c.get("/api/diffusion/frame?step=0").status_code == 404
    assert c.get("/api/status").json()["model"]["kind"] == "unet"
    assert c.get("/api/model/structure").json()["kind"] == "unet"
    seen = []
    D.sample(steps=3, keep=True, progress=lambda it, **k: (seen.append(SESSION.activity()) or i for i in it))
    act = c.get("/api/activity").json()
    assert act["n_layers"] == len(LABELS) and "step" not in act and seen[-1]["step"] == 1 and seen[-1]["n_steps"] == 3
    st = c.get("/api/diffusion/state").json()
    assert st["has_run"] and st["n_steps"] == 3 and len(st["timesteps"]) == 3 and not st["stale"] and st["scheduler"] == "ddim"
    for q in ("step=3&which=x", "step=2&which=x0"):
        r = c.get("/api/diffusion/frame?" + q)
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert c.get("/api/diffusion/frame?step=3&which=x0").status_code == 400
    maps = c.get("/api/diffusion/maps?step=1").json()
    u = maps["units"][DOWN]
    assert maps["step"] == 1 and maps["t"] == st["timesteps"][1] and len(maps["units"]) == len(LABELS)
    assert (u["h"], u["w"]) == (8, 8) and len(base64.b64decode(u["data"])) == 64
    out = c.get(f"/api/diffusion/site_out?layer={ATTN}&site=attn_heads&step=0&k=3").json()
    assert (out["h"], out["w"], out["n_channels"], len(out["channels"])) == (8, 8, 64, 3)
    assert out["channels"][0]["rms"] == max(out["rms"])
    assert len(base64.b64decode(out["channels"][0]["data"])) == 8 * 8 * 4
    assert "has no site" in c.get(f"/api/diffusion/site_out?layer={RES}&site=attn_out").json()["error"]
    name = "model.layers.0.resnet.conv1.weight"
    assert c.get(f"/api/model/tensor?name={name}").json()["shape"] == [32, 32, 3, 3]
    assert c.get(f"/api/model/tensor_img?name={name}").json()["view"] == [32, 288]
    assert c.get(f"/api/model/tensor_top?name={name}").json()["view"] == [32, 288]
    add(kind="zero", layers="0")
    assert c.get("/api/diffusion/state").json()["stale"]
    assert c.get("/api/choices/layers").json()[0]["label"] == "0 D0.0"
    assert "kinds" in c.get("/api/tools").json()[0]


def test_unload_then_text_model(unet_dir, tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({"<eos>": 0, "Hi": 1, "<unk>": 2}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", unk_token="<unk>").save_pretrained(tmp_path)
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(n_embd=16, n_layer=2, n_head=2, vocab_size=3, bos_token_id=0, eos_token_id=0)).save_pretrained(tmp_path)
    D.sample(steps=2, keep=True)
    SESSION.load(str(tmp_path), device="cpu", dtype="float32")
    assert SESSION.kind == "lm" and D.LAST is None and SESSION.n_layers == 2 and "kind" not in SESSION.info()
    assert "kind" not in structure() and "step" not in SESSION.activity()
    with pytest.raises(ValueError, match="image UNet"):
        D.sample()
    res = run_tool("stack_add", {"kind": "zero", "layers": "0", "steps": "1"})
    assert res["status"] == "error" and "steps" in res["error"]
    assert run_tool("stack_add", {"kind": "zero", "layers": "0", "site": "skip_in"})["status"] == "error"
    SESSION.unload()
    assert SESSION.kind == "lm" and SESSION.info() == {"loaded": False}
    SESSION.load(unet_dir, device="cpu")
    assert SESSION.kind == "unet"
    SESSION.unload()
