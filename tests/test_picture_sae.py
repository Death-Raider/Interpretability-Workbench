"""SAEs on image models (docs/PLAN_JOIN.md): collecting activations while the picture is made, training and browsing, and
the Stack's sae_clamp. Tiny random UNets and a tiny random Qwen-Image transformer, CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_picture_sae.py -q
"""
import json
import time

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import datasets as Ds  # noqa: E402
from intr_wrkbnch.core import db, dit, registry  # noqa: E402
from intr_wrkbnch.core import diffusion as D  # noqa: E402
from intr_wrkbnch.core import picture_acts as PA  # noqa: E402
from intr_wrkbnch.core.hooks import STACK  # noqa: E402
from intr_wrkbnch.core.sae import load_artifact  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.tools.sae_tools import load_acts  # noqa: E402
from test_dit import files  # noqa: E402,F401
from test_text_unet import save_pipeline  # noqa: E402

PROMPTS = ["a red cat", "a dog", "a red dog, a cat"]


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    from diffusers import DDPMScheduler, UNet2DModel
    root = tmp_path_factory.mktemp("picture")
    torch.manual_seed(0)
    UNet2DModel(sample_size=16, in_channels=3, out_channels=3, block_out_channels=(32, 64), layers_per_block=1,
                norm_num_groups=8, attention_head_dim=8, down_block_types=("DownBlock2D", "AttnDownBlock2D"),
                up_block_types=("AttnUpBlock2D", "UpBlock2D")).save_pretrained(root / "plain")
    DDPMScheduler().save_pretrained(root / "plain")
    return {"text": save_pipeline(root / "text"), "plain": str(root / "plain")}


@pytest.fixture(params=["text", "plain", "dit"])
def model(request, dirs):
    """name, the (layer, site) of the tests, and the keywords of a short run."""
    STACK.clear()
    if request.param == "dit":
        source = request.getfixturevalue("files")["model"]
        if SESSION.source != source:
            SESSION.load(source, device="cpu", dtype="float32", run=True)
        yield {"name": "dit", "point": (1, "resid_post"), "kw": {"steps": 4, "guidance": 1.0, "size": 256}}
    else:
        if SESSION.source != dirs[request.param]:
            SESSION.load(dirs[request.param], device="cpu")
        D.reset()
        text = request.param == "text"
        layer = next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == ("D0.0" if text else "D1.0"))
        yield {"name": request.param, "point": (layer, "attn_out" if text else "block_out"),
               "kw": {"steps": 4, "guidance": 1.0} if text else {"steps": 4}}
    STACK.clear()


def prompts(m, n=3):
    return [""] * n if m["name"] == "plain" else PROMPTS[:n]


def collect(m, n=3, **kw):
    return PA.collect(prompts(m, n), [m["point"]], **{**m["kw"], **kw})


def picture(m, prompt=None, seed=0, use_stack=True, **kw):
    """The finished latent of one run, as the tools make it."""
    kw = {**m["kw"], **kw}
    if m["name"] == "dit":
        return dit.sample(prompt or PROMPTS[0], seed=seed, use_stack=use_stack, **kw).xs[-1]
    return D.sample(seed=seed, use_stack=use_stack, prompt=None if m["name"] == "plain" else prompt or PROMPTS[0], **kw).xs[-1]


def tool(tool_name, **inputs):
    spec = registry.TOOLS[tool_name]
    spec.check_kind()
    res = spec.fn(spec.Inputs(**inputs), registry.Ctx()) or {}
    json.dumps(res, allow_nan=False)
    return res


def test_collect_equals_a_hand_written_hook(model):
    if model["name"] == "text":                         # with guidance: every second call is the prompt's
        model["kw"]["guidance"] = 3.0
    layer, site = model["point"]
    seen = []

    def hook(mod, args, out):
        out = out[0] if isinstance(out, tuple) else out
        seen.append(out.detach().clone())

    handle = SESSION.module_for(layer, site).register_forward_hook(hook)
    try:
        plain = picture(model, seed=5, use_stack=False)
    finally:
        handle.remove()
    calls = seen[::2] if model["name"] == "text" else seen
    assert len(calls) == 4
    X, refs, info = collect(model, n=1, seed=5, record=[1, 3])
    want = []
    for s in (1, 3):
        h = calls[s][0]
        if model["name"] == "dit":
            h = h[-256:]
        elif h.dim() == 3:
            h = h.flatten(1).T
        want.append(h)
    n = len(want[0])
    assert torch.equal(X[:, 0], torch.cat(want).half()) and info["grid"][0] * info["grid"][1] == n
    assert refs[:, 0].eq(0).all() and refs[:, 1].tolist() == [1] * n + [3] * n and refs[:n, 2].tolist() == list(range(n))
    assert info["recorded"] == [1, 3] and len(info["timesteps"]) == 4
    assert torch.equal(picture(model, seed=5, use_stack=False), plain)          # capturing leaves the picture as it was


def test_seeds_repeat_and_places_are_sampled(model):
    a, b = collect(model, n=2, per_picture=7), collect(model, n=2, per_picture=7)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2]["seeds"] == [0, 1]
    assert all(np.array_equal(x, y) for x, y in zip(a[2]["pictures"], b[2]["pictures"]))
    assert len(a[0]) == 2 * 4 * 7 and a[2]["pictures"][0].dtype == np.uint8 and a[2]["pictures"][0].shape[2] == 3
    assert not torch.equal(collect(model, n=2, per_picture=7, seed=9)[0], a[0])
    with pytest.raises(ValueError, match="record"):
        collect(model, record=[9])
    if model["name"] == "plain":
        with pytest.raises(ValueError, match="takes no prompt"):
            PA.collect(["a cat"], [model["point"]])


def trained(m):
    layer, site = m["point"]
    extra = {} if m["name"] == "plain" else {"dataset": _dataset()}
    extra |= {"max_texts": 3} if m["name"] == "plain" else {}
    acts = tool("collect_activations", layer=layer, site=site, **extra, **m["kw"])["artifacts"][0]
    sae = tool("train_sae", acts=acts, expansion=2, k=4, epochs=2, batch=64, device="cpu")["artifacts"][0]
    return sae, acts


def _dataset():
    try:
        Ds.get("three_prompts")
    except KeyError:
        Ds.add_inline("three_prompts", "corpus", "\n".join(PROMPTS))
    return "three_prompts"


def test_train_browse_search(model):
    sae, acts = trained(model)
    A = load_acts(acts)
    assert A["meta"]["modality"] == "picture" and len(A["pictures"]) == 3 and (A["folder"] / "2.png").exists()
    assert len(A["step"]) == len(A["acts"]) == len(A["token_idx"])
    tool("sae_overview", sae=sae, acts=acts)
    top = int(load_artifact(sae).encode(A["acts"].float()).sum(0).argmax())
    for dedupe in (True, False):
        res = tool("feature_browser", sae=sae, acts=acts, feature=str(top), k=4, dedupe=dedupe)
        ex = res["data"][top]["examples"]
        assert ex and res["plots"][0]["layout"]["images"] and len(res["table"]["rows"]) == len(ex)
        assert not dedupe or len({e["picture"] for e in ex}) == len(ex)
    kw = model["kw"]
    found = tool("feature_search", sae=sae, prompt=PROMPTS[0], **kw)
    assert found["data"]["top_features"] and found["plots"][0]["layout"]["images"]
    at = tool("feature_search", sae=sae, prompt=PROMPTS[0], place="1,2", **kw)
    assert at["data"]["top_features"]
    with pytest.raises(ValueError, match="place"):
        tool("feature_search", sae=sae, prompt=PROMPTS[0], place="99,0", **kw)


def test_clamp(model):
    sae_id, _ = trained(model)
    sae = load_artifact(sae_id)
    layer, site = model["point"]
    X, refs, info = collect(model, n=1, record=[1])
    z = sae.encode(X[:, 0].float())
    place, f = divmod(int(z.argmax()), z.shape[1])
    plain = picture(model)
    position = place + (len(dit.encode([PROMPTS[0]])[0][0]) if model["name"] == "dit" else 0)

    def clamp(value, **kw):
        STACK.clear()
        tool("stack_add", kind="sae_clamp", sae=sae_id, feature=f, value=str(value), layers=str(layer), site=site, **kw)

    clamp(float(z[place, f]), positions=str(position), steps="1")
    assert torch.allclose(picture(model), plain, atol=2e-2)                 # the current value changes nothing
    clamp(50.0)
    assert not torch.allclose(picture(model), plain, atol=1e-2)
    clamp(50.0, steps="2", positions=str(position))
    before = PA.collect(prompts(model, 1), [model["point"]], record=[1], use_stack=True, **model["kw"])[0]
    assert torch.equal(before, X)                                           # step 1 is left alone
    after = collect(model, n=1, record=[2])[0][:, 0]
    edited = collect(model, n=1, record=[2], use_stack=True)[0][:, 0]
    changed = (edited != after).any(1).nonzero().flatten().tolist()
    assert changed == [place]                                               # only the place that was clamped

    want = picture(model)
    saved = tool("stack_save", name="clamp", safety_eval=False)["artifacts"][0]
    STACK.clear()
    tool("stack_load", stack=saved)
    assert torch.equal(picture(model), want)


def test_clamp_and_loading_are_checked(model):
    sae_id, _ = trained(model)
    layer, site = model["point"]
    sae = load_artifact(sae_id)
    other = (layer + 1) % SESSION.n_layers
    with pytest.raises(ValueError, match="trained at layer|has no site"):
        tool("stack_add", kind="sae_clamp", sae=sae_id, feature=0, value="1", layers=str(other), site=site)
    with pytest.raises(ValueError, match="out of range"):
        tool("stack_add", kind="sae_clamp", sae=sae_id, feature=10 ** 6, value="1", layers=str(layer), site=site)
    assert not STACK.stack
    tool("stack_add", kind="add", direction=f"sae:{sae_id}:0", coef="1", layers=str(layer), site=site)
    assert torch.equal(STACK.stack[0].params["vector"], sae.decoder_dir(0).cpu())
    STACK.clear()
    upload = db.DATA / "uploads"
    upload.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().clone() for k, v in sae.state_dict().items()}, upload / "picture_sae.pt")
    got = tool("load_sae", file="picture_sae.pt", layer=layer, site=site, activation="topk", k=4,
               input_scale=sae.scale)
    assert got["data"]["validation"]["tokens"] > 0 and got["data"]["site"] == SESSION.canon_site(site)


def test_built_in_picture_prompts():
    Ds.add_builtin("picture_prompts", name="builtin_prompts")            # no download: the test run is offline
    got = Ds.texts("builtin_prompts")
    assert len(got) == len(set(got)) == 200 and len({t.split(" at ")[0] for t in got[:10]}) == 10


def test_picture_defaults_reach_the_tool(dirs, monkeypatch):
    SESSION.load(dirs["text"], device="cpu")
    D.reset()
    layer = next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == "D0.0")
    got = registry.run_tool("collect_activations", {"layer": layer, "site": "attn_out", "steps": 2, "guidance": 1.0, "size": 16})
    job = registry.JOBS[got["job"]]
    while job.status == "running":
        time.sleep(.1)
    meta = registry.get_run(got["run_id"])["result"]["data"]
    assert meta["dataset"] == "picture_prompts" and meta["n_pictures"] == 50          # both from picture_default

    spec = registry.TOOLS["make_direction"]
    assert spec.inputs({}).source == "two prompts" and "source" not in spec.inputs({}).model_fields_set
    assert spec.inputs({"contrast": "contrast_sentiment"}).source == "contrast dataset"      # what was set still counts
    monkeypatch.setattr(type(SESSION), "kind", property(lambda _: "lm"))
    assert spec.inputs({}).source == "contrast dataset"
    assert registry.TOOLS["train_clt"].inputs({}).dataset == "corpus_mix"
