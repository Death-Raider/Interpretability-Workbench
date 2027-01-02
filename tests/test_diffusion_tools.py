"""Diffusion tools on a tiny random UNet2DModel built in a temp dir (no downloads).
Run:  .venv\\Scripts\\python -m pytest tests/test_diffusion_tools.py -q
"""
import base64
import io
import json
import threading

import pytest

pytest.importorskip("diffusers")
import torch  # noqa: E402

from intr_wrkbnch import tools  # noqa: E402,F401  registers every tool
from intr_wrkbnch.core import registry  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402

RUN = {"seed": 3, "steps": 4}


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


def run(name, **inputs):
    """Run a tool the way the server does, but in this thread."""
    spec = registry.TOOLS[name]
    res = spec.fn(spec.Inputs(**inputs), registry.Ctx()) or {}
    json.dumps(res, allow_nan=False)                      # every result is JSON-safe as it is
    return res


def pictures(res):
    return [p["data"][0]["source"] for p in res["plots"] if p["data"][0]["type"] == "image"]


def pixels(uri):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))


def unit_with(site):
    return next(i for i, u in enumerate(SESSION.unet_units()) if site in u["sites"])


def test_denoise_plain():
    from intr_wrkbnch.core import diffusion as D
    res = run("denoise", n_images=2, **RUN)
    assert len(pictures(res)) == 1 and "table" not in res
    assert pixels(pictures(res)[0]).size == (2 * 17 - 1, 16)
    assert res["data"]["stack_edits"] == 0 and len(res["data"]["timesteps"]) == 4
    assert D.LAST.n == 2 and D.LAST.xs.shape[0] == 5


def test_denoise_compare():
    from intr_wrkbnch.core import diffusion as D
    layer = unit_with("res_out")
    STACK.add(Intervention("scale", layer, "res_out", "all", {"factor": 1.0}))
    same = run("denoise", n_images=2, **RUN)
    assert len(pictures(same)) == 3 and same["data"]["rms_difference"] == 0
    STACK.clear()
    STACK.add(Intervention("zero", layer, "res_out", "all", {}))
    res = run("denoise", n_images=2, **RUN)
    assert res["data"]["rms_difference"] > 0 and len(res["table"]["rows"]) == 2
    assert D.LAST.use_stack
    assert torch.equal(D.LAST.xs, D.sample(n=2, use_stack=True, **RUN).xs)        # the kept run is the edited one
    only = run("denoise", n_images=2, compare_stack=False, **RUN)
    assert len(pictures(only)) == 1


def test_step_lens():
    res = run("step_lens", show=3, **RUN)
    assert res["data"]["steps_shown"][0] == 0 and res["data"]["steps_shown"][-1] == 3
    assert len(pictures(res)) == 2 and len(res["plots"]) == 3 and len(res["table"]["rows"]) == 3
    STACK.add(Intervention("zero", unit_with("res_out"), "res_out", "all", {}))
    res = run("step_lens", show=8, **RUN)
    assert res["data"]["steps_shown"] == [0, 1, 2, 3]
    assert len(pictures(res)) == 4 and set(res["data"]["rms_to_final"]) == {"with the Stack", "plain"}


def test_feature_maps():
    from intr_wrkbnch.core import diffusion as D
    D.LAST = None
    layer = unit_with("attn_out")
    res = run("feature_maps", layer=layer, site="attn_out", step=-1, k=5)
    assert D.LAST is not None
    assert len(res["plots"][0]["data"]) == 5 and len(res["table"]["rows"]) == 5
    rms = res["data"]["rms"]
    assert res["data"]["channels"] == sorted(range(len(rms)), key=lambda c: -rms[c])[:5]
    top = res["plots"][0]["data"][0]
    assert top["zmin"] == -top["zmax"]
    plain = next(i for i, u in enumerate(SESSION.unet_units()) if "attn_out" not in u["sites"])
    with pytest.raises(ValueError, match="has no site"):
        run("feature_maps", layer=plain, site="attn_out")
    with pytest.raises(ValueError, match="out of range"):
        run("feature_maps", layer=0, step=999)
    with pytest.raises(ValueError, match="out of range"):
        run("feature_maps", layer=999)


@pytest.mark.parametrize("part,site", [("block", "res_out"), ("attn", "attn_out"), ("skip", "skip_in")])
def test_block_scan(part, site):
    from intr_wrkbnch.core import diffusion as D
    res = run("block_scan", part=part, step_groups=2, **RUN)
    scan = res["data"]["scan"]
    assert scan["units"] == [i for i, u in enumerate(SESSION.unet_units()) if site in u["sites"]]
    assert scan["groups"] == [[0, 1], [2, 3]] and res["plots"][0]["data"][0]["x"] == ["0-1", "2-3"]
    assert [len(r) for r in scan["values"]] == [2] * len(scan["units"])
    layer = scan["units"][0]
    iv = (Intervention("zero", layer, "skip_in", "all", {}, steps=[2, 3]) if part == "skip" else
          Intervention("bypass", layer, {"block": "block_out", "attn": "attn_out"}[part], "all", {"part": part}, steps=[2, 3]))
    base = D.sample(**RUN).xs[-1]
    hand = D.sample(extra=[iv], **RUN).xs[-1]
    assert scan["values"][0][1] == pytest.approx(float((hand - base).pow(2).mean().sqrt()), abs=1e-7)
    assert scan["values"][0][1] > 0
    assert not STACK.stack


def test_bad_ranges():
    for name, bad in [("denoise", {"n_images": 17}), ("denoise", {"steps": 0}), ("step_lens", {"show": 1}),
                      ("feature_maps", {"k": 0}), ("block_scan", {"step_groups": 0})]:
        with pytest.raises(ValueError):
            registry.TOOLS[name].Inputs(**bad)
    with pytest.raises(ValueError, match="only 2 steps"):
        run("block_scan", steps=2, step_groups=4)


def test_cancel():
    job = registry.Job(id="t", tool="block_scan")
    ctx = registry.Ctx(job)
    log = ctx.log
    ctx.log = lambda m: (log(m), job.stop())          # cancel after the first cell
    spec = registry.TOOLS["block_scan"]
    out = []

    def work():
        registry._HERE.job = job
        try:
            spec.fn(spec.Inputs(**RUN), ctx)
        except registry.Cancelled:
            out.append("cancelled")
        finally:
            job.unhook()

    t = threading.Thread(target=work)
    t.start()
    t.join(120)
    assert out == ["cancelled"] and not STACK.stack
    assert 0 < job.progress < 1


def test_run_tool_and_wrong_kind(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    res = registry.run_tool("denoise", RUN)                # long tool: a job
    job = registry.JOBS[res["job"]]
    import time
    while job.status == "running":
        time.sleep(.05)
    assert job.status == "done", job.log

    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<unk>").save_pretrained(tmp_path)
    GPT2LMHeadModel(GPT2Config(vocab_size=2, n_embd=16, n_layer=1, n_head=2)).save_pretrained(tmp_path)
    SESSION.load(str(tmp_path), device="cpu", dtype="float32")
    assert SESSION.kind == "lm"
    for name in ("denoise", "step_lens", "feature_maps", "block_scan"):
        res = registry.run_tool(name, {})
        job = registry.JOBS[res["job"]]
        while job.status == "running":
            time.sleep(.05)
        assert job.status == "error" and "works on" in job.log[-1], job.log
