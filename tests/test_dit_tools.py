"""Tools for text-to-image transformers (tools/dit_tools.py), on the tiny random model of tests/test_dit.py. CPU only.
Run:  .venv\\Scripts\\python -m pytest tests/test_dit_tools.py -q
"""
import base64
import io
import json
import time

import numpy as np
import pytest
import torch
from PIL import Image
from test_dit import BLOCKS, PROMPT, clean, files, loaded, tool  # noqa: F401  (pytest fixtures)

from intr_wrkbnch.core import dit, registry
from intr_wrkbnch.core.hooks import STACK, Intervention

RUN = {"prompt": PROMPT, "steps": 3}


def picture(plot):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(plot["data"][0]["source"].split(",")[1]))))


def test_registered():
    for name in ("text_to_image", "dit_step_lens", "word_maps", "dit_block_scan"):
        spec = registry.TOOLS[name]
        kinds = ("dit",) if name == "dit_block_scan" else ("dit", "unet")        # the others also take text UNets
        assert spec.group == "Text to image" and spec.kinds == kinds and spec.long


def test_text_to_image(loaded):
    a, b = tool("text_to_image", **RUN), tool("text_to_image", **RUN)
    assert np.array_equal(picture(a["plots"][0]), picture(b["plots"][0])) and len(a["plots"]) == 1
    assert picture(a["plots"][0]).shape == (64, 64, 3)                      # the tiny VAE scales by 4
    assert dit.LAST.prompt == PROMPT and dit.LAST.steps == 3 and dit.frame(-1, "plain") is None
    plain = dit.LAST.xs[-1]
    STACK.add(Intervention("zero", 1, "mlp_out", "all", {}))
    c = tool("text_to_image", **RUN)
    assert c["data"]["stack_edits"] == 1 and c["data"]["rms_difference"] > 0 and len(c["plots"]) == 2
    assert picture(c["plots"][0]).shape == (64, 129, 3)                     # two pictures and a gap
    assert torch.equal(dit.LAST.plain, plain) and dit.frame(-1, "plain")[:4] == b"\x89PNG"
    off = tool("text_to_image", **RUN, compare_stack=False)
    assert dit.LAST.plain is None and "compare_stack is off" in off["text"]


def test_step_lens(loaded):
    dit.LAST = None
    res = tool("dit_step_lens")                                            # makes a run with the default prompt
    assert dit.LAST.steps == 12 and res["data"]["steps_shown"] == [0, 2, 4, 7, 9, 11]
    assert picture(res["plots"][0]).shape == (64, 6 * 65 - 1, 3) and len(res["data"]["rms_to_final"]) == 12
    assert res["data"]["rms_to_final"][-1] < 1e-3
    version = dit.VERSION
    res = tool("dit_step_lens", at="0,3-4")
    assert res["data"]["steps_shown"] == [0, 3, 4] and len(res["table"]["rows"]) == 3 and dit.VERSION == version
    with pytest.raises(ValueError, match="out of range"):
        tool("dit_step_lens", at="12")
    with pytest.raises(ValueError, match="steps must look like"):
        tool("dit_step_lens", at="x")


def test_word_maps(loaded):
    tool("text_to_image", **RUN)
    T = len(dit.LAST.tokens)
    res = tool("word_maps")
    d = res["data"]
    assert d["tokens"] == list(range(T)) and d["blocks"] == list(range(BLOCKS)) and d["steps"] == [0, 1, 2]
    assert np.shape(d["maps"]) == (T, 16, 16) and len(res["table"]["rows"]) == T and "not that it caused" in res["text"]
    want = sum(dit.attention(s, list(range(BLOCKS)))["maps"] for s in range(3)) / 3
    assert np.allclose(d["maps"], want.numpy(), atol=1e-6)
    per_block = torch.stack([dit.attention(1, [l])["maps"].mean((1, 2)) for l in range(BLOCKS)])
    one = tool("word_maps", at="1")["data"]
    assert one["strongest"] == per_block.argmax(0).tolist() and np.allclose(one["share"], per_block.mean(0).numpy(), atol=1e-6)
    got = tool("word_maps", words="fox,0-1", blocks="1-2", at="0")["data"]
    assert got["words"][0] == "fox" and got["tokens"][1:] == [0, 1] and got["blocks"] == [1, 2]
    for kw, msg in (({"words": "zebra"}, "no token 'zebra'"), ({"words": "99"}, "prompt tokens are"),
                    ({"blocks": "7"}, "out of range"), ({"at": "3"}, "out of range")):
        with pytest.raises(ValueError, match=msg):
            tool("word_maps", **kw)


def test_block_scan(loaded):
    tool("text_to_image", **RUN)
    kept, version = dit.LAST, dit.VERSION
    kw = {"prompt": PROMPT, "steps": 3, "stride": 2}
    plan = tool("dit_block_scan", **kw)
    assert "ESTIMATE" in plan["text"] and plan["data"]["pictures"] == 6 and "plots" not in plan
    res = tool("dit_block_scan", confirm=True, **kw)
    scan = res["data"]["scan"]
    assert scan["blocks"] == [0, 2] and scan["groups"] == [[0], [1], [2]] and np.shape(scan["values"]) == (2, 3)
    assert len(res["table"]["rows"]) == 6 and dit.LAST is kept and dit.VERSION == version and not STACK.stack

    def final():
        return dit.sample(PROMPT, size=256, steps=3).xs[-1]

    base = final()
    STACK.add(Intervention("bypass", 2, "resid_post", "all", {"part": "block"}, steps=[1]))
    assert scan["values"][1][1] == pytest.approx(float((final() - base).pow(2).mean().sqrt()), rel=1e-5)
    STACK.clear()
    for part in ("attn", "mlp"):
        got = tool("dit_block_scan", part=part, confirm=True, **kw)["data"]["scan"]["values"]
        STACK.add(Intervention("zero", 0, f"{part}_out", "all", {}, steps=[0]))
        assert got[0][0] == pytest.approx(float((final() - base).pow(2).mean().sqrt()), rel=1e-5)
        STACK.clear()


@pytest.mark.parametrize("name,inputs", [("text_to_image", {"size": 300}), ("text_to_image", {"steps": 0}),
                                         ("dit_block_scan", {"steps": 2}), ("dit_block_scan", {"stride": 0}),
                                         ("dit_block_scan", {"part": "skip"})])
def test_refused_inputs(name, inputs):
    with pytest.raises(ValueError, match=next(iter(inputs))):
        registry.TOOLS[name].Inputs(**inputs)


def test_results_are_json(loaded):
    res = registry.run_tool("text_to_image", RUN)                            # through the job runner
    job = registry.JOBS[res["job"]]
    for _ in range(600):
        if job.status != "running":
            break
        time.sleep(.1)
    assert job.status == "done", job.log
    json.dumps(registry.get_run(res["run_id"])["result"], allow_nan=False)
