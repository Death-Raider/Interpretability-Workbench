"""core/pictures.py and the four steering tools on pictures (docs/PLAN_JOIN.md), on the tiny models of test_text_unet,
test_unet_core and test_dit. CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_picture_steer.py -q
"""
import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")

import test_dit  # noqa: E402
import test_text_unet as T  # noqa: E402
import test_unet_core  # noqa: E402
from intr_wrkbnch.core import diffusion as D  # noqa: E402
from intr_wrkbnch.core import dit, parts  # noqa: E402
from intr_wrkbnch.core import pictures as PI  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.registry import TOOLS  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402

files = test_dit.files
SET = {"text": {"steps": 4, "size": 64, "guidance": 3.0, "seed": 3}, "plain": {"steps": 4, "seed": 3},
       "dit": {"steps": 4, "size": 256, "guidance": 4.0, "seed": 3}}


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    from diffusers import DDPMScheduler, UNet2DModel
    text = T.save_pipeline(tmp_path_factory.mktemp("sd") / "tiny")
    plain = tmp_path_factory.mktemp("unet")
    torch.manual_seed(0)
    UNet2DModel(sample_size=16, in_channels=3, out_channels=3, block_out_channels=(32, 64), layers_per_block=1,
                norm_num_groups=8, attention_head_dim=8, down_block_types=("DownBlock2D", "AttnDownBlock2D"),
                up_block_types=("AttnUpBlock2D", "UpBlock2D")).save_pretrained(plain)
    DDPMScheduler().save_pretrained(plain)
    return {"text": text, "plain": str(plain)}


@pytest.fixture(params=["text", "plain", "dit"])
def model(request):
    STACK.clear()
    kind = request.param
    path = request.getfixturevalue("files")["model"] if kind == "dit" else request.getfixturevalue("dirs")[kind]
    if SESSION.source != path:
        SESSION.load(path, device="cpu", dtype="float32", run=True)
    D.reset()
    if kind == "dit":
        dit.reset()
    yield kind
    STACK.clear()


def tool(name, **inputs):
    return test_dit.tool(name, **inputs)


def prompt(kind):
    return "" if kind == "plain" else "a red cat"


def render(kind, **kw):
    return PI.render(prompt(kind), **{**SET[kind], **kw})


def kept_run(kind):
    return dit.LAST if kind == "dit" else D.LAST


def version():
    return D.VERSION, dit.VERSION


def keep_a_run(kind):
    """The run the 3D view shows."""
    if kind == "dit":
        dit.sample("another", size=256, steps=2, seed=9, keep=True)
    else:
        D.sample(steps=2, seed=9, keep=True, **({"prompt": "dog", "size": 64} if kind == "text" else {}))
    return kept_run(kind), version()


def layer(kind):
    return 1 if kind == "dit" else 2


def width(kind):
    return SESSION.site_dim("resid_post", layer(kind))


def curve(kind, **kw):
    return tool("steer_curve", direction="random:1", layers=str(layer(kind)), curve="30", prompt=prompt(kind),
                **SET[kind], **kw)


def test_render_equals_the_picture_tool(model):
    run, v = keep_a_run(model)
    shot = render(model)
    assert kept_run(model) is run and version() == v          # the 3D view's run is untouched
    if model == "plain":
        tool("denoise", seed=3, steps=4)
        want = D.to_uint8(D.LAST.xs[-1][0])
    else:
        given = {k: v for k, v in SET[model].items() if model == "dit" or k != "size"}     # 64 px is the model's own
        res = tool("text_to_image", prompt=prompt(model), **given)
        from intr_wrkbnch.tools.diffusion_tools import _picture
        want = None
        assert _picture(torch.from_numpy(shot.picture).permute(2, 0, 1).float() / 127.5 - 1, "result")["data"][0]["source"] \
            == res["plots"][0]["data"][0]["source"]
    if want is not None:
        assert np.array_equal(shot.picture, want)
    assert PI.change(shot.picture, shot.picture) == 0


def test_coefficient_zero_is_the_plain_picture(model):
    res = tool("steer_sweep", direction="random:1", layers=str(layer(model)), coefs="0,2", prompt=prompt(model), **SET[model])
    assert res["data"]["changes"][0] == 0 and res["data"]["changes"][1] > 0 and res["data"]["norm_ref"]
    assert not STACK.stack
    zero = Intervention("add", layer(model), "resid_post", "all", {"vector": torch.ones(width(model)), "coef": 0.0})
    assert np.array_equal(render(model, extra=[zero]).picture, render(model).picture)


def test_pushed_curve_gives_the_shown_picture(model):
    run, v = keep_a_run(model)
    res = curve(model)
    assert kept_run(model) is run and version() == v
    assert res["data"]["change"] > 0 and len(STACK.stack) == 1
    assert STACK.stack[0].positions == ("image" if model == "dit" else "all")
    shown = res["plots"][0]["data"][0]["source"]
    again = PI.strip([render(model, use_stack=False), render(model)], ["plain", "steered"], "t")["data"][0]["source"]
    assert again == shown


def effect(kind):
    return tool("edit_effect", prompt=prompt(kind), **SET[kind])["data"]


def test_edit_effect(model):
    run, v = keep_a_run(model)
    got = effect(model)
    assert got["change"] == 0 and got["n_active"] == 0 and all(x == 0 for row in got["resid_change"] for x in row)
    at = layer(model)
    STACK.add(Intervention("add", at, "resid_post", "all", {"vector": torch.ones(width(model)), "coef": 300.0}, steps=[2, 3]))
    got = effect(model)
    grid = got["resid_change"]
    assert kept_run(model) is run and version() == v
    assert len(grid) == SESSION.n_layers and len(grid[0]) == 4
    assert all(row[:2] == [0, 0] for row in grid) and grid[at][2] > 0 and got["change"] > 0
    if model != "plain":                                      # the other two parts edited too
        STACK.add(Intervention("scale", 1, "resid_post", "all", {"factor": 3.0}, part="text"))
        STACK.add(Intervention("scale", 2, "block_out", "all", {"factor": 3.0}, part="vae"))
        both = effect(model)
        assert both["resid_change"][at][0] > 0               # the embeddings changed: every step differs
        base, edited = render(model, use_stack=False), render(model)
        assert both["change"] == PI.change(base.picture, edited.picture) > 0
        assert parts.key("vae")


def test_make_direction(model):
    def make(**kw):
        return tool("make_direction", source="two prompts", prompt_a="a red cat", prompt_b="a dog", layer=layer(model),
                    **SET[model], **kw)

    if model == "plain":
        with pytest.raises(ValueError, match="no prompt"):
            make()
        return
    run, v = keep_a_run(model)
    res = make()
    assert kept_run(model) is run and version() == v
    spec = res["data"]["direction"]
    assert 0 < res["data"]["natural"] == res["data"]["layers"][str(layer(model))]["natural"] and f"layer {layer(model)}" in res["text"]
    from intr_wrkbnch.core.vectors import resolve_direction
    assert resolve_direction(spec, width=width(model)).numel() == width(model)
    assert tool("steer_sweep", direction=spec, layers=str(layer(model)), coefs="1", prompt=prompt(model),
                **SET[model])["data"]["changes"][0] > 0
    if model == "text":
        other = next(l for l in range(SESSION.n_layers) if SESSION.site_dim("resid_post", l) != width(model))
        with pytest.raises(ValueError, match="width"):
            tool("steer_curve", direction=spec, layers=str(other), prompt="a", **SET[model])
        with pytest.raises(ValueError, match="different widths"):
            tool("steer_curve", direction=spec, layers=f"{layer(model)},{other}", prompt="a", **SET[model])
        several = make(more_layers=str(other))               # layers of two widths, one vector each
        assert len(several["artifacts"]) == 2


def test_tool_kinds_and_form():
    for name in ("make_direction", "steer_curve", "steer_sweep", "edit_effect"):
        assert set(TOOLS[name].kinds) == {"lm", "unet", "dit"} and TOOLS[name].video is False
    on = {k: v.get("on") for k, v in TOOLS["steer_sweep"].Inputs.model_json_schema()["properties"].items()}
    assert on["seed"] == on["steps"] == "picture" and on["max_new_tokens"] == on["chat"] == "lm" and on["prompt"] is None
