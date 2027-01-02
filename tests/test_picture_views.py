"""The inspect views on image models (docs/PLAN_JOIN.md, 2.0.3): attention from one place, size per layer and step, places
as points, and one place through layers or steps. Tiny random UNets and a tiny random Qwen-Image transformer, CPU only.
Run:  .venv\\Scripts\\python -m pytest tests/test_picture_views.py -q
"""
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers")

from intr_wrkbnch.core import db, registry  # noqa: E402
from intr_wrkbnch.core import picture_acts as PA  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from test_dit import files  # noqa: E402,F401
from test_picture_sae import dirs, model, prompts, tool  # noqa: E402,F401


def kw(m):
    return {**m["kw"], "seed": 3}


def lines(m, n=2):
    return "\n".join(p or "x" for p in prompts(m, n))       # the UNet without a prompt ignores the text


def test_attention(model):
    res = tool("attention", prompt=lines(model, 1), layer=-1, **kw(model))
    d = res["data"]
    maps = torch.tensor(d["attention"])
    total = maps.flatten(1).sum(1) + torch.tensor(d.get("words", [0.0] * len(maps)))
    assert len(maps) == d["n_heads"] and torch.allclose(total, torch.ones(len(maps)), atol=1e-4)
    assert d["place"] == [d["grid"][0] // 2, d["grid"][1] // 2] and res["plots"] and len(res["table"]["rows"]) == len(maps)
    other = tool("attention", prompt=lines(model, 1), layer=-1, place="0,0", heads="0", record="0", **kw(model))["data"]
    assert other["place"] == [0, 0] and other["step"] == 0 and len(other["attention"]) == 1
    with pytest.raises(ValueError, match="place"):
        tool("attention", prompt=lines(model, 1), layer=-1, place="99,0", **kw(model))
    if SESSION.has_units:
        bare = next(l for l in range(SESSION.n_layers) if not hasattr(SESSION.layers[l], "attn"))
        with pytest.raises(ValueError, match="no self-attention: use one of"):
            tool("attention", prompt=lines(model, 1), layer=bare, **kw(model))


def test_layer_stats(model):
    res = tool("layer_stats", prompt=lines(model, 1), **kw(model))
    d = res["data"]
    assert len(d["norm"]) == SESSION.n_layers == len(res["table"]["rows"]) and d["steps"] == [0, 1, 2, 3]
    prompt = "" if model["name"] == "plain" else prompts(model, 1)[0]
    for l in (0, model["point"][0], SESSION.n_layers - 1):
        X, refs, info = PA.collect([prompt], [(l, "resid_post")], **kw(model), use_stack=True)
        for j, s in enumerate(d["steps"]):
            want = float(X[refs[:, 1] == s, 0].float().norm(dim=-1).mean())
            assert d["norm"][l][j] == pytest.approx(want, rel=2e-2)


def test_activation_pca(model):
    res = tool("activation_pca_3d", prompts=lines(model), layers=str(model["point"][0]), **kw(model))
    cloud = res["plots"][0]["data"]
    assert len(cloud) == 2 and len(cloud[0]["marker"]["color"]) == len(cloud[0]["x"]) > 3
    assert tool("activation_pca_3d", prompts=lines(model), layers="", **kw(model))["plots"]


def test_trajectory_along_steps_saves_and_reloads(model):
    res = registry.run_tool("layer_trajectory_3d", {"prompts": lines(model), "along": "steps", **kw(model)})
    assert res["status"] == "done", res.get("error")
    d = res["data"]
    assert d["layers"] == 4 and [len(p["pcs"]) for p in d["paths"]] == [4, 4]
    rid = res["run_id"]
    saved = tool("save_trajectories", run_ids=str(rid), name="views")
    item = json.loads((Path(db.get_artifact(saved["artifacts"][0])["path"]) / "set.json")
                      .read_text(encoding="utf-8"))["items"][0]
    assert item["kind"] == "traj" and item["data"] == json.loads(json.dumps(d))


def test_trajectory_through_layers(model):
    if model["name"] == "dit":
        res = tool("layer_trajectory_3d", prompts=lines(model), place="1,1", **kw(model))
        assert res["data"]["layers"] == SESSION.n_layers and res["data"]["place"] == [1, 1]
        return
    shapes = {}
    for u in SESSION.unet_units():
        shapes.setdefault((u["ch_out"], tuple(u["hw"])), []).append(SESSION.unet_units().index(u))
    assert len(shapes) > 1                                          # mixed widths
    res = tool("layer_trajectory_3d", prompts=lines(model), **kw(model))
    assert res["data"]["layers"] == max(map(len, shapes.values())) and "Left out" in res["text"]
    one_each = ",".join(str(v[0]) for v in shapes.values())
    with pytest.raises(ValueError, match="pick layers of one of these sets"):
        tool("layer_trajectory_3d", prompts=lines(model), layers=one_each, **kw(model))


def test_trajectory_compares_the_stack(model):
    tool("stack_add", kind="scale", layers="0", site="attn_out" if model["name"] == "dit" else "block_out", factor=0.0)
    res = tool("layer_trajectory_3d", prompts=lines(model, 1), along="steps", layer=0, compare_stack=True, **kw(model))
    assert len(res["data"]["paths"]) == 2 and max(res["data"]["divergence_per_layer"][0]) > 0
