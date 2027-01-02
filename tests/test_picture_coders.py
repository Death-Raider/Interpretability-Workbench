"""Transcoders, crosscoders and CLTs on image models (docs/PLAN_JOIN.md, 2.0.2): training, the Stack and the browsers.
Tiny random UNets and a tiny random Qwen-Image transformer, CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_picture_coders.py -q
"""
import pytest
import torch

pytest.importorskip("diffusers")

from intr_wrkbnch.core import picture_acts as PA  # noqa: E402
from intr_wrkbnch.core.clt import load_clt  # noqa: E402
from intr_wrkbnch.core.coders import load_crosscoder, mlp_pair  # noqa: E402
from intr_wrkbnch.core.hooks import STACK  # noqa: E402
from intr_wrkbnch.core.sae import load_artifact  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from test_dit import files  # noqa: E402,F401
from test_picture_sae import _dataset, dirs, model, picture, prompts, tool, trained  # noqa: E402,F401

TRAIN = {"k": 4, "expansion": 2, "steps": 20, "batch": 64, "confirm": True}


def data(m):
    return {} if m["name"] == "plain" else {"dataset": _dataset()}


def short(m):
    """The run settings of a tool that keeps `steps` for its training."""
    kw = dict(m["kw"])
    return {"denoise_steps": kw.pop("steps"), **kw}


def layer_of(m):
    """A layer with an MLP or a resnet, whose pictures the tiny model makes at one grid."""
    if m["name"] == "dit":
        return 1
    want = "D0.0" if m["name"] == "text" else "D1.0"
    return next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == want)


def grids(layer):
    meta = SESSION.layers[layer].meta
    return tuple(meta["hw"])


def transcoder(m, **kw):
    return tool("train_transcoder", layer=layer_of(m), n_texts=3, max_tokens=500, **data(m), **TRAIN, **short(m), **kw)


def test_transcoder(model):
    est = tool("train_transcoder", layer=layer_of(model), n_texts=3, k=4, expansion=2,
                                                     batch=64, **data(model), **short(model))
    assert est["data"]["estimate"] and not est.get("artifacts")
    res = transcoder(model)
    aid = res["artifacts"][0]
    tc = load_artifact(aid)
    assert (tc.cfg["in_site"], tc.cfg["out_site"]) == mlp_pair(layer_of(model)) and res["data"]["picture_change_zero"] >= 0

    plain = picture(model)
    STACK.clear()
    tool("stack_add", kind="tc_replace", transcoder=aid)
    assert not torch.equal(picture(model), plain)
    saved = tool("stack_save", name="tc", safety_eval=False)["artifacts"][0]
    want = picture(model)
    STACK.clear()
    tool("stack_load", stack=saved)
    assert torch.equal(picture(model), want)
    STACK.clear()

    rep = tool("transcoder_features", transcoder=aid, n=2, max_texts=3, ablate_texts=2, **data(model), **model["kw"])
    f = next(iter(rep["data"]["features"]))
    assert rep["data"]["features"][f]["examples"] and rep["data"]["features"][f]["abl_change"] >= 0
    assert any(p["layout"].get("images") for p in rep["plots"])


def test_clamp_to_the_current_value_changes_nothing(model):
    aid = transcoder(model)["artifacts"][0]
    tc = load_artifact(aid)
    li, lo = tc.cfg["layer"], tc.cfg["out_layer"]
    from intr_wrkbnch.core.hooks import Intervention
    plain = picture(model)
    X = PA.collect(prompts(model, 1), [(li, tc.cfg["in_site"])], record=[1], apart=True, **model["kw"])[0][0]
    z = tc.encode(X.float())
    f = int(z.max(0).values.argmax())
    place = int(z[:, f].argmax())
    position = place + (len(__import__("intr_wrkbnch.core.dit", fromlist=["x"]).encode([prompts(model, 1)[0]])[0][0])
                        if model["name"] == "dit" else 0)
    STACK.clear()
    STACK.add(Intervention("tc_clamp", lo, tc.cfg["out_site"], [position], {"tc": tc, "feature": f, "value": float(z[place, f])},
                           steps=[1]))
    assert torch.allclose(picture(model), plain, atol=2e-2)
    STACK.clear()


def test_sae_report(model):
    sae, _ = trained(model)
    rep = tool("sae_feature_report", sae=sae, n=2, max_texts=3, ablate=False, **data(model), **model["kw"])
    assert len(rep["table"]["rows"]) == 2


def test_crosscoder_layers_and_stack(model):
    L = layer_of(model)
    site = model["point"][1]
    STACK.clear()
    tool("stack_add", kind="scale", factor=2.0, layers=str(L), site=site)
    res = tool("train_crosscoder", sources=f"{L} {site} base\n{L} {site} current", n_texts=3, max_tokens=500, **data(model),
               **TRAIN, **short(model))
    STACK.clear()
    aid = res["artifacts"][0]
    assert load_crosscoder(aid, "cpu").cfg["modality"] == "picture" and "top ctx 1" in res["table"]["columns"]
    got = tool("crosscoder_features", crosscoder=aid, mode="b_only", n=2)
    assert len(got["table"]["rows"]) == 2 and any(p["layout"].get("images") for p in got["plots"])
    if model["name"] != "plain":
        tool("crosscoder_features", crosscoder=aid, mode="contrast", n=2, dataset_a=_dataset(), dataset_b=_dataset())


def test_clt(model):
    L = layer_of(model)
    rng = {"dit": "0-2", "text": str(L), "plain": str(L)}[model["name"]]
    res = tool("train_clt", layers=rng, n_texts=3, max_tokens=500, **data(model), **TRAIN, **short(model))
    aid = res["artifacts"][0]
    clt = load_clt(aid)
    plain = picture(model)
    STACK.clear()
    tool("stack_add", kind="clt_replace", clt=aid)
    assert not torch.equal(picture(model), plain)
    STACK.clear()
    tool("stack_add", kind="clt_clamp", clt=aid, layers=str(clt.layers[0]), feature=0, value="40")
    assert not torch.equal(picture(model), plain)
    STACK.clear()
    got = tool("clt_features", clt=aid, n=2)
    assert got["table"]["rows"] and any(p["layout"].get("images") for p in got["plots"])
    rep = tool("clt_feature_report", clt=aid, n=1, max_texts=3, ablate_texts=1, **data(model), **model["kw"])
    assert rep["data"]["features"]


def test_points_with_different_grids(model):
    if model["name"] == "dit":
        pytest.skip("every block of a transformer has one grid")
    L = layer_of(model)
    other = next(i for i, u in enumerate(SESSION.unet_units()) if tuple(u["hw"]) != grids(L) and "res_out" in u["sites"])
    with pytest.raises(ValueError, match=r"grid \d+x\d+.*grid \d+x\d+"):
        tool("train_crosscoder", sources=f"{L} block_out base\n{other} block_out base", n_texts=3, **data(model), **TRAIN,
             **short(model))


def test_estimates_and_wrong_conditions(model):
    L, site = layer_of(model), model["point"][1]
    kw = {"n_texts": 3, "k": 4, "expansion": 2, "batch": 64, **data(model), **short(model)}
    for name, inputs in (("train_crosscoder", {"sources": f"{L} {site} base\n{L} {site} current"}), ("train_clt", {"layers": str(L)})):
        res = tool(name, **inputs, **kw)
        assert res["data"]["estimate"] and not res.get("artifacts")
    with pytest.raises(ValueError, match="base, current or stack"):
        tool("train_transcoder", layer=L, condition="lora:1", confirm=True, **kw)


def test_report_makes_each_plain_picture_once(model, monkeypatch):
    from intr_wrkbnch.core import pictures as PI
    aid = transcoder(model)["artifacts"][0]
    seen, render = [], PI.render

    def spy(prompt, **kw):
        shot = render(prompt, **kw)
        seen.append((kw.get("extra"), kw["seed"], shot.picture))
        return shot

    monkeypatch.setattr(PI, "render", spy)
    kw = dict(transcoder=aid, n=3, max_texts=2, ablate_texts=2, **data(model), **model["kw"])
    rep = tool("transcoder_features", **kw)
    assert seen and all(extra for extra, _, _ in seen)              # the plain ones are those of the reading pass
    change = [f["abl_change"] for f in rep["data"]["features"].values() if "abl_change" in f]
    seen.clear()
    again = tool("transcoder_features", use_stack=True, **kw)        # empty Stack: rendered, once per prompt
    assert sum(not extra for extra, _, _ in seen) == len({seed for _, seed, _ in seen})
    assert [f["abl_change"] for f in again["data"]["features"].values() if "abl_change" in f] == pytest.approx(change, abs=2e-2)
