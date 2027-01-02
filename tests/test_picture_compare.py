"""The weight and comparison tools on image models (docs/PLAN_JOIN.md, 2.0.4). Tiny random UNets and a tiny random
Qwen-Image transformer, CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_picture_compare.py -q
"""
import json
import shutil

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("diffusers")

from intr_wrkbnch.core import db, dit, stream  # noqa: E402
from intr_wrkbnch.core import pictures as PI  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.modelfile import ModelFile  # noqa: E402
from intr_wrkbnch.core.registry import TOOLS  # noqa: E402
from intr_wrkbnch.core.rotation import RotationArtifact  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.core.vectors import load_vector, save_vector  # noqa: E402
from test_dit import files  # noqa: E402,F401
from test_picture_sae import dirs, model, tool  # noqa: E402,F401

PROMPTS = "a red cat\na dog\na red dog, a cat\na cat"


def kw(m):
    return {k: v for k, v in m["kw"].items() if k != "steps"}


def pic(m):
    return {**m["kw"], "seed": 1}


def weights():
    """Every weight of the loaded model, as bytes that must not change."""
    out = {n: p.detach().clone() for n, p in SESSION.model.named_parameters()}
    for n, mod in SESSION.model.named_modules():
        if isinstance(mod, stream.StreamLinear):
            out[n] = mod.stored().clone()
    return out


def same(a, b):
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_language_model_defaults_are_marked():
    for name in ("perturb_landscape", "weight_direction", "weight_compare", "weight_diff", "fit_rotation"):
        props = TOOLS[name].schema()["schema"]["properties"]
        for k, p in props.items():
            if "Qwen" in str(p.get("default")):
                assert "picture_default" in p and "Qwen" not in p["picture_default"], (name, k)


def test_difference_to_itself_is_zero(model):
    before = weights()
    d = tool("weight_diff", other=SESSION.source)["data"]
    assert len(d["rel"]) == SESSION.n_layers and max(v for r in d["rel"] for v in r if v is not None) == 0
    with pytest.raises(ValueError, match="another checkpoint"):
        tool("weight_diff")
    same(before, weights())


def test_directions(model):
    before = weights()
    a = tool("weight_direction")["data"]["wdir"]
    assert db.get_artifact(a)["meta"]["source"] == "random:0"
    assert db.get_artifact(a)["meta"]["layers"] == [SESSION.n_layers // 2]
    d = tool("weight_compare", directions=f"wdir:{a}\nrandom:0\nmodel:{SESSION.source}",
             layers=f"0,{SESSION.n_layers // 2}", detail_layer=0)
    cos = d["data"]["cos"]
    assert cos[0] == pytest.approx([1, 1], abs=1e-6) and cos[1] == [0, 0] and d["table"]["rows"]
    assert len(tool("weight_compare")["data"]["pairs"]) == 1
    if model["name"] == "dit":
        with pytest.raises(ValueError, match="Gradients are not available"):
            tool("weight_direction", source="grad", **pic(model))
    else:
        g = tool("weight_direction", source="grad", prompts=PROMPTS, record="1,2", **pic(model))["data"]["wdir"]
        got = tool("weight_compare", directions=f"wdir:{g}\nrandom:0", layers="0")["data"]["cos"]
        assert abs(got[0][0]) < .5 and not any(p.requires_grad and p.grad is not None for p in SESSION.model.parameters())
    same(before, weights())


def test_landscape(model, monkeypatch):
    before = weights()
    if model["name"] == "dit":
        with pytest.raises(ValueError, match="compressed"):
            tool("perturb_landscape")
        return
    land = lambda **k: tool("perturb_landscape", denoise_steps=4, record="1,3", seed=1, **kw(model), **k)  # noqa: E731
    got = land(steps=3, alpha="-0.01,0.01", beta="-0.01,0.01")
    small = got["data"]["change"]
    big = land(steps=3, alpha="-0.3,0.3", beta="-0.3,0.3")["data"]["change"]
    assert small[1][1] < 1e-12 and 0 < small[0][0] < big[0][0] and "0.00e+00" in got["text"]
    assert len(got["plots"]) == 3
    assert len(land(d2="", steps=3, layers="0,1")["data"]["change"][0]) == 3
    same(before, weights())
    calls = []

    def fail(self, *a):                                    # an error inside the grid: the weights come back
        calls.append(1)
        if len(calls) > 2:
            raise ValueError("stop")
        return 0.0
    monkeypatch.setattr(PI.Measure, "change", fail)
    with pytest.raises(ValueError, match="stop"):
        land(steps=3)
    same(before, weights())


def snap(model, **k):
    return tool("snapshot", prompts=PROMPTS, record="1,3", **pic(model), **k)["artifacts"][0]


def test_snapshots_and_cka(model):
    a, b = snap(model), snap(model)
    got = tool("compare_snapshots", snapshot_a=a, snapshot_b=b)
    cka = torch.tensor(got["data"]["cka"])
    assert cka.shape == (SESSION.n_layers,) * 2 and got["data"]["change"] == 0
    assert torch.allclose(cka.diagonal(), torch.ones(SESSION.n_layers), atol=1e-4)
    steps = tool("compare_snapshots", snapshot_a=a, snapshot_b=a, step_a="1", step_b="3")["data"]
    assert steps["change"] > 0
    STACK.add(Intervention("scale", 0, "resid_post", "all", {"factor": .5}))
    c = snap(model, use_stack=True)
    assert tool("compare_snapshots", snapshot_a=a, snapshot_b=c)["data"]["change"] > 0
    STACK.clear()
    with pytest.raises(ValueError, match="recorded the steps"):
        tool("compare_snapshots", snapshot_a=a, snapshot_b=b, step_a="2")

    layer = SESSION.n_layers - 1
    width = SESSION.site_dim("resid_post", layer)
    v = save_vector("v", torch.randn(width), {"layer": layer, "site": "resid_post"})
    res = tool("direction_transfer", snapshot_a=a, snapshot_b=b, vector=v)
    new = res["data"]["vector_id"]
    assert load_vector(new).numel() == width and db.get_artifact(new)["meta"]["layer"] == layer


def test_rotation_of_a_model_onto_itself(model):
    before = weights()
    res = tool("fit_rotation", prompts=PROMPTS, record="1,3", max_rows=600, **pic(model))
    d = res["data"]
    assert max(d["mean_angle_deg"]) < 1 and max(d["dist"].values()) < .02
    assert max(v["mapped"] for v in d["patch_change"].values()) < 1e-6
    ra = RotationArtifact(res["artifacts"][0])
    assert (ra.folder / "spheres.json").exists() and ra.config["model_b"] == "current"
    assert "computed" in tool("rotation_spheres", rotation=ra.id, recompute=True)["text"]
    ref = tool("fit_rotation", prompts=PROMPTS, record="1,3", max_rows=600, model_b=f"model:{SESSION.source}",
               spheres=False, **pic(model))["data"]
    assert max(ref["mean_angle_deg"]) < 1
    STACK.add(Intervention("scale", 0, "resid_post", "all", {"factor": .5}))
    other = tool("fit_rotation", prompts=PROMPTS, record="1,3", max_rows=600, spheres=False, **pic(model))["data"]
    assert max(v["identity"] for v in other["patch_change"].values()) > 0
    STACK.clear()
    assert tool("fit_rotation", mode="adjacent_layers", prompts=PROMPTS, record="1,3", max_rows=600,
                **pic(model))["data"]["layers"]
    same(before, weights())


def test_int8_file_against_its_bf16_original(files, tmp_path):
    SESSION.load(files["model"], device="cpu", dtype="float32", run=True)
    mf = ModelFile(files["model"])
    linear = {n + ".weight" for n, m in files["ref"].named_modules() if isinstance(m, torch.nn.Linear)}
    tensors, conf = {}, {}
    for n in mf.names():
        t = mf.tensor(n).clone()
        if n in linear:
            scale = t.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
            tensors[n] = (t / scale).round().to(torch.int8)
            tensors[n + "_scale"] = scale
            conf[n.removesuffix(".weight")] = {"format": "int8_tensorwise"}
        else:
            tensors[n] = t.contiguous()
    path = tmp_path / "int8.safetensors"
    save_file(tensors, str(path), metadata={"_quantization_metadata": json.dumps({"layers": conf})})
    before = weights()
    d = tool("weight_diff", other=str(path))["data"]
    worst = max(v for r in d["rel"] for v in r if v is not None)
    assert 0 < worst < .02
    got = tool("fit_rotation", model_b=f"model:{path}", prompts=PROMPTS, record="1,3", max_rows=600, spheres=False,
               steps=4, guidance=1.0)["data"]
    assert max(got["patch_change"][l]["identity"] for l in got["patch_change"]) < .01
    same(before, weights())
    shutil.rmtree(tmp_path, ignore_errors=True)
