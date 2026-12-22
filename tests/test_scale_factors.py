"""'scale' with one factor per dim (params factors), on the tiny LLaVA: numbers, persistence, save / load, errors, Python API.

    .venv\\Scripts\\python -m pytest tests/test_scale_factors.py -q
"""
import json

import pytest
import torch

from test_persist import _restart, env  # noqa: F401  (pytest fixture)

DIMS = [11, 2, 5, 7]                       # deliberately not sorted
FACTORS = [0.0, 0.3, -1.7, 2.5]
SITES = ["resid_pre", "resid_post", "attn_out", "mlp_in", "mlp_out", "attn_heads", "mlp_neurons",
         "vis_resid_pre", "vis_resid_post", "vis_attn_out", "vis_mlp_in", "vis_mlp_out", "vis_attn_heads", "vis_mlp_neurons", "proj_out"]
PROMPT = "<image>\nThe capital of France is"


def _run(ivs, site):
    """(logits, activation at layer 1 of `site`) with exactly these edits."""
    from intr_wrkbnch.core.gen import forward
    from intr_wrkbnch.core.hooks import STACK
    STACK.clear()
    for iv in ivs:
        STACK.add(iv)
    logits, cap, _ = forward(PROMPT, use_stack=True, capture=[(_layer(site), site)])
    STACK.clear()
    return logits, cap[(_layer(site), site)]


def _layer(site):
    return 0 if site == "proj_out" else 1


def _iv(site, params, positions="all"):
    from intr_wrkbnch.core.hooks import Intervention
    return Intervention("scale", _layer(site), site, positions, params)


@pytest.mark.parametrize("site", SITES)
def test_factors_equal_single_scales(vlm, site):
    one = _run([_iv(site, {"dims": DIMS, "factors": FACTORS})], site)
    many = _run([_iv(site, {"dims": [d], "factor": f}) for d, f in zip(DIMS, FACTORS)], site)
    assert torch.equal(one[0], many[0]) and torch.equal(one[1], many[1])
    plain = _run([], site)[1]
    rest = [d for d in range(plain.shape[-1]) if d not in DIMS]
    assert torch.equal(one[1][..., rest], plain[..., rest])
    for d, f in zip(DIMS, FACTORS):
        assert torch.equal(one[1][..., d], plain[..., d] * f), d


@pytest.mark.parametrize("positions", ["last", "prompt", "gen", "image", "text", [0, -1]])
def test_positions(vlm, positions):
    one = _run([_iv("mlp_out", {"dims": DIMS, "factors": FACTORS}, positions)], "mlp_out")
    many = _run([_iv("mlp_out", {"dims": [d], "factor": f}, positions) for d, f in zip(DIMS, FACTORS)], "mlp_out")
    assert torch.equal(one[0], many[0]) and torch.equal(one[1], many[1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_unbatched_states_and_dtypes(vlm, dtype):
    """Qwen-VL's vision blocks pass (patches, d); the edit keeps shape and dtype."""
    from intr_wrkbnch.core.hooks import STACK
    h = torch.randn(6, 16, generator=torch.Generator().manual_seed(0)).to(dtype)
    out = STACK._apply(_iv("vis_resid_post", {"dims": DIMS, "factors": FACTORS}), h)
    want = h.clone()
    for d, f in zip(DIMS, FACTORS):
        want[:, d] = (h[:, d].float() * f).to(dtype)
    assert out.dtype == dtype and torch.equal(out, want)


def test_stack_add_and_errors(vlm, iwb):
    from intr_wrkbnch.core.hooks import STACK
    add = lambda **kw: iwb.run("stack_add", **{"kind": "scale", "layers": "1", "site": "mlp_neurons", **kw})
    add(dims="630,69,3", factors="0, 0.5,2")
    add(dims="3,4", factors="0.5")
    add(dims="3", factor=0.5)
    assert [i.params for i in STACK.stack] == [{"dims": [630, 69, 3], "factors": [0.0, 0.5, 2.0]},
                                               {"dims": [3, 4], "factors": [0.5, 0.5]}, {"dims": [3], "factor": 0.5}]
    json.dumps(STACK.describe(), allow_nan=False)
    for kw, msg in [(dict(dims="1,2", factors="1,2,3"), "3 factors for 2 dims"), (dict(dims="", factors="0.5"), "needs dims"),
                    (dict(dims="1,2", factors="nan,1"), "finite"), (dict(dims="1", factors="inf"), "finite"), (dict(dims="1", factors="1e39"), "finite"),
                    (dict(dims="1,2", factors="a,b"), "must be numbers"), (dict(dims="5,5", factors="0,1"), "more than once"),
                    (dict(dims="-1", factors="0"), "0 or larger")]:
        with pytest.raises(Exception, match=msg):
            add(**kw)
    assert len(STACK.stack) == 3


def test_python_api(vlm, iwb):
    got = iwb.stack.push("scale", layers=1, site="mlp_neurons", dims=[11, 802], factors=[0, 0.3])
    assert got[0]["params"] == {"dims": [11, 802], "factors": [0.0, 0.3]}
    got = iwb.stack.push("scale", layers=1, site="mlp_neurons", dims=torch.tensor([1, 2]), factors=torch.tensor([0.5, 2.0]))
    assert got[0]["params"] == {"dims": [1, 2], "factors": [0.5, 2.0]}


def test_save_load_and_pattern_save(vlm, iwb):
    from intr_wrkbnch.core import persist
    from intr_wrkbnch.core.hooks import STACK
    iwb.stack.push("scale", layers=1, site="mlp_neurons", dims=[11, 80], factors=[0, 0.5])
    iwb.stack.push("scale", layers=2, site="mlp_out", dims=[1], factor=0.5)      # the old form beside it
    want = [(i.layer, i.site, i.params, i.label) for i in STACK.stack]
    packed = [persist._plain(persist.pack_item(i)) for i in STACK.stack]          # what the Stack file keeps
    assert [persist.unpack_item(p, {}).params for p in packed] == [w[2] for w in want]
    aid = iwb.run("stack_save", name="both", safety_eval=False).data["artifact"]
    STACK.clear()
    iwb.run("stack_load", stack=aid)
    assert [(i.layer, i.site, i.params, i.label) for i in STACK.stack] == want

    before = [i.id for i in STACK.stack]
    pattern = {"layers": "3", "site": "vis_mlp_neurons", "positions": "all", "dims": "4,9", "factors": "0,2", "label": "pair"}
    aid = iwb.run("stack_save", name="pair", pattern=json.dumps(pattern)).data["artifact"]
    assert [i.id for i in STACK.stack] == before                                  # the live Stack is untouched
    iwb.run("stack_load", stack=aid, replace=True)
    assert [(i.layer, i.site, i.params, i.label) for i in STACK.stack] == [(3, "vis_mlp_neurons", {"dims": [4, 9], "factors": [0.0, 2.0]}, "pair")]


def test_stack_file_survives_a_restart(env):
    STACK, persist = env["STACK"], env["persist"]
    env["iwb"].stack.push("scale", layers=1, site="mlp_neurons", dims=DIMS, factors=FACTORS)
    before = [i.params for i in STACK.stack]
    _restart(env)
    persist.restore()
    assert [i.params for i in STACK.stack] == before == [{"dims": DIMS, "factors": FACTORS}]


def test_pattern_save_replays_as_the_same_pattern(vlm, iwb):
    """History "replay" of a pattern save must save the pattern again, never the whole Stack."""
    import torch as t
    from fastapi.testclient import TestClient

    from intr_wrkbnch import server
    from intr_wrkbnch.core import db
    from intr_wrkbnch.core.hooks import STACK
    iwb.stack.push("zero", layers=2, site="mlp_out")                               # something else on the live Stack
    web = TestClient(server.app)
    pattern = json.dumps({"layers": "1", "site": "mlp_neurons", "positions": "all", "dims": "4,9", "factors": "0,2", "label": "pair"})
    first = web.post("/api/run/stack_save", json={"name": "pair", "safety_eval": False, "pattern": pattern}).json()
    recorded = web.get(f"/api/runs/{first['run_id']}").json()["inputs"]
    assert recorded["pattern"] == pattern
    again = web.post(f"/api/runs/{first['run_id']}/replay").json()
    assert again["data"]["artifact"] != first["data"]["artifact"]
    for res in (first, again):
        items = t.load(db.get_artifact(res["data"]["artifact"], "stack")["path"], weights_only=False)
        assert [(i["kind"], i["params"]) for i in items] == [("scale", {"dims": [4, 9], "factors": [0.0, 2.0]})]
    assert [i.kind for i in STACK.stack] == ["zero"]
