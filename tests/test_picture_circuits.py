"""The circuit tools on image models (docs/PLAN_JOIN.md, 2.0.3): the change of the prediction, patching, attribution, the
ablation scans, the circuit graph and diff, and the feature graphs. Tiny random UNets and a tiny random Qwen-Image
transformer, CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_picture_circuits.py -q
"""
import pytest
import torch

pytest.importorskip("diffusers")

from intr_wrkbnch.core import pictures as PI  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from test_dit import files  # noqa: E402,F401
from test_picture_sae import _dataset, dirs, model, tool, trained  # noqa: E402,F401

A, B = "a red cat", "a dog"


def run(m):
    return {**m["kw"], "seed": 3}


def prompt(m, text=A):
    return "" if m["name"] == "plain" else text


def last():
    return SESSION.n_layers - 1


def with_prompt(m):
    if m["name"] == "plain":
        with pytest.raises(ValueError, match="takes no prompt"):
            tool("activation_patching", clean=A, corrupt=B, **run(m))
        pytest.skip("patching needs a prompt")


def measure(m, **kw):
    shot = PI.render(prompt(m), seed=3, **m["kw"])
    return PI.Measure(shot.run, None, **kw)


def layer_with(site):
    for l in range(SESSION.n_layers):
        try:
            SESSION.module_for(l, site)
            return l
        except ValueError:
            pass


def test_measure(model):
    m = measure(model)
    assert m([]) == 0 and len(m.steps) == 4
    off = Intervention("zero", layer_with("attn_out"), "attn_out", "all", {})
    assert m([off]) > 0
    part = measure(model, region="0-1,0-1")
    assert part([]) == 0 and part([off]) != m([off]) and int(part.mask.sum()) == 4
    with pytest.raises(ValueError, match="outside"):
        measure(model, region="0,999")


def test_patching_a_prompt_into_itself_moves_nothing(model):
    with_prompt(model)
    got = tool("activation_patching", clean=A, corrupt=A, **run(model))["data"]
    assert max(max(r) for r in got["change"]) < 1e-10 and "same prediction" not in str(got["recovery"])


def test_patching_the_last_layer_goes_all_the_way(model):
    with_prompt(model)
    res = tool("activation_patching", clean=A, corrupt=B, **run(model))
    d = res["data"]
    assert d["layers"][-1] == last() and d["total"][-1] == pytest.approx(1, abs=1e-4)
    assert d["recovery"][-1] == pytest.approx([1] * 4, abs=1e-4) and d["best"] != last() and res["plots"]
    part = tool("activation_patching", clean=A, corrupt=B, region="0-1,0-1", layers=str(last()), **run(model))["data"]
    if model["name"] == "dit":          # a UNet normalises over all places after its last unit, so a region is not exact there
        assert part["total"][0] == pytest.approx(1, abs=1e-4)
    else:
        assert 0 < part["total"][0] <= 1


def test_patched_picture_with_guidance(model):
    """Every step of the patched picture takes A's activation on its own latents; the call without the prompt is left alone."""
    with_prompt(model)
    kw = {**run(model), "guidance": 3.0}
    # prompts of one token count: on a transformer another count rounds differently in the last layers (a pixel level)
    whole = tool("activation_patching", clean=A, corrupt="a red dog", layers=str(last()), **kw)["data"]
    assert whole["patched_to_a"] == 0 and whole["b_to_a"] > 0                  # the last layer everywhere = picture A
    same = tool("activation_patching", clean=B, corrupt=B, layers="0", **kw)["data"]
    assert same["patched_to_a"] == 0                                           # A = B: exactly picture B


def test_attribution_patching(model):
    with_prompt(model)
    if model["name"] == "dit":
        with pytest.raises(ValueError, match="Gradients are not available"):
            tool("attribution_patching", clean=A, corrupt=B, **run(model))
        return
    res = tool("attribution_patching", clean=A, corrupt=B, verify_top=2, **run(model))["data"]
    assert len(res["verify"]) == 2 and len(res["estimate"]) == len(res["layers"])
    # a small part of the way from B to A: the estimate and the real patch agree in sign
    shot = PI.render(B, seed=3, **model["kw"])
    m = PI.Measure(shot.run)
    from intr_wrkbnch.tools import circuit_pictures as CP
    other = CP._other(m.run, A, False)
    l, s = res["verify"][0]["layer"], res["verify"][0]["step"]
    caps, a = m.at(s, [(l, "block_out")], run=other)
    mine = m.at(s, [(l, "block_out")])[0][(l, "block_out")]
    source = CP._places(mine + .01 * (caps[(l, "block_out")] - mine), l, m.run)[0]
    moved = m.at(s, extra=[Intervention("patch", l, "block_out", "all", {"source": source, "picture": True})])[1]
    den = m.parts(m.base[s], a)[0]
    true = 1 - m.parts(moved, a)[0] / den
    assert true == pytest.approx(.01 * res["verify"][0]["estimate"], rel=.15)      # first-order: right for a small step


def test_neuron_attribution(model):
    if model["name"] == "dit":
        with pytest.raises(ValueError, match="Gradients are not available"):
            tool("neuron_attribution", prompt=A, **run(model))
        return
    res = tool("neuron_attribution", prompt=prompt(model), top_k=4, **run(model))["data"]
    assert len(res["top"]) == 4 and res["top"][0]["prediction_change"] > 0
    from intr_wrkbnch.tools import circuit_pictures as CP
    m = measure(model)
    r = res["top"][0]
    true = CP._kept(m.predict([CP._neuron_iv(r["layer"], r["neuron"], .99)]), m) - 1
    assert true * r["estimated_change"] > 0


def test_head_scan_and_head_curve(model):
    res = tool("head_ablation_scan", prompt=prompt(model), push_top=1, **run(model))
    d = res["data"]
    assert d["top"][0]["delta"] > 0 and len(STACK.stack) == 1 and res["plots"] and len(d["picture_change"]) <= 3
    STACK.clear()
    with pytest.raises(ValueError, match="zero"):
        tool("head_ablation_scan", prompt=prompt(model), mode="mean", **run(model))
    l = layer_with("attn_heads")
    heads = SESSION.layers[l].meta["heads"] if SESSION.has_units else SESSION.n_heads
    tool("stack_head_curve", layer=l, factors=",".join(["0"] + ["1"] * (heads - 1)))
    m = measure(model, use_stack=False)
    assert len(STACK.stack) == 1 and m(STACK.stack) == pytest.approx(
        m([Intervention("ablate_heads", l, "attn_heads", "all", {"heads": [0]})]), rel=1e-4)


def test_circuit_graph(model):
    STACK.clear()
    STACK.add(Intervention("scale", 0, "attn_out" if model["name"] != "plain" else "res_out", "all", {"factor": 0.0}))
    saved = tool("stack_save", name="off", safety_eval=False)["artifacts"][0]
    STACK.clear()
    res = tool("circuit_graph", conditions=f"base\nstack:{saved}", clean=prompt(model), top_k=5, **run(model))
    assert "Edges are left out" in res["text"] and res["data"]["stats"] and not STACK.stack
    assert len(res["plots"]) == 4 and any(v for *_, v in res["data"]["nodes"]["base"])


@pytest.mark.parametrize("analysis", ["activation_patching", "head_ablation_scan", "neuron_attribution"])
def test_circuit_diff(model, analysis):
    if analysis == "activation_patching":
        with_prompt(model)
    if analysis == "neuron_attribution" and model["name"] == "dit":
        return
    res = tool("circuit_diff", analysis=analysis, conditions="base\ncurrent", clean=prompt(model), corrupt=prompt(model, B),
               **run(model))
    s = res["data"]["stats"]["current"]
    assert s["overlap"] == s["overlap_of"] and res["plots"]


def test_circuit_diff_has_no_words(model):
    with pytest.raises(ValueError, match="word scores"):
        tool("circuit_diff", analysis="logit_metric", **run(model))


def extra_data(m):
    return {} if m["name"] == "plain" else {"prompts": "a red cat\na dog"}


def test_feature_graph_and_edit(model):
    first, _ = trained(model)
    layer, site = model["point"]
    later = last()
    out = "block_out" if SESSION.has_units else "resid_post"
    at = {"steps": 4, **model["kw"]}
    acts = tool("collect_activations", layer=later, site=out, **({} if model["name"] == "plain" else {"dataset": _dataset()}),
                max_texts=3, **at)["artifacts"][0]
    second = tool("train_sae", acts=acts, expansion=2, k=4, epochs=2, batch=64, device="cpu")["artifacts"][0]
    kw = dict(src_sae=first, dst_sae=second, n_src=3, n_dst=3, max_texts=2, **extra_data(model), **run(model))
    res = tool("feature_graph", **kw)
    gid = res["artifacts"][0]
    assert len(res["data"]["pred_src"]) == 3 and max(res["data"]["pred_src"]) > 0 and len(res["plots"]) == 3
    assert tool("graph_view", graph=gid)["data"]["n_edges_shown"] > 0
    at_place = tool("feature_graph", place="0,0", method="virtual", **kw) if SESSION.site_dim(site, layer) == SESSION.site_dim(
        out, later) else tool("feature_graph", place="0,0", **kw)
    assert at_place["artifacts"]

    src, dst = res["table"]["rows"][0][0], res["table"]["rows"][0][1]
    got = tool("graph_edit", graph=gid, action="clamp_src", feature=src, value=20.0, prompt=prompt(model), **run(model))
    assert got["data"]["prediction_change"] > 0 and got["plots"]
    STACK.clear()
    grids = SESSION.has_units and SESSION.layers[layer].meta["hw"] != SESSION.layers[later].meta["hw"]
    if grids:
        with pytest.raises(ValueError, match="same grid"):
            tool("graph_edit", graph=gid, action="scale_edge", feature=src, feature2=dst,
                 prompt=prompt(model), **run(model))
        assert not STACK.stack
    else:
        f2 = res["table"]["rows"][0][1]
        tool("graph_edit", graph=gid, action="scale_edge", feature=src, feature2=f2, weight=5.0, prompt=prompt(model),
             **run(model))
        assert len(STACK.stack) == 2
    STACK.clear()


def test_clt_graph(model):
    from test_picture_coders import TRAIN, data, short
    if model["name"] == "plain":
        pytest.skip("this tiny UNet has no two neighbouring units whose MLP or resnet inputs have one width")
    if model["name"] == "dit":
        a, b, rng = 0, 2, "0-2"
    else:
        a = next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == "U1.0")
        b, rng = a + 1, f"{a}-{a + 1}"
    clt = tool("train_clt", layers=rng, n_texts=3, max_tokens=500, **data(model), **TRAIN, **short(model))["artifacts"][0]
    res = tool("clt_graph", clt=clt, src_layer=a, dst_layer=b, n_src=2, n_dst=2, max_texts=2, **extra_data(model), **run(model))
    assert res["artifacts"] and len(res["data"]["pred_dst"]) == 2
    tool("graph_edit", graph=res["artifacts"][0], action="clamp_src", feature=res["table"]["rows"][0][0], value=5.0,
         prompt=prompt(model), **run(model))
    STACK.clear()


def test_language_model_forms_keep_their_fields():
    from intr_wrkbnch.core.registry import TOOLS
    for name in ("activation_patching", "circuit_diff", "circuit_graph", "feature_graph", "clt_graph", "graph_edit",
                 "head_ablation_scan", "neuron_attribution", "attribution_patching"):
        props = TOOLS[name].schema()["schema"]["properties"]
        assert "lm" in TOOLS[name].kinds and props["seed"]["on"] == props["region"]["on"] == "picture"
