"""latent_map and latent_pick (docs/VAE.md) on the tiny random Llama of test_vae_steer.
Run:  .venv\\Scripts\\python -m pytest tests/test_latent_map.py -q
"""
import pytest
import torch

from intr_wrkbnch.core import registry
from intr_wrkbnch.core.gen import forward
from intr_wrkbnch.core.hooks import STACK
from intr_wrkbnch.core.sae import load_artifact
from test_vae import PROMPT, logits, run
from test_vae_steer import made  # noqa: F401  the loaded tiny model and its saved VAEs

KEY = (1, "resid_post")
SIDES = dict(source="two prompts", prompt_a="the river and the garden", prompt_b="a letter about winter music")


def logged(tool, **inputs):
    """Through the run log, as the server does, so that latent_pick finds the map. Both tools run in this thread."""
    spec = registry.TOOLS[tool]
    was, spec.long = spec.long, False
    try:
        res = registry.run_tool(tool, inputs)
    finally:
        spec.long = was
    assert res["status"] == "done", res.get("error")
    return res


@pytest.fixture(scope="module")
def mapped(made):  # noqa: F811
    res = logged("latent_map", vae=made["same"], prompt=PROMPT, target="city", foil="stone", grid=5, range=2, **SIDES)
    return res, res["data"]


def cell_probs(d, method, j, i):
    return [(w, p) for w, p in d["methods"][method]["top"][j][i]]


def next_probs(extra):
    return torch.log_softmax(forward(PROMPT, use_stack=False, extra=extra)[0][-1], -1).exp()


def ids_of(d):
    from intr_wrkbnch.core.session import SESSION
    return {SESSION.tok.decode([t]): t for t in range(len(SESSION.tok))}


def pick_iv(run_id, x, y, method):
    run("latent_pick", run=run_id, x=x, y=y, method=method, what="add to Stack")
    iv = STACK.stack[-1]
    STACK.remove(iv.id)
    return iv


def test_centre_is_unedited(mapped):
    res, d = mapped
    base = next_probs([])
    p, t = base.topk(5)
    for name in ("latent", "plain"):
        assert d["methods"][name]["top"][2][2] == d["base"]["top"]
        assert d["methods"][name]["kl"][2][2] == 0 and d["methods"][name]["score"][2][2] == d["base"]["score"]
    assert d["values"] == [-2, -1, 0, 1, 2] and d["size"][2][2] == 0
    assert [q for _, q in d["base"]["top"]] == [round(float(q), 5) for q in p]
    from intr_wrkbnch.core.session import SESSION
    assert [d["words"][w] for w, _ in d["base"]["top"]] == [SESSION.tok.decode([int(i)]) for i in t]
    assert all(v == 0 for v in d["methods"]["plain"]["move"][2][2])
    assert len(res["plots"]) == 2 and "Unedited next word" in res["text"] and "Along x toward A" in res["text"]


@pytest.mark.parametrize("method", ["latent", "plain"])
def test_cell_is_the_stack_edit(mapped, method):
    res, d = mapped
    from intr_wrkbnch.core.session import SESSION
    for j, i in ((0, 0), (1, 4), (4, 2)):
        iv = pick_iv(res["run_id"], d["values"][i], d["values"][j], method)
        assert iv.kind == ("vae_steer" if method == "latent" else "add")
        probs = next_probs([iv])
        for w, q in cell_probs(d, method, j, i):
            ids = [k for k in probs.topk(20).indices.tolist() if SESSION.tok.decode([k]) == d["words"][w]]
            assert ids and float(probs[ids[0]]) == pytest.approx(q, abs=1e-4)


def test_same_size_of_change(mapped):
    res, d = mapped
    enc = SESSION_enc()
    h = logits(enc, capture=[KEY])[1][KEY][0][0]
    for i, j in ((0, 0), (3, 1), (4, 4)):
        sizes = []
        for method in ("latent", "plain"):
            h2 = logits(enc, [pick_iv(res["run_id"], d["values"][i], d["values"][j], method)], capture=[KEY])[1][KEY][0][0]
            sizes.append(float((h2 - h)[1:].norm(dim=-1).mean()))
            assert torch.equal(h2[0], h[0])
        assert sizes[0] == pytest.approx(d["size"][j][i], rel=1e-3) and sizes[1] == pytest.approx(sizes[0], rel=1e-3)


def SESSION_enc():
    from intr_wrkbnch.core.session import SESSION
    return SESSION.encode(PROMPT)


def test_add_and_remove_restore(mapped):
    res, d = mapped
    enc = SESSION_enc()
    plain = logits(enc)
    for method in ("latent", "plain"):
        out = run("latent_pick", run=res["run_id"], x=2, y=1, method=method, what="add to Stack")
        assert [i.id for i in STACK.stack] == [out["data"]["added"]] and not torch.equal(logits(enc), plain)
        STACK.remove(out["data"]["added"])
        assert torch.equal(logits(enc), plain)
        gen = run("latent_pick", run=res["run_id"], x=2, y=1, method=method, max_new_tokens=3)["data"]
        assert isinstance(gen["generation"], str) and not STACK.stack and torch.equal(logits(enc), plain)
    centre = run("latent_pick", run=res["run_id"], max_new_tokens=3)["data"]
    assert centre["generation"] == centre["unedited"]


def test_second_contrast_and_axes(made, mapped):  # noqa: F811
    _, d = mapped
    for name in ("latent", "plain"):
        a, b = (torch.tensor(d["axes"][name][k]) for k in ("x", "y"))
        assert abs(float(a @ b)) < 1e-4 * float(a.norm() * b.norm())
    two = run("latent_map", vae=made["same"], prompt=PROMPT, y_contrast="contrast_sentiment", max_rows=3, grid=5, **SIDES)["data"]
    assert two["y_name"] == "contrast_sentiment" and two["methods"]["latent"]["score"] is None


def test_refusals(made, mapped):  # noqa: F811
    res, _ = mapped
    def refused(match, tool="latent_map", **kw):
        with pytest.raises((ValueError, KeyError), match=match):
            run(tool, **kw)
    refused("input point = output point", vae=made["span"])
    refused("wide", vae=made["wide"])
    refused("odd", vae=made["same"], grid=6)
    refused("needs a target", vae=made["same"], foil="x")
    refused("give a prompt", vae=made["same"], prompt=" ")
    refused("same mean", vae=made["same"], source="two prompts", prompt_a="the city", prompt_b="the city")
    refused("same way", vae=made["same"], max_rows=3, y_contrast="contrast_sentiment")
    refused("no run", tool="latent_pick", run=10 ** 6)
    refused("nothing to add", tool="latent_pick", run=res["run_id"], what="add to Stack")
    assert not STACK.stack
