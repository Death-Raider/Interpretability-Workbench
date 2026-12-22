"""The four dictionary trainers: same seed = same weights, another seed = other weights, global RNG left alone.
Runs on the tiny random LLaVA of conftest.py (CPU).  .venv\\Scripts\\python -m pytest tests/test_seed.py -q"""
import pytest
import torch
from safetensors.torch import load_file

SMALL = dict(n_texts=40, max_tokens=300, steps=8, expansion=1, k=4, batch=32, confirm=True, dataset="seed_texts")


@pytest.fixture(scope="module")
def acts(vlm, iwb):
    words = "cat dog sun rain tree river stone bird fish road hill lake star moon leaf".split()
    text = "\n".join(f"The {a} sat near the {b} and looked at the {c} for a while."
                     for i, a in enumerate(words) for b, c in [(words[(i + j) % 15], words[(i + 2 * j + 1) % 15]) for j in range(1, 9)])
    iwb.run("dataset_paste", name="seed_texts", kind="corpus", text=text)
    return iwb.run("collect_activations", dataset="seed_texts", layer=5, max_texts=20).artifacts[0]


def _weights(aid):
    from intr_wrkbnch.core import db
    a = db.get_artifact(aid)
    out = {f"{p.name}:{k}": v for p in sorted(__import__("pathlib").Path(a["path"]).glob("*.safetensors"))
           if p.name != "feat_stats.safetensors" for k, v in load_file(str(p)).items()}
    assert out
    return out, a["meta"]


@pytest.mark.parametrize("tool,inputs", [
    # enough epochs for a dead-feature resample, so those draws are covered too
    ("train_sae", dict(expansion=8, k=2, epochs=6, batch=64, resample_every=1, device="cpu")),
    ("train_transcoder", dict(SMALL, layer=5)),
    ("train_crosscoder", dict(SMALL, sources="4 resid_post base\n6 resid_post base")),
    ("train_clt", dict(SMALL, layers="4-5")),
])
def test_seed(iwb, acts, tool, inputs):
    if tool == "train_sae":
        inputs = dict(inputs, acts=acts)
    runs = []
    for seed in (0, 0, 1):
        torch.manual_seed(1234 + len(runs))          # the global state differs before every run: it must not matter
        before = torch.get_rng_state()
        res = iwb.run(tool, seed=seed, **inputs)
        assert torch.equal(before, torch.get_rng_state()), f"{tool} moved the global RNG"
        w, meta = _weights(res.artifacts[0])
        assert meta["seed"] == seed
        runs.append(w)
    a, b, c = runs
    assert a.keys() == b.keys() == c.keys()
    assert all(torch.equal(a[k], b[k]) for k in a), f"{tool}: same seed, different weights"
    assert any(not torch.equal(a[k], c[k]) for k in a), f"{tool}: another seed changed nothing"
