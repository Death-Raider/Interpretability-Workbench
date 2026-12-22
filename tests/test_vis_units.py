"""The vision blocks' neuron views (vis_site_out, vis_unit_map, vis_act_img) on the tiny random LLaVA, Qwen2.5-VL, Qwen3-VL and Gemma 4, on CPU.

    .venv\\Scripts\\python -m pytest tests/test_vis_units.py -q
Skipped if the tokenizer / processor are not in the local HF cache.
"""
import base64

import numpy as np
import pytest
import torch
from fastapi import HTTPException

from test_patch_vlm import SIZES, _load, gemma_dir, picture, qwen3_dir, qwen_dir  # noqa: F401  (fixtures)

KINDS = ["llava", "qwen", "qwen3", "gemma"]
SITES = ["vis_mlp_neurons", "vis_attn_heads"]


@pytest.fixture(params=KINDS)
def vis(request, iwb):
    from intr_wrkbnch import server
    k = request.param
    S = _load(iwb, str(request.getfixturevalue("tiny_llava_dir" if k == "llava" else f"{k}_dir")))
    iwb.set_image(picture(SIZES["wide"]))
    server._VIS_UNITS.clear()
    return S


@pytest.fixture
def runs(monkeypatch):
    """Counts the tower runs behind the three endpoints."""
    from intr_wrkbnch.core import visacts
    calls, real = [], visacts.unit_run
    monkeypatch.setattr(visacts, "unit_run", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def _vals(d, dtype=np.float16):
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=dtype).astype(np.float32)


def _truth(layer, site, use_stack=False):
    """(patches, units) in picture order, through visacts' own capture (not the code under test)."""
    from intr_wrkbnch.core import visacts
    return visacts.run_active([(layer, site)], use_stack=use_stack)[0][(layer, site)].numpy()


def _strongest(a):
    return a[np.abs(a).argmax(0), np.arange(a.shape[1])]


def _close(got, want):
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("site", SITES)
def test_values_and_maps_equal_the_captured_activations(vis, runs, site):
    from intr_wrkbnch import server
    for layer in (0, 1):
        A = _truth(layer, site)
        top = server.model_vis_site_out(layer=layer, site=site)
        R, C = top["grid"]
        assert R * C == len(A) and top["n"] == A.shape[1] == vis.site_dim(site)
        assert top["n_heads"] == 4 and top["head_dim"] * 4 == vis.site_dim("vis_attn_heads")
        _close(_vals(top), _strongest(A))
        _close(_vals(server.model_vis_site_out(layer=layer, site=site, patch="mean")), A.mean(0))
        r, c = R - 1, C // 2
        one = server.model_vis_site_out(layer=layer, site=site, patch=f"{r},{c}")
        _close(_vals(one), A[r * C + c])
        u = int(np.abs(A).max(0).argmax())
        m = server.model_vis_unit_map(layer=layer, site=site, unit=u)
        v = _vals(m, np.float32)
        _close(v, A[:, u])
        i = int(np.abs(v).argmax())
        assert m["argmax"] == [i // C, i % C] and m["max"] == pytest.approx(float(v[i]))
        assert m["share"] == pytest.approx(float((np.abs(v) > .5 * abs(v[i])).mean()))
        assert m["p99"] == pytest.approx(float(np.percentile(np.abs(v), 99)), rel=1e-5)
        assert m["max"] == pytest.approx(float(_vals(top)[u]), rel=2e-3)
    assert len(runs) == 1                                     # every block and both sites came from one tower run


def test_projector_output(vis, iwb, runs):
    from intr_wrkbnch import server
    A = _truth(0, "proj_out")
    top = server.model_vis_site_out(layer=0, site="proj_out")
    R, C = top["grid"]
    assert R * C == len(A) and top["n"] == A.shape[1]
    _close(_vals(top), _strongest(A))
    r, c = R - 1, C // 2
    one = server.model_vis_site_out(layer=0, site="proj_out", patch=f"{r},{c}")
    _close(_vals(one), A[r * C + c])
    m = server.model_vis_unit_map(layer=0, site="proj_out", unit=3)
    assert m["grid"] == [R, C] and len(runs) == 1
    _close(_vals(m, np.float32), A[:, 3])
    iwb.run("stack_add", kind="scale", layers="0", site="proj_out", factor=0.0, dims="3", positions=str(one["position"]))
    want = A[:, 3].copy()
    want[r * C + c] = 0
    _close(_vals(server.model_vis_unit_map(layer=0, site="proj_out", unit=3), np.float32), want)
    with pytest.raises(HTTPException):
        server.model_vis_site_out(layer=1, site="proj_out")


def test_first_block_matches_a_plain_hook(vis):
    """Ground truth without our hook machinery: a pre-hook on the module itself sees the same numbers (the patches possibly reordered)."""
    from intr_wrkbnch import server
    from intr_wrkbnch.core import visacts
    for site in SITES:
        seen = []
        h = vis.module_for(0, site).register_forward_pre_hook(lambda _m, a: seen.append(a[0].detach().float().cpu()))
        try:
            visacts.run_active([(0, "vis_resid_post")])
        finally:
            h.remove()
        raw = seen[0].reshape(-1, seen[0].shape[-1])
        n = len(_truth(0, site))
        if len(raw) == n + 1:                                 # CLS
            raw = raw[1:]
        raw = raw[:n]                                         # Gemma 4: padding comes after the real patches
        _close(_vals(server.model_vis_site_out(layer=0, site=site)), _strongest(raw.numpy()))


def test_stack_edits_change_the_values_and_the_cache_notices(vis, iwb, runs):
    from intr_wrkbnch import server
    hd = server.model_vis_site_out(layer=0, site="vis_attn_heads")["head_dim"]
    before = _vals(server.model_vis_site_out(layer=0, site="vis_attn_heads"))
    later = _vals(server.model_vis_site_out(layer=1, site="vis_mlp_neurons"))
    head = list(range(hd, 2 * hd))
    iwb.run("stack_add", kind="scale", layers="0", site="vis_attn_heads", factor=0.0, dims=",".join(map(str, head)))
    after = _vals(server.model_vis_site_out(layer=0, site="vis_attn_heads"))
    assert len(runs) == 2 and np.all(after[head] == 0) and np.any(before[head] != 0)
    _close(np.delete(after, head), np.delete(before, head))
    assert not np.allclose(_vals(server.model_vis_site_out(layer=1, site="vis_mlp_neurons")), later)
    _close(_vals(server.model_vis_site_out(layer=0, site="vis_attn_heads", use_stack=False)), before)


def test_one_patch_edit_hits_exactly_that_patch(vis, iwb):
    from intr_wrkbnch import server
    plain = _truth(0, "vis_mlp_neurons")
    R, C = server.model_vis_site_out(layer=0)["grid"]
    r, c = R - 1, 1
    one = server.model_vis_site_out(layer=0, patch=f"{r},{c}")
    iwb.run("stack_add", kind="scale", layers="0", site="vis_mlp_neurons", factor=0.0, dims="0,3", positions=str(one["position"]))
    edited = _truth(0, "vis_mlp_neurons", use_stack=True)
    want = plain.copy()
    want[r * C + c, [0, 3]] = 0
    _close(edited, want)
    assert np.all(_vals(server.model_vis_site_out(layer=0, patch=f"{r},{c}"))[[0, 3]] == 0)


@pytest.mark.parametrize("cap", [400 << 20, 0])
def test_act_img(vis, runs, monkeypatch, cap):
    from intr_wrkbnch import server
    monkeypatch.setattr(server, "_VIS_UNIT_CAP", cap)
    d = server.model_vis_act_img()
    assert len(d["layers"]) == 2 and len(runs) == 1
    for layer, row in enumerate(d["layers"]):
        for site in SITES:
            want = server._pool_abs(torch.tensor(_strongest(_truth(layer, site))))       # tiny model: nothing is pooled
            _close(_vals(row[site]), want)
        assert row["vis_attn_heads"]["n_heads"] == 4 and row["vis_attn_heads"]["head_dim"] * 4 == row["vis_attn_heads"]["n"]
    from intr_wrkbnch.core import visacts
    proj = visacts.run_active([(0, "proj_out")])[0][(0, "proj_out")].numpy()
    _close(_vals(d["proj"]), _strongest(proj))
    server.model_vis_site_out(layer=1)
    assert len(runs) == (1 if cap else 2)                     # over the limit: only the strongest values were kept
    server.model_vis_act_img()
    assert len(runs) == (1 if cap else 2)
    if not cap:
        assert set(server._VIS_UNITS["A"]) == {(1, s) for s in SITES} | {(0, "proj_out")}


def test_pooling_keeps_the_largest_entries():
    from intr_wrkbnch import server
    v = torch.zeros(5000)
    v[7], v[4999] = -3.0, 2.0
    a = server._pool_abs(v)
    assert len(a) <= 2048 and a.min() == -3 and a.max() == 2


def test_bad_inputs(vis, iwb):
    from intr_wrkbnch import server
    R, C = server.model_vis_site_out(layer=0)["grid"]
    for kw in ({"layer": 2}, {"layer": -1}, {"layer": 0, "site": "vis_mlp_out"}, {"layer": 0, "patch": "median"},
               {"layer": 0, "patch": f"{R},0"}, {"layer": 0, "patch": "1"}):
        with pytest.raises(HTTPException) as e:
            server.model_vis_site_out(**kw)
        assert e.value.status_code == 400, kw
    for unit in (-1, 10 ** 6):
        with pytest.raises(HTTPException) as e:
            server.model_vis_unit_map(layer=0, unit=unit)
        assert e.value.status_code == 400
    iwb.set_image(None)
    for fn in (lambda: server.model_vis_site_out(layer=0), lambda: server.model_vis_unit_map(layer=0, unit=0), server.model_vis_act_img):
        with pytest.raises(HTTPException) as e:
            fn()
        assert e.value.status_code == 400 and "image" in e.value.detail
