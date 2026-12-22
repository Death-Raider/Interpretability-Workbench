"""patch_trajectory on the tiny random LLaVA (conftest.py), CPU, plus its pure helpers.

    .venv\\Scripts\\python -m pytest tests/test_patch_trajectory.py -q
"""
import numpy as np
import pytest
import torch

from intr_wrkbnch.core.gen import forward
from intr_wrkbnch.core.hooks import STACK
from intr_wrkbnch.core.visacts import norm_outliers, run_active, token_of_patch
from intr_wrkbnch.tools.vision_trajectory import far_apart, parse_patches

PROMPT = "<image>\nWhat is in this picture?"
VIS_KEYS = [(0, "vis_resid_pre"), (0, "vis_resid_post"), (1, "vis_resid_post")]


@pytest.fixture
def S(vlm, iwb, test_image):
    iwb.set_image(str(test_image))
    return vlm["session"]


def run(iwb, **kw):
    return iwb.run("patch_trajectory", prompt=PROMPT, **kw)


def norm_levels(xs):
    """The hand computation: mean over non-outlier patches removed, divided by their RMS distance to it."""
    out = []
    for x in xs:
        x = x.double()
        n = x.norm(dim=-1)
        ok = n <= 4 * float(np.median(n.numpy()))
        m = x[ok].mean(0)
        s = (x[ok] - m).pow(2).sum(-1).mean().sqrt()
        out.append(((x - m) / s, ok))
    return out


def by_hand(levels, idx):
    """Exact PCA (SVD) of the non-outlier rows of all levels -> (levels, 3) coordinates of the mean of patches idx."""
    rows = torch.cat([z[ok] for z, ok in levels])
    V = torch.linalg.svd(rows - rows.mean(0), full_matrices=False).Vh[:3].T
    v = torch.stack([z[idx].mean(0) for z, _ in levels]) @ V
    return v.numpy()


def same_up_to_sign(a, b, tol=1e-3):
    a, b = np.asarray(a, float), np.asarray(b, float)
    for j in range(3):
        sign = 1 if np.dot(a[:, j], b[:, j]) >= 0 else -1
        np.testing.assert_allclose(a[:, j], sign * b[:, j], atol=tol)


def test_values_equal_hand_computation_and_box_is_average(S, iwb):
    r = run(iwb, patches="1,2; 0-1,0-1", use_stack=False)
    d = r.data
    assert d["kind"] == "patch" and d["grid"] == [4, 4] and d["vis_levels"] == ["emb", "V0", "V1"] and len(d["lm_layers"]) == 28
    assert [p["patches"] for p in d["paths"]] == [[[1, 2]], [[0, 0], [0, 1], [1, 0], [1, 1]]]

    got, _ = run_active(VIS_KEYS, use_stack=False)
    vis = norm_levels([got[k] for k in VIS_KEYS])
    same_up_to_sign(d["paths"][0]["vis"], by_hand(vis, [6]))
    same_up_to_sign(d["paths"][1]["vis"], by_hand(vis, [0, 1, 4, 5]))

    _, cap, toks = forward(PROMPT, use_stack=False, chat=True, capture=[(l, "resid_post") for l in range(28)])
    pos = [i for i, t in enumerate(toks) if t.startswith("<img")]
    lm = norm_levels([cap[(l, "resid_post")][pos] for l in range(28)])
    same_up_to_sign(d["paths"][0]["lm"], by_hand(lm, [6]))
    same_up_to_sign(d["paths"][1]["lm"], by_hand(lm, [0, 1, 4, 5]))

    assert len(d["paths"][0]["lens"]) == 28 and len(d["paths"][0]["lens"][0]) == 3
    assert len(d["ev_vis"]) == 3 and 0 < sum(d["ev_vis"]) <= 1 + 1e-6 and 0 < sum(d["ev_lm"]) <= 1 + 1e-6
    assert r.table["columns"][0] == "patch (row, col)"
    assert [row[0] for row in r.table["rows"]] == ["(1, 2)", "(0-1, 0-1)"]
    assert len(r.plots) == 2 and r.text


def test_blank_picks_four_distinct_non_outliers(S, iwb):
    d = run(iwb, patches="", into_lm=False).data
    cells = [tuple(p["patches"][0]) for p in d["paths"]]
    assert len(cells) == 4 and len(set(cells)) == 4
    got, _ = run_active(VIS_KEYS, use_stack=False)
    out = norm_outliers(got[VIS_KEYS[-1]].norm(dim=-1).numpy())
    assert not any(out[r * 4 + c] for r, c in cells)
    assert d["lm_layers"] == [] and d["ev_lm"] is None and all(p["lm"] is None and p["lens"] is None for p in d["paths"])
    assert run(iwb, into_lm=False).data["paths"] == d["paths"]                 # deterministic


def test_far_apart_skips_outliers():
    z = torch.tensor([[0., 0], [100, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    pick = far_apart(z, torch.tensor([True, False, True, True, True, True]))
    assert len(set(pick)) == 4 and 1 not in pick


def test_stack_edit_at_a_vision_block_changes_only_from_there_on(S, iwb):
    iwb.run("stack_add", kind="zero", layers="1", site="vis_mlp_out", positions="all")
    d = run(iwb, patches="1,2", compare_stack=True).data
    plain, edited = d["paths"]
    assert plain["stack"] is False and edited["stack"] is True and plain["color"] == edited["color"]
    np.testing.assert_allclose(plain["vis"][:2], edited["vis"][:2], atol=1e-5)          # emb and V0: untouched
    assert np.abs(np.array(plain["vis"][2]) - np.array(edited["vis"][2])).max() > 1e-3
    STACK.clear()


def test_hooks_left_clean(S, iwb):
    a = run(iwb, patches="1,2").data["paths"]
    b = run(iwb, patches="1,2").data["paths"]
    assert a == b


def test_patches_in_another_grid(S, iwb):
    d = run(iwb, patches="1,0", grid="2,2", into_lm=False).data
    assert d["paths"][0]["patches"] == [[2, 0], [2, 1], [3, 0], [3, 1]]


def test_parse_and_token_mapping():
    assert parse_patches("1,2; 0-1,3", (4, 4)) == [(1, 1, 2, 2), (0, 1, 3, 3)]
    assert token_of_patch(5, (4, 4), (4, 4), 16, 16) == 5
    assert token_of_patch(10, (4, 4), (2, 2), 16, 4) == 3          # patch (2, 2) -> the cell it falls in
    assert token_of_patch(3, (4, 4), (2, 2), 16, 4) == 1


@pytest.mark.parametrize("bad, msg", [("4,0", "outside"), ("a,b", "cannot read"), ("2-1,0", "backwards"),
                                      ("0,0;" * 7, "at most 6")])
def test_bad_patches(S, iwb, bad, msg):
    with pytest.raises(Exception, match=msg):
        run(iwb, patches=bad, into_lm=False)


def test_prompt_without_image_and_no_image(S, iwb, test_image):
    with pytest.raises(Exception, match="no image"):
        iwb.run("patch_trajectory", prompt="just text")
    iwb.set_image(None)
    try:
        with pytest.raises(Exception, match="no image"):
            run(iwb)
    finally:
        iwb.set_image(str(test_image))


def test_saved_set(S, iwb):
    r = run(iwb, patches="1,2")
    s = iwb.run("save_trajectories", run_ids=str(r.run_id), name="pt")
    assert s.data["kinds"] == ["patch"] and s.data["layers"] == 28


def test_text_model_error(monkeypatch, S, iwb):
    monkeypatch.setattr(type(S), "is_vlm", property(lambda self: False))
    with pytest.raises(Exception, match="text-only"):
        iwb.run("patch_trajectory")
