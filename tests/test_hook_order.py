"""Edits on one site apply in Stack order and a capture at that site sees them, on every kind of site (output hooks once ran backwards).

    .venv\\Scripts\\python -m pytest tests/test_hook_order.py -q
"""
import pytest
import torch

from test_patch_vlm import SIZES, _load, picture

TEXT = ["resid_pre", "resid_post", "attn_out", "mlp_in", "mlp_out", "attn_heads", "mlp_neurons"]
VISION = ["vis_resid_pre", "vis_resid_post", "vis_attn_out", "vis_mlp_in", "vis_mlp_out", "vis_attn_heads", "vis_mlp_neurons", "proj_out"]


@pytest.fixture
def vlm(iwb, tiny_llava_dir):
    S = _load(iwb, str(tiny_llava_dir))
    iwb.set_image(picture(SIZES["wide"]))
    return S


def _capture(site, ivs):
    from intr_wrkbnch.core import visacts
    from intr_wrkbnch.core.gen import forward
    from intr_wrkbnch.core.hooks import STACK
    if site in TEXT:
        return forward("The capital of France is", use_stack=False, extra=ivs, capture=[(0, site)])[1][(0, site)]
    for iv in ivs:
        STACK.add(iv)
    return visacts.run_active([(0, site)], use_stack=True)[0][(0, site)]


@pytest.mark.parametrize("site", TEXT + VISION)
def test_edits_in_order_and_seen_by_the_capture(vlm, site):
    from intr_wrkbnch.core.hooks import Intervention
    a = Intervention("set_dims", 0, site, "all", {"dims": [1], "values": [7.0]})
    b = Intervention("scale", 0, site, "all", {"factor": 0.5, "dims": [1]})
    x = _capture(site, [a, b])
    assert torch.allclose(x[:, 1], torch.full_like(x[:, 1], 3.5))          # 7, then halved; backwards it would be 7


def test_bypass_is_seen_and_other_hooks_still_come_after(vlm):
    from intr_wrkbnch.core.hooks import STACK, Intervention
    assert not _capture("mlp_out", [Intervention("bypass", 0, "mlp_out", "all", {"part": "mlp"})]).any()
    seen = []
    mod = vlm.module_for(0, "mlp_out")
    h = mod.register_forward_hook(lambda _m, _a, out: seen.append((out[0] if isinstance(out, tuple) else out).detach()))
    try:
        _capture("mlp_out", [Intervention("zero", 0, "mlp_out", "all", {"dims": None})])
    finally:
        h.remove()
    assert len(seen) == 1 and not seen[0].any()
    assert not STACK._own_hooks and not mod._forward_hooks
