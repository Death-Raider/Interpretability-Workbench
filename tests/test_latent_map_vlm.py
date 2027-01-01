"""latent_map on a tiny random LLaVA: the picture is read once, and the map is the same as without that shortcut.
Run:  .venv\\Scripts\\python -m pytest tests/test_latent_map_vlm.py -q
"""
import pytest
import torch

from intr_wrkbnch.core.hooks import STACK
from intr_wrkbnch.core.vae import VAE
from intr_wrkbnch.tools import latent_map as LM
from intr_wrkbnch.tools.sae_tools import _new_artifact_dir
from test_latent_map import SIDES, logged

PROMPT = "<image> The animal in this picture is"


@pytest.fixture
def made(vlm):
    from intr_wrkbnch.core.session import SESSION
    STACK.clear()
    torch.manual_seed(0)
    d = SESSION.d_model
    vae = VAE({"d_in": d, "d_out": d, "d_lat": 8, "hidden": 0, "layer": 2, "in_site": "resid_post", "out_layer": 2,
               "out_site": "resid_post", "outlier_norm": None}).eval().requires_grad_(False)
    aid, folder = _new_artifact_dir("vae", "tiny_vlm", dict(vae.cfg), SESSION.source)
    vae.save(folder)
    return aid


def make(aid, positions, prompt=PROMPT):
    return logged("latent_map", vae=aid, prompt=prompt, grid=5, range=2, positions=positions, **SIDES)["data"]


def test_picture_read_once_gives_the_same_map(made, monkeypatch):
    real, got = LM._read_once, []
    monkeypatch.setattr(LM, "_read_once", lambda *a: got.append(real(*a)) or got[-1])
    fast = make(made, "text")
    assert got[0] is not None
    monkeypatch.setattr(LM, "_read_once", lambda *a: None)
    full = make(made, "text")
    for m in ("latent", "plain"):
        assert torch.allclose(torch.tensor(fast["methods"][m]["kl"]), torch.tensor(full["methods"][m]["kl"]), atol=2e-4)
        assert max(map(max, full["methods"][m]["kl"])) > 1e-3          # the edit does something


def test_positions_pick_picture_or_words(made):
    every, words, picture = (make(made, p)["methods"]["latent"]["kl"] for p in ("all", "text", "image"))
    assert words != picture and every != words
    with pytest.raises(AssertionError, match="touch no token"):
        make(made, "image", prompt="no picture in this prompt")
