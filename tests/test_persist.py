"""The Stack, the image and LoRAs survive a restart (core/persist.py).

    .venv\\Scripts\\python -m pytest tests/test_persist.py -q
"""
import pytest
import torch

from test_patch_vlm import _load


@pytest.fixture
def env(tiny_llava_dir, test_image, iwb, tmp_path, monkeypatch):
    """The tiny LLaVA with persistence on, saving into a fresh folder."""
    from intr_wrkbnch.core import db, persist
    from intr_wrkbnch.core.hooks import STACK
    from intr_wrkbnch.core.session import SESSION
    monkeypatch.delenv("WB_RESTORE", raising=False)
    real = persist.path_for
    monkeypatch.setattr(persist, "path_for", lambda src: tmp_path / real(src).name)
    _load(iwb, str(tiny_llava_dir))
    STACK.clear()
    assert persist.enable()
    yield {"persist": persist, "STACK": STACK, "SESSION": SESSION, "db": db, "iwb": iwb,
           "dir": str(tiny_llava_dir), "image": str(test_image), "tmp": tmp_path}
    persist.disable()


def _edits(STACK, d=64):
    from intr_wrkbnch.core.hooks import Intervention
    v = torch.randn(d, generator=torch.Generator().manual_seed(1))
    STACK.add(Intervention("add", 3, "resid_post", "all", {"vector": v, "coef": 4.0}, "steer"))
    STACK.add(Intervention("zero", 5, "attn_out", [0, 2], {}, "zeroed"))
    STACK.add(Intervention("scale", 7, "mlp_out", "last", {"factor": 0.5, "dims": [1, 2]}, "scaled"))
    off = STACK.add(Intervention("zero", 2, "mlp_out", "all", {}, "off"))
    STACK.toggle(off.id, False)


def _plain(STACK):
    return [(i.kind, i.layer, i.site, i.positions, i.label, i.enabled) for i in STACK.stack]


def _logits():
    from intr_wrkbnch.core.gen import forward
    return forward("<image>\nThe capital of France is", use_stack=True)[0]


def _restart(env):
    """What a new server process starts from: nothing in memory, the model freshly loaded."""
    env["persist"].flush()
    with env["persist"].quiet():
        env["STACK"].clear()
        env["SESSION"].set_image(None)


def test_stack_and_image_come_back(env):
    STACK, persist = env["STACK"], env["persist"]
    env["iwb"].set_image(env["image"])
    _edits(STACK)
    before, items = _logits(), _plain(STACK)
    _restart(env)
    r = persist.restore()
    assert (r["n"], r["image"], r["skipped"]) == (4, "circle.png", [])
    assert _plain(STACK) == items and env["SESSION"].image_name == "circle.png"
    assert torch.equal(_logits(), before)


def test_missing_sae_is_skipped(env):
    from intr_wrkbnch.core import sae
    from intr_wrkbnch.core.hooks import Intervention
    STACK, persist, db = env["STACK"], env["persist"], env["db"]
    aid = db.add_artifact("gone", "sae", env["SESSION"].source, {}, "")
    obj = object()
    sae._CACHE[aid] = obj
    try:
        STACK.add(Intervention("zero", 1, "resid_post", "all", {}, "kept"))
        STACK.add(Intervention("sae_clamp", 1, "resid_post", "all", {"sae": obj, "feature": 0, "value": 1.0}, "clamp"))
        STACK.add(Intervention("sae_clamp", 1, "resid_post", "all", {"sae": object()}, "unsaveable"))
        _restart(env)
    finally:
        sae._CACHE.pop(aid)
    db.q("DELETE FROM artifacts WHERE id=?", (aid,))
    r = persist.restore()
    assert r["n"] == 1 and len(r["skipped"]) == 1 and "clamp" in r["skipped"][0]
    assert [i.label for i in STACK.stack] == ["kept"]


def test_condition_swap_is_not_saved(env):
    from intr_wrkbnch.core.conditions import condition
    from intr_wrkbnch.core.hooks import Intervention
    STACK, persist = env["STACK"], env["persist"]
    _edits(STACK)
    persist.flush()
    with condition("base"):
        STACK.add(Intervention("zero", 1, "resid_post", "all", {}, "temporary"))
        persist.flush()
        assert len(persist._read(env["SESSION"].source)["items"]) == 4
    persist.flush()
    assert [i["label"] for i in persist._read(env["SESSION"].source)["items"]] == ["steer", "zeroed", "scaled", "off"]


def test_load_model_keeps_the_file(env):
    STACK, persist, iwb = env["STACK"], env["persist"], env["iwb"]
    _edits(STACK)                       # not flushed: load_model has to do it
    load = dict(source=env["dir"], device="cpu", dtype="float32")
    res = iwb.run("load_model", **load)
    persist.flush()
    assert not STACK.stack and "restore ticked" in res.text
    assert len(persist._read(env["SESSION"].source)["items"]) == 4
    res = iwb.run("load_model", restore=True, **load)
    assert len(STACK.stack) == 4 and "Brought back 4" in res.text


def test_nothing_written_when_off(env):
    persist = env["persist"]
    persist.disable()
    _edits(env["STACK"])
    env["iwb"].set_image(env["image"])
    persist.flush()
    assert persist.restore() is None and not list(env["tmp"].iterdir())


def test_env_turns_it_off(env, monkeypatch):
    env["persist"].disable()
    monkeypatch.setenv("WB_RESTORE", "0")
    assert not env["persist"].enable()


def test_corrupt_file_does_not_raise(env):
    persist = env["persist"]
    persist.path_for(env["SESSION"].source).write_bytes(b"not a torch file")
    assert not persist.has_state()
    persist.restore_on_start()
    assert persist.RESTORED["n"] == 0 and persist.RESTORED["skipped"]
