"""An artifact id of the wrong type is refused by name (it used to fail on the file: "invalid load key", "no such file")."""
import json

import pytest

from intr_wrkbnch.core import db


@pytest.fixture
def lib(monkeypatch):
    rows = {1: "model", 2: "vector", 3: "graph"}
    monkeypatch.setattr(db, "q", lambda sql, args=(), one=False: {"id": args[0], "name": f"x{args[0]}", "type": rows[args[0]],
                                                                  "path": "nowhere", "meta": json.dumps({})} if args[0] in rows else None)


def _loaders():
    from intr_wrkbnch.core import coders, lora, sae, vectors, weights
    from intr_wrkbnch.tools import train
    return {"vector": vectors.load_vector, "sae or transcoder": sae.load_artifact, "crosscoder": coders.load_crosscoder,
            "lora": lora.LoRA.load, "wdir": lambda i: weights.load_wdir(i, 0), "stack": train._load_stack_ivs}


@pytest.mark.parametrize("want", ["vector", "sae or transcoder", "crosscoder", "lora", "wdir", "stack"])
def test_wrong_type_is_named(lib, want):
    with pytest.raises(ValueError, match=f"artifact #1 .x1. is a model, not a {want}"):
        _loaders()[want](1)


def test_right_type_and_missing_id(lib):
    assert db.get_artifact(2, "vector")["name"] == "x2" and db.get_artifact(3)["type"] == "graph"
    with pytest.raises(KeyError):
        db.get_artifact(9, "vector")
