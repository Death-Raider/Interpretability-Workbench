"""Model files in the session, view only: open, structure, the weight endpoints, parts, the refusals, the folders. Tiny files written here.
Run:  .venv\\Scripts\\python -m pytest tests/test_modelfile_session.py -q
"""
import base64
import os

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from intr_wrkbnch import tools  # noqa: F401
from intr_wrkbnch.core import persist
from intr_wrkbnch.core.hooks import STACK, Intervention
from intr_wrkbnch.core.registry import TOOLS, run_tool
from intr_wrkbnch.core.session import SESSION
from intr_wrkbnch.core.structure import structure
from intr_wrkbnch.server import app

client = TestClient(app, raise_server_exceptions=False)
NEEDS_RUN = "can be looked at but not run"


def _tensors():
    torch.manual_seed(0)
    t = {"img_in.weight": torch.randn(8, 4), "img_in.alpha": torch.tensor(2.0), "table": torch.randn(1, 6, 8)}
    for i in range(3):
        p = f"transformer_blocks.{i}."
        for n in ("attn.to_q", "attn.to_k", "attn.to_out.0", "ff.net.0.proj"):
            t[p + n + ".weight"] = torch.randn(8, 8)
        t[p + "attn.to_q.bias"] = torch.randn(8)
        t[p + "norm1.weight"] = torch.randn(12)
    for i in range(2):
        t[f"refiner.{i}.attn.to_q.weight"] = torch.randn(4, 4)
    return t


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    save_file(_tensors(), str(d / "tiny_image.safetensors"))
    return d


@pytest.fixture
def path(folder):
    p = str(folder / "tiny_image.safetensors")
    res = run_tool("load_model", {"source": p})
    res = _wait(res)
    assert res["status"] == "done", res.get("error")
    yield p
    SESSION.unload()


def _wait(res):
    from intr_wrkbnch.core.registry import JOBS, get_run
    if "job" not in res:
        return res
    import time
    job = JOBS[res["job"]]
    while job.status == "running":
        time.sleep(.02)
    return {**get_run(res["run_id"])["result"], "status": job.status}


def get(url, **params):
    r = client.get(url, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def arr(b64, dtype=np.float16):
    return np.frombuffer(base64.b64decode(b64), dtype=dtype)


def test_open_and_info(path):
    info = SESSION.info()
    assert SESSION.kind == "file" and info["kind"] == "file" and info["view_only"] and info["device"] == "disk"
    assert info["part"] == "transformer_blocks" and info["n_layers"] == 3 == SESSION.n_layers and info["d_model"] == 8
    assert info["dtype"] == "f32" and [p["id"] for p in info["parts"]] == ["transformer_blocks", "refiner"]
    assert SESSION.tok is None and not SESSION.is_vlm
    assert get("/api/status")["model"]["kind"] == "file"
    assert get("/api/activity")["n_layers"] == 3
    assert [c["value"] for c in get("/api/choices/layers")] == [0, 1, 2]
    assert [c["value"] for c in get("/api/choices/parts")] == ["transformer_blocks", "refiner"]
    get("/api/choices/sites")
    res = run_tool("model_info", {})
    assert res["status"] == "done" and "view only" in res["text"] and res["table"]["rows"][0][:2] == ["transformer_blocks", 3]
    assert not persist.has_state() and persist.restore() is None


def test_structure(path):
    s = get("/api/model/structure")
    assert s["kind"] == "file" and s["part"] == "transformer_blocks" and len(s["layers"]) == 3
    groups = {g["name"]: g for g in s["layers"][1]["modules"]}
    assert {"attn", "mlp", "norm"} <= set(groups)
    kids = {c["name"]: c for c in groups["attn"]["children"]}
    assert set(kids) == {"attn.to_q", "attn.to_k", "attn.to_out.0"}
    assert kids["attn.to_q"]["params"] == {"weight": [8, 8], "bias": [8]}
    assert kids["attn.to_q"]["tensors"]["weight"] == "transformer_blocks.1.attn.to_q.weight"
    assert kids["attn.to_q"]["fmt"]["weight"] == "f32"
    assert {r["name"] for r in s["rest"]} >= {"img_in.weight", "table", "refiner.0.attn.to_q.weight"}


def test_weight_endpoints(path):
    t = _tensors()
    want = t["transformer_blocks.1.attn.to_q.weight"]
    for name in ("model.layers.1.attn.to_q.weight", "transformer_blocks.1.attn.to_q.weight"):
        r = get("/api/model/tensor", name=name, r0=2, c0=1, rows=3, cols=4)
        assert r["shape"] == [8, 8] and r["dtype"] == "f32" and np.allclose(r["values"], want[2:5, 1:5])
        assert r["stats"]["max"] == pytest.approx(float(want.max()))
    for _ in range(2):              # the second window reads only its rows
        r = get("/api/model/tensor_img", name="model.layers.1.attn.to_q.weight", r0=1, c0=2, rows=3, cols=3)
        assert np.allclose(arr(r["b64"]).reshape(3, 3), want[1:4, 2:5], atol=1e-2) and r["view"] == [8, 8] and r["n_experts"] is None
    big = get("/api/model/tensor_img", name="model.layers.1.attn.to_q.weight", maxpx=16, mode="mean", thr=0.5)
    assert (big["h"], big["w"]) == (8, 8) and "frac" in big
    top = get("/api/model/tensor_top", name="model.layers.1.attn.to_q.weight", k=2)
    i = int(want.abs().argmax())
    assert top["weights"][0][:2] == [i // 8, i % 8]
    vec = get("/api/model/tensor_img", name="model.layers.0.norm.norm1.weight")
    assert vec["view"] == [3, 4] and vec["shape"] == [12]
    assert get("/api/model/tensor", name="model.layers.0.norm.norm1.weight")["values"][0] == pytest.approx(t["transformer_blocks.0.norm1.weight"].tolist())
    one = get("/api/model/tensor_img", name="img_in.alpha", rows=1, cols=1)
    assert one["view"] == [1, 1] and one["shape"] == [] and get("/api/model/tensor_img", name="img_in.alpha")["shape"] == []
    three = get("/api/model/tensor_img", name="table")
    assert three["view"] == [6, 8] and three["shape"] == [1, 6, 8]
    assert client.get("/api/model/tensor", params={"name": "nope"}).status_code == 400


def test_part_switch(path):
    r = client.post("/api/model/part", json={"part": "refiner"})
    assert r.status_code == 200 and r.json()["n_layers"] == 2
    assert structure()["part"] == "refiner" and len(structure()["layers"]) == 2
    assert get("/api/model/tensor", name="model.layers.1.attn.to_q.weight")["shape"] == [4, 4]
    assert client.post("/api/model/part", json={"part": "nope"}).status_code == 400
    res = run_tool("model_file_part", {"part": "transformer_blocks"})
    assert res["status"] == "done" and res["data"]["n_layers"] == 3


def test_refusals(path):
    res = _wait(run_tool("generate", {}))
    assert res["status"] == "error" and "needs a model that can run; tiny_image.safetensors is open for viewing only" in res["error"]
    for name, spec in TOOLS.items():
        if spec.needs_model and spec.kinds and "file" not in spec.kinds:
            with pytest.raises(RuntimeError, match="viewing only"):
                spec.check_kind()
    with pytest.raises(RuntimeError, match="viewing only"):
        STACK.add(Intervention("zero", 0, "mlp_out", "all", {}))
    for use in (SESSION.require, lambda: SESSION.layers, lambda: STACK.run().__enter__()):
        with pytest.raises(RuntimeError, match=NEEDS_RUN):
            use()
    assert not STACK.stack
    for url in ("act_img", "site_out?layer=0", "unit_tokens?layer=0&unit=0", "resid_img", "resid_seq", "moe_routing",
                "moe_expert_act?layer=0", "vis_site_out?layer=0", "vis_unit_map?layer=0&unit=0", "vis_act_img", "vis_resid"):
        r = client.get("/api/model/" + url)
        assert r.status_code == 400 and NEEDS_RUN in r.text and "Traceback" not in r.text, (url, r.text)
    for url in ("/api/resid_norm?layer=0", "/api/diffusion/state", "/api/diffusion/maps"):
        r = client.get(url)
        assert r.status_code == 400 and NEEDS_RUN in r.text, (url, r.text)
    assert client.get("/api/model/image").status_code == 404


def test_file_report(path):
    res = _wait(run_tool("file_report", {}))
    assert res["status"] == "done", res.get("error")
    rows = {(r[0], r[1]): r for r in res["table"]["rows"]}
    assert rows["transformer_blocks", "attn"][2:4] == [3, 12] and rows["transformer_blocks", "attn"][6] == "f32"
    assert ("refiner", "attn") in rows and ("(outside the parts)", "") in rows
    heat = res["plots"][0]["data"][0]
    assert len(heat["x"]) == 3 and len(heat["z"]) == len(heat["y"])
    t = _tensors()["transformer_blocks.0.norm1.weight"]
    assert heat["z"][heat["y"].index("norm")][0] == pytest.approx(float(t.square().mean().sqrt()), rel=1e-5)
    assert _wait(run_tool("file_report", {"part": "nope"}))["status"] == "error"


def test_folders(folder, monkeypatch, tmp_path):
    monkeypatch.delenv("WB_MODEL_DIRS", raising=False)
    assert get("/api/modelfiles") == {"folders": [], "files": []}
    r = client.post("/api/modelfiles/folder", json={"path": str(folder)}).json()
    assert r["folders"] == [{"path": str(folder), "source": "user"}]
    assert [f["name"] for f in r["files"]] == ["tiny_image"] and r["files"][0]["n_blocks"] == 3
    res = run_tool("model_folder", {})
    assert res["status"] == "done" and res["table"]["rows"][0][0] == "tiny_image"
    assert client.post("/api/modelfiles/folder", json={"path": str(folder), "remove": True}).json()["folders"] == []
    assert client.post("/api/modelfiles/folder", json={"path": str(folder / "none")}).status_code == 400
    monkeypatch.setenv("WB_MODEL_DIRS", os.pathsep.join([str(folder), str(tmp_path)]))
    assert [f["source"] for f in get("/api/modelfiles")["folders"]] == ["env", "env"]
    assert client.post("/api/modelfiles/folder", json={"path": str(folder), "remove": True}).status_code == 400


def test_bad_file_keeps_the_open_one(path, folder):
    bad = folder.parent / "bad.safetensors"
    bad.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="could not be opened"):
        SESSION.load(str(bad))
    assert SESSION.source == path and SESSION.kind == "file"


def test_then_text_model_and_unet(path, tmp_path):
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("the tokenizer is not in the local HF cache")
    structure()
    mf = SESSION.model
    torch.manual_seed(0)
    lm = tmp_path / "lm"
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2)).save_pretrained(lm)
    tok.save_pretrained(lm)
    info = SESSION.load(str(lm), device="cpu", dtype="float32")
    assert SESSION.kind == "lm" and "kind" not in info and info["n_layers"] == 2 and SESSION.part is None and mf._closed
    assert structure()["layers"][0]["modules"]
    assert get("/api/model/tensor", name="model.layers.0.self_attn.q_proj.weight")["shape"] == [32, 32]
    assert run_tool("file_report", {})
    SESSION.load(path)
    assert SESSION.kind == "file" and SESSION.tok is None and structure()["kind"] == "file"
    diffusers = pytest.importorskip("diffusers")
    unet = tmp_path / "unet"
    diffusers.UNet2DModel(sample_size=16, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8,
                          down_block_types=("DownBlock2D", "AttnDownBlock2D"),
                          up_block_types=("AttnUpBlock2D", "UpBlock2D")).save_pretrained(unet)
    SESSION.load(str(unet), device="cpu")
    assert SESSION.kind == "unet" and structure()["kind"] == "unet" and SESSION.info()["n_layers"] == 10
    SESSION.unload()
    assert SESSION.model is None and SESSION.kind == "lm" and SESSION.part is None
