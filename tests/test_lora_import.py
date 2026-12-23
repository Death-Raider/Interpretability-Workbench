"""Importing Hugging Face PEFT LoRAs: the workbench must give exactly peft's numbers (tiny random models, CPU, fp32).

    .venv\\Scripts\\python -m pytest tests/test_lora_import.py -q
"""
import copy
import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from conftest import TOK

pytest.importorskip("peft")
from peft import LoraConfig, PeftModel, get_peft_model                      # noqa: E402

from intr_wrkbnch.core import db, persist                                   # noqa: E402
from intr_wrkbnch.core import lora as LR                                    # noqa: E402
from intr_wrkbnch.core.conditions import condition                          # noqa: E402
from intr_wrkbnch.core.session import SESSION                               # noqa: E402

TARGETS = ["q_proj", "o_proj", "down_proj"]
SHAPE = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             head_dim=8, tie_word_embeddings=False, initializer_range=0.15, pad_token_id=151643, bos_token_id=151643,
             eos_token_id=151645)


# ---------------------------------------------------------------- building
def _save_model(kind: str, out: str, **over):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{TOK} tokenizer is not in the local HF cache ({type(e).__name__})")
    torch.manual_seed(0)
    cfg = AutoConfig.for_model(kind, **{**SHAPE, "vocab_size": len(tok), **over})
    AutoModelForCausalLM.from_config(cfg).save_pretrained(out)
    tok.save_pretrained(out)
    return out


def _plain(path):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").eval()


def _randomize(pm, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)


def _make_adapter(model_dir, out, seed=1, **cfg):
    """A real PEFT adapter with random non-zero B on disk; returns (peft's logits with it, the base logits)."""
    m = _plain(model_dir)
    with torch.no_grad():
        base = m(IDS).logits.clone()
    torch.manual_seed(seed)
    pm = get_peft_model(m, LoraConfig(**{"r": 4, "lora_alpha": 8, "target_modules": TARGETS, **cfg})).eval()
    _randomize(pm, seed)
    pm.save_pretrained(out)
    with torch.no_grad():
        return pm(IDS).logits.clone(), base


def _logits():
    with torch.no_grad():
        return SESSION.model(input_ids=IDS).logits.clone()


def _load(iwb, path):
    iwb.run("load_model", source=str(path), device="cpu", dtype="float32")


IDS = torch.tensor([[785, 6722, 315, 9625, 374, 100, 7, 42]])


@pytest.fixture(autouse=True)
def _clean():
    yield
    LR.remove()


@pytest.fixture(scope="module", params=["olmo3", "llama", "qwen3"])
def fam(request, tmp_path_factory):
    d = tmp_path_factory.mktemp(request.param)
    model = _save_model(request.param, str(d / "model"))
    ref, base = _make_adapter(model, str(d / "a"), seed=1)
    ref2, _ = _make_adapter(model, str(d / "b"), seed=2, target_modules=["up_proj", "down_proj"], lora_alpha=4)
    return {"model": model, "a": d / "a", "b": d / "b", "ref": ref, "ref2": ref2, "base": base, "dir": d}


@pytest.fixture
def loaded(fam, iwb):
    if SESSION.source != fam["model"]:
        _load(iwb, fam["model"])
    assert torch.equal(_logits(), fam["base"])
    return fam


@pytest.fixture(scope="module")
def llama(tmp_path_factory):
    d = tmp_path_factory.mktemp("one_llama")
    model = _save_model("llama", str(d / "model"))
    ref, base = _make_adapter(model, str(d / "a"))
    return {"model": model, "a": d / "a", "ref": ref, "base": base, "dir": d}


@pytest.fixture
def on_llama(llama, iwb):
    if SESSION.source != llama["model"]:
        _load(iwb, llama["model"])
    return llama


def _copy(llama, tmp_path, config=None, tensors=None, name="x"):
    out = tmp_path / name
    shutil.copytree(llama["a"], out)
    if config is not None:
        f = out / "adapter_config.json"
        f.write_text(json.dumps({**json.loads(f.read_text()), **config}))
    if tensors is not None:
        f = out / "adapter_model.safetensors"
        save_file(tensors(load_file(str(f))), str(f))
    return out


# ---------------------------------------------------------------- numbers against peft
def test_equals_peft_and_switches(loaded, iwb):
    f = loaded
    a = iwb.lora.add(f["a"])
    assert torch.allclose(_logits(), f["ref"], atol=1e-5, rtol=0) and not torch.allclose(f["ref"], f["base"], atol=1e-3)
    iwb.lora.off(a)
    assert torch.equal(_logits(), f["base"]) and iwb.status()["active_loras"] == [a]
    iwb.lora.on(a)
    for x in (0.5, 2.0, -1.0):
        iwb.lora.strength(a, x)
        pm = PeftModel.from_pretrained(_plain(f["model"]), str(f["a"])).eval()
        for m in pm.modules():
            if hasattr(m, "scale_layer"):
                m.scale_layer(x)
        with torch.no_grad():
            want = pm(IDS).logits
        assert torch.allclose(_logits(), want, atol=1e-5, rtol=0) and not torch.allclose(want, f["ref"], atol=1e-3)
    iwb.lora.strength(a, 1.0)

    b = iwb.lora.add(f["b"])                                      # two at once: both deltas
    pm = PeftModel.from_pretrained(_plain(f["model"]), str(f["a"]), adapter_name="a")
    pm.load_adapter(str(f["b"]), adapter_name="b")
    pm.base_model.set_adapter(["a", "b"])
    with torch.no_grad():
        both = pm.eval()(IDS).logits
    assert torch.allclose(_logits(), both, atol=1e-5, rtol=0)
    iwb.lora.off(a)
    assert torch.allclose(_logits(), f["ref2"], atol=1e-5, rtol=0)
    iwb.lora.remove(a)
    iwb.lora.remove(b)
    assert torch.equal(_logits(), f["base"]) and iwb.lora.list() == []


@pytest.mark.parametrize("cfg", [
    {"use_rslora": True},
    {"rank_pattern": {"layers.1.self_attn.q_proj": 2, "down_proj": 6}, "alpha_pattern": {"model.layers.2.mlp.down_proj": 1, "o_proj": 16}},
    {"use_rslora": True, "rank_pattern": {"q_proj": 2}},
])
def test_scales_are_folded(on_llama, iwb, tmp_path, cfg):
    ref, base = _make_adapter(on_llama["model"], str(tmp_path / "p"), seed=3, **cfg)
    iwb.lora.add(tmp_path / "p")
    assert torch.allclose(_logits(), ref, atol=1e-5, rtol=0) and not torch.allclose(ref, base, atol=1e-3)


# ---------------------------------------------------------------- refusals
@pytest.mark.parametrize("config, why", [
    ({"peft_type": "LOHA"}, "only LORA"), ({"use_dora": True}, "use_dora"), ({"bias": "lora_only"}, "bias"),
    ({"lora_bias": True}, "lora_bias"), ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
    ({"fan_in_fan_out": True}, "fan_in_fan_out"), ({"r": 5}, "says rank 5"),
])
def test_refused_config(on_llama, tmp_path, config, why):
    before = len(db.list_artifacts("lora"))
    with pytest.raises(ValueError, match=why):
        LR.import_peft(_copy(on_llama, tmp_path, config=config))
    assert len(db.list_artifacts("lora")) == before


def _add(t, name, rows=4, cols=32, out=32):
    return {**t, f"base_model.model.{name}.lora_A.weight": torch.zeros(rows, cols),
            f"base_model.model.{name}.lora_B.weight": torch.zeros(out, rows)}


@pytest.mark.parametrize("change, why", [
    (lambda t: _add(t, "model.embed_tokens"), "outside the decoder layers"),
    (lambda t: _add(t, "lm_head"), "outside the decoder layers"),
    (lambda t: _add(t, "model.layers.9.mlp.down_proj"), "not in the loaded model"),
    (lambda t: _add(t, "model.vision_tower.encoder.layers.0.mlp.down_proj"), "not in the loaded model"),
    (lambda t: {**t, "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(4, 8)}, "embedding"),
    (lambda t: {**t, "base_model.model.lm_head.weight": torch.zeros(2, 2)}, "unexpected tensor"),
    (lambda t: {k: v for k, v in t.items() if not k.endswith("0.mlp.down_proj.lora_B.weight")}, "lora_B is missing"),
])
def test_refused_tensors(on_llama, tmp_path, change, why):
    with pytest.raises(ValueError, match=why):
        LR.import_peft(_copy(on_llama, tmp_path, tensors=change))


def test_wrong_shapes_pickle_and_base_name(on_llama, iwb, tmp_path):
    wide = _save_model("llama", str(tmp_path / "wide"), hidden_size=64)
    _make_adapter(wide, str(tmp_path / "w"), seed=4)
    with pytest.raises(ValueError, match="(?s)shapes do not fit.*made for `.*wide`.*is loaded"):
        LR.import_peft(tmp_path / "w")
    p = _copy(on_llama, tmp_path)
    (p / "adapter_model.safetensors").rename(p / "adapter_model.bin")
    with pytest.raises(ValueError, match="pickle"):
        LR.import_peft(p)
    with pytest.raises(Exception, match="pickle"):
        iwb.run("lora_import", source=str(p))
    other = _copy(on_llama, tmp_path, config={"base_model_name_or_path": "somebody/another-model"}, name="other")
    r = iwb.run("lora_import", source=str(other))
    assert "another-model" in r.text and r.data["warnings"]


def test_old_prefix_and_default_adapter_name(on_llama, tmp_path):
    rename = lambda t: {k.replace("model.model.layers", "model.model.language_model.layers")
                        .replace(".weight", ".default.weight"): v for k, v in t.items()}
    a = LR.import_peft(_copy(on_llama, tmp_path, tensors=rename))
    LR.apply(a)
    assert torch.allclose(_logits(), on_llama["ref"], atol=1e-5, rtol=0)


# ---------------------------------------------------------------- folders, repos, re-import
def _two_subfolders(llama, tmp_path):
    root = tmp_path / "many"
    for n in ("1-Rq-only", "2-Mt-only"):
        shutil.copytree(llama["a"], root / n)
    return root


def test_subfolders_all_and_reuse(on_llama, iwb, tmp_path):
    root = _two_subfolders(on_llama, tmp_path)
    with pytest.raises(Exception, match="(?s)1-Rq-only, 2-Mt-only"):
        iwb.run("lora_import", source=str(root))
    with pytest.raises(Exception, match="3-no.*it has: 1-Rq-only"):
        iwb.run("lora_import", source=str(root), subfolder="1-Rq-only, 3-no")
    one = iwb.run("lora_import", source=str(root), subfolder="1-Rq-only").artifacts
    both = iwb.run("lora_import", source=str(root), subfolder="all")
    assert both.artifacts[0] == one[0] and len(both.artifacts) == 2 and "already imported" in both.text
    assert iwb.run("lora_import", source=str(root), subfolder="1-Rq-only, 2-Mt-only").artifacts == both.artifacts
    a = db.get_artifact(one[0])
    assert a["name"] == "1-Rq-only" and a["meta"]["mode"] == "imported" and a["meta"]["layers"] == [0, 1, 2]
    assert a["meta"]["rank"] == 4 and a["meta"]["kinds"] == ["down", "o", "q"] and a["meta"]["source"].endswith("1-Rq-only")
    assert iwb.lora.add(root, subfolder=["1-Rq-only", "2-Mt-only"]) == both.artifacts
    assert [x["id"] for x in iwb.lora.list()] == both.artifacts


def _fake_repo(llama, hub):
    snap = hub / "models--me--loras" / "snapshots" / "abc"
    for n in ("1-Rq-only", "2-Mt-only"):
        shutil.copytree(llama["a"], snap / n)
    (hub / "models--me--loras" / "refs").mkdir()
    (hub / "models--me--loras" / "refs" / "main").write_text("abc")
    return snap


def test_repo_from_cache_offline(on_llama, tmp_path, monkeypatch):
    import huggingface_hub
    snap = _fake_repo(on_llama, tmp_path)
    monkeypatch.setattr(LR, "_hub_cache", lambda: tmp_path)

    def offline(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", offline)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    items, warns = LR.resolve_peft("me/loras", "2-Mt-only")
    assert items == [(snap / "2-Mt-only", "me/loras / 2-Mt-only")] and not warns
    items, warns = LR.resolve_peft("https://huggingface.co/me/loras", "all")
    assert [p.name for p, _ in items] == ["1-Rq-only", "2-Mt-only"] and "already downloaded" in warns[0]
    with pytest.raises(ValueError, match="1-Rq-only, 2-Mt-only"):
        LR.resolve_peft("me/loras")
    with pytest.raises(ValueError, match="could not be read"):
        LR.resolve_peft("me/nothing")


def test_repo_downloads_only_the_adapter_files(on_llama, tmp_path, monkeypatch):
    import huggingface_hub
    got = []
    repo = ["README.md", "model.safetensors", "x/adapter_config.json", "x/adapter_model.safetensors", "x/optimizer.pt",
            "y/adapter_config.json", "y/adapter_model.bin"]

    def fetch(repo_id, filename, subfolder=None, revision=None):
        got.append((subfolder, filename, revision))
        out = tmp_path / "snapshots" / "c0" / subfolder
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(on_llama["a"] / filename, out / filename)
        return str(out / filename)
    monkeypatch.setattr(LR, "_hub_cache", lambda: tmp_path / "empty")
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, r: repo)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    items, _ = LR.resolve_peft("me/loras", "x")
    assert got == [("x", "adapter_config.json", None), ("x", "adapter_model.safetensors", "c0")]
    assert LR.import_many(items)[0][1] is False
    with pytest.raises(ValueError, match="pickle"):
        LR.resolve_peft("me/loras", "all")


# ---------------------------------------------------------------- state: tool, caches, conditions, restarts
def test_tool_actions_and_cache_key(on_llama, iwb):
    from intr_wrkbnch import server
    a = LR.import_peft(on_llama["a"])
    with pytest.raises(Exception, match="not attached"):
        iwb.run("lora_apply", action="disable", lora=a)
    seen = []
    old, LR.on_change = LR.on_change, lambda: seen.append(1)
    try:
        keys = [server._model_state()]
        iwb.run("lora_apply", action="apply", lora=a)
        keys.append(server._model_state())
        iwb.lora.off(a)
        keys.append(server._model_state())
        iwb.lora.strength(a, 0.25)
        keys.append(server._model_state())
        assert len(set(keys)) == 4 and len(seen) == 3
        s = server.status()
        assert s["active_loras"] == [a] and s["lora_state"] == [{"id": a, "name": "a", "enabled": False, "strength": 0.25}]
        assert "(off)" in iwb.run("lora_apply", action="list").text
        r = iwb.run("generate", prompt="The capital", max_new_tokens=2)
        assert "LoRA" not in r.table["rows"][1][0]                  # off: not named as part of the edited model
        iwb.lora.on(a)
        assert "x0.25" in iwb.run("generate", prompt="The capital", max_new_tokens=2).table["rows"][1][0]
    finally:
        LR.on_change = old
    with pytest.raises(Exception, match="(?i)finite"):
        iwb.lora.strength(a, float("nan"))


@pytest.mark.parametrize("enabled, strength", [(False, 0.5), (True, 2.0)])
def test_condition_runs_at_one_and_restores(on_llama, enabled, strength):
    a = LR.import_peft(on_llama["a"])
    LR.apply(a)
    LR.set_state(a, enabled, strength)
    with condition(f"lora:{a}"):
        assert torch.allclose(_logits(), on_llama["ref"], atol=1e-5, rtol=0)
    with condition("base"):
        assert torch.equal(_logits(), on_llama["base"])
    assert (LR.ACTIVE[a].enabled, LR.ACTIVE[a].strength) == (enabled, strength)


def test_restart_brings_state_back(on_llama, tmp_path, monkeypatch):
    monkeypatch.delenv("WB_RESTORE", raising=False)
    real = persist.path_for
    monkeypatch.setattr(persist, "path_for", lambda src: tmp_path / real(src).name)
    assert persist.enable()
    try:
        a = LR.import_peft(on_llama["a"])
        LR.apply(a)
        LR.set_state(a, False, 0.5)
        persist.flush()
        with persist.quiet():
            LR.remove()
        assert persist.restore()["loras"] == 1
        assert (LR.ACTIVE[a].enabled, LR.ACTIVE[a].strength) == (False, 0.5)
        path = persist.path_for(SESSION.source)                     # a file written before 1.1: ids only
        old = torch.load(str(path), weights_only=True)
        del old["lora_state"]
        torch.save(old, str(path))
        with persist.quiet():
            LR.remove()
        assert persist.restore()["loras"] == 1
        assert (LR.ACTIVE[a].enabled, LR.ACTIVE[a].strength) == (True, 1.0)
    finally:
        persist.disable()


def test_text_adapter_on_a_vision_language_model(tiny_llava_dir, iwb, tmp_path):
    _load(iwb, tiny_llava_dir)
    cfg = copy.deepcopy(SESSION.cfg)
    d, out = cfg.hidden_size, "model.layers.3.mlp.down_proj"
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, cfg.intermediate_size, generator=g) * 0.1, torch.randn(d, 2, generator=g) * 0.1

    def write(name, names):
        p = tmp_path / name
        p.mkdir()
        (p / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2, "bias": "none"}))
        save_file({f"base_model.model.{n}.lora_{k}.weight": (a if k == "A" else b).clone() for n in names for k in "AB"},
                  str(p / "adapter_model.safetensors"))
        return p
    aid = LR.import_peft(write("text", [out]))
    assert db.get_artifact(aid)["meta"]["modules"] == ["model.language_model.layers.3.mlp.down_proj"]
    before = _logits()
    mod = dict(SESSION.model.named_modules())["model.language_model.layers.3.mlp.down_proj"]
    with torch.no_grad():
        kept = mod.weight.clone()
        mod.weight += b @ a
        want = _logits()
        mod.weight.copy_(kept)
    LR.apply(aid)
    assert torch.allclose(_logits(), want, atol=1e-5, rtol=0) and not torch.allclose(want, before, atol=1e-3)
    for bad in ("model.vision_tower.vision_model.encoder.layers.0.mlp.fc1", "vision_tower.vision_model.encoder.layers.0.mlp.fc1"):
        with pytest.raises(ValueError, match="outside the decoder layers|not in the loaded model"):
            LR.import_peft(write(bad.split(".")[0] + "_v", [bad]))
