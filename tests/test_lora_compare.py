"""lora_compare without a stack: weight numbers against the brute-force dW, prediction numbers, state restored
(tiny random llama, CPU, fp32).

    .venv\\Scripts\\python -m pytest tests/test_lora_compare.py -q
"""
import pytest
import torch

pytest.importorskip("peft")

from intr_wrkbnch.core import datasets as D                                 # noqa: E402
from intr_wrkbnch.core import db                                            # noqa: E402
from intr_wrkbnch.core import lora as LR                                    # noqa: E402
from intr_wrkbnch.core.hooks import STACK                                   # noqa: E402
from intr_wrkbnch.core.session import SESSION                               # noqa: E402
from intr_wrkbnch.tools import train as T                                   # noqa: E402
from test_lora_import import _load, _make_adapter, _save_model              # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("cmp")
    model = _save_model("llama", str(d / "model"))
    _make_adapter(model, str(d / "a"), seed=1)
    _make_adapter(model, str(d / "b"), seed=2, target_modules=["up_proj", "down_proj"], lora_alpha=4)
    return {"model": model, "pa": d / "a", "pb": d / "b", "dir": d}


@pytest.fixture
def env(tiny, iwb):
    if SESSION.source != tiny["model"]:
        _load(iwb, tiny["model"])
    a, b = LR.import_peft(tiny["pa"]), LR.import_peft(tiny["pb"])
    zmods = LR.target_modules([1], ["q"])
    zero = LR.LoRA(zmods, 2, 2).save("zero", {})                           # B = 0: changes nothing
    if "cmp_texts" not in {d["name"] for d in D.list_all()}:
        D.add_inline("cmp_texts", "corpus", "The cat sat on the mat.\nTwo plus two is four.\nRain fell all night.")
    yield {"a": a, "b": b, "zero": zero, **tiny}
    LR.remove()
    STACK.clear()


def _run(iwb, **kw):
    kw = {"anchor_dataset": "cmp_texts", "new_tokens": 3, "prompts": "Hi there\nWhat is 2+2?", **kw}
    return iwb.run("lora_compare", **kw)


def _data(res):
    return res.data, {int(k): v for k, v in res.data["loras"].items()}


def _dense(aid):
    return LR.LoRA.load(aid).delta_w()


def test_numbers_equal_brute_force(env, iwb):
    a, b, zero = env["a"], env["b"], env["zero"]
    data, per = _data(_run(iwb, loras=f"{a},{b},{zero},{a}"))
    assert data["ids"] == [a, b, zero]
    dw = {i: {k: v.double() for k, v in _dense(i).items()} for i in (a, b, zero)}
    named = dict(SESSION.model.named_modules())
    for i in (a, b):
        num = sum(float((d ** 2).sum()) for d in dw[i].values())
        den = sum(float((named[k].weight.detach().double() ** 2).sum()) for k in dw[i])
        assert per[i]["rel_change"] == pytest.approx((num / den) ** 0.5, rel=1e-5) and num > 0
        for L, v in per[i]["by_layer"].items():
            ks = [k for k in dw[i] if f".layers.{L}." in k]
            n = sum(float((dw[i][k] ** 2).sum()) for k in ks)
            m = sum(float((named[k].weight.detach().double() ** 2).sum()) for k in ks)
            assert v == pytest.approx((n / m) ** 0.5, rel=1e-5)
    flat = lambda i, keys: torch.cat([(dw[i][k] if k in dw[i] else torch.zeros_like(named[k].weight).double()).flatten()
                                      for k in keys])
    keys = sorted(set(dw[a]) | set(dw[b]))
    want = float(torch.nn.functional.cosine_similarity(flat(a, keys), flat(b, keys), dim=0))
    assert set(dw[a]) & set(dw[b]) and set(dw[a]) - set(dw[b])             # some modules shared, some not
    assert data["cosine"][0][1] == pytest.approx(want, rel=1e-5) and data["cosine"][1][0] == pytest.approx(want, rel=1e-5)
    assert data["cosine"][0][0] == pytest.approx(1.0) and data["cosine"][0][2] == 0
    assert per[zero]["rel_change"] == 0 and per[zero]["kl_from_base"] == 0 and per[zero]["top1_agree"] == 1
    assert per[a]["kl_from_base"] > 0 and data["kl_between"][0][0] == 0
    assert data["kl_between"][2][2] == 0 and data["kl_between"][0][1] > 0


def test_predictions_and_answers_match_direct_runs(env, iwb):
    a = env["a"]
    res = _run(iwb, loras=str(a), chat=False, n_texts=2)
    data, per = _data(res)
    assert "cosine" not in data and "kl_between" not in data and len(res.plots) == 1
    base, with_a = [], []
    for t in D.texts("cmp_texts", 2):
        enc = SESSION.encode(t)
        with torch.no_grad():
            base.append(torch.log_softmax(SESSION.model(**enc).logits[0].float(), -1))
            LR.apply(a)
            with_a.append(torch.log_softmax(SESSION.model(**enc).logits[0].float(), -1))
            LR.remove(a)
    p, q = torch.cat(base), torch.cat(with_a)
    assert per[a]["kl_from_base"] == pytest.approx(float((p.exp() * (p - q)).sum(-1).mean()), rel=1e-4)
    assert per[a]["top1_agree"] == pytest.approx(float((p.argmax(-1) == q.argmax(-1)).float().mean()))
    df = res.df()
    assert list(df.columns)[:2] == ["prompt", "base"] and str(df.columns[2]).startswith(f"#{a} ") and len(df) == 2
    assert df["base"][0] == T.generate("Hi there", 3, use_stack=False)
    LR.apply(a)
    assert df.iloc[0, 2] == T.generate("Hi there", 3, use_stack=False)


def _state():
    return {k: (v.enabled, v.strength) for k, v in LR.ACTIVE.items()}, [i.label for i in STACK.stack], STACK.hidden_stack


def test_state_restored_and_blank_means_attached(env, iwb):
    a, b, zero = env["a"], env["b"], env["zero"]
    LR.apply(a)
    LR.apply(b)
    LR.set_state(a, strength=0.5)
    LR.set_state(b, enabled=False)
    iwb.stack.push("scale", layers="1", dims="0", factor=0.0)
    before = _state()
    data, per = _data(_run(iwb, loras=""))
    assert data["ids"] == [a, b] and _state() == before
    _, alone = _data(_run(iwb, loras=f"{b}, {zero}"))                       # one of them not attached
    assert alone[b]["kl_from_base"] == pytest.approx(per[b]["kl_from_base"]) and _state() == before


@pytest.mark.parametrize("where", ["answers", "predictions"])
def test_state_restored_after_an_error(env, iwb, monkeypatch, where):
    a, b = env["a"], env["b"]
    LR.apply(a)
    LR.set_state(a, strength=2.0)
    before = _state()

    def boom(*_a, **_k):
        raise RuntimeError("boom")
    if where == "answers":
        monkeypatch.setattr(T, "generate", boom)
    else:
        monkeypatch.setattr(T, "check_cancel", lambda: boom() if len(LR.ACTIVE) > 1 else None)
    with pytest.raises(Exception, match="boom"):
        _run(iwb, loras=f"{a},{b}", prompts="x" if where == "answers" else "")
    assert _state() == before


def test_split_and_skips(env, iwb):
    assert T._split_prompts("a\nb\n\n") == ["a", "b"]
    assert T._split_prompts("a\nb\r\n --- \nc\n---\n") == ["a\nb", "c"]
    res = _run(iwb, loras=str(env["a"]), n_texts=0, prompts="")
    assert "kl_from_base" not in _data(res)[1][env["a"]] and res.df().columns[0] == "weight change by module"


def test_errors(env, iwb):
    with pytest.raises(Exception, match="no LoRAs to compare"):
        _run(iwb, loras="")
    with pytest.raises(Exception, match="artifact ids"):
        _run(iwb, loras="abc")
    other = LR.import_peft(env["pa"], "elsewhere")
    other = db.add_artifact("foreign", "lora", "some/other-model", db.get_artifact(other)["meta"],
                            db.get_artifact(other)["path"])
    with pytest.raises(Exception, match="made for some/other-model"):
        _run(iwb, loras=str(other))
    assert not LR.ACTIVE
    LR.apply(env["a"])
    with pytest.raises(Exception, match="detach active LoRAs"):
        iwb.run("lora_compare", stack=999, loras=str(env["a"]))


def test_heatmap_with_one_limit_keeps_it():
    from intr_wrkbnch.core import plots as P
    tr = P.heatmap([[.3, None], [.4, float('nan')]], zmin=0)["data"][0]
    assert (tr["zmin"], tr["zmax"]) == (0, .4)
    assert "zmax" not in P.heatmap([[0.0]], zmin=0)["data"][0]
    assert "zmin" not in P.heatmap([[1.0]])["data"][0]
