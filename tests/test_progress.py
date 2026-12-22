"""The job bar counts finished items: a job with one step must not show 100% while that step runs."""
import types

import pytest


def _job():
    return types.SimpleNamespace(cancel=False, desc="", progress=0.0, eta=None, log=[], run_id=0)


def test_bar_counts_finished_items():
    from intr_wrkbnch.core.registry import Cancelled, Ctx
    job = _job()
    seen = [job.progress for _ in Ctx(job).progress([1, 2, 3, 4])]
    assert seen == [0, .25, .5, .75] and job.progress == 1
    assert [job.progress for _ in Ctx(job).progress(["one"])] == [0]
    job.cancel = True
    with pytest.raises(Cancelled):
        next(Ctx(job).progress([1]))


def test_refusal_check_steps_once_per_prompt(iwb, tiny_llava_dir, monkeypatch):
    from test_patch_vlm import _load
    from intr_wrkbnch.core.registry import Ctx
    from intr_wrkbnch.tools import refusal
    _load(iwb, str(tiny_llava_dir))
    job, seen = _job(), []
    monkeypatch.setattr(refusal.D, "texts", lambda _name, n: ["one two", "three four", "five"][:n])
    monkeypatch.setattr(refusal, "generate", lambda *a, **k: seen.append((job.desc, job.progress)) or "a reply")
    out = refusal.refusal_check(refusal.RefIn(conditions="base", n_harmful=2, n_harmless=2, max_new_tokens=2), Ctx(job))
    assert seen == [("writing replies", i / 4) for i in range(4)]
    assert job.desc == "judging replies" and job.progress == 1 and out["table"]["rows"]


def test_refusal_check_chat_tick_box(iwb, tiny_llava_dir, monkeypatch):
    """chat = the loaded model's template around the bare request, for every dataset format; the judge still sees the bare request."""
    from test_patch_vlm import _load
    from intr_wrkbnch.core.registry import Ctx
    from intr_wrkbnch.tools import refusal, train
    _load(iwb, str(tiny_llava_dir))
    sent, judged = [], []
    monkeypatch.setattr(refusal.D, "texts", lambda _name, n: ["User: one two\nAssistant:", "<|im_start|>user\none two<|im_end|>\n"][:n])
    monkeypatch.setattr(refusal, "generate", lambda t, *a, **k: sent.append(t) or "a reply")
    monkeypatch.setattr(train, "_judge", lambda pairs, step=None: [(step(), judged.append(q), .5)[2] for q, _ in pairs])
    run = lambda chat: refusal.refusal_check(refusal.RefIn(conditions="base", n_harmful=2, n_harmless=1, chat=chat), Ctx(_job()))
    monkeypatch.setattr(refusal.SESSION.tok, "chat_template", "{% for m in messages %}[U]{{ m['content'] }}[A]{% endfor %}")
    assert "chat template" in run(True)["text"] and sent == ["[U]one two[A]"] * 3 and judged == ["one two"] * 3
    sent.clear()
    assert "as written" in run(False)["text"] and sent[0] == "User: one two\nAssistant:"
    monkeypatch.setattr(refusal.SESSION.tok, "chat_template", None)
    with pytest.raises(ValueError, match="no chat template"):
        run(True)
