"""Cancel works like Ctrl+C: a running job stops in the middle of whatever it does, and everything it changed is put back.

    .venv\\Scripts\\python -m pytest tests/test_cancel.py -q
"""
import threading
import time

import pytest
import torch
from pydantic import BaseModel

from test_patch_vlm import _load


class In(BaseModel):
    pass


@pytest.fixture
def start(iwb, tiny_llava_dir):
    from intr_wrkbnch.core import registry as R
    S = _load(iwb, str(tiny_llava_dir))
    names = []

    def go(fn, **kw):
        name = f"_cancel_{len(names)}"
        names.append(name)
        R.TOOLS[name] = R.ToolSpec(name, "t", "t", "", In, fn, long=True, **kw)
        return R.JOBS[R.run_tool(name, {})["job"]]
    yield S, R, go
    for n in names:
        R.TOOLS.pop(n)


def _ends(job, within=5.0):
    t = time.time()
    while job.status == "running" and time.time() - t < within:
        time.sleep(.01)
    return job.status


def _no_hooks():
    from torch.nn.modules import module as m
    from torch.optim.optimizer import _global_optimizer_pre_hooks
    return not m._global_forward_pre_hooks and not _global_optimizer_pre_hooks


def test_stops_in_the_middle_of_generation_and_cleans_up(start):
    S, R, go = start
    from intr_wrkbnch.core.gen import generate
    from intr_wrkbnch.core.hooks import STACK, Intervention
    running, cleaned = threading.Event(), []

    def fn(inp, ctx):                                        # no progress step at all, a broad except, and clean-up that runs the model
        with torch.no_grad(), STACK.run(use_stack=False, extra=[Intervention("zero", 0, "resid_post", "all", {"dims": [1]})]):
            running.set()
            try:
                while True:
                    try:
                        S.model(**S.encode("one two three"))
                    except Exception:
                        pass
            finally:
                S.model(**S.encode("one"))
                cleaned.append(1)
    job = go(fn)
    assert running.wait(10)
    time.sleep(.1)
    assert job.status == "running"
    job.stop()
    assert _ends(job) == "cancelled" and cleaned == [1]
    assert _no_hooks() and not S.module_for(0, "resid_post")._forward_hooks
    assert S.lock.acquire(timeout=1)
    S.lock.release()
    generate("one two", 2)                                   # the next run is untouched
    assert R.get_run(job.run_id)["status"] == "cancelled"


def test_real_refusal_check_stops_inside_a_reply(start, monkeypatch):
    S, R, _ = start
    from intr_wrkbnch.tools import refusal
    monkeypatch.setattr(refusal.D, "texts", lambda _n, n: ["one two three"] * 200)
    job = R.JOBS[R.run_tool("refusal_check", {"conditions": "base", "max_new_tokens": 300})["job"]]
    time.sleep(1)
    assert job.status == "running"
    job.stop()
    assert _ends(job) == "cancelled" and _no_hooks()


def test_training_loop_and_waiting_job(start):
    S, R, go = start
    p = torch.nn.Parameter(torch.ones(3))

    def train(inp, ctx):                                     # no nn.Module, no progress bar: the optimizer step is the stopping point
        opt = torch.optim.SGD([p], lr=0.0)
        while True:
            opt.step()
    a = go(train)
    b = go(lambda inp, ctx: {"text": "ran"})                 # waits for the model
    time.sleep(.3)
    b.stop()
    assert _ends(b) == "cancelled" and a.status == "running"
    a.stop()
    assert _ends(a) == "cancelled" and _no_hooks()


def test_cancel_leaves_other_threads_and_finished_jobs_alone(start):
    S, R, go = start
    go_on = threading.Event()
    job = go(lambda inp, ctx: go_on.wait(10) and {} or {}, needs_model=False)
    job.stop()
    torch.nn.Linear(2, 2)(torch.ones(2))                     # this thread is not the job's
    go_on.set()
    assert _ends(job) == "done" and _no_hooks()              # it had nothing left to stop
    job.stop()
    assert _no_hooks() and job.status == "done"
