"""Tool registry + runner + background jobs + run log.

A tool is a function decorated with @tool. It takes a pydantic Inputs model and
a Ctx, and returns a Result dict:

  {"text": str, "table": {"columns": [...], "rows": [[...]]}, "plots": [plotly fig dict],
   "data": any-json, "artifacts": [artifact ids]}         (every key optional)

The UI builds each tool's form from Inputs.model_json_schema(). A field can carry
json_schema_extra={"choices": "<kind>"} so the UI shows a dropdown filled from
/api/choices/<kind>; kinds: datasets, datasets:corpus|probe|contrast,
artifacts:<type>, layers, sites, builtins.

Every call (short or long) is written to the run log with its inputs and a
snapshot of the intervention stack, so it can be replayed or diffed later.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel
from tqdm import tqdm

from . import db
from .hooks import STACK
from .session import SESSION

TOOLS: dict[str, "ToolSpec"] = {}
JOBS: dict[str, "Job"] = {}


@dataclass
class ToolSpec:
    name: str
    group: str
    title: str
    desc: str
    Inputs: type[BaseModel]
    fn: Callable
    long: bool = False          # run in background as a job
    needs_model: bool = True    # hold the model lock while running

    def schema(self) -> dict:
        return {"name": self.name, "group": self.group, "title": self.title, "desc": self.desc,
                "long": self.long, "needs_model": self.needs_model,
                "schema": self.Inputs.model_json_schema()}


def tool(name: str, group: str, title: str, desc: str, Inputs: type[BaseModel],
         long: bool = False, needs_model: bool = True):
    def deco(fn):
        TOOLS[name] = ToolSpec(name, group, title, desc, Inputs, fn, long, needs_model)
        return fn
    return deco


@dataclass
class Job:
    id: str
    tool: str
    status: str = "running"     # running | done | error | cancelled
    progress: float = 0.0
    desc: str = ""
    eta: float | None = None
    log: list[str] = field(default_factory=list)
    run_id: int | None = None
    cancel: bool = False

    def view(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "tool", "status", "progress", "desc", "eta", "run_id")} | {
            "log": self.log[-50:]}


class Cancelled(Exception):
    pass


class Ctx:
    """Passed to every tool: progress bars (tqdm + job state) and log lines."""

    def __init__(self, job: Job | None = None):
        self.job = job
        self.session = SESSION
        self.stack = STACK
        self.cleanup = []          # callables run when the tool ends, whether it finished, failed or was cancelled

    def progress(self, iterable, total: int | None = None, desc: str = ""):
        total = total if total is not None else (len(iterable) if hasattr(iterable, "__len__") else None)
        bar = tqdm(iterable, total=total, desc=desc)
        for i, item in enumerate(bar, 1):
            if self.job:
                if self.job.cancel:
                    raise Cancelled()
                self.job.desc = desc
                if total:
                    self.job.progress = i / total
                    rate = bar.format_dict.get("rate")
                    self.job.eta = (total - i) / rate if rate else None
            yield item

    def log(self, msg: str):
        tqdm.write(msg)
        if self.job:
            self.job.log.append(msg)


# ---------------- runner ----------------
def _jsonable(o):
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def _summary(res: dict) -> str:
    if res.get("text"):
        return res["text"][:200]
    parts = []
    if res.get("plots"):
        parts.append(f"{len(res['plots'])} plot(s)")
    if res.get("table"):
        parts.append(f"table {len(res['table'].get('rows', []))} rows")
    if res.get("artifacts"):
        parts.append(f"artifacts {res['artifacts']}")
    return ", ".join(parts)


def _execute(spec: ToolSpec, inputs: BaseModel, ctx: Ctx, run_id: int) -> dict:
    t0 = time.time()
    try:
        if spec.needs_model:
            with SESSION.lock:
                # the stack may have changed while this run waited for the lock: log the one it really uses
                db.q("UPDATE runs SET stack=?, model=? WHERE id=?", (json.dumps(STACK.describe()), SESSION.source, run_id))
                res = spec.fn(inputs, ctx) or {}
        else:
            res = spec.fn(inputs, ctx) or {}
        res = _jsonable(res)
        status = "done"
    except Cancelled:
        res, status = {"text": "cancelled"}, "cancelled"
    except Exception as e:
        res, status = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}, "error"
        tqdm.write(res["trace"])
    finally:
        for done in reversed(ctx.cleanup):
            try:
                done()
            except Exception:
                tqdm.write(traceback.format_exc())
    path = db.DATA / "runs" / f"{run_id}.json"
    db.write_text_atomic(path, json.dumps(res))
    db.q("UPDATE runs SET status=?, summary=?, result_path=?, seconds=? WHERE id=?",
         (status, res.get("error") or _summary(res), str(path), time.time() - t0, run_id))
    res["run_id"] = run_id
    res["status"] = status
    return res


def run_tool(name: str, raw_inputs: dict) -> dict:
    if name not in TOOLS:
        raise KeyError(f"unknown tool {name!r}")
    spec = TOOLS[name]
    inputs = spec.Inputs(**(raw_inputs or {}))
    run_id = db.insert(
        "INSERT INTO runs(tool,inputs,stack,model,status,started) VALUES(?,?,?,?,?,?)",
        (name, inputs.model_dump_json(), json.dumps(STACK.describe()), SESSION.source, "running", time.time()))
    if not spec.long:
        return _execute(spec, inputs, Ctx(), run_id)
    job = Job(id=uuid.uuid4().hex[:8], tool=name, run_id=run_id)
    JOBS[job.id] = job

    def work():
        res = _execute(spec, inputs, Ctx(job), run_id)
        job.status = res["status"]
        if res.get("error"):
            job.log.append(res["error"])
        job.progress = 1.0 if job.status == "done" else job.progress

    threading.Thread(target=work, daemon=True).start()
    return {"job": job.id, "run_id": run_id, "status": "running"}


def get_run(run_id: int) -> dict:
    r = db.q("SELECT * FROM runs WHERE id=?", (run_id,), one=True)
    if not r:
        raise KeyError(run_id)
    r["inputs"] = json.loads(r["inputs"] or "{}")
    r["stack"] = json.loads(r["stack"] or "[]")
    if r.get("result_path"):
        try:
            with open(r["result_path"], encoding="utf-8") as f:
                r["result"] = json.load(f)
        except FileNotFoundError:
            r["result"] = None
    return r
