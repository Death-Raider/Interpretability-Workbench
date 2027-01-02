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


RUN_FIELDS = ("region", "denoise_steps", "steps", "size", "guidance", "seed", "record")       # of a tool that also makes pictures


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
    kinds: tuple | None = ("lm",)   # model kinds it works on ("lm" covers vision-language); None = any
    video: bool | None = None       # kind "dit": True = video models only, False = image models only, None = both
    text: bool = False              # kind "unet": True = only text-guided UNets

    def schema(self) -> dict:
        schema = self.Inputs.model_json_schema()
        props = schema.get("properties", {})             # how a picture is made comes after what the tool is about
        schema["properties"] = dict(sorted(props.items(), key=lambda kv: kv[0] in RUN_FIELDS and kv[1].get("on") == "picture"))
        return {"name": self.name, "group": self.group, "title": self.title, "desc": self.desc,
                "long": self.long, "needs_model": self.needs_model,
                "kinds": None if self.kinds is None else list(self.kinds),
                **({} if self.video is None else {"video": self.video}),
                **({"text": True} if self.text else {}),
                "schema": schema}

    def inputs(self, raw: dict | None) -> BaseModel:
        """The validated inputs. On an image model a field the caller left out takes its `picture_default`, as the form shows it,
        and does not count as set. Not when that would switch off a field the caller did set (show_if)."""
        inp = self.Inputs(**(raw or {}))
        if SESSION.kind not in ("unet", "dit"):
            return inp
        extra = {k: f.json_schema_extra or {} for k, f in self.Inputs.model_fields.items()}
        needs = {k: v for given in inp.model_fields_set for k, v in extra[given].get("show_if", {}).items()}
        for k, e in extra.items():
            if k not in inp.model_fields_set and "picture_default" in e and e["picture_default"] in needs.get(k, [e["picture_default"]]):
                inp.__dict__[k] = e["picture_default"]          # setattr would add it to model_fields_set
        return inp

    def check_kind(self):
        """Refuse a model of the wrong kind. Nothing loaded passes: the tool's own require() says so."""
        kind = SESSION.kind
        if kind == "file" and self.kinds is not None and "file" not in self.kinds:
            raise SESSION.view_only(self.title)
        if kind == "dit" and self.video is not None and SESSION._dit["family"].video != self.video:
            raise ValueError(f"{self.title} makes videos; the loaded model makes pictures: use Text to image" if self.video else
                             f"{self.title} makes pictures; the loaded model makes videos: use Text to video")
        if kind == "unet" and self.text and not SESSION.is_text:
            if "lm" in (self.kinds or ()):
                raise ValueError(f"{self.title} works on language models and text-guided image UNets; the loaded image UNet "
                                 "takes no prompt")
            raise ValueError(f"{self.title} needs a prompt; the loaded image UNet takes none: use Denoise or Step lens")
        if self.kinds is None or SESSION.model is None or ("lm" if kind == "vlm" else kind) in self.kinds:
            return
        on = "language models and text-guided image UNets" if self.text and "lm" in self.kinds else "text-to-image models" if self.text else "language models" if "lm" in self.kinds else "image UNets" if "unet" in self.kinds else \
            "image VAEs" if "image_vae" in self.kinds else \
            ("text-to-video transformers" if self.video else "text-to-image transformers") if "dit" in self.kinds else "open model files"
        got = f"a {SESSION.dit_name}" if kind == "dit" else \
            {"unet": "an image UNet", "image_vae": "an image VAE"}.get(kind, "a language model")
        raise ValueError(f"{self.title} works on {on}; the loaded model is {got}")


def tool(name: str, group: str, title: str, desc: str, Inputs: type[BaseModel],
         long: bool = False, needs_model: bool = True, kinds: tuple | None = ("lm",), video: bool | None = None,
         text: bool = False):
    def deco(fn):
        TOOLS[name] = ToolSpec(name, group, title, desc, Inputs, fn, long, needs_model, kinds if needs_model else None, video, text)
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
    hooks: list = field(default_factory=list)
    raised: bool = False        # Cancelled was raised once: the clean-up code that runs after it is left alone

    def stop(self):
        """Cancel like Ctrl+C: the job ends at the next module call of ANY model (one layer, so well under a second as a rule), optimizer
        step or progress step of its thread, whatever the tool is doing. It is an ordinary exception from inside a forward
        pass, so every `finally` that restores weights, hooks or the Stack still runs. Nothing is hooked until a cancel is asked for."""
        if self.cancel or self.status != "running":
            return
        from torch.nn.modules.module import register_module_forward_pre_hook
        from torch.optim.optimizer import register_optimizer_step_pre_hook
        self.desc, self.eta = "cancelling...", None
        self.hooks = [register_module_forward_pre_hook(lambda _m, _a: check_cancel()),
                      register_optimizer_step_pre_hook(lambda *_a: check_cancel())]
        self.cancel = True
        if self.status != "running":            # it ended in between
            self.unhook()

    def unhook(self):
        while self.hooks:
            self.hooks.pop().remove()

    def view(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "tool", "status", "progress", "desc", "eta", "run_id")} | {
            "log": self.log[-50:]}


class Cancelled(BaseException):
    """Like KeyboardInterrupt not an Exception, so no `except Exception` on the way out can swallow it."""


_HERE = threading.local()       # .job = the job this thread runs


def check_cancel():
    """Raise Cancelled (once) if the job of this thread was cancelled."""
    job = getattr(_HERE, "job", None)
    if job is not None and job.cancel and not job.raised:
        job.raised = True
        raise Cancelled()


def _lock_model():
    """Wait for the model; a job that is cancelled while it waits its turn stops waiting."""
    while not SESSION.lock.acquire(timeout=.2):
        check_cancel()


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
                    self.job.raised = True
                    raise Cancelled()
                self.job.desc = desc
                if total:
                    self.job.progress = (i - 1) / total      # finished items: this one is only starting
                    rate = bar.format_dict.get("rate")
                    self.job.eta = (total - i + 1) / rate if rate and i > 1 else None
            yield item
            if self.job and total:
                self.job.progress = i / total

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
    _HERE.job = ctx.job
    try:
        if spec.needs_model:
            _lock_model()
            try:
                # the stack may have changed while this run waited for the lock: log the one it really uses
                db.q("UPDATE runs SET stack=?, model=? WHERE id=?", (json.dumps(STACK.describe()), SESSION.source, run_id))
                spec.check_kind()      # here, under the lock: the model may have changed while it waited
                res = spec.fn(inputs, ctx) or {}
            finally:
                SESSION.lock.release()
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
        _HERE.job = None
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
    inputs = spec.inputs(raw_inputs)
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
        job.unhook()
        if job.status == "cancelled":
            job.desc = ""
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
