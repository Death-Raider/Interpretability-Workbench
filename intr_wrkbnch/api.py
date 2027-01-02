"""Python API: drive the workbench from a script or notebook, and watch it in the web app.

    import intr_wrkbnch
    iwb.load("Qwen/Qwen3-0.6B")
    iwb.stack.push("scale", layers=4, site="mlp_neurons", dims=[11, 802], factor=0)
    print(iwb.run("generate", prompt="The capital of France is").df())
    iwb.serve()                         # the web app, on this same model and Stack

Every tool of the web app is `iwb.run(<tool name>, **inputs)`; `iwb.list_tools()` lists them and `iwb.help(name)` shows
their inputs. The Stack is `iwb.stack`: push, toggle, remove and clear edits; every later run uses them.

Two backends, one API, picked on first use:
- remote: a workbench server is already running (WB_URL, default http://127.0.0.1:8770). Every call goes to it over
  HTTP, so the web app shows each push and each run as it happens (the page polls every 2.5 s).
- local: no server answers. The model loads in this process. `iwb.serve()` starts the web server on a background thread
  of the same process, so the page and your code share one model, one Stack and one job list.
`iwb.connect(url)` and `iwb.use_local()` choose explicitly; WB_MODE=local|remote does the same from the environment.
Runs and artifacts go to the same run log (data/) either way, so they appear in History and the Library.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager

DEFAULT_URL = "http://127.0.0.1:8770"

# Stack edit kinds -> the tool that adds them (every one is logged in History like a push from the page)
_ADD_KINDS = ("add", "set_proj", "ablate_dir", "scale", "zero", "set_dims", "patch", "sae_clamp", "ablate_heads",
              "sae_edge", "clt_replace", "clt_clamp", "expert_scale", "tc_replace")
_OTHER_KINDS = {"bypass": "stack_bypass", "weight_edit": "stack_weight_edit", "weight_mask": "stack_weight_mask",
                "head_curve": "stack_head_curve"}


class WorkbenchError(RuntimeError):
    """A tool failed or was cancelled. `.result` holds what the run returned (error text and traceback)."""

    def __init__(self, msg: str, result: dict | None = None):
        super().__init__(msg)
        self.result = result or {}


class Result(dict):
    """A tool's result: the same dict the web app gets (text, table, plots, data, artifacts, run_id, status),
    with attribute access and two helpers."""

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return self.get(k)

    def df(self):
        """The result's table as a pandas DataFrame (None if it has no table)."""
        t = self.get("table")
        if not t:
            return None
        import pandas as pd
        return pd.DataFrame(t.get("rows", []), columns=t.get("columns"))

    def figures(self) -> list:
        """The result's plots as plotly Figures (needs the plotly package); call .show() on one to see it."""
        import plotly.graph_objects as go
        return [go.Figure(p) for p in self.get("plots") or []]

    def __repr__(self):
        bits = [f"run #{self.get('run_id')}", self.get("status") or ""]
        if self.get("text"):
            bits.append(repr(self["text"][:120]))
        if self.get("table"):
            bits.append(f"table {len(self['table'].get('rows', []))} rows")
        if self.get("plots"):
            bits.append(f"{len(self['plots'])} plot(s)")
        if self.get("artifacts"):
            bits.append(f"artifacts {self['artifacts']}")
        return f"<Result {' | '.join(b for b in bits if b)}>"


def _finish(res: dict) -> Result:
    res = Result(res)
    if res.get("status") == "error" or (res.get("error") and not res.get("status")):
        raise WorkbenchError(res.get("error") or "the tool failed", res)
    if res.get("status") == "cancelled":
        raise WorkbenchError("the run was cancelled", res)
    return res


# ---------------------------------------------------------------- backends
class _Remote:
    """Talks to a running server over its HTTP API (the same calls the page makes)."""
    kind = "remote"

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self._tools = None

    def _req(self, method: str, path: str, body=None, timeout: float = 600, busy_wait: float = 600):
        data = json.dumps(body).encode() if body is not None else None
        t0 = time.time()
        while True:
            rq = urllib.request.Request(self.url + path, data=data, method=method,
                                        headers={"Content-Type": "application/json"} if data else {})
            try:
                with urllib.request.urlopen(rq, timeout=timeout) as r:
                    return json.loads(r.read() or b"null")
            except urllib.error.HTTPError as e:
                try:
                    j = json.loads(e.read())
                    msg = j.get("error") or j.get("detail")
                except Exception:
                    msg = None
                if e.code == 503 and time.time() - t0 < busy_wait:      # a job holds the model: wait for it
                    time.sleep(1.0)
                    continue
                raise WorkbenchError(f"{method} {path}: HTTP {e.code}: {msg or e.reason}") from None

    def alive(self, timeout: float = 1.0) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/api/status", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def tools(self) -> list[dict]:
        if self._tools is None:
            self._tools = self._req("GET", "/api/tools")
        return self._tools

    def status(self) -> dict:
        return self._req("GET", "/api/status")

    def run(self, name: str, inputs: dict, wait: bool) -> Result | dict:
        r = self._req("POST", f"/api/run/{urllib.parse.quote(name)}", inputs)
        if "job" not in r:
            return _finish(r)
        if not wait:
            return r
        return self.wait(r)

    def wait(self, started: dict) -> Result:
        from tqdm import tqdm
        jid = started["job"]
        bar = tqdm(total=100, desc=f"{jid}", leave=False, bar_format="{desc} {percentage:3.0f}%|{bar}| {elapsed}")
        try:
            while True:
                j = self._req("GET", f"/api/jobs/{jid}")
                bar.n = int(100 * (j.get("progress") or 0))
                bar.set_description_str(j.get("desc") or j["tool"])
                if j["status"] != "running":
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            self._req("POST", f"/api/jobs/{jid}/cancel", {})
            raise
        finally:
            bar.close()
        run = self._req("GET", f"/api/runs/{started['run_id']}")
        res = dict(run.get("result") or {})
        res.update(run_id=started["run_id"], status=j["status"])
        return _finish(res)

    def stack(self) -> list[dict]:
        return self._req("GET", "/api/stack")

    def stack_toggle(self, iid: int, enabled: bool | None):
        cur = next((i for i in self.stack() if i["id"] == iid), None)
        if cur is None:
            raise KeyError(f"no stack item #{iid}")
        if enabled is None or bool(cur["enabled"]) != bool(enabled):
            self._req("POST", f"/api/stack/{iid}/toggle", {})

    def stack_remove(self, iid: int):
        self._req("DELETE", f"/api/stack/{iid}")

    def stack_clear(self):
        self._req("DELETE", "/api/stack")

    def read(self, prompt: str, layer: int, site: str, use_stack: bool, chat: bool):
        import numpy as np
        q = urllib.parse.urlencode({"layer": layer, "site": site, "prompt": prompt, "use_stack": str(use_stack).lower(),
                                    "chat": str(chat).lower()})
        r = self._req("GET", f"/api/model/site_out?{q}")
        a = np.frombuffer(base64.b64decode(r["b64"]), dtype=np.float16).reshape(r["T"], r["n"]).astype(np.float32)
        return r["tokens"], a

    def upload(self, name: str, data: bytes) -> str:
        """POST /api/upload (multipart), as the page's upload button does. Returns the stored file name."""
        import uuid
        b = uuid.uuid4().hex
        body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
                f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
        rq = urllib.request.Request(self.url + "/api/upload", data=body, method="POST",
                                    headers={"Content-Type": f"multipart/form-data; boundary={b}"})
        with urllib.request.urlopen(rq, timeout=120) as r:
            return json.loads(r.read())["file"]


class _Local:
    """Runs everything in this process, on the same objects the server uses (iwb.serve() shows them in the page)."""
    kind = "local"

    def __init__(self):
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from . import tools as _t  # noqa: F401  (registers every tool)
        from .core import registry
        from .core.hooks import STACK
        from .core.session import SESSION
        self.R, self.STACK, self.SESSION = registry, STACK, SESSION
        self.server = None

    def tools(self) -> list[dict]:
        return [t.schema() for t in self.R.TOOLS.values()]

    def status(self) -> dict:
        from .core import lora
        return {"model": self.SESSION.info(), "stack": self.STACK.user_view(), "active_loras": list(lora.ACTIVE),
                "lora_state": lora.state(), "jobs": [j.view() for j in self.R.JOBS.values() if j.status == "running"]}

    def _autoload(self, name: str):
        """Like the server's start-up: the first run that needs a model loads WB_MODEL (unless WB_AUTOLOAD=0)."""
        spec = self.R.TOOLS.get(name)
        if self.SESSION.model is None and spec and spec.needs_model and name != "load_model" \
                and os.environ.get("WB_AUTOLOAD", "1") == "1":
            src = os.environ.get("WB_MODEL", "Qwen/Qwen3-0.6B")
            print(f"[iwb] no model loaded: loading {src} (set WB_MODEL to choose another, or call iwb.load first)")
            self.run("load_model", {"source": src}, True)

    def run(self, name: str, inputs: dict, wait: bool) -> Result | dict:
        self._autoload(name)
        r = self.R.run_tool(name, inputs)
        if "job" not in r:
            return _finish(r)
        if not wait:
            return r
        return self.wait(r)

    def wait(self, started: dict) -> Result:
        job = self.R.JOBS[started["job"]]
        try:
            while job.status == "running":
                time.sleep(0.1)
        except KeyboardInterrupt:
            job.stop()
            raise
        res = dict(self.R.get_run(started["run_id"]).get("result") or {})
        res.update(run_id=started["run_id"], status=job.status)
        return _finish(res)

    def stack(self) -> list[dict]:
        return self.STACK.user_view()

    def stack_toggle(self, iid: int, enabled: bool | None):
        if not any(i.id == iid for i in self.STACK.stack):
            raise KeyError(f"no stack item #{iid}")
        with self.SESSION.lock:
            self.STACK.toggle(iid, enabled)

    def stack_remove(self, iid: int):
        with self.SESSION.lock:
            self.STACK.remove(iid)

    def stack_clear(self):
        with self.SESSION.lock:
            self.STACK.clear()

    def read(self, prompt: str, layer: int, site: str, use_stack: bool, chat: bool):
        from .core.gen import forward
        self._autoload("model_info")
        with self.SESSION.lock:
            _, cap, toks = forward(prompt, use_stack=use_stack, chat=chat, capture=[(layer, site)])
        return toks, cap[(layer, site)].float().numpy()

    def upload(self, name: str, data: bytes) -> str:
        import re
        from .core import db
        name = re.sub(r"[^\w.\-]", "_", os.path.basename(name or "upload"))
        (db.DATA / "uploads").mkdir(parents=True, exist_ok=True)
        (db.DATA / "uploads" / name).write_bytes(data)
        return name


_backend: _Remote | _Local | None = None
_pick_lock = threading.Lock()


def backend() -> _Remote | _Local:
    """The backend in use, picked on first call: WB_MODE, else a server answering at WB_URL, else local."""
    global _backend
    with _pick_lock:
        if _backend is None:
            mode = os.environ.get("WB_MODE", "auto").lower()
            url = os.environ.get("WB_URL", DEFAULT_URL)
            if mode == "remote":
                _backend = _Remote(url)
                if not _backend.alive():
                    raise WorkbenchError(f"WB_MODE=remote but no workbench server answers at {url}")
            elif mode == "local":
                _backend = _Local()
            else:
                r = _Remote(url)
                _backend = r if r.alive(0.5) else _Local()
            where = f"server at {_backend.url}" if _backend.kind == "remote" else "this process (iwb.serve() opens the web app)"
            print(f"[iwb] using {where}")
        return _backend


def connect(url: str = DEFAULT_URL):
    """Use the server at `url` from now on: the web app there shows every push and run."""
    global _backend
    r = _Remote(url)
    if not r.alive():
        raise WorkbenchError(f"no workbench server answers at {url}")
    with _pick_lock:
        _backend = r
    return r


def use_local():
    """Run in this process from now on (load a model with iwb.load; iwb.serve() to see it in the web app)."""
    global _backend
    with _pick_lock:
        if not isinstance(_backend, _Local):
            _backend = _Local()
    return _backend


# ---------------------------------------------------------------- tools
def _coerce(name: str, inputs: dict) -> dict:
    """Let Python values stand in for the form's text fields: 4 -> "4", [3, 9] / a tensor / an array -> "3,9"."""
    spec = next((t for t in backend().tools() if t["name"] == name), None)
    if spec is None:
        raise WorkbenchError(f"unknown tool {name!r}; iwb.list_tools() lists them")
    props = spec["schema"].get("properties", {})
    unknown = [k for k in inputs if k not in props]
    if unknown:
        raise WorkbenchError(f"{name} has no input(s) {unknown}; it takes: {', '.join(props)}")
    out = {}
    for k, v in inputs.items():
        typ = props[k].get("type")
        if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
            v = v.tolist()
        if isinstance(v, (list, tuple, set, range)) and typ in ("string", None):
            v = ",".join(str(x) for x in _flat(v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and typ == "string":
            v = str(v)
        out[k] = v
    return out


def _flat(v):
    for x in v:
        if isinstance(x, (list, tuple)):
            yield from _flat(x)
        else:
            yield x


def run(tool: str, wait: bool = True, **inputs) -> Result | dict:
    """Run one tool, exactly as the page's Run button does (logged in History; long tools show as a job).
    Blocks until it finishes and returns its Result (raises WorkbenchError if it failed). wait=False returns at once
    with {"job", "run_id"} for a long tool; pass that to iwb.wait()."""
    b = backend()
    return b.run(tool, _coerce(tool, inputs), wait)


def wait(started: dict) -> Result:
    """Wait for a job started with run(..., wait=False) and return its Result."""
    return backend().wait(started)


def list_tools(group: str | None = None) -> list[str]:
    """Tool names (optionally of one group, e.g. "Stack"), as `name - title`."""
    return [f"{t['name']} - {t['title']}" for t in backend().tools() if group in (None, t["group"])]


def help(tool: str) -> None:  # noqa: A001  (iwb.help(name) reads naturally)
    """Print one tool's description and inputs with their defaults."""
    t = next((t for t in backend().tools() if t["name"] == tool), None)
    if t is None:
        raise WorkbenchError(f"unknown tool {tool!r}")
    print(f"{t['name']} ({t['group']}): {t['title']}\n  {t['desc']}")
    req = set(t["schema"].get("required", []))
    for k, p in t["schema"].get("properties", {}).items():
        d = "required" if k in req else f"default {p.get('default')!r}"
        opts = f" one of {p['enum']}" if "enum" in p else ""
        print(f"  {k}: {d}{opts}" + (f" - {p['description']}" if p.get("description") else ""))


def status() -> dict:
    """Loaded model, Stack, active LoRAs and running jobs."""
    return backend().status()


def load(source: str = "Qwen/Qwen3-0.6B", device: str = "auto", dtype: str = "bfloat16", force: bool = False) -> dict:
    """Load a model (HF id, huggingface.co link or local folder). Does nothing if that model is already loaded,
    unless force=True. Loading clears the Stack, as in the page."""
    import re
    m = status()["model"]
    ref = re.sub(r"^https?://(?:www\.)?huggingface\.co/([^/]+/[^/?#]+).*$", r"\1", source.strip())
    if not force and m.get("loaded") and m.get("source") in (source, ref):
        return m
    return run("load_model", source=source, device=device, dtype=dtype).get("data")


def read(prompt: str, layer: int, site: str = "mlp_neurons", use_stack: bool = True, chat: bool = False):
    """What one site produced for a prompt: (tokens, values) with values a (tokens x units) float32 numpy array.
    Sites: mlp_neurons (input of down_proj), attn_heads (input of o_proj, heads x head_dim), attn_out, mlp_out; the
    local backend also takes resid_pre / resid_post. A server returns at most the last 64 tokens."""
    return backend().read(prompt, layer, site, use_stack, chat)


# ---------------------------------------------------------------- the Stack
def set_image(image=None, name: str | None = None) -> Result:
    """Vision-language models: set the image each <image> in a prompt stands for (a PIL image, a file path or bytes;
    None clears it). It is uploaded to the server like the page's upload button, so the web app sees it too.

        iwb.load("llava-hf/llava-interleave-qwen-0.5b-hf")
        iwb.set_image("cat.jpg")
        iwb.run("generate", prompt="<image>\\nWhat is in this picture?", chat=True)
    """
    if image is None:
        return run("set_image", file="")
    if isinstance(image, (bytes, bytearray)):
        data, name = bytes(image), name or "image.png"
    elif hasattr(image, "save"):                      # PIL image
        import io
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        data, name = buf.getvalue(), name or "image.png"
    else:
        path = os.fspath(image)
        with open(path, "rb") as f:
            data = f.read()
        name = name or os.path.basename(path)
    stored = backend().upload(name, data)
    return run("set_image", file=stored)


class Stack:
    """The intervention Stack shared with the web app. Items are dicts: id, kind, layer, site, positions, params,
    label, enabled."""

    @property
    def items(self) -> list[dict]:
        return backend().stack()

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def __repr__(self):
        its = self.items
        if not its:
            return "<Stack: empty>"
        rows = [f"  #{i['id']} {'on ' if i['enabled'] else 'off'} {i['kind']:<12} L{i['layer']} {i['site']:<12} "
                f"pos {i['positions']}  {i['label']}" for i in its]
        return "<Stack\n" + "\n".join(rows) + "\n>"

    def push(self, kind: str, **inputs) -> list[dict]:
        """Add an edit; returns the item(s) added (one per layer).
        kind: add, set_proj, ablate_dir, scale, zero, set_dims, patch, sae_clamp, ablate_heads, sae_edge, clt_replace,
        clt_clamp, tc_replace, expert_scale (inputs as in iwb.help("stack_add")), or bypass, weight_edit, weight_mask, head_curve (inputs as in
        iwb.help("stack_<kind>")). Python values are fine: layers=4, dims=[11, 802] or a tensor, direction=<a vector>.
        scale takes factor=, or factors=[0, 0.5] with one multiplier per entry of dims.
        expert_scale (MoE): layers=L, expert=e, dims = that expert's neurons, factor= or factors=."""
        if kind in _ADD_KINDS:
            tool, inputs = "stack_add", {"kind": kind, **inputs}
            d = inputs.get("direction")
            if d is not None and not isinstance(d, str):      # a vector of numbers -> the form's "paste" direction
                inputs["direction"], inputs["pasted"] = "paste", ",".join(repr(float(x)) for x in _flat(d.tolist() if hasattr(d, "tolist") else d))
        elif kind in _OTHER_KINDS or kind.startswith("stack_"):
            tool = _OTHER_KINDS.get(kind, kind)
        else:
            raise WorkbenchError(f"unknown stack kind {kind!r}; one of {', '.join(_ADD_KINDS + tuple(_OTHER_KINDS))}")
        return run(tool, **inputs).get("data") or []

    def _id(self, item) -> int:
        return int(item["id"] if isinstance(item, dict) else item)

    def toggle(self, item, enabled: bool | None = None):
        """Switch an item on/off (enabled=None flips it). `item` is an id or an item dict."""
        backend().stack_toggle(self._id(item), enabled)

    def enable(self, item):
        self.toggle(item, True)

    def disable(self, item):
        self.toggle(item, False)

    def remove(self, item):
        backend().stack_remove(self._id(item))

    def clear(self):
        backend().stack_clear()

    @contextmanager
    def scoped(self):
        """Items pushed inside the block are removed when it ends (also on error), the rest of the Stack is kept:
            with iwb.stack.scoped():
                iwb.stack.push("zero", layers=12, site="attn_out")
                iwb.run("generate", prompt="...")"""
        before = {i["id"] for i in self.items}
        try:
            yield self
        finally:
            for i in self.items:
                if i["id"] not in before:
                    self.remove(i["id"])


stack = Stack()


# ---------------------------------------------------------------- LoRAs
class Loras:
    """Saved LoRAs on the live model, shared with the web app. `item` is an artifact id or a dict from list()."""

    def add(self, source, subfolder="", name: str | None = None, attach: bool = True):
        """Import a Hugging Face PEFT LoRA (folder or repo id) for the loaded model and attach it. Returns its id, or a
        list of ids when `subfolder` names several ("a, b", a list, or "all")."""
        r = run("lora_import", source=str(source), subfolder=subfolder, name=name or "", attach=attach)
        ids = r["artifacts"]
        return ids[0] if len(ids) == 1 else ids

    def _do(self, action: str, item, **kw):
        return run("lora_apply", action=action, lora=int(item["id"] if isinstance(item, dict) else item), **kw)

    def on(self, item):
        """Switch on (attaches it first if needed); its strength is kept."""
        self._do("apply", item)

    def off(self, item):
        """Switch off: exactly the base model, the LoRA stays attached."""
        self._do("disable", item)

    def strength(self, item, x: float):
        self._do("strength", item, strength=float(x))

    def remove(self, item):
        self._do("remove", item)

    def list(self) -> list[dict]:
        """Attached LoRAs: [{"id", "name", "enabled", "strength"}]."""
        return status()["lora_state"]

    def __repr__(self):
        rows = [f"  #{x['id']} {'on ' if x['enabled'] else 'off'} strength {x['strength']:g}  {x['name']}" for x in self.list()]
        return "<LoRAs\n" + "\n".join(rows) + "\n>" if rows else "<LoRAs: none attached>"


lora = Loras()


# ---------------------------------------------------------------- web app
def serve(port: int | None = None, host: str | None = None, block: bool = False) -> str:
    """Start the web app on a background thread of this process, sharing its model, Stack and jobs, and return its URL.
    The server stops when Python exits: in a script, end with iwb.serve(block=True) (or input()) to keep it open.
    If a server already runs at WB_URL, your calls already go there and show in its page: nothing to start."""
    b = backend()
    if b.kind == "remote":
        print(f"[iwb] already using the server at {b.url}: open {b.url}")
        return b.url
    if b.server is None:
        import uvicorn
        from .server import app
        from .core import lora, persist
        from .core.hooks import STACK
        from .core.session import SESSION
        if persist.enable() and SESSION.model is not None and not (STACK.stack or lora.ACTIVE or SESSION.image):
            persist.restore_on_start()           # only into an untouched session
        port = int(port or os.environ.get("WB_PORT", 8770))
        host = host or os.environ.get("WB_HOST", "0.0.0.0")       # reachable from the local network, like the standalone server
        cfg = uvicorn.Config(app, host=host, port=port, log_level="warning")
        srv = uvicorn.Server(cfg)
        th = threading.Thread(target=srv.run, name="wb-server", daemon=True)
        th.start()
        while not srv.started and th.is_alive():
            time.sleep(0.05)
        if not srv.started:
            raise WorkbenchError(f"the web server could not start on port {port} (in use?); try iwb.serve(port=...)")
        b.server, b.server_thread, b.server_url = srv, th, f"http://127.0.0.1:{port}"
        print(f"[iwb] web app: {b.server_url}  (this process's model and Stack)")
    if block:
        try:
            b.server_thread.join()
        except KeyboardInterrupt:
            stop()
    return b.server_url


def start_server(port: int | None = None, host: str | None = None, open_browser: bool = True, block: bool = False) -> str:
    """Start the web app on this process's model and Stack (see serve), open it in the browser, return its URL.
    With a server already running, just opens that one."""
    url = serve(port, host) + "/"
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    if block:
        serve(block=True)
    return url


def preview_stack(prompt: str | None = None, max_new_tokens: int = 24, chat: bool = False):
    """Print the Stack. With a prompt, also generate with the Stack off and on and print both, so you see what the
    edits do (the run is logged in History like any other). Returns that Result, or the Stack's items."""
    print(stack)
    if prompt is None:
        return stack.items
    r = run("generate", prompt=prompt, max_new_tokens=max_new_tokens, chat=chat, compare_base=True)
    for name, text in r["table"]["rows"]:
        print(f"--- {name}\n{prompt}{text}")
    return r


def stop():
    """Stop a server started with iwb.serve()."""
    b = _backend
    if getattr(b, "server", None) is not None:
        b.server.should_exit = True
        b.server_thread.join(timeout=10)
        b.server = None


def session():
    """The loaded ModelSession (torch model, tokenizer, layers) for your own code. Local backend only: with a server,
    the model lives in the server process."""
    b = backend()
    if b.kind != "local":
        raise WorkbenchError("iwb.session() needs the local backend (iwb.use_local()); the model is in the server process")
    b._autoload("model_info")
    return b.SESSION


stop_server = stop
