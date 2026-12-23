"""Run every tool through the server with realistic inputs; log status, time and first line.
usage: python regress.py [filter] [--golden save|compare] [--keep] [--force]   -> progress on stdout, appends regress.log.
--golden save     store every case's text + data + table shapes in golden.json (run before a refactor)
--golden compare  compare against golden.json (after): ids and timings are masked, numbers have a tolerance
--keep            keep the artifacts the run creates (the Stack is emptied anyway)
--force           go on although another model is loaded / the Stack is not empty (it gets DELETED) / golden.json was
                  made on another model, dtype or device
Exit code: 1 = a case is BAD (or, comparing, differs), 2 = refused to start, 130 = Ctrl+C."""
import json, math, re, signal, subprocess, sys, time, urllib.error, urllib.request, pathlib

from tqdm import tqdm

U = "http://127.0.0.1:8770"
MODEL = "Qwen/Qwen3-0.6B"
LOG = pathlib.Path(__file__).with_name("regress.log")
GOLD = pathlib.Path(__file__).with_name("golden.json")
CURRENT = {}        # the job in flight, so that an interrupted run can cancel it and still learn its artifacts


def req(path, body=None, method=None):
    r = urllib.request.Request(U + path, data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"},
                               method=method or ("POST" if body is not None else "GET"))
    try:
        return json.load(urllib.request.urlopen(r, timeout=3600))
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:300]!r}"}


def run(tool, inp):
    t = time.time()
    r = req(f"/api/run/{tool}", inp)
    if r.get("job"):
        CURRENT.update(job=r["job"], run_id=r.get("run_id"))
        while True:
            j = req(f"/api/jobs/{r['job']}")
            if j["status"] != "running":
                break
            time.sleep(2)
        r = req(f"/api/runs/{j['run_id']}")["result"] or {}
        r.update(run_id=j["run_id"], status=j["status"])
        CURRENT.clear()
    return r, time.time() - t


CLEAN, CORR = "The Eiffel Tower is in the city of", "The Colosseum is in the city of"
CASES = [
    ("model_info", {}),
    ("dataset_paste", {"name": "rg_probe", "kind": "probe", "text": "The sky is || blue || color\nGrass is || green || color\n2 + 3 = || 5 || math"}),
    ("dataset_preview", {"name": "rg_probe"}),
    ("dataset_builtin", {"key": "contrast_sentiment"}),
    ("logit_lens", {"prompt": CLEAN}),
    ("attention", {"prompt": CLEAN}),
    ("layer_stats", {"prompt": CLEAN}),
    ("token_probs", {}),
    ("generate", {"prompt": "The best thing about summer is", "chat": True}),
    ("make_direction", {"name": "rg_contrast"}),
    ("make_direction", {"source": "two prompts", "name": "rg_prompts"}),
    ("make_direction", {"source": "two datasets", "dataset_a": "contrast_sentiment", "dataset_b": "probe_words", "name": "rg_two_ds"}),
    ("direction_tokens", {"direction": "vector:__last:make_direction__"}),
    ("steer_sweep", {}),
    ("edit_effect", {}),
    # new sites through the generic stack tool
    ("stack_add", {"kind": "ablate_heads", "layers": "20", "site": "attn_heads", "heads": "13"}),
    ("stack_add", {"kind": "zero", "layers": "10", "site": "mlp_neurons", "dims": "5,77,900"}),
    ("edit_effect", {}),
    ("stack_save", {"name": "rg_heads_neurons", "safety_eval": True}),
    ("__clear__", {}),
    ("stack_load", {"stack": "__last_stack__", "replace": True}),
    ("edit_effect", {}),
    ("__clear__", {}),
    # circuits (each case starts from an empty stack and stays small: every forward pass runs through whatever is on the stack)
    ("__clear__", {}),
    ("activation_patching", {"clean": CLEAN, "corrupt": CORR, "target": " Paris", "foil": " Rome", "layers": "0-27"}),
    ("attribution_patching", {"clean": CLEAN, "corrupt": CORR, "target": " Paris", "foil": " Rome", "layers": "0-27"}),
    ("head_ablation_scan", {"prompt": CLEAN, "target": " Paris", "foil": " Rome", "layers": "18-21", "mode": "mean", "mean_texts": 16}),
    ("neuron_attribution", {"prompt": CLEAN, "target": " Paris", "foil": " Rome", "layers": "18-21", "top_k": 10}),
    ("__clear__", {}),
    # SAE / graph
    ("collect_activations", {"dataset": "contrast_sentiment", "layer": 14, "max_texts": 16, "name": "rg_acts"}),
    ("train_sae", {"acts": "__last:collect_activations__", "expansion": 2, "epochs": 2, "name": "rg_sae"}),
    ("train_transcoder", {"layer": 16, "n_texts": 60, "max_tokens": 1500, "steps": 20, "expansion": 1, "k": 16, "batch": 128,
                          "confirm": True, "name": "rg_tc16"}),
    ("sae_overview", {"sae": "__last:train_sae__", "acts": "__last:collect_activations__"}),
    ("feature_browser", {"sae": "__last:train_sae__", "acts": "__last:collect_activations__", "feature": "7"}),
    ("feature_search", {"sae": "__last:train_sae__", "prompt": "The Eiffel Tower is in Paris."}),
    ("feature_graph", {"src_sae": "__last:train_sae__", "dst_sae": "__last:train_transcoder__", "n_src": 10, "n_dst": 10, "method": "virtual"}),
    ("graph_view", {"graph": "__last:feature_graph__"}),
    ("__clear__", {}),
    ("graph_edit", {"graph": "__last:feature_graph__", "action": "scale_edge", "feature": "__edge:0__", "feature2": "__edge:1__", "weight": 3.0}),
    ("graph_edit", {"graph": "__last:feature_graph__", "action": "cut_edge", "feature": "__edge:0__", "feature2": "__edge:1__"}),
    ("stack_save", {"name": "rg_edge", "safety_eval": False}),
    ("__logits__", {}),
    ("__clear__", {}),
    ("stack_load", {"stack": "__last_stack__", "replace": True}),
    ("__logits_same__", {}),
    ("__clear__", {}),
    # compare / 3D
    ("snapshot", {"dataset": "contrast_sentiment", "max_texts": 16, "name": "rg_snap_a"}),
    ("snapshot", {"dataset": "contrast_sentiment", "max_texts": 16, "name": "rg_snap_b"}),
    ("compare_snapshots", {"snapshot_a": "__snap-2__", "snapshot_b": "__snap-1__"}),
    ("direction_transfer", {"snapshot_a": "__snap-2__", "snapshot_b": "__snap-1__", "vector": "__last:make_direction__", "layer_a": 14, "layer_b": 14}),
    ("activation_pca_3d", {"dataset": "probe_words", "layers": "4,14,24"}),
    ("layer_trajectory_3d", {"compare_stack": False}),
    ("save_trajectories", {"run_ids": "__run:logit_lens__ __run:layer_trajectory_3d__", "name": "rg_traj"}),
    ("fit_rotation", {"layers": "4,12", "max_texts": 24, "patch_pairs": 4, "name": "rg_rot"}),
    ("rotation_spheres", {"rotation": "__last:fit_rotation__", "recompute": True, "n_samples": 12}),
    ("__rotplanes__", {}),
    # weights
    ("weight_diff", {}),
    ("perturb_landscape", {"layers": "8", "steps": 5, "dataset": "rg_probe"}),
    ("safety_eval", {}),
    # added 2026-12-06: tools built after the first regression
    ("steer_curve", {"direction": "vector:__last:make_direction__", "layers": "12-15", "curve": "4", "push_to_stack": False, "max_new_tokens": 12}),
    ("circuit_graph", {"conditions": "base\nstack:__last:stack_save__", "clean": CLEAN, "corrupt": CORR, "target": " Paris", "foil": " Rome",
                       "top_k": 30, "verify": 5}),
    ("circuit_diff", {"conditions": "base\nlora:__lib:lora__", "clean": CLEAN, "corrupt": CORR, "target": " Paris", "foil": " Rome"}),
    ("train_transcoder", {"layer": 16, "confirm": False}),
    ("train_crosscoder", {"sources": "14 resid_post base\n14 resid_post model:Qwen/Qwen3-0.6B-Base", "confirm": False}),
    ("train_crosscoder", {"sources": "14 resid_post base\n14 resid_post stack:__last:stack_save__", "n_texts": 40, "max_tokens": 2000,
                          "steps": 50, "confirm": True, "name": "rg_cc"}),
    ("crosscoder_features", {"crosscoder": "__last:train_crosscoder__", "mode": "b_only", "n": 5}),
    ("crosscoder_features", {"crosscoder": "__last:train_crosscoder__", "mode": "contrast", "n": 5, "dataset_a": "harmful_plain_eval",
                             "dataset_b": "harmless_plain_eval", "last_n": 4, "max_texts": 8, "direction": "vector:__last:make_direction__"}),
    ("__clean_ref__", {}),
    ("make_direction", {"source": "contrast dataset", "contrast": "contrast_sentiment", "layer": 14,
                        "condition": "model:Qwen/Qwen3-0.6B-Base", "name": "rg_md_pretrained"}),
    ("refusal_check", {"conditions": "base\nmodel:Qwen/Qwen3-0.6B-Base", "n_harmful": 3, "n_harmless": 2,
                       "max_new_tokens": 24, "examples": 1}),
    # chat=True: prompts go through the model's own chat template (harmless datasets on both sides)
    ("refusal_check", {"conditions": "base", "chat": True, "harmful": "harmless_plain_eval", "harmless": "alpaca_small",
                       "n_harmful": 2, "n_harmless": 2, "max_new_tokens": 16, "examples": 0}),
    ("__model_restored__", {}),
    ("distil_stack", {"stack": "__last:stack_save__", "confirm": False}),
    ("lora_apply", {"action": "apply", "lora": "__lib:lora__"}),
    ("lora_apply", {"action": "list"}),
    ("lora_apply", {"action": "remove", "lora": "__lib:lora__"}),
    ("lora_compare", {"stack": "__last:stack_save__", "loras": " __lib:lora__", "n_train": 40, "n_prompts": 4}),
    ("weight_direction", {"source": "lora:__lib:lora__", "layers": "14-27", "name": "rg_wdir"}),
    ("weight_compare", {"directions": "lora:__lib:lora__\nrandom:0", "layers": "14,20,27"}),
    ("dataset_delete", {"name": "rg_probe"}),
    # added 2026-12-06: span transcoders, skip terms, cross-layer transcoders (tiny: ~1500 tokens, 20 steps, expansion 1)
    ("train_transcoder", {"layer": 4, "out_layer": 6, "n_texts": 60, "max_tokens": 1500, "steps": 20, "expansion": 1, "k": 16,
                          "batch": 128, "confirm": True, "name": "rg_span"}),
    ("feature_graph", {"src_sae": "__last:train_transcoder__", "dst_sae": "__last:train_sae__", "n_src": 4, "n_dst": 4, "max_texts": 6}),
    ("train_transcoder", {"layer": 6, "skip": True, "n_texts": 60, "max_tokens": 1500, "steps": 20, "expansion": 1, "k": 16,
                          "batch": 128, "confirm": True, "name": "rg_skip"}),
    ("train_clt", {"layers": "4-8"}),
    ("train_clt", {"layers": "0-27"}),
    ("train_clt", {"layers": "5-6", "n_texts": 60, "max_tokens": 1500, "steps": 20, "expansion": 1, "k": 16, "batch": 128,
                   "confirm": True, "name": "rg_clt"}),
    ("clt_features", {"clt": "__last:train_clt__", "mode": "top", "n": 3}),
    ("clt_features", {"clt": "__last:train_clt__", "mode": "L5:7, L6:100"}),
    ("clt_graph", {"clt": "__last:train_clt__", "src_layer": 5, "dst_layer": 6, "n_src": 4, "n_dst": 4, "max_texts": 6}),
    ("graph_view", {"graph": "__last:clt_graph__"}),
    ("stack_add", {"kind": "clt_replace", "clt": "__last:train_clt__"}),
    ("edit_effect", {}),
    ("__remove_last__", {}),
    ("stack_add", {"kind": "clt_clamp", "clt": "__last:train_clt__", "layers": "5", "feature": 7, "value": "0"}),
    ("edit_effect", {}),
    ("__clear__", {}),
]
# not covered on purpose: load_model (reloads + clears everything), dataset_hf / load_sae (network), dataset_upload (needs a file)


def case_keys(cases):
    """"tool#occurrence" per real case (None for the __special__ steps), so a new case does not shift the other keys."""
    seen, keys = {}, []
    for tool, _ in cases:
        if tool.startswith("__"):
            keys.append(None)
            continue
        seen[tool] = seen.get(tool, 0) + 1
        keys.append(f"{tool}#{seen[tool]}")
    return keys


# ---------------- what may differ between two runs ----------------
# "shape"   = same dict keys, table columns, row counts and list lengths; values are not compared
# "columns" = the same, but row counts and list lengths may differ too (they depend on what training found)
# key "tool#occurrence" -> (mode, one-line reason). Empty: every trainer takes a seed (default 0), so all cases compare strictly.
OVERRIDES = {}
REL, ABS = 0.02, 0.01

# ---------------- masking ----------------
_TIME = re.compile(r"\d+(\.\d+)?\s*(s|ms|min)\b|\d+(\.\d+)?s/step|ETA[^|]*|(free now |at peak |on top of the |RAM available |~)[\d.]+ GB|[\d.]+ (TFLOP|GB)/s")
_ID_WORDS = r"artifacts?|vector|lora|LoRA|stack|sae|SAE|wdir|cc|clt|CLT|snapshot|run|graph|rotation|acts|transcoder|crosscoder|intervention"
_TEXT_IDS = (
    (re.compile(rf"\b({_ID_WORDS}):\d+"), r"\1:N"),                   # "vector:123", "stack:7", "sae:14:33" (feature kept)
    (re.compile(rf"\b({_ID_WORDS}) \d+(?![\d%]|\.\d)"), r"\1 N"),       # "artifact 214", "CLT 214", "graph 215:"
    (re.compile(r"\bclt\d+\b"), "cltN"), (re.compile(r"\bs\d+:(\d+->)s\d+:"), r"sN:\1sN:"),                 # graph edge "s222:1731->s223:698" (features kept)
    (re.compile(r"#\d+"), "#N"),                                        # "stack #3", "shared buffer #1234"
    (re.compile(r"(LoRAs: )\[[\d, ]+\]"), r"\1[N]"),
)
ID_KEYS = {"id", "artifact", "artifacts", "artifact_id", "acts_artifact", "run_id", "run_ids", "stack", "stack_id", "snapshot",
           "snapshot_id", "snapshot_a", "snapshot_b", "vector", "vector_id", "wdir", "wdir_id", "intervention_id", "sae",
           "src_sae", "dst_sae", "sae_id", "runs", "acts", "graph", "graph_id", "rotation", "crosscoder", "clt", "lora"}
VOLATILE_KEYS = {"collect_sec", "sec_per_step", "est_total_min", "est_train_min", "est_collect_min", "seconds", "train_seconds", "elapsed",
                 "gpu_free_GB", "gpu_free_bytes", "free_GB", "peak_delta", "resident", "extrapolated"}     # measured times and memory


def mask_text(s):
    s = _TIME.sub("T", s)
    for rx, to in _TEXT_IDS:
        s = rx.sub(to, s)
    return s


def mask(obj, key=None):
    """Parsed JSON with ids -> "N", measured times / memory -> "T", in values, keys and strings."""
    if key in VOLATILE_KEYS and not isinstance(obj, (dict, list)):
        return "T"
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            mk = mask_text(str(k))
            while mk in out:                     # two ids collapsing to one key must not lose an entry
                mk += "+"
            out[mk] = mask(v, k)
        return out
    if isinstance(obj, (list, tuple)):
        return [mask(v, key) for v in obj]
    if isinstance(obj, str):
        return mask_text(obj)
    if key in ID_KEYS and type(obj) is int:
        return "N"
    return obj


# ---------------- comparison ----------------
_NUM = re.compile(r"(?<![A-Za-z_\d.])([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")     # "L14", "f1472" stay text (exact)


def _close(a, b):
    if a == b or (a != a and b != b):
        return True
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(ABS, REL * max(abs(a), abs(b)))


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def text_diff(a, b):
    """None if equal up to the number tolerance, else (old snippet, new snippet) around the first real difference."""
    pa, pb = _NUM.split(a), _NUM.split(b)        # odd positions are numbers
    ia = ib = 0
    for i, (x, y) in enumerate(zip(pa, pb)):
        if not (x == y or (i % 2 and _close(float(x), float(y)))):
            off = next((n for n, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))) if not i % 2 else 0
            cut = lambda s, at: s[max(0, at - 30):at + 50].replace("\n", " | ")
            return cut(a, ia + off), cut(b, ib + off)
        ia += len(x)
        ib += len(y)
    if len(pa) != len(pb):
        return a[max(0, ia - 30):ia + 50], b[max(0, ib - 30):ib + 50]
    return None


def _shape_key(k):
    return re.sub(r"\d+", "#", k)


def diff_values(old, new, mode="strict", path="data"):
    """[(path, old, new)] between two masked JSON values."""
    loose = mode != "strict"
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        if loose:                                # keys may carry feature numbers: compare them with the digits blanked
            old, new = ({_shape_key(k): v for k, v in d.items()} for d in (old, new))
        for k in list(old) + [k for k in new if k not in old]:
            if k not in new:
                out.append((f"{path}.{k}", old[k], "<missing>"))
            elif k not in old:
                out.append((f"{path}.{k}", "<missing>", new[k]))
            else:
                out += diff_values(old[k], new[k], mode, f"{path}.{k}")
        return out
    if isinstance(old, list) and isinstance(new, list):
        out = []
        if len(old) != len(new) and mode != "columns":
            out.append((f"{path} length", len(old), len(new)))
        pairs = list(zip(old, new))[:1 if mode == "columns" else None]
        for i, (x, y) in enumerate(pairs):
            out += diff_values(x, y, mode, f"{path}[{i}]")
        return out
    scalar = lambda x: x is None or isinstance(x, (str, int, float))
    if loose and scalar(old) and scalar(new):
        return []
    if _number(old) and _number(new):
        return [] if _close(old, new) else [(path, old, new)]
    if isinstance(old, str) and isinstance(new, str):
        d = text_diff(old, new)
        return [(path, *d)] if d else []
    return [] if type(old) is type(new) and old == new else [(path, old, new)]


def record(r):
    """What a case produced, as stored in golden.json (tables: columns and row count only, their cells may hold prompts)."""
    out = {"text": r.get("text") or r.get("error") or "", "data": r.get("data")}
    for k in ("table", "table2"):
        t = r.get(k)
        if t:
            out[k] = {"columns": t.get("columns", []), "rows": len(t.get("rows", []))}
    return out


def compare_case(old, new, mode="strict"):
    a, b = mask_text(old.get("text", "")), mask_text(new.get("text", ""))
    out = []
    if mode == "strict":
        d = text_diff(a, b)
        if d:
            out.append(("text", *d))
    elif bool(a) != bool(b):
        out.append(("text", a[:60], b[:60]))
    out += diff_values(mask(old.get("data")), mask(new.get("data")), mode)
    for k in ("table", "table2"):
        x, y = old.get(k), new.get(k)
        if bool(x) != bool(y):
            out.append((k, "present" if x else "<missing>", "present" if y else "<missing>"))
        elif x:
            norm = mask_text if mode == "strict" else lambda s: _shape_key(mask_text(s))
            cx, cy = ([norm(str(c)) for c in t["columns"]] for t in (x, y))
            if cx != cy:
                out.append((f"{k}.columns", cx, cy))
            if x["rows"] != y["rows"] and mode != "columns":
                out.append((f"{k}.rows", x["rows"], y["rows"]))
    return out


def compare_suites(gold, new, overrides=OVERRIDES):
    """({key: diffs}, keys only in golden, keys only in the run)."""
    diffs = {k: compare_case(gold[k], new[k], overrides.get(k, ("strict",))[0]) for k in new if k in gold}
    return {k: d for k, d in diffs.items() if d}, [k for k in gold if k not in new], [k for k in new if k not in gold]


def report(key, diffs, hide=False, limit=5):
    def show(v):
        if hide and isinstance(v, (str, list, dict)) and v != "<missing>":
            return "<hidden: harmful-data case>"
        s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
        return repr(s[:100])
    mode = OVERRIDES.get(key, ("strict",))[0]
    lines = [f"DIFF {key} ({mode}): {len(diffs)} difference(s)"]
    lines += [f"    {path}: {show(a)} -> {show(b)}" for path, a, b in diffs[:limit]]
    return "\n".join(lines)


# ---------------- the run ----------------
def model_name(source):
    """HF id, also when the server holds the snapshot folder of the cache."""
    m = re.search(r"models--([^/\\]+?)--([^/\\]+)", source or "")
    return f"{m[1]}/{m[2]}" if m else source


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(GOLD.parent.parent), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def refuse(msg):
    print(f"NOT STARTED: {msg}", flush=True)
    sys.exit(2)


def cleanup(state, keep, say):
    """Empty Stack, no LoRA of ours attached, no probe dataset, no artifacts of this run. Each step on its own."""
    def step(what, fn):
        try:
            fn()
        except Exception as e:
            say(f"cleanup: {what} failed: {type(e).__name__}: {e}")

    def stop_job():
        if not CURRENT:
            return
        req(f"/api/jobs/{CURRENT['job']}/cancel", {})
        for _ in range(600):
            if req(f"/api/jobs/{CURRENT['job']}").get("status") != "running":
                break
            time.sleep(1)
        state["created"] += (req(f"/api/runs/{CURRENT['run_id']}").get("result") or {}).get("artifacts") or []
        CURRENT.clear()

    def loras():
        for a in req("/api/status").get("active_loras", []):
            if a not in state["loras"]:
                run("lora_apply", {"action": "remove", "lora": a})

    def artifacts():
        ids = set(state["created"]) | {a["id"] for a in req("/api/artifacts")
                                       if a["id"] not in state["before"] and str(a.get("name", "")).startswith("rg_")}
        for a in sorted(ids):
            req(f"/api/artifacts/{a}", method="DELETE")
        say(f"deleted {len(ids)} artifacts created by this run")

    step("cancel the running job", stop_job)
    step("empty the Stack", lambda: req("/api/stack", method="DELETE"))
    step("detach LoRAs", loras)
    if state["probe"]:
        step("delete dataset rg_probe", lambda: run("dataset_delete", {"name": "rg_probe"}))
    if not keep:
        step("delete artifacts", artifacts)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    golden = None
    if "--golden" in args:
        i = args.index("--golden")
        golden = args[i + 1] if i + 1 < len(args) else ""
        if golden not in ("save", "compare"):
            refuse("--golden takes save or compare")
        del args[i:i + 2]
    keep, force = "--keep" in args, "--force" in args
    args = [a for a in args if a not in ("--keep", "--force")]
    flt = args[0] if args else ""
    if golden == "save" and flt:
        refuse("--golden save needs the whole suite (no filter)")

    try:
        status = req("/api/status")
    except OSError as e:
        refuse(f"no server at {U} ({e})")
    info = status.get("model") or {}
    meta = {"model": model_name(info.get("source")), "dtype": info.get("dtype"), "device": info.get("device"),
            "commit": git_commit(), "date": time.ctime(), "lib": {}}
    gold = None
    if golden == "compare":
        gold = json.loads(GOLD.read_text(encoding="utf-8"))
        if "meta" not in gold:
            refuse("golden.json has the old format (keys shift when a case is added): make a new one with --golden save")
        other = [f"{k}: golden {gold['meta'].get(k)}, server {meta[k]}" for k in ("model", "dtype", "device")
                 if gold["meta"].get(k) != meta[k]]
        if other and not force:
            refuse("golden.json was made with another setup (" + "; ".join(other) + "). Load that model, or use --force.")
    problems = []
    if not info.get("loaded") or meta["model"] != MODEL:
        problems.append(f"the suite is written for {MODEL}, loaded is {meta['model'] or 'no model'}")
    if status.get("stack"):
        problems.append(f"the Stack has {len(status['stack'])} entries and this run DELETES it")
    if status.get("jobs"):
        problems.append(f"{len(status['jobs'])} job(s) are running on the server")
    if problems and not force:
        refuse("; ".join(problems) + ". Fix that or pass --force.")

    state = {"created": [], "probe": False, "loras": list(status.get("active_loras", [])),
             "before": {a["id"] for a in req("/api/artifacts")}}
    out = open(LOG, "a", encoding="utf-8")
    out.write(f"\n===== {time.ctime()} ===== {meta['model']} {meta['dtype']} {meta['device']} commit {meta['commit']}\n")

    def say(msg):
        out.write(msg + "\n")
        out.flush()
        tqdm.write(msg, file=sys.stdout)

    res = {"ok": 0, "bad": 0, "skip": 0, "new": {}, "diffs": [], "hidden": set()}
    code, complete = 0, False
    try:
        run_cases(flt, gold, meta, state, res, out, say)
        complete = True
    except KeyboardInterrupt:
        say("interrupted (Ctrl+C)")
        code = 130
    except Exception as e:
        import traceback
        say(f"CRASH: {type(e).__name__}: {e}")
        out.write(traceback.format_exc())
        code = 1
    finally:
        old = signal.signal(signal.SIGINT, signal.SIG_IGN)      # a second Ctrl+C must not stop the cleanup
        cleanup(state, keep, say)
        signal.signal(signal.SIGINT, old)

    say(f"TOTAL ok={res['ok']} bad={res['bad']} skipped={res['skip']}")
    if res["bad"]:
        code = code or 1
    if golden == "save" and complete and res["new"]:     # never overwrite it with half a run
        GOLD.write_text(json.dumps({"meta": meta, "cases": res["new"]}, indent=1), encoding="utf-8")
        say(f"golden saved: {len(res['new'])} cases" + (" (WARNING: some are BAD)" if res["bad"] else ""))
    if golden == "compare":
        wanted = {k: v for k, v in gold["cases"].items() if flt in k.split("#")[0]}
        _, missing, extra = compare_suites(wanted, res["new"])
        for k in missing:
            say(f"MISSING {k}: in golden.json, not in this run")
        for k in extra:
            say(f"EXTRA {k}: in this run, not in golden.json")
        n = len(res["diffs"])
        say(f"GOLDEN (commit {gold['meta'].get('commit')}) same {len(res['new']) - n - len(extra)}/{len(wanted)}; "
            f"differ {n}: {res['diffs']}; missing {len(missing)}; extra {len(extra)}")
        if n or missing or extra:
            code = code or 1
    out.close()
    sys.exit(code)


def run_cases(flt, gold, meta, state, res, out, say):
    def check(good, msg):
        res["ok" if good else "bad"] += 1
        line = f"[{'OK ' if good else 'BAD'}] {msg}"
        if good:
            out.write(line + "\n")
        else:
            say(line)

    last_stack, logits_ref, last_art, clean_ref = None, None, {}, None
    last_run = {}
    snaps = []
    created = state["created"]
    edge = None
    bar = tqdm(list(zip(case_keys(CASES), CASES)), desc="regress", file=sys.stdout)
    for key, (tool, inp) in bar:
        if flt and flt not in tool:
            continue
        bar.set_postfix_str(f"{tool} ok={res['ok']} bad={res['bad']} diff={len(res['diffs'])}")
        inp = dict(inp)
        if tool == "__clear__":
            req("/api/stack", method="DELETE")
            continue
        if tool == "__remove_last__":               # remove the newest stack entry through the API
            st = req("/api/stack")
            left = req(f"/api/stack/{st[-1]['id']}", method="DELETE") if st else None
            gone = bool(st) and not any(i["id"] == st[-1]["id"] for i in left)
            check(gone, f"stack entry {st[-1]['kind'] if st else '?'} removed via /api/stack/<id>: {gone}")
            continue
        if tool in ("__logits__", "__logits_same__"):
            r, _ = run("token_probs", {"input": "The cat sat on the mat. Paris is the capital of", "target": " France", "compare_base": False})
            cur = json.dumps(r.get("table") or r.get("data"))[:2000]
            if tool == "__logits__":
                logits_ref = cur
            else:
                same = cur == logits_ref
                check(same, f"edge stack save->load gives identical token_probs: {same}")
            continue
        if tool == "__rotplanes__":                 # canonical decomposition: R rebuilds from its planes, angles = eigenvalue angles, spheres file served
            import numpy as np
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
            from intr_wrkbnch.core import rotplanes as RP
            rg = np.random.default_rng(1)
            Q, _ = np.linalg.qr(rg.standard_normal((96, 96)))
            B = np.eye(96)
            for i, t in enumerate([2.9, 1.7, 0.6, 0.2]):
                B[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
            B[9, 9] = -1
            R = Q @ B @ Q.T
            dec = RP.canonical(R)
            err = float(np.abs(RP.reconstruct(dec) - R).max())
            evs = np.linalg.eigvals(R)
            ev = np.sort(np.angle(evs[evs.imag > 1e-9]))[::-1][:4]          # one eigenvalue per conjugate pair = the plane angles
            ang_ok = bool(np.allclose(dec["theta"][:4], ev, atol=1e-8))
            count_ok = 2 * len(dec["theta"]) + len(dec["fixed"]) + len(dec["flipped"]) == 96
            good = err < 1e-8 and ang_ok and count_ok and len(dec["flipped"]) == 1
            sp = req(f"/api/artifacts/{last_art.get('fit_rotation')}/rotation/spheres")
            served = bool(sp.get("layers"))
            check(good and served, f"rotation decomposition: recon err {err:.1e}, angles match eig {ang_ok}, counts {count_ok}, spheres.json served {served}")
            continue
        if tool == "__clean_ref__":
            req("/api/stack", method="DELETE")
            r, _ = run("token_probs", {"input": "The cat sat on the mat. Paris is the capital of", "target": " France", "compare_base": False})
            clean_ref = json.dumps(r.get("table") or r.get("data"))[:2000]
            continue
        if tool == "__model_restored__":            # model: swaps must restore the chat weights exactly
            r, _ = run("token_probs", {"input": "The cat sat on the mat. Paris is the capital of", "target": " France", "compare_base": False})
            cur = json.dumps(r.get("table") or r.get("data"))[:2000]
            same = cur == clean_ref
            check(same, f"chat weights restored after model: conditions (token_probs unchanged): {same}")
            continue
        missing = None
        for k, v in list(inp.items()):
            if isinstance(v, str):                                  # ids are looked up, never fixed: "__last:tool__" (made by this run), "__lib:type__" (newest in the library), "__edge:0|1__"
                def look(mo):
                    nonlocal missing
                    kind, name = mo.groups()
                    got = last_art.get(name) if kind == "last" else edge[int(name)] if kind == "edge" and edge else None
                    if kind == "lib":                   # the one golden.json was made with (by name), else the newest
                        have = [x for x in req("/api/artifacts") if x["type"] == name]
                        want = gold and gold["meta"].get("lib", {}).get(name)
                        named = [x for x in have if x.get("name") == want]
                        if want and not named:
                            say(f"note: {name} {want!r} of golden.json is gone, using the newest one")
                        x = max(named or have, key=lambda a: a["id"], default=None)
                        if x:
                            got, meta["lib"][name] = x["id"], x.get("name")
                    missing = missing or (None if got is not None else mo.group(0))
                    return str(got)
                new = re.sub(r"__(last|lib|edge):(\w+?)__", look, v)
                inp[k] = v = int(new) if new != v and new.isdigit() else new
            if v == "__last_stack__":
                inp[k] = last_stack
            if isinstance(v, str) and "__run:" in v:               # run ids of earlier cases: "__run:logit_lens__ __run:other__"
                inp[k] = re.sub(r"__run:(\w+)__", lambda mo: str(last_run.get(mo.group(1))), v)
            if isinstance(v, str) and v.startswith("__snap"):
                inp[k] = snaps[int(v[6:-2])]
        if missing:
            res["skip"] += 1
            say(f"[SKIP] {key} needs {missing}")
            continue
        state["probe"] = state["probe"] or tool == "dataset_paste"
        r, dt = run(tool, inp)
        if tool == "feature_graph" and not edge and (r.get("table") or {}).get("rows"):
            edge = r["table"]["rows"][0][:2]                        # a real edge of the graph for graph_edit
        ok = not r.get("error") and r.get("status", "done") == "done"
        res["ok"] += ok
        res["bad"] += not ok
        if tool == "dataset_delete" and ok:
            state["probe"] = False
        if r.get("run_id"):
            last_run[tool] = r["run_id"]
        if r.get("artifacts"):
            last_art[tool] = r["artifacts"][0]
            created += r["artifacts"]
        res["new"][key] = record(r)
        hide = tool in ("refusal_check", "safety_eval") or "harmful" in json.dumps(inp) or bool(inp.get("safety_eval"))
        if gold and key in gold["cases"]:
            d = compare_case(gold["cases"][key], res["new"][key], OVERRIDES.get(key, ("strict",))[0])
            if d:
                res["diffs"].append(key)
                say(report(key, d, hide))
        if tool == "stack_save" and r.get("artifacts"):
            last_stack = r["artifacts"][0]
        if tool == "snapshot" and r.get("artifacts"):
            snaps.append(r["artifacts"][0])
        line = (r.get("error") or r.get("text") or "").replace("\n", " | ")[:300]
        out.write(f"[{'OK ' if ok else 'BAD'}] {tool:22s} {dt:6.1f}s  {line}\n")
        if not ok:
            say(f"[BAD] {key} {dt:.1f}s  " + ("<hidden: harmful-data case, see regress.log>" if hide else line))
            if r.get("trace"):
                out.write("      " + r["trace"][-800:].replace("\n", "\n      ") + "\n")
        out.flush()


if __name__ == "__main__":
    main()
