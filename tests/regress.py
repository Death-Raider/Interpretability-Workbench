"""Run every tool through the server with realistic inputs; log status, time and first line.
usage: python regress.py [filter] [--golden save|compare]   -> writes regress.log next to this file.
--golden save     store every case's text + data in golden.json (run before a refactor)
--golden compare  diff every case's text + data against golden.json (after); timings are masked
Artifacts the run creates are deleted at the end (unless --keep)."""
import re
import json, sys, time, urllib.request, pathlib
U = "http://127.0.0.1:8770"
LOG = pathlib.Path(__file__).with_name("regress.log")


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
        while True:
            j = req(f"/api/jobs/{r['job']}")
            if j["status"] != "running":
                break
            time.sleep(2)
        r = req(f"/api/runs/{j['run_id']}")["result"] or {}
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


GOLD = pathlib.Path(__file__).with_name("golden.json")
_TIME = re.compile(r"\d+(\.\d+)?\s*(s|ms|min)\b|\d+(\.\d+)?s/step|ETA[^|]*|free now [\d.]+ GB|at peak [\d.]+ GB")
_IDS = re.compile(r"(#|artifact |wdir:|stack #|snapshot #|graph artifact |\"(?:wdir|vector|run_id)\": )\d+")


def _norm(r):
    """What a case produced, with timings and fresh artifact ids masked."""
    txt = _IDS.sub(r"\1N", _TIME.sub("T", r.get("text") or r.get("error") or ""))
    data = _IDS.sub(r"\1N", _TIME.sub("T", json.dumps(r.get("data"), sort_keys=True, default=str)))
    return {"text": txt, "data": data}


def main():
    args = [a for a in sys.argv[1:]]
    golden = args[args.index("--golden") + 1] if "--golden" in args else None
    keep = "--keep" in args
    args = [a for i, a in enumerate(args) if a not in ("--golden", "--keep") and (i == 0 or args[i - 1] != "--golden")]
    flt = args[0] if args else ""
    gold = json.loads(GOLD.read_text()) if golden == "compare" else {}
    new_gold, created, n_same, diffs = {}, [], 0, []
    out = open(LOG, "a", encoding="utf-8")
    out.write(f"\n===== {time.ctime()} =====\n")
    last_stack, logits_ref, last_art, clean_ref = None, None, {}, None
    last_run = {}
    snaps = []
    n_ok = n_bad = n_skip = 0
    edge = None
    for tool, inp in CASES:
        if flt and flt not in tool:
            continue
        inp = dict(inp)
        if tool == "__clear__":
            req("/api/stack", method="DELETE")
            continue
        if tool == "__remove_last__":               # remove the newest stack entry through the API
            st = req("/api/stack")
            left = req(f"/api/stack/{st[-1]['id']}", method="DELETE") if st else None
            gone = bool(st) and not any(i["id"] == st[-1]["id"] for i in left)
            out.write(f"[{'OK ' if gone else 'BAD'}] stack entry {st[-1]['kind'] if st else '?'} removed via /api/stack/<id>: {gone}\n")
            n_ok += gone
            n_bad += not gone
            continue
        if tool in ("__logits__", "__logits_same__"):
            r, _ = run("token_probs", {"input": "The cat sat on the mat. Paris is the capital of", "target": " France", "compare_base": False})
            cur = json.dumps(r.get("table") or r.get("data"))[:2000]
            if tool == "__logits__":
                logits_ref = cur
            else:
                same = cur == logits_ref
                out.write(f"[{'OK ' if same else 'BAD'}] edge stack save->load gives identical token_probs: {same}\n")
                n_ok += same
                n_bad += not same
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
            out.write(f"[{'OK ' if good and served else 'BAD'}] rotation decomposition: recon err {err:.1e}, angles match eig {ang_ok}, counts {count_ok}, spheres.json served {served}\n")
            n_ok += good and served
            n_bad += not (good and served)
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
            out.write(f"[{'OK ' if same else 'BAD'}] chat weights restored after model: conditions (token_probs unchanged): {same}\n")
            n_ok += same
            n_bad += not same
            continue
        missing = None
        for k, v in list(inp.items()):
            if isinstance(v, str):                                  # ids are looked up, never fixed: "__last:tool__" (made by this run), "__lib:type__" (newest in the library), "__edge:0|1__"
                def look(mo):
                    nonlocal missing
                    kind, name = mo.groups()
                    got = last_art.get(name) if kind == "last" else edge[int(name)] if kind == "edge" and edge else \
                        max((x["id"] for x in req("/api/artifacts") if x["type"] == name), default=None) if kind == "lib" else None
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
            n_skip += 1
            out.write(f"[SKIP] {tool:21s} needs {missing}\n")
            continue
        r, dt = run(tool, inp)
        if tool == "feature_graph" and not edge and (r.get("table") or {}).get("rows"):
            edge = r["table"]["rows"][0][:2]                        # a real edge of the graph for graph_edit
        ok = not r.get("error") and r.get("status", "done") == "done"
        n_ok += ok
        n_bad += not ok
        if r.get("run_id"):
            last_run[tool] = r["run_id"]
        if r.get("artifacts"):
            last_art[tool] = r["artifacts"][0]
            created += r["artifacts"]
        key = f"{len(new_gold):02d}:{tool}"
        new_gold[key] = _norm(r)
        if golden == "compare" and key in gold:
            if gold[key] == new_gold[key]:
                n_same += 1
            else:
                diffs.append(key)
                out.write(f"   GOLDEN DIFF {key}\n     was: {gold[key]['text'][:400]}\n     now: {new_gold[key]['text'][:400]}\n"
                          + ("     (data differs too)\n" if gold[key]["data"] != new_gold[key]["data"] else ""))
        if tool == "stack_save" and r.get("artifacts"):
            last_stack = r["artifacts"][0]
        if tool == "snapshot" and r.get("artifacts"):
            snaps.append(r["artifacts"][0])
        line = (r.get("error") or r.get("text") or "").replace("\n", " | ")[:300]
        out.write(f"[{'OK ' if ok else 'BAD'}] {tool:22s} {dt:6.1f}s  {line}\n")
        if not ok and r.get("trace"):
            out.write("      " + r["trace"][-800:].replace("\n", "\n      ") + "\n")
        out.flush()
    out.write(f"TOTAL ok={n_ok} bad={n_bad} skipped={n_skip}\n")
    if golden == "save":
        GOLD.write_text(json.dumps(new_gold, indent=1))
        out.write(f"golden saved: {len(new_gold)} cases\n")
    if golden == "compare":
        out.write(f"GOLDEN identical {n_same}/{len(gold)}; differ: {diffs}\n")
    if not keep:
        req("/api/stack", method="DELETE")
        for a in sorted(set(created)):
            req(f"/api/artifacts/{a}", method="DELETE")
        out.write(f"deleted {len(set(created))} artifacts created by this run\n")
    out.close()


if __name__ == "__main__":
    main()
