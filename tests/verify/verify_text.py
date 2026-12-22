"""Workbench vs plain Hugging Face on a REAL text model that is already in the HF cache (nothing is downloaded).

Usage (from the repo root):
    .venv\\Scripts\\python tests/verify/verify_text.py <hf id> [--device cpu|cuda] [--dtype float32|bfloat16]

One copy of the weights at a time: every plain-HF reference (logits, hidden states, edited runs, greedy text) is computed
first and kept on the CPU, the HF model is deleted, then the workbench loads the model and is compared.
One row per check; exits 1 if any fails. The hooks on the plain model are written here (tests/test_text_families.py
uses them too) and share nothing with the workbench's module lookup.
"""
import argparse
import gc
import os
import sys
import tempfile
from pathlib import Path

import torch

PROMPTS = ["The capital of France is", "def fibonacci(n):\n    if n < 2:", "Water boils at a temperature of"]


# ---------------------------------------------------------------- the independent view of the plain HF model
def _layers(hf):
    for path in ("model.language_model.layers", "model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        try:
            return hf.get_submodule(path)
        except AttributeError:
            pass
    raise AssertionError("no decoder layers found")


def _first(mod, *names):
    return next((getattr(mod, n) for n in names if hasattr(mod, n)), None)


def _site(hf, layer, site):
    """(module, is_input) for a workbench site. 'What attention / the MLP adds' is the post-norm where there is one."""
    L = _layers(hf)[layer]
    attn = _first(L, "self_attn", "attn", "attention")
    post = hasattr(L, "post_feedforward_layernorm")
    mlp = _first(L, "mlp", "block_sparse_moe")   # OPT has none: fc1 and fc2 sit in the layer
    if site == "resid_pre":
        return L, True
    if site == "resid_post":
        return L, False
    if site == "attn_out":
        return (L.post_attention_layernorm if post else attn), False
    if site == "mlp_out":
        return (L.post_feedforward_layernorm if post else L.fc2 if mlp is None else mlp), False
    if site == "mlp_in":
        return (L.fc1 if mlp is None else mlp), True
    if site == "attn_heads":
        return _first(attn, "o_proj", "c_proj", "dense", "out_proj"), True
    if site == "mlp_neurons":
        return (L.fc2 if mlp is None else _first(mlp, "down_proj", "c_proj", "dense_4h_to_h")), True
    raise ValueError(site)


def _hf_hook(hf, layer, site, fn):
    mod, is_input = _site(hf, layer, site)
    if is_input:
        def pre(m, args, kwargs):
            if args:
                return (fn(args[0]),) + args[1:], kwargs
            return args, dict(kwargs, hidden_states=fn(kwargs["hidden_states"]))
        return mod.register_forward_pre_hook(pre, with_kwargs=True)

    def post(m, args, out):
        return (fn(out[0]),) + out[1:] if isinstance(out, tuple) else fn(out)
    return mod.register_forward_hook(post)


@torch.no_grad()
def _hf_logits(hf, ids, hooks=()):
    hs = [_hf_hook(hf, *h) for h in hooks]
    try:
        return hf(input_ids=ids, use_cache=False).logits[0].float().cpu()
    finally:
        for h in hs:
            h.remove()


# ---------------------------------------------------------------- the run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="HF repo id in the local cache, or a model folder")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()
    os.environ.update(WB_MODE="local", WB_DATA=tempfile.mkdtemp(prefix="wb_verify_"), WB_DEVICE=args.device,
                      WB_AUTOLOAD="0", HF_HUB_OFFLINE="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.stdout.reconfigure(errors="replace")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tol = 1e-3 if args.dtype == "float32" else 5e-2
    head_off = lambda hd: lambda h: torch.cat([h[..., :hd], h[..., hd:2 * hd] * 0, h[..., 2 * hd:]], -1)
    edits = [("zero", {}, lambda h: h * 0), ("scale", {"factor": 2.5}, lambda h: h * 2.5)]
    sites = ["resid_pre", "resid_post", "attn_out", "mlp_out", "mlp_in", "attn_heads", "mlp_neurons"]

    # -------- 1. plain HF reference --------
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    vlm = getattr(AutoConfig.from_pretrained(args.model, local_files_only=True), "vision_config", None) is not None
    hf = (AutoModelForImageTextToText if vlm else AutoModelForCausalLM).from_pretrained(       # a VLM: its text half is checked
        args.model, local_files_only=True, dtype=getattr(torch, args.dtype), attn_implementation="eager").to(args.device).eval()
    cfg = hf.config.get_text_config()
    nl = cfg.num_hidden_layers
    mid = nl // 2
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    try:
        _site(hf, mid, "mlp_neurons")[0].weight
    except AttributeError:
        sites.remove("mlp_neurons")          # mixture-of-experts: no single down projection
    ref = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.to(args.device)
        with torch.no_grad():
            out = hf(input_ids=ids, output_hidden_states=True, use_cache=False)
        r = {"logits": out.logits[0].float().cpu(), "hs": [h[0].float().cpu() for h in out.hidden_states], "edits": {}}
        for site in sites:
            for kind, _, fn in edits:
                r["edits"][kind, site] = _hf_logits(hf, ids, [(mid, site, fn)])[-1]
        r["edits"]["head 1 off", "attn_heads"] = _hf_logits(hf, ids, [(mid, "attn_heads", head_off(hd))])[-1]
        h = _hf_hook(hf, mid, "resid_post", lambda x: x * 1.5)
        try:
            gen = hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=8,
                              pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        finally:
            h.remove()
        r["gen"] = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        ref.append(r)
    del hf, out
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------- 2. the workbench --------
    import interpretability_workbench as iwb
    iwb.use_local()
    iwb.run("load_model", source=args.model, device=args.device, dtype=args.dtype)
    from intr_wrkbnch.core import gen as G
    from intr_wrkbnch.core.hooks import Intervention
    from intr_wrkbnch.core.session import SESSION as S

    rows: dict = {}                          # check -> worst difference over the prompts

    def diff(name, a, b):
        d = float((a.float() - b.float()).abs().max()) / max(1.0, float(b.float().abs().max()))
        rows[name] = max(rows.get(name, 0.0), d if d == d else float("inf"))

    keys = [(l, s) for l in range(nl) for s in ("resid_pre", "resid_post", "attn_out", "mlp_out")]
    scale = getattr(cfg, "residual_multiplier", 1.0)
    for p, r in zip(PROMPTS, ref):
        logits, cap, _ = G.forward(p, capture=keys)
        diff("logits, empty stack", logits, r["logits"])
        for l in range(nl):
            post = cap[l, "resid_post"]
            if l == nl - 1:
                with torch.no_grad():
                    post = S.final_norm(post[None].to(S.device, S.dtype))[0].float().cpu()
            diff("captured resid_post vs HF hidden states (all layers)", post, r["hs"][l + 1])
            diff("resid_pre + attn_out + mlp_out = resid_post (all layers)",
                 cap[l, "resid_pre"] + scale * (cap[l, "attn_out"] + cap[l, "mlp_out"]), cap[l, "resid_post"])
        with torch.no_grad():
            lens = S.logits_from_resid(cap[nl - 1, "resid_post"].to(S.device, S.dtype)).float().cpu()
        diff("logit lens at last layer = logits", lens, r["logits"])
        for site in sites:
            for kind, params, _ in edits:
                got = G.forward(p, extra=[Intervention(kind, mid, site, "all", dict(params))])[0][-1]
                diff(f"L{mid} {site}: {kind}", got, r["edits"][kind, site])
        got = G.forward(p, extra=[Intervention("ablate_heads", mid, "attn_heads", "all", {"heads": [1]})])[0][-1]
        diff(f"L{mid} head 1 off", got, r["edits"]["head 1 off", "attn_heads"])
        text = G.generate(p, 8, extra=[Intervention("scale", mid, "resid_post", "all", {"factor": 1.5})])
        rows["greedy text with an edit (1 = differs)"] = max(rows.get("greedy text with an edit (1 = differs)", 0.0),
                                                            float(text != r["gen"]))

    print(f"\n{args.model}  {args.device} {args.dtype}  {len(PROMPTS)} prompts, {nl} layers")
    print(f"difference = max |workbench - HF| / max(1, max |HF|), tolerance {tol:g}")
    bad = 0
    for name, d in rows.items():
        ok = d <= tol
        bad += not ok
        print(f"{name:62s} {d:10.3g}  {'PASS' if ok else 'FAIL'}")
    print(f"{'FAIL' if bad else 'PASS'}: {len(rows) - bad}/{len(rows)} checks")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
