"""Step 2 of the verification: recompute the workbench's numbers with TransformerLens and compare.

TransformerLens 2.x implements the model itself (its own attention, MLP, norms and hooks), so agreement is not two views
of the same Hugging Face code. It needs an older `transformers` than the workbench, so give it its own environment:

    python -m venv .venv-tl
    .venv-tl\\Scripts\\pip install torch "transformer_lens>=2.17,<3"
    .venv-tl\\Scripts\\python tests/verify/compare_transformer_lens.py out.pt docs/VERIFICATION.md

`out.pt` comes from dump_workbench.py (run in the workbench's environment).
"""
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer

ROWS = []          # (what, workbench tool, numbers compared, largest difference, scale of the values, pass)


def record(what, tool, ours, ref, tol):
    ours = torch.as_tensor(ours, dtype=torch.float64)
    ref = torch.as_tensor(ref, dtype=torch.float64)
    assert ours.shape == ref.shape, (what, ours.shape, ref.shape)
    diff = float((ours - ref).abs().max())
    scale = float(ref.abs().max())
    ROWS.append((what, tool, ours.numel(), diff, scale, tol, diff <= tol))
    tqdm.write(f"{'ok  ' if diff <= tol else 'FAIL'} {what}: max diff {diff:.3g} (values up to {scale:.3g}, n={ours.numel()})")


def main(dump_path: str, report_path: str):
    D = torch.load(dump_path, weights_only=False)
    torch.set_grad_enabled(False)
    m = HookedTransformer.from_pretrained_no_processing(D["model"], device="cpu", dtype=torch.float32)
    n_layers, n_heads, L = m.cfg.n_layers, m.cfg.n_heads, D["layer"]
    toks = {p: torch.tensor([ids]) for p, ids in D["ids"].items()}

    # ---------------- forward pass, lens, attention, layer statistics
    lens_p, lens_top, att = [], [], []
    for p in D["prompts"]:
        logits, cache = m.run_with_cache(toks[p])
        record(f"logits, {p!r}", "(model forward pass)", D["logits"][p], logits[0], 2e-3)
        probs = torch.stack([m.unembed(m.ln_final(cache["resid_post", l]))[0].softmax(-1) for l in range(n_layers)])
        record(f"logit lens top-1 probability, {p!r}", "logit_lens", D["lens"][p]["top1_p"], probs.max(-1).values, 1e-3)
        agree = [m.to_string(torch.tensor([int(probs[l, -1].argmax())])) == D["lens"][p]["last_top"][l][0][0]
                 .replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r") for l in range(n_layers)]
        record(f"logit lens top token at every layer, {p!r}", "logit_lens", [float(a) for a in agree], [1.0] * n_layers, 0)
        for layer, heads in D["attention"][p].items():
            record(f"attention pattern L{layer}, {p!r}", "attention", heads,
                   cache["pattern", int(layer)][0][:len(heads)], 1e-4)
        S = D["stats"][p]
        for key, hook in (("resid_norm", "resid_post"), ("attn_norm", "attn_out"), ("mlp_norm", "mlp_out")):
            ref = [float(cache[hook, l][0, 1:].norm(dim=-1).mean()) for l in range(n_layers)]
            record(f"{key.replace('_', ' ')} per layer, {p!r}", "layer_stats", S[key], ref, max(1e-3, 1e-5 * max(ref)))

    # ---------------- activation and attribution patching
    t = m.to_single_token(D["target"])
    f = m.to_single_token(D["foil"])
    metric = lambda lg: lg[:, -1, t] - lg[:, -1, f]
    clean, corrupt = toks[D["clean"]], toks[D["corrupt"]]
    T = clean.shape[1]
    clean_logits, clean_cache = m.run_with_cache(clean)
    m_clean, m_corrupt = float(metric(clean_logits)[0]), float(metric(m(corrupt))[0])
    denom = m_clean - m_corrupt
    for site, data in D["patching"].items():
        record(f"patching clean / corrupt metric, {site}", "activation_patching", [data["m_clean"], data["m_corrupt"]],
               [m_clean, m_corrupt], 2e-3)
        ref = []
        for l in tqdm(range(n_layers), desc=f"patching {site}", leave=False):
            src = clean_cache[site, l][0]

            def patch(act, hook, src=src):
                idx = torch.arange(T)
                act[idx, idx] = src[idx]
                return act
            lg = m.run_with_hooks(corrupt.repeat(T, 1), fwd_hooks=[(f"blocks.{l}.hook_{site}", patch)])
            ref.append(((metric(lg) - m_corrupt) / denom).tolist())
        record(f"activation patching grid, {site} ({n_layers} layers x {T} tokens)", "activation_patching",
               data["recovery"], ref, 2e-3)

    with torch.enable_grad():
        grads, acts = {}, {}
        names = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)]
        m.reset_hooks()
        for name in names:
            def keep(act, hook):
                act.retain_grad() if act.requires_grad else act.requires_grad_(True)
                acts[hook.name] = act
                return act
            m.add_hook(name, keep)
        metric(m(corrupt))[0].backward()
        m.reset_hooks()
        grads = {n: acts[n].grad for n in names}
    ref = [(((clean_cache[n][0] - acts[n][0].detach()) * grads[n][0]).sum(-1) / denom).tolist() for n in names]
    record("attribution patching estimate grid", "attribution_patching", D["attribution"]["estimate"], ref, 2e-3)
    m.zero_grad(set_to_none=True)

    # ---------------- head ablation, neurons
    base = float(metric(clean_logits)[0])
    record("unablated metric", "head_ablation_scan", D["heads"]["base"], base, 2e-3)
    ref = []
    for l in tqdm(range(n_layers), desc="head ablation", leave=False):
        row = []
        for h in range(n_heads):
            def ablate(z, hook, h=h):
                z[:, :, h] = 0
                return z
            row.append(float(metric(m.run_with_hooks(clean, fwd_hooks=[(f"blocks.{l}.attn.hook_z", ablate)]))[0]) - base)
        ref.append(row)
    record(f"head ablation, every head ({n_layers} x {n_heads})", "head_ablation_scan", D["heads"]["delta"], ref, 2e-3)

    est_ref, act_ref, ours_est, ours_act = [], [], [], []
    with torch.enable_grad():
        mlp = {}

        def keep(act, hook):
            act.retain_grad() if act.requires_grad else act.requires_grad_(True)
            mlp[hook.name] = act
            return act
        for l in range(n_layers):
            m.add_hook(f"blocks.{l}.mlp.hook_post", keep)
        metric(m(clean))[0].backward()
        m.reset_hooks()
    for r in tqdm(D["neurons"]["top"], desc="neurons", leave=False):
        a = mlp[f"blocks.{r['layer']}.mlp.hook_post"]
        est_ref.append(float(a[0, -1, r["neuron"]] * a.grad[0, -1, r["neuron"]]))
        ours_est.append(r["attribution"])

        def zero(act, hook, n=r["neuron"]):
            act[:, -1, n] = 0
            return act
        lg = m.run_with_hooks(clean, fwd_hooks=[(f"blocks.{r['layer']}.mlp.hook_post", zero)])
        act_ref.append(float(metric(lg)[0]) - base)
        ours_act.append(r["actual_change"])
    record("neuron attribution (activation x gradient), top 20", "neuron_attribution", ours_est, est_ref, 2e-3)
    record("neuron zero-ablation, top 20", "neuron_attribution", ours_act, act_ref, 2e-3)
    m.zero_grad(set_to_none=True)

    # ---------------- stack edits: same edit made with TransformerLens hooks / weights, compare the final logits
    v = D["vector"]
    u = v / v.norm()

    def run(hooks=()):
        return m.run_with_hooks(clean, fwd_hooks=list(hooks))[0]

    def add(x, hook):
        return x + 4.0 * v

    def remove(x, hook):
        return x - (x @ u)[..., None] * u

    def zero_neurons(x, hook):
        x[..., list(range(0, 400, 3))] = 0
        return x

    def ablate(z, hook):
        z[:, :, [0, 5]] = 0
        return z

    ref = {"add vector": run([(f"blocks.{L}.hook_resid_post", add)]),
           "remove direction": run([(f"blocks.{L}.hook_resid_post", remove)]),
           "zero neurons": run([(f"blocks.{L}.mlp.hook_post", zero_neurons)]),
           "ablate heads": run([(f"blocks.{L}.attn.hook_z", ablate)]),
           "skip MLP": run([(f"blocks.{L}.hook_mlp_out", lambda x, hook: x * 0)])}

    W = m.blocks[L].mlp.W_out                        # (d_mlp, d_model): the transpose of down_proj.weight (d_model, d_mlp)
    keep_w = W.data.clone()
    W.data[7, 3] += 2.5
    W.data[11, 100] += -4.0
    ref["weight edit"] = run()
    W.data.copy_(keep_w)

    W = m.blocks[L].attn.W_O                         # (head, d_head, d_model): the transpose of o_proj.weight
    keep_w = W.data.clone()
    W.data[W.data.abs() < 0.02] = 0
    ref["weight prune"] = run()
    W.data.copy_(keep_w)
    ref["removed again"] = run()

    for name, r in ref.items():
        record(f"edited logits: {name}", "Stack", D["edits"][name], r, 2e-3)
        if name != "removed again":
            changed = float((D["edits"][name] - D["unedited"]).abs().max())
            assert changed > 1e-2, f"{name} had no effect ({changed}), so the comparison would prove nothing"
    record("stored weights after removing all edits (exact)", "Stack", D["edits"]["removed again"], D["unedited"], 0)

    # ---------------- the activations SAEs are trained on
    A = D["acts"]
    ref = []
    for text_i, ids in enumerate(tqdm(A["ids"], desc="activations", leave=False)):
        mask = A["text_idx"] == text_i
        if mask.any():
            _, cache = m.run_with_cache(torch.tensor([ids]), names_filter=f"blocks.{A['layer']}.hook_resid_post")
            ref.append(cache["resid_post", A["layer"]][0][A["token_idx"][mask].long()])
    ref = torch.cat(ref)
    record(f"collected activations, resid_post L{A['layer']} (stored as float16)", "collect_activations", A["x"], ref,
           float(ref.abs().max()) * 1e-3 + 2e-3)

    write_report(report_path, D)


def write_report(path, D):
    passed = sum(r[-1] for r in ROWS)
    by_tool = {}
    for what, tool, n, diff, scale, tol, ok in ROWS:
        t = by_tool.setdefault(tool, [0, 0, 0, 0.0, 0.0, True])
        t[0] += 1
        t[1] += n
        t[3] = max(t[3], diff)
        t[4] = max(t[4], scale)
        t[5] &= ok
    lines = ["# Verification against TransformerLens", "",
             f"The workbench's tools were run on `{D['model']}` (CPU, float32) and the same quantities were recomputed with "
             f"TransformerLens {version('transformer_lens')} `HookedTransformer`, which implements the model itself.", "",
             f"**{passed} of {len(ROWS)} comparisons are within tolerance.**", "",
             "| Tool | Comparisons | Numbers compared | Largest difference | Largest value | Result |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {tool} | {c} | {n:,} | {diff:.2g} | {scale:.3g} | {'pass' if ok else '**FAIL**'} |"
              for tool, (c, n, _, diff, scale, ok) in by_tool.items()]
    lines += ["", "## Every comparison", "", "| What | Largest difference | Tolerance | Result |", "|---|---|---|---|"]
    cell = lambda s: s.replace("|", "\\|")
    lines += [f"| {cell(what)} | {diff:.2g} | {tol:.2g} | {'pass' if ok else '**FAIL**'} |" for what, _, _, diff, _, tol, ok in ROWS]
    lines += ["", "## What this does not cover", "",
              "SAE, transcoder, CLT and crosscoder training, steering sweeps, LoRA, rotations, the graph tools and the "
              "mixture-of-experts tools are not compared here. TransformerLens does not provide a like-for-like reference for "
              "them. Only one model, three prompts for the forward pass and one clean / corrupt pair for the circuit tools were "
              "used, in float32; the app's default is bfloat16, where results differ slightly.", "",
              "## Rerun", "",
              f"Workbench side (torch {D['versions']['torch']}, transformers {D['versions']['transformers']}):", "",
              "```bash", ".venv\\Scripts\\python tests/verify/dump_workbench.py out.pt", "```", "",
              "Reference side, in a separate environment (TransformerLens 2.x needs an older `transformers`):", "",
              "```bash", "python -m venv .venv-tl", ".venv-tl\\Scripts\\pip install torch \"transformer_lens>=2.17,<3\"",
              ".venv-tl\\Scripts\\python tests/verify/compare_transformer_lens.py out.pt docs/VERIFICATION.md", "```", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"{passed}/{len(ROWS)} within tolerance -> {path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
