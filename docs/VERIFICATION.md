# Verification against TransformerLens

The workbench's tools were run on `Qwen/Qwen3-0.6B` (CPU, float32) and the same quantities were recomputed with TransformerLens 2.18.0 `HookedTransformer`, which implements the model itself.

**48 of 48 comparisons are within tolerance.**

| Tool | Comparisons | Numbers compared | Largest difference | Largest value | Result |
|---|---|---|---|---|---|
| (model forward pass) | 3 | 3,646,464 | 4.2e-05 | 20.1 | pass |
| logit_lens | 6 | 756 | 7.6e-06 | 1 | pass |
| attention | 9 | 11,808 | 2.1e-06 | 1 | pass |
| layer_stats | 9 | 252 | 0.00012 | 710 | pass |
| activation_patching | 6 | 846 | 2e-05 | 10.1 | pass |
| attribution_patching | 1 | 280 | 3e-06 | 0.915 | pass |
| head_ablation_scan | 2 | 449 | 4.8e-05 | 7.77 | pass |
| neuron_attribution | 2 | 40 | 4.9e-05 | 2.39 | pass |
| Stack | 9 | 13,674,240 | 6e-05 | 26.4 | pass |
| collect_activations | 1 | 163,840 | 0.015 | 33.7 | pass |

## Every comparison

| What | Largest difference | Tolerance | Result |
|---|---|---|---|
| logits, 'The capital of France is' | 2e-05 | 0.002 | pass |
| logit lens top-1 probability, 'The capital of France is' | 3.1e-06 | 0.001 | pass |
| logit lens top token at every layer, 'The capital of France is' | 0 | 0 | pass |
| attention pattern L0, 'The capital of France is' | 1.7e-06 | 0.0001 | pass |
| attention pattern L14, 'The capital of France is' | 1.3e-06 | 0.0001 | pass |
| attention pattern L27, 'The capital of France is' | 1.2e-06 | 0.0001 | pass |
| resid norm per layer, 'The capital of France is' | 6.1e-05 | 0.0054 | pass |
| attn norm per layer, 'The capital of France is' | 3.1e-05 | 0.001 | pass |
| mlp norm per layer, 'The capital of France is' | 3.1e-05 | 0.0021 | pass |
| logits, 'When Mary and John went to the store, John gave a drink to' | 4.2e-05 | 0.002 | pass |
| logit lens top-1 probability, 'When Mary and John went to the store, John gave a drink to' | 7.6e-06 | 0.001 | pass |
| logit lens top token at every layer, 'When Mary and John went to the store, John gave a drink to' | 0 | 0 | pass |
| attention pattern L0, 'When Mary and John went to the store, John gave a drink to' | 1.3e-06 | 0.0001 | pass |
| attention pattern L14, 'When Mary and John went to the store, John gave a drink to' | 2e-06 | 0.0001 | pass |
| attention pattern L27, 'When Mary and John went to the store, John gave a drink to' | 2.1e-06 | 0.0001 | pass |
| resid norm per layer, 'When Mary and John went to the store, John gave a drink to' | 0.00012 | 0.0058 | pass |
| attn norm per layer, 'When Mary and John went to the store, John gave a drink to' | 1.5e-05 | 0.001 | pass |
| mlp norm per layer, 'When Mary and John went to the store, John gave a drink to' | 3.1e-05 | 0.0023 | pass |
| logits, '2 + 2 =' | 1.1e-05 | 0.002 | pass |
| logit lens top-1 probability, '2 + 2 =' | 2.9e-06 | 0.001 | pass |
| logit lens top token at every layer, '2 + 2 =' | 0 | 0 | pass |
| attention pattern L0, '2 + 2 =' | 1.3e-06 | 0.0001 | pass |
| attention pattern L14, '2 + 2 =' | 1.1e-06 | 0.0001 | pass |
| attention pattern L27, '2 + 2 =' | 9.5e-07 | 0.0001 | pass |
| resid norm per layer, '2 + 2 =' | 6.1e-05 | 0.0071 | pass |
| attn norm per layer, '2 + 2 =' | 2.3e-05 | 0.001 | pass |
| mlp norm per layer, '2 + 2 =' | 9.2e-05 | 0.0026 | pass |
| patching clean / corrupt metric, resid_post | 2e-05 | 0.002 | pass |
| activation patching grid, resid_post (28 layers x 10 tokens) | 3.3e-06 | 0.002 | pass |
| patching clean / corrupt metric, attn_out | 2e-05 | 0.002 | pass |
| activation patching grid, attn_out (28 layers x 10 tokens) | 2.1e-06 | 0.002 | pass |
| patching clean / corrupt metric, mlp_out | 2e-05 | 0.002 | pass |
| activation patching grid, mlp_out (28 layers x 10 tokens) | 2.1e-06 | 0.002 | pass |
| attribution patching estimate grid | 3e-06 | 0.002 | pass |
| unablated metric | 7.6e-06 | 0.002 | pass |
| head ablation, every head (28 x 16) | 4.8e-05 | 0.002 | pass |
| neuron attribution (activation x gradient), top 20 | 4.8e-05 | 0.002 | pass |
| neuron zero-ablation, top 20 | 4.9e-05 | 0.002 | pass |
| edited logits: add vector | 5.2e-05 | 0.002 | pass |
| edited logits: remove direction | 5.7e-05 | 0.002 | pass |
| edited logits: zero neurons | 6e-05 | 0.002 | pass |
| edited logits: ablate heads | 4.8e-05 | 0.002 | pass |
| edited logits: skip MLP | 5.7e-05 | 0.002 | pass |
| edited logits: weight edit | 5.6e-05 | 0.002 | pass |
| edited logits: weight prune | 5.5e-05 | 0.002 | pass |
| edited logits: removed again | 5.7e-05 | 0.002 | pass |
| stored weights after removing all edits (exact) | 0 | 0 | pass |
| collected activations, resid_post L14 (stored as float16) | 0.015 | 0.036 | pass |

## What this does not cover

SAE, transcoder, CLT and crosscoder training, steering sweeps, LoRA, rotations, the graph tools and the mixture-of-experts tools are not compared here. TransformerLens does not provide a like-for-like reference for them. Only one model, three prompts for the forward pass and one clean / corrupt pair for the circuit tools were used, in float32; the app's default is bfloat16, where results differ slightly.

## Rerun

Workbench side (torch 2.11.0+cu128, transformers 5.26.0):

```bash
.venv\Scripts\python tests/verify/dump_workbench.py out.pt
```

Reference side, in a separate environment (TransformerLens 2.x needs an older `transformers`):

```bash
python -m venv .venv-tl
.venv-tl\Scripts\pip install torch "transformer_lens>=2.17,<3"
.venv-tl\Scripts\python tests/verify/compare_transformer_lens.py out.pt docs/VERIFICATION.md
```
