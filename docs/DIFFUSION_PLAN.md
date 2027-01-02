# Plan: text diffusion language models (2.2)

Status: plan only, nothing built. Written 2026-12-20 against transformers 5.26.0 in `.venv`.
Scope: text diffusion LMs. Image diffusion (UNet / DiT) comes earlier (see [ROADMAP.md](../ROADMAP.md)) and is not covered here.

## 1. What is actually installed

`transformers` 5.26.0 ships exactly one text-diffusion family: **`diffusion_gemma`**
(`DiffusionGemmaForBlockDiffusion`, registered in `AutoModelForCausalLM`'s mapping next to `DiffusionGemmaModel`).
LLaDA and Dream are NOT in the package (no `llada` / `dream` model folders); they ship as `trust_remote_code`
repos, which the workbench refuses today (`SUPPORTED_HINT`). So the plan has two tiers:

- Tier 1 (in the library, supportable now): `diffusion_gemma`.
- Tier 2 (remote code): LLaDA, Dream and similar masked-diffusion LMs. Only behind an explicit opt-in flag
  (`trust_remote_code`, off by default, with a visible warning), after Tier 1 has fixed the abstractions.

Important: `diffusion_gemma` is not the "mask token + unmasking" design that LLaDA/Dream use. Read from
`modeling_diffusion_gemma.py` and `generation_diffusion_gemma.py`:

- **Block diffusion.** The reply is produced canvas by canvas (`canvas_length`, default 256 tokens). Canvases are
  autoregressive; inside a canvas the model denoises.
- **Encoder + decoder.** An encoder (`model.encoder.language_model.layers`, `DiffusionGemmaEncoderTextLayer`) reads the
  prompt and everything already accepted, and leaves a KV cache. A decoder (`model.decoder.layers`,
  `DiffusionGemmaDecoderTextLayer`) takes the canvas and attends bidirectionally over canvas + the encoder KV cache.
  Two layer lists, two sets of sites. `lm_head` is tied to `model.decoder.embed_tokens`; final logit softcapping applies.
- **No mask token.** The canvas starts as uniform-random vocabulary tokens (`EntropyBoundSampler.initialize_canvas`).
  A step = decoder forward -> sample a denoiser canvas -> accept the k lowest-entropy tokens whose
  `sum(entropy) - max(entropy) <= entropy_bound` -> **renoise** the unaccepted positions with fresh random tokens.
- **Self-conditioning.** Step t also receives step t-1's logits (softmaxed, multiplied through the embedding matrix,
  mixed in by `DiffusionGemmaSelfConditioning`). So steps are not independent forwards: step state = (canvas,
  previous logits).
- **Adaptive stopping.** `max_denoising_steps` (48 by default) plus `StableAndConfidentStoppingCriteria`
  (argmax canvas unchanged for N steps and mean entropy below a threshold); a temperature schedule processor.
- Attention is bidirectional in the decoder (`is_causal = False`); the encoder is causal unless
  `use_bidirectional_attention`. There is no "last position whose logits predict the next token": every canvas
  position has logits, each for its own slot.

The plan must therefore treat the denoising loop as a first-class, model-specific object (a `Denoiser` adapter), not
assume mask-and-reveal.

## 2. How diffusion LMs differ from what the workbench assumes

| Assumption in the code today | Diffusion reality |
|---|---|
| One forward = one next-token distribution at position `-1` | One forward = a distribution at every canvas slot |
| `generate()` = HF `generate` with a per-token stopping callback | Generation = outer canvas loop x inner denoising loop, custom `generate` |
| Hook position `"last"` = the generated token | No such thing; positions are canvas slots that get re-predicted every step |
| `STACK.run` offset from `cache_position` / cache length (`_offset_hook`) | Canvas offset = cached prefix length, but the same canvas is forwarded many times |
| One layer list at one path (`_ARCH_PATHS`) | Encoder list + decoder list (+ possibly cross-attention) |
| Teacher-forced scoring `log P(target | prompt)` | Exact likelihood is intractable; only ELBO / per-step estimates |
| Gradients through one forward | Gradient through one step is fine; through the whole trajectory is not (sampling is discrete) |

## 3. Core abstractions

New vocabulary, kept small:

- **Step** (`t`): one decoder forward on a canvas. Captures, hook calls and edits are indexed by step.
- **Trajectory** (a "run"): the list of steps for one canvas (and, outer, one list per canvas). Stored per step:
  canvas ids before / after, denoiser logits (top-k only by default, full on request, bf16 on CPU), accept mask,
  entropy per slot, optional captured residuals. Memory is the main design constraint: 256 slots x 48 steps x 262k vocab
  is far too big, so store top-k and entropy, and recompute full logits on demand by replaying a step.
- **Axes**: positions (canvas slot) x steps x layers. Existing activation tensors are `(T, d)` per (layer, site);
  trajectory captures are `(steps, T, d)` per (layer, site), same hook machinery with a step counter.
- **Denoiser adapter** (`core/denoise.py`, new): `init_canvas`, `step(canvas, state) -> StepResult`, `accept`,
  `renoise`, `stop`. Implementations: `DiffusionGemmaDenoiser` (reuses the library's `EntropyBoundSampler` objects, so
  we do not re-implement the sampler), later `MaskedDenoiser` (LLaDA/Dream: mask id, confidence- or margin-ordered
  reveal, semi-autoregressive blocks).
- **Session changes** (`core/session.py`):
  - `load`: detect diffusion via `config.model_type` containing `diffusion` (and `canvas_length`), load with
    `AutoModelForCausalLM` (already mapped), set `self.kind = "diffusion"`.
  - `_ARCH_PATHS` becomes a table keyed by role: `decoder_layers`, `encoder_layers`, norm, embed. `layers` returns
    the decoder list by default (that is where the canvas lives); a new `part` argument (`"encoder" | "decoder"`)
    selects the other. `module_for(layer, site)` gains `part`; Stack interventions gain `part` (default `decoder`).
  - `logits_from_resid`: must apply the decoder final norm, the tied head and the softcap. Verify the decoder's final-norm
    attribute name in D0 (not yet confirmed).
  - `info()` reports `kind`, `canvas_length`, `max_denoising_steps`, sampler settings.
- **Hooks** (`core/hooks.py`): a `step` counter in `HookManager`, incremented by a pre-hook on the decoder forward
  (the existing `_offset_hook` pattern). `Intervention` gains `steps` (`"all"` default | `[t0, t1]` range |
  explicit list | `"first"` / `"last"`), checked in `_apply` next to the position mask. Positions in a diffusion run are
  canvas slots, plus new specs `"canvas"` (all slots), `"prefix"` (the encoder side), `"unaccepted"` and `"accepted"`
  (resolved per step from the sampler state, like `image` / `text` are resolved from `_img`).

## 4. Tool-by-tool verdicts

Verdict key: UNCHANGED (works as is on the decoder with a fixed canvas), STEP (needs a step axis or a chosen step),
SKIP (does not make sense for diffusion, or is deferred). "Chosen step" = the user picks t (default: last) and the tool
runs one decoder forward on the recorded canvas at that step.

Model: `load_model` STEP (diffusion detection, parts), `model_info` STEP (new fields), `generate` STEP (new
denoising generate, returns text + trajectory id), `set_image` SKIP (diffusion_gemma has a vision tower; keep LLaVA
path untouched, revisit in D6).

Inspect:
- `logit_lens`: STEP. Per-step logit lens on every canvas slot (the headline new view, see section 5).
- `token_probs`: STEP. Probability of a token at a slot at step t, plus its trajectory over t.
- `attention`: STEP. Bidirectional, so the matrix is full (no lower triangle); canvas-to-prefix block is the
  cross-attention view. Plot per step.
- `layer_stats`, `activation_pca_3d`, `layer_trajectory_3d`, `save_trajectories`, `direction_tokens`: UNCHANGED on a
  chosen step (layer_trajectory_3d could animate over steps later). Name clash: the existing "trajectory" means
  layers; call the new thing "denoising run" in the UI.

Circuits:
- `activation_patching`: STEP. Patch from a clean canvas state into a corrupted one at one step; the metric is the
  logprob of the clean token at a slot. Patching across steps (source step != destination step) is a new, useful mode.
- `attribution_patching`: STEP. Gradient through one decoder step works; the metric must be a per-slot logit
  difference, not "last position".
- `head_ablation_scan`, `neuron_attribution`: STEP (same metric change).
- `circuit_graph`, `circuit_diff`, `clt_graph`: SKIP at first (they assume a causal metric and per-prompt single
  forward); revisit once D4 metrics exist.

Compare / Steer / Safety / Data:
- `snapshot`, `compare_snapshots`, `direction_transfer`, `fit_rotation`, `rotation_spheres`: UNCHANGED (a snapshot is one
  step's activations; offer "step" as a parameter).
- `make_direction`: UNCHANGED (diff of means over prompts at a chosen step).
- `steer_sweep`, `steer_curve`, `edit_effect`: STEP. Effect measured on the final canvas and on the accept-order, with the
  edit applied at all steps or a range.
- `judge_calibration`, `judge_pick_vector`, `refusal_check`, `edit_scan`: STEP (they call `generate`; once `generate`
  is the denoising generate they work, but scoring that assumes first-token logits must use the first accepted
  tokens or the final text instead).
- `dataset_*`, `judge_demo_data`: UNCHANGED.
- `stack_add`, `stack_bypass`, `stack_head_curve`, `stack_weight_edit`, `stack_weight_mask`, `stack_save`,
  `stack_load`: STEP for `stack_add` / `stack_bypass` / `stack_head_curve` (new `steps` and `part` params);
  weight edits are UNCHANGED (they apply to every step by construction).
- `stack_moe_patch`, `expert_report`, `dense_to_moe`, `moe_*`, `train_moe`: UNCHANGED only if the diffusion model is MoE
  (the diffusion_gemma modules include a router/experts class); otherwise SKIP. Test with a tiny MoE config in D6.

Training and SAE side (`sae_tools`, `coders_tools`, `clt_tools`, `tc_features`, `train`): UNCHANGED for
collecting activations at chosen steps; SKIP training new coders on the full trajectory until the activation
distribution shift across steps is understood (the residual at step 1, near pure noise, differs a lot from step 40).

## 5. New views

1. **Unmasking-order heatmap.** x = canvas slot, y = denoising step; colour = entropy of the slot's distribution, with
   a marker where the slot was accepted (committed) and a second marker for slots that were renoised after being
   accepted-then-rejected (diffusion_gemma can re-noise; show it, do not hide it). Reading: where does the model
   commit first (usually punctuation and structure) and what comes last.
2. **Commit timeline.** For each final token: the step at which it was first accepted and the step after which it
   never changed. Sortable table plus a strip over the decoded text (colour = commit step).
3. **Per-step logit lens on slots.** Grid of (step, layer) for one chosen slot: top token and probability; and a
   (slot, layer) grid at one chosen step. Answers "at which layer and step does the model decide this word".
4. **Token flip trace.** Argmax of a slot across steps (what it would say at each step), with probability.
5. **Self-conditioning probe.** Same step with and without the previous-step signal (`self_conditioning_mask`),
   to show how much a step leans on its own earlier guesses.
6. **Prefix influence.** Attention from canvas slots to prompt tokens, per step (the cross-attention picture).
7. **Replay scrubber.** Slider over steps showing the canvas text, accept mask, and the captured layer view; replaying
   a step recomputes it deterministically from the stored canvas and previous logits (no sampling inside).

3D scene: keep the existing column; add a step slider that re-colours the layer glow. Encoder column shown as a second,
dimmer column feeding the decoder (analogous to the vision tower in L5). Not before D5.

## 6. Stack edits per step

- `steps="all"`: the edit fires on every decoder forward of the run (default; matches today's behaviour).
- `steps=[t0, t1]` or a list: only those denoising steps (counted from 1 at the noisiest, per canvas; also offer a
  fraction of `max_denoising_steps`, because adaptive stopping changes the real count).
- Combination with `positions`: `"accepted"` / `"unaccepted"` slots of that step; explicit slot indices are canvas-relative
  (index 0 = first canvas slot), not absolute token positions, because the canvas moves forward each outer loop.
- `part`: `decoder` (default) or `encoder`. Encoder edits change the KV cache that every later decoder step reads, so they
  are applied once per canvas, not per step; the UI must say so.
- Interaction with self-conditioning: an edit at step t changes logits, which flow into step t+1 via the soft embedding.
  Document that edits compound across steps; offer "edit this step only, but feed the unedited logits forward" as an
  option (`feed_forward="clean"`) for clean causal attribution.
- Replay determinism: the sampler and renoise draw random numbers. Every run stores its RNG seed; a with-edit and
  without-edit run share the seed, and a "paired comparison" mode forces the same accept mask for both until they diverge.
  Otherwise differences are noise.
- Saved stacks (`stack_save` / `stack_load`) gain the new fields with defaults, so old files load unchanged.

## 7. Verification plan (vs plain HF)

Extend `docs/VERIFICATION.md` with a diffusion section; same style as `VERIFICATION_VLM.md`.

1. **Tiny model from config, no download.** Build a random `DiffusionGemmaForBlockDiffusion` from a shrunken config
   (2 layers, small vocab, `canvas_length` 8). Used for every unit test and CI.
2. **Hook identity.** Empty stack: logits from our step loop equal a plain `model(...)` call, bit for bit.
3. **Generate parity.** Fixed seed, same `generation_config`: our `denoise.generate` returns the same canvas history as
   HF `model.generate`, step by step (compare `argmax_canvas` per step). Needs our loop to call the library's sampler
   and stopping objects, not copies.
4. **Capture parity.** Residuals captured by hooks equal `output_hidden_states` for encoder and decoder.
5. **Edit parity.** A scale-by-1 / zero-vector add changes nothing; a known edit (zero MLP at layer 0 via hook) equals
   the same edit via a patched module in plain HF.
6. **Step-range test.** An edit with `steps=[3,3]` changes only step 3's logits (and, via self-conditioning, later ones);
   steps 1-2 byte-identical to the unedited run.
7. **Replay.** Replaying step t from the stored canvas + previous logits reproduces stored top-k exactly.
8. **Real model.** Smallest real diffusion_gemma checkpoint on the RunPod pod (size and name to be checked then,
   nothing downloaded now); compare generated text and step counts to plain HF with the same seed. Results into
   `docs/VERIFICATION_DIFFUSION.md`. Tier 2 (LLaDA) parity checked against the authors' reference `generate`.

## 8. Milestones (each ships on its own, text-only features keep working)

- [ ] **D0 Load.** Detect diffusion models, load via `AutoModelForCausalLM`, role-based `_ARCH_PATHS` with encoder and
  decoder lists, correct `unembed` / norm / softcap in `logits_from_resid`, `info()` fields. Tested on a tiny random
  config. Every existing tool still refuses with a clear message on diffusion models unless marked STEP-ready, instead
  of returning wrong numbers (a `supports` flag per tool, shown in the UI).
- [ ] **D1 Denoising generate.** `core/denoise.py` with `DiffusionGemmaDenoiser`; `generate` tool runs the canvas loop,
  stores a trajectory (canvas, top-k logits, entropy, accept mask per step, seed). Parity test 3. Progress and cancel
  per step through `ctx`. No hooks yet beyond the identity check.
- [ ] **D2 Step-aware hooks and capture.** Step counter, `Intervention.steps` and `part`, captures shaped
  `(steps, T, d)`, `"canvas" / "prefix" / "accepted" / "unaccepted"` positions. Tests 2, 4, 5, 6.
- [ ] **D3 Views.** Unmasking-order heatmap, commit timeline, token-flip trace, replay scrubber (items 1, 2, 4, 7 of
  section 5) as plots first, web UI after. This is the first milestone users see; it needs only D1.
- [ ] **D4 Lens and circuits per step.** `logit_lens` (step x layer x slot), `token_probs`, `attention` with a step
  choice, `activation_patching` incl. cross-step patching, `attribution_patching` with a per-slot metric.
- [ ] **D5 Edits and steering per step.** `steer_sweep` / `edit_effect` over step ranges, paired-seed comparison,
  `feed_forward="clean"`, self-conditioning probe; saved stacks with the new fields; 3D step slider and encoder column.
- [ ] **D6 Real-model check and Tier 2.** Test 8 on a pod; then the opt-in remote-code path with a `MaskedDenoiser`
  for LLaDA / Dream (mask id, reveal order by confidence, semi-AR blocks), verified against their reference code.
  Optional: diffusion_gemma with images (vision tower already present), MoE variants.

D3 can move before D2 if only read-only views are wanted first.

## 9. Risks

- **Memory.** Trajectories are large. Store top-k and entropy; recompute the rest by replay; cap steps x slots kept;
  warn before capturing residuals for all steps.
- **Randomness.** Sampler and renoise are stochastic, so comparisons without paired seeds are meaningless. Seed
  handling and paired mode are core, not extras.
- **Library drift.** `diffusion_gemma` is new and its generation classes may change in 5.x. Pin the supported
  transformers range in the docs and in D0's detection; keep the denoiser a thin adapter over library objects.
- **Misleading analogies.** Logit lens and "which token is predicted" are not the same thing when every slot is
  predicted at once and re-predicted each step; label views precisely ("what the model would commit at this slot now").
- **Self-conditioning and encoder edits.** Effects propagate across steps and canvases, so naive per-step attribution
  can mislead; the `feed_forward` option and clear UI wording are the mitigation.
- **Two layer lists and tied weights.** Code that assumes one `layers` path (3D structure trace, weight edits,
  `real_name`, MoE tools, SAE training sites) will silently pick the decoder; each needs an explicit `part`.
- **Tier 2 trust.** LLaDA / Dream need `trust_remote_code`, which runs repo code. Keep it opt-in, off by default, and out of
  the default install story; their mask-based loop differs enough that parity testing is mandatory.
- **Few independent references.** No TransformerLens equivalent for diffusion LMs; the only reference is the library's own
  `generate`, so tests 3 and 7 carry the weight.
- **Scope creep into image diffusion.** Keep UNet / DiT, timestep embeddings and spatial latents out of this plan; the
  step axis and trajectory store designed here should be reused there, nothing else.
