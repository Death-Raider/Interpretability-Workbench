# Joining every model type to the existing tools (2.0.1 – 2.0.4)

No new model types and no new kinds of tool. The tools that exist learn to work on the models that exist.
Of 113 tools, 70 run on language models only. 47 can work on pictures and are listed here; 23 cannot and stay hidden there.

Model types: **UNet** (with and without a prompt), **DiT** (Qwen-Image 2.1, MOSS-Image), **video** (LTX 2.5, MiniMax H3), **image VAE**.
A tool counts as joined to a type when it runs on a real model of it, has its button where that layer is opened in the UI, works with the Stack
where that applies, has a test on a tiny model, and its entry in TOOLS.md says what differs. If a type cannot work, the tool says why in one sentence.

## Three shared pieces

| On text | On pictures |
|---|---|
| run these **texts** | run these **prompts**, each with a seed, and record chosen **steps** |
| **token** 5 | a **place** in the picture (row, column) at a step |
| **how likely** is this word | **how much** did the picture (or a chosen region of it) change |

- `core/picture_acts.py`: `collect(prompts, pairs, *, steps=None, size=None, guidance=None, seed=0, record=None, per_picture=0, use_stack=False, ctx=None)`
  → `(X, refs, info)`. `pairs` = [(layer, site)], all with the same grid. `X`: (rows, len(pairs), d) float16. `refs`: int32 (rows, 3) = picture, step, flat place.
  `info` = {grid: (h, w), pictures: [uint8 H×W×3 of the finished pictures], prompts, seeds, timesteps, recorded: [steps]}.
  `record`: step numbers; None = 4 steps spread over the run. `per_picture`: random places kept per picture and step, 0 = all.
  Recording happens inside the one denoising pass, never by running it again: a step of a DiT takes seconds. Picture tokens only, the call with the prompt only.
  `prompts` on a UNet without a prompt: a list of empty strings, one per picture.
- `core/pictures.py`: `render(prompt, *, seed=0, steps=None, size=None, guidance=None, use_stack=True, extra=None, progress=None)` → `Shot(picture uint8, latent, run)`.
  Never replaces the run shown in the 3D view. `change(a, b)` → RMS difference on 0–1. `strip(shots, labels, title)` → a plot of pictures side by side.
- Form fields that only make sense on one side (max tokens, chat / steps, size, guidance, seed) are shown only for the loaded model's type.

## Checklist

| Release | Tools |
|---|---|
| **2.0.1** SAE and steering | `collect_activations`, `feature_browser`, `feature_search`, `load_sae`, Stack kind `sae_clamp`; `make_direction`, `steer_curve`, `steer_sweep`, `edit_effect` |
| **2.0.2** trained blocks | `train_transcoder`, `transcoder_features`, `sae_feature_report`, `train_crosscoder`, `crosscoder_features`, `train_clt`, `clt_features`, `clt_feature_report`; `vae_trajectory`, `vae_steer`, `compare_coders`, `latent_map`, `latent_pick`; `lora_compare`, `distil_stack`. On DiTs also the five that UNets have: `train_vae`, `vae_size_sweep`, `stack_vae`, `lora_import`, `lora_apply` |
| **2.0.3** circuits and views | `activation_patching`, `attribution_patching`, `head_ablation_scan`, `neuron_attribution`, `circuit_diff`, `circuit_graph`; `feature_graph`, `graph_edit`, `clt_graph`; `attention`, `layer_stats`, `activation_pca_3d`, `layer_trajectory_3d`, `save_trajectories`; `stack_head_curve` |
| **2.0.4** weights and comparison | `perturb_landscape`, `weight_direction`, `weight_compare`, `weight_diff`; `snapshot`, `compare_snapshots`, `direction_transfer`, `rotation_spheres`, `fit_rotation` |

Video comes with each release after its picture version works: a place is then (latent frame, row, column).
Lessons and `/classic` forms come with the release of their tools.

Not on pictures (23): `generate`, `set_image`, `token_probs`, `direction_tokens`, `logit_lens` (`step_lens` is its picture version), `judge_calibration`,
`judge_pick_vector`, the six MoE tools, `stack_moe_patch`, `refusal_check`, `edit_scan`, `safety_eval`, and the six tools for a vision encoder.

## 2.0.1 in detail (UNet and DiT)

- `collect_activations`: `dataset` = a text dataset, each text is a prompt; or `prompt` for a single one. The `acts` artifact gets `modality: "picture"`, a tensor `step`,
  and the finished pictures as small PNGs in its folder. `train_sae` and `sae_overview` read it unchanged.
- `feature_browser`: the pictures where a feature is strongest, with the feature's map over the picture, and a histogram of the steps it fires at.
- `feature_search`: one prompt → the strongest features with their maps; optionally one chosen place.
- `sae_clamp` on the Stack: as on text, at the SAE's point; `steps` and `positions` apply. Value = the current one changes nothing.
- `make_direction`: prompts A minus prompts B, same seeds, mean over places and recorded steps; separation per layer as on text. No unembedding table.
- `steer_sweep`: one picture per coefficient in a strip, with how much each changed. `steer_curve`: a coefficient per layer, picture before and after; `norm` units as on text.
- `edit_effect`: the picture with and without the Stack, the difference, and the change per layer and step.

Done when, on `segmind/tiny-sd`: an SAE trained in under 5 minutes has features whose maps follow objects, clamping one visibly changes the picture at that place, and a
direction from two lists of prompts moves the picture as named. Then the same on one DiT at 256 px. No tool changes its result on a language model.
