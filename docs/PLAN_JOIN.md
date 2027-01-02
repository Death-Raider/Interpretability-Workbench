# Joining every model type to the existing tools (2.1.0, built in the four steps 2.0.1 – 2.0.4)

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

## 2.0.2 in detail (trained blocks)

Everywhere: activations through `picture_acts.collect`, pictures through `core/pictures.py`, and the field markers `"on": "lm"|"picture"` from 2.0.1. A "token" is one place at one step.
Two points can be joined only if they have the same grid; otherwise a plain ValueError that names both grids. Nothing changes on a language model.

Coders
- `train_transcoder`: in → out of one layer. DiT: `mlp_in` → `mlp_out`. UNet: the input and output of the unit's MLP where it has one, else `block_in` → `res_out`. The Stack kind that puts it in the model works there too.
- `train_crosscoder`: sources = several layers with the same grid, or the same layer with and without the Stack. `train_clt`: layers with the same grid (on a DiT any range; on a UNet neighbours at one resolution).
  Stack kinds `clt_replace` and `clt_clamp` work on the same layers.
- `transcoder_features`, `sae_feature_report`, `crosscoder_features`, `clt_features`, `clt_feature_report`: strongest pictures with the feature's map over them, and the steps it fires at, like `feature_browser`. No output words.

VAE and LoRA
- DiTs get `train_vae`, `vae_size_sweep`, `stack_vae` as UNets have them. Damage is the change of the picture and of the predicted noise, never a KL over words.
- `vae_trajectory`: a path = one place (or the mean of the picture) over the denoising steps, for two or more prompts or seeds; where they split, in the latent and in raw space.
- `vae_steer`, `latent_map`, `latent_pick`: the pad's background is how much the picture changes at that spot (few steps, small size, states its time estimate); hovering shows the nearest picture already made. `compare_coders`: the same damage measure for all.
- `lora_import`, `lora_apply`: LoRAs for Qwen-Image 2.1 and MOSS-Image, as hooks on the block's linear layers, so compressed weights stay as they are. `lora_compare`: one strip, the plain model and each LoRA, same seeds.
- `distil_stack`: a LoRA that makes the model without the Stack predict what it predicts with it: mean squared error on the prediction at random steps. UNets only; on compressed transformers the tool says in one sentence that they cannot be trained here.

Done when: on `segmind/tiny-sd` each tool runs in under 5 minutes, putting a trained coder in the model changes the picture less than zeroing that point does, and a distilled LoRA gives a picture closer to the edited one than the plain one is.
On MOSS-Image at 256 px: a VAE or transcoder on one block trains and its replacement runs.

## 2.0.3 in detail (circuits and views)

One measure for every scan, in `core/pictures.py`: **the change of the prediction**. Run the model once to the end, keep its latent at the recorded steps (4 spread over the run unless set), then repeat only those
single calls with the change in place: `sum |new - old|² / sum |old|²` over the prediction, optionally over one `region` of the picture (rows and columns of the grid). One call per step instead of a whole run, so a scan of a UNet
takes a minute and a scan of a DiT a few. The strongest results are then shown as finished pictures (`pictures.render`), at most 4. Ablation means zero, as in `block_scan`. Nothing changes on a language model.

Circuits
- `activation_patching`: two prompts, same seed, same latents. Copy layer L's output at the recorded steps from the run with prompt A into the run with prompt B, and read how far the prediction moves from B towards A:
  `1 - |patched - A|² / |B - A|²`. Heatmap layer × step; with a `region`, only those places are copied. Then the finished picture with the best layer patched at all steps.
- `attribution_patching`, `neuron_attribution`: gradients of the same measure, on UNets. On compressed transformers: one sentence that says gradients are not available there and names the tool that answers the question by switching off parts.
- `head_ablation_scan`: layer × head, attention over the picture or to the prompt (`attn_heads`; on a UNet the sites it has). `stack_head_curve`: as on text, one factor per head of a layer, on the Stack; also on a UNet's attention units.
- `circuit_graph`, `circuit_diff`: nodes = attention and MLP (or resnet) of each layer, strength by switching off; edges as on text where gradients exist, else left out with a note.
- `feature_graph`, `clt_graph`, `graph_edit`: features of image SAEs, transcoders and CLTs at one place and step; the target is the prediction in a region, not a word. UNets, and DiTs where no gradient is needed.

Views
- `attention`: from one place of the picture, where the picture looks (a map), per head; the words are already in `word_maps`.
- `layer_stats`: size per layer and step. `activation_pca_3d`: places as points, coloured as the finished picture is at that place. `layer_trajectory_3d`, `save_trajectories`: one place through the layers, or through the steps (`along` = layers | steps).
  On a UNet, layers of different width or grid cannot share one space: say so and use the layers that can.

Done when: on `segmind/tiny-sd`, patching "a cat" into "a dog" moves the picture towards the cat at some layers and not at others, each scan takes under 3 minutes, and the scan's top layer really changes the picture most of the four shown.

## 2.0.4 in detail (weights and comparison)

The measure is the change of the prediction (`Measure` in `core/pictures.py`). Nothing changes on a language model. On compressed transformers weights are unpacked one tensor at a time and never written back.

Weights
- `weight_diff`: relative change per tensor and layer against another checkpoint of the same model: a `diffusers` model for UNets, a model file for transformers. Works on compressed weights: the two are unpacked tensor by tensor. Example: the int8 and the bf16 file of MOSS-Image must be almost equal.
- `weight_direction`: from another checkpoint, random, or a gradient. The gradient is that of the prediction's strength `<new, old> / |old|²` over a few prompts, on UNets. `weight_compare`: cosines between directions per layer, as on text.
- `perturb_landscape`: weights of one or more UNet units moved along two directions; height = change of the prediction at the recorded steps, next to the picture at the corners and the centre (at most 5 pictures). On compressed transformers: one sentence that says why not.

Comparison
- `snapshot`: per prompt the mean over places at each recorded step, for every layer, plus the prediction; layers keep their own width. `compare_snapshots`: linear CKA between all layer pairs (widths may differ), for two models, with and without the Stack, or two steps of one run.
- `direction_transfer`: a ridge map between two snapshots, as on text; the saved vector carries its layer and site, so it can be used at once.
- `fit_rotation`, `rotation_spheres`: between two conditions (base, Stack, a LoRA, another checkpoint) at the same layer, or between two layers of equal width and grid; rows = places. Patch test: the change of the prediction when A's rotated activations replace B's.

Done when, on `segmind/tiny-sd`: a model against itself gives a difference of 0, a CKA of 1 on the diagonal and a rotation of 0 degrees; a small random step changes the prediction less than a large one; each tool takes under 3 minutes.
