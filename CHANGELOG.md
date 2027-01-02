# Changelog

All notable changes to this project are written here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) (the workbench is a research tool, so breaking changes are marked **Breaking** below).

## [Unreleased]

## [2.1.1] - 2027-01-02

Fixes only: results that were wrong without an error. If you used one of the tools below with Stack edits on, run it again.

### Fixed

- `distil_stack` and `lora_compare`: with an edit at `last`, `gen`, a negative position or `image` / `text`, the KL on continuations edited only the last token of each text, so the "edited model" was almost the plain one and the KL far too small (8 times on a tiny test model). It now follows generation.
- `snapshot`, `collect_activations` (with the Stack): texts run in padded batches, so a `last` or negative-position edit landed on padding and every text but the longest was read unedited. Such Stacks now run one text at a time.
- `perturb_landscape` and the maths loss of the side-effect checks (with the Stack): the same edits did not reach the tokens that predict the target, so probabilities and losses were those of the model without them.
- `bfloat16` / `float16`: a weight edit on a Linear was added after the output had been rounded, so cancelling a large weight could also lose the small ones in its row.
- Two `expert_mask` items on one layer: only the last one held.
- `ablate_heads` with a head the layer does not have (for example `-1`) was accepted and removed nothing. It is now refused.
- `make_direction` with a Stack in its `condition` (`stack:<id>` or `current`) read the model without that Stack.
- `fit_rotation` patch test with a Stack in `model_b`: its probabilities and percentages were measured without that Stack.
- A transcoder on a vision block with `image` or `text` positions edited the wrong patches or stopped with an error.
- A cross-layer transcoder edit that failed to attach left its first hooks on the model, which kept editing every later run.
- Vision-language models: after changing the picture, the activation views could show the numbers of the old one.
- `distil_stack` (`kl_distil` and all its KL numbers): training and held-out texts run in padded batches, so an edit at `last` or a negative position edited padding. Those edits now run one text at a time; `kl_distil` with a `gen` edit, which changed nothing, is refused.
- `train_moe` with such Stack edits: the training and eval losses were those of edits on padding or on the wrong tokens. Rows now run one at a time and `last` follows generation on input / target rows. On plain text a `last` or `gen` edit, which no loss reads, is refused.
- The logit lens (`logit_lens`, snapshot next-token numbers, trajectory lens words, `image_lens`, `occlusion_scan`) and the `edit_scan` maths loss ignored Stack weight edits on `lm_head`.
- `float32`: a weight edit or mask added after an activation zero on the same module was not zeroed (a mask even left minus the kept output).
- A LoRA on the very Linear a site reads (OPT's `mlp_out`): captures showed the output without the LoRA, and a zero did not remove the LoRA's part.
- A saved Stack used by `distil_stack`, `lora_compare` or a `stack:<id>` condition lost its `steps` limits: the edits ran at every denoising step.
- `circuit_graph`: head edges were computed without the Stack's weight edits and masks on `o_proj` and without skipped attention, MLP or block parts. Other activation edits on `attn_out` cannot be split into heads and are now refused.
- `feature_graph` with `virtual` weights left out the target dictionary's input scale, so every edge (and a `cut_edge` made from it) was off by that factor.
- Chat format on models whose template and tokenizer both add a start token (the Llama 3 pattern): prompts had it twice.
- `judge_calibration` with directions: on models with a start token the last prompt token was averaged into the answer.

## [2.1.0] - 2027-01-02

The tools for language models work on UNets and image transformers. Language models behave as before. See `docs/IMAGE_TOOLS.md`.

### Added

On UNets and image transformers:

- SAEs and steering: `collect_activations`, `train_sae`, `sae_overview`, `feature_browser`, `feature_search`, `load_sae`, `make_direction`, `steer_sweep`, `steer_curve`, `edit_effect`, and the Stack kind `sae_clamp`.
- Trained blocks: `train_transcoder`, `train_crosscoder`, `train_clt`, `train_vae`, `vae_size_sweep` and their browsers, `vae_trajectory`, `vae_steer`, `compare_coders`, and `latent_map` with a picture in every cell.
- LoRAs: `lora_import` and `lora_apply` on image transformers, `lora_compare`, and `distil_stack` on text-guided UNets.
- Circuits: `activation_patching`, `attribution_patching`, `head_ablation_scan`, `neuron_attribution`, `circuit_diff`, `circuit_graph`, `feature_graph`, `clt_graph`.
- Views: `attention`, `layer_stats`, `activation_pca_3d`, `layer_trajectory_3d`.
- Weights and comparison: `perturb_landscape` (UNets), `weight_direction`, `weight_compare`, `weight_diff`, `snapshot`, `compare_snapshots`, `direction_transfer`, `fit_rotation`, `rotation_spheres`.
- Buttons for these tools where a unit or block is opened, in folds, with the layer filled in.

Also on language models:

- Stack kind `tc_replace`: a transcoder in place of the MLP.

### Changed

- Easier first use: layer labels sit on a bracket under their own layer, the layer slider works in the component view, the logit lens states the next word in one line, attention and MLP windows open on a weight matrix, the first screen has a "Load a model" button, and short explanations for the words on screen.
- The text encoder and the VAE decoder unfold into joined 3D plates instead of separate flat tiles: the decoder drawn like the image VAE (with the latent, and a unit opens into its parts), the encoder like a language model's layers, with the residual stream at the picked word (`/api/parts/text/resid`). The bars per word moved to the layer's window.
- An opened UNet unit shows where its inputs come from and what they do: the denoising step and the shared time embedding (a block beside the U with its sizes and weights) and, on text-guided UNets, the prompt words (a plate that opens the text encoder) and q, k and v.
- Image transformers: the prompt cache on disk also keeps what every text encoder layer did, so a repeated prompt shows it too. Older cache files are encoded once more.
- On text-guided UNets the VAE decoder sits on the line between the UNet and the output picture.
- Forms show only the fields that fit the loaded model, and layer defaults that exist in it.
- `train_vae` and `vae_size_sweep` on a text-guided UNet learn from pictures of the dataset's prompts. Before, they used pictures made without a prompt. New fields: `denoise_steps`, `size`, `guidance`, `record`.
- On image models, `iwb.run` uses the same defaults as the forms, and dataset fields default to the new built-in `picture_prompts`.

### Fixed

- Image transformers: "Residuals" works. After every block it shows the stream at one square of the picture or one picked word (`/api/dit/resid`). A block's view no longer draws a bare bar under the blocks, the card of the closer views has both pictures and a heading and leaves out the chat template's tokens, and fewer labels lie on each other. Video models keep the button dimmed.
- A block opens with one click or two and fills the view; its window has "Switch this MLP / attention off" at the top, which acts at once; clicking a block in the Model view goes to that block.

## [2.0.0] - 2027-01-02

The whole text-to-image path in one scene, with one Stack. Other models behave as before. See `docs/ONE_SCENE.md`.

### Added

- The text encoder and the VAE decoder of an image model are drawn beside it and unfold into their layers, with what each layer adds, its weights and its edits.
- `stack_add` and `stack_bypass` have a `part`: the model, its text encoder or its VAE decoder.
- Text-guided UNets (Stable Diffusion 1.x and its small versions): `text_to_image`, `word_maps`, `step_lens`, `feature_maps` and `block_scan`, with guidance and a negative prompt.
- `lora_import` and `lora_apply` work with image LoRAs for UNets (`diffusers` and kohya formats).
- `docs/VERIFICATION_DIFFUSION.md`: what the image and video models were compared with.

## [1.5.1] - 2027-01-02

MiniMax H3 runs next to LTX 2.5, with the same view, tools and Stack edits.

### Added

- `load_model` with `run` loads a MiniMax H3 file and finds its text encoder (Qwen3-VL 32B), video VAE and 8-step LoRA.
- When RAM is short, some blocks stay in the file and are read at every step. `load_model` says how many blocks are where.

### Changed

- `text_to_video`: `frames` 0 means the model's own number of frames.

## [1.5.0] - 2027-01-02

Run a text-to-video transformer, LTX 2.5, and look inside it step by step and frame by frame. Other models behave as before. See `docs/TEXT_TO_VIDEO.md`.

### Added

- `load_model` with `run` loads an LTX 2.5 file and finds its text encoder and video VAE. It fits in 4 GB of GPU memory and 32 GB of RAM.
- New tools: `text_to_video`, `frame_maps`. `dit_step_lens`, `word_maps` and `dit_block_scan` work on videos too.
- A frame slider with a play button, maps that follow the frame, and a button that saves the clip.
- A new place for Stack edits on video models: `cross_out`, what the prompt adds.

### Not yet

- Starting from a picture, sound, and the upscaler.

## [1.4.1] - 2027-01-02

MOSS-Image runs next to Qwen-Image 2.1, with the same view, tools and Stack edits.

### Added

- `load_model` with `run` loads a MOSS-Image file and finds its text encoder (Qwen3.5 9B) and VAE (Flux2).
- Image model files in int8 and rotated int8 run without being unpacked first.
- Steps and guidance start at the loaded model's own defaults.

## [1.4.0] - 2027-01-02

Run a text-to-image transformer, Qwen-Image 2.1, from single model files, and look inside it while it paints. Other models behave as before. See `docs/TEXT_TO_IMAGE.md`.

### Added

- `load_model` with `run` loads a Qwen-Image 2.1 file (GGUF or safetensors) and finds its text encoder and VAE. Weights stay compressed in RAM and are unpacked on the GPU when used, so it fits in 4 GB.
- New tools: `text_to_image`, `dit_step_lens`, `word_maps`, `dit_block_scan`.
- A 3D view with the prompt's words, the picture at every step, the picture the model is heading for, and a map of what each block adds.
- Stack edits, weight edits and masks, bypass, and saved Stacks work on the blocks, in all steps or some. Positions `text` and `image` choose the prompt or the picture.
- With edits in the Stack, the picture without them is made too.
- The button on an opened file says "Run this model" and names a part that is missing.

### Not yet

Training SAEs, VAEs and transcoders on these blocks, patching between runs, and sizes above 512 px.

## [1.3.2] - 2027-01-01

Steering through the latent of a VAE, always next to a plain steering vector, and a comparison of VAE, PCA, SAE and transcoder. See `docs/VAE.md`.

### Added

- **Latent pad** (`latent_map`, `latent_pick`): a map to steer through a VAE latent, with the next word at every spot, next to plain steering of the same size of change. On vision-language models the picture can be part of the prompt.
- `vae_steer`: steer along a contrast inside the latent, next to a plain steering vector of the same size of change. Stack edit `vae_steer`.
- `compare_coders`: put a VAE, PCA, an SAE and a transcoder at the same point and compare what the model loses.

### Fixed

- Scrolling a form with the mouse wheel no longer changes the number in the focused box.

## [1.3.1] - 2027-01-01

Run the VAE of an image model: picture, latent, picture. Other models behave as before. See `docs/IMAGE_VAE.md`.

### Added

- `load_model` runs `AutoencoderKL`, Flux2 and Qwen-Image 2.1 VAEs from a `diffusers` folder or repo, or from one `.safetensors` file with the new option `run`. Without it a file still opens view-only.
- New tools: `encode_picture`, `latent_edit`, `latent_blend`, `latent_channels`, `image_vae_scan`.
- Stack edits, weight edits and masks, bypass, and saved Stacks work on the blocks of an image VAE.
- A 3D view of the whole path, with one tile per latent channel.
- A "Run this VAE" button next to "view only" when the opened file is an image VAE.
- `docs/TOOLS.md`: every tool with its inputs, outputs, effect on other tools, and how to run it in the app and in code.

### Fixed

- Small result pictures no longer leave a tall empty box under them.
- Mistakes in the in-app help of several tools, for example `distil_stack`, `occlusion_scan` and `crosscoder_features`.

### Not yet

Video and audio VAEs, and training an SAE or a VAE on the blocks of an image VAE.

## [1.3.0] - 2027-01-01

A small variational autoencoder trained on any one point of the model, to see how few numbers that point needs. It is not an SAE: its latents are not readable features. See `docs/VAE.md`.

### Added

- New tools: `train_vae`, `vae_size_sweep`, `vae_trajectory`, `stack_vae`, `load_vae` (a saved VAE, no model needed).
- Every VAE is measured next to PCA of the same size and the zeroed point.
- Artifact type `vae` and Stack edit `vae_replace`, on text, vision-encoder and UNet points.

### Fixed

- Gemma 4 with recent `transformers`: the later layers received only the last token while generating or when only the last output was needed. Edits at chosen positions could land on the wrong token there, and activation patching crashed the GPU.

### Not yet

Image VAEs, steering through the latent, and trajectories on image tokens or UNets.

## [1.2.1] - 2027-01-01

Open a `.safetensors` or `.gguf` model file and look at it. Nothing runs. Text, vision-language and UNet models behave as before. See `docs/MODEL_FILES.md`.

### Added

- `load_model` with the path of a model file opens it view-only. Its repeated blocks are drawn in the 3D view and the weight views read the real values from disk.
- Model folders: set `WB_MODEL_DIRS` or add folders in the app. The folders are only read.
- New tools: `model_folder`, `model_file_part`, `file_report`.

### Not yet

Running, editing or training a model opened from a file.

## [1.2.0] - 2027-01-01

Unconditional pixel UNets (`diffusers` `UNet2DModel`, e.g. `google/ddpm-cifar10-32`). Text and vision-language models behave as before. See `docs/DIFFUSION.md`.

### Added

- Load a UNet with `load_model` (needs `pip install interpretability-workbench[diffusion]`).
- The model is drawn as a U, with a step bar that plays the denoising loop and shows feature maps on the blocks.
- New tools: `denoise`, `step_lens`, `feature_maps`, `block_scan`.
- Stack edits, weight edits and bypass work on UNet units, and `stack_add` can limit an edit to chosen steps.
- A Learning lesson for the UNet.

### Fixed

- After an update the browser could keep showing the old page with the new scripts. Pages are now re-checked on every load.

### Not yet

Text-guided and latent UNets, SAEs on UNet activations and attention maps.

## [1.1.1] - 2027-01-01

Documentation only. No code changes apart from the version number.

### Changed

- README: new top with badges, install steps, what is new in 1.1, a table of tools, contents and the road to 2.0.
- ROADMAP: new order. Image diffusion comes first, then VAEs, DiT and video models. Text diffusion moves to 2.1. Added a table of checks per model family.

## [1.1.0] - 2026-12-25

### Added

- Bring your own LoRA: the new `lora_import` tool (library button **Import a LoRA**) reads a Hugging Face PEFT adapter from a folder or a repo, and `lora_apply` can switch it on or off and set its strength. Python: `iwb.lora.add / on / off / strength / remove / list`. 86 tools.
- `lora_compare` no longer needs a Stack: without one it compares any LoRAs with the plain model and each other (answers, prediction changes, weight changes and their similarity).
- Attached LoRAs have an on/off switch and a strength box in the Stack panel; restarts bring both back.
- `patch_trajectory` (Vision, "Patch trajectories"): follows image patches, or a box of them, through every vision block and then the language model at their image tokens. Drawn above the model with the patches outlined on the picture, optionally without and with the Stack, and can be saved as a trajectory set.
- `scale` takes `factors`, one multiplier per entry of `dims`, as an alternative to `factor` (form field, `iwb.stack.push("scale", ..., factors=[0, 0.5])`). One Stack item, one switch.
- Mixture-of-experts experts have an Output view (one expert's neurons per prompt token, with the tokens the router sent to it marked), and the new Stack kind `expert_scale` multiplies chosen neurons of one expert. 1.0.x does not know this kind.
- Text trajectories above the model now use one scale for all layers, so true gap sizes show; a switch (**each layer**) gives the old view.
- Output view: **Add to pattern** collects picks with different multipliers; **Add to Stack** adds them as one item, and the pattern can be saved as a stack without touching the live Stack.

### Compatibility

- A LoRA's modules now light up in the 3D view (before, only its badge showed).
- Saved Stacks and saved stack artifacts from 1.0.x load unchanged. **1.0.x cannot read Stacks saved with `factors`.**

### Fixed

- `token_probs` and the steering sweep now apply "last position" edits while each target token is being predicted. Before, a one-token target showed no change at all. Thanks to [@WillPastor](https://github.com/WillPastor) ([#1](https://github.com/Death-Raider/Interpretability-Workbench/pull/1)).
- Overlapping pruning masks now remove each weight once. On BF16 and FP16 linear layers, pruning runs before rounding and preserves separate weight edits in either Stack order. Thanks to [@WillPastor](https://github.com/WillPastor) ([#2](https://github.com/Death-Raider/Interpretability-Workbench/pull/2)).
- While the model is busy, the residual beam stays on screen, faded and marked as from before the last change, instead of disappearing.
- A switched-off LoRA shows its label only on the opened layer, and several switched-on LoRAs share one "N LoRAs" label on the other layers.
- On a phone the "Above the model" list no longer covers the toolbar.
- Heatmaps with only a lower colour limit now keep it.

## [1.0.1] - 2026-12-23

### Added

- The tests run on GitHub at every push and pull request.

### Changed

- The residual tube has one colour: the brighter a stretch, the more the layer before it turned the residual. The number is shown on hover, and the legend says this more clearly.
- Picking units in the Output view: click picks one, drag picks a box, right-drag unpicks, and clicking a head's name picks the whole head. The picked count and a clear button are under the picture.
- Frames in the picture show what the Stack does to a unit: off, reduced or boosted.

### Fixed

- **Add to Stack** shows "adding…", and a double click adds once.
- The residual tube and the head dots were missing until a reload when the page was opened during a job; they now appear when the job ends.
- **See through** kept jumping to the first layers.
- Trajectory and logit-lens lines were buried inside the layers, and prompts past the eighth were all drawn in one colour.

### Removed

- Unused pictures in `docs/img`.

## [1.0.0] - 2026-12-22

Vision-language models (LLaVA, InternVL, Qwen-VL and Gemma 4) now load, show and can be edited alongside text models. **Breaking:** `attn_out` / `mlp_out` on Gemma 2/3/4 and OLMo 2 changed meaning, so SAEs, transcoders and vectors trained at those sites must be trained again (see Fixed).

### Added

- **Vision-language models: LLaVA, InternVL, Qwen-VL and Gemma 4.** Tested on LLaVA-interleave 0.5B, InternVL3-1B, Qwen3-VL-2B and Gemma 4 E2B. Models whose config has a `vision_config` load with `AutoModelForImageTextToText` and `AutoProcessor`, with the language model at `model.language_model`. Text-only prompts work with every existing tool. Guide: [docs/VISION.md](docs/VISION.md).
- `iwb.set_image(path_or_image_or_bytes)` (and the **Model > Set image** tool): sets the active image. Each `<image>` in a prompt becomes that image's tokens, labelled `<img r,c>` by patch-grid position. `set_image(None)` clears it, and loading a new model clears it too.
- Vision sites for hooks, `iwb.read` and the Stack: `vis_resid_pre`, `vis_resid_post`, `vis_attn_out`, `vis_mlp_out`, `vis_mlp_neurons` (vision-encoder blocks) and `proj_out` (the projector output the language model is fed).
- Vision tools (group **Vision**): `image_lens` (logit lens on every image patch), `vision_layers` (size and rewrite of the encoder's residual stream per block, and which block the projector reads), `image_attention` (attention from a text token to each patch, with a per-head chart), `patch_activations` (per-patch norm or one unit of any site) and `occlusion_scan` (block-by-block patch ablation at `proj_out`, drawn as a change in log-probability over the picture). Each has in-app help.
- Stack `positions` accepts the keywords `image` (every image-token position in the prompt) and `text` (every other position), so an edit can target the picture or the text only.
- 3D scene: the vision encoder, projector and picture. Vision blocks open into their parts, have the same weight view, neuron view, attention heads and see-through as the text layers, and light up when edited. A strip of maps shows the residual stream per patch.
- Vision SAEs, transcoders and feature graphs, also for pictures of different sizes (Qwen-VL, Gemma 4).
- **The Stack, the image and applied LoRAs survive a server restart**, per model. Loading a model yourself still starts clean; tick `restore` to bring them back. `WB_RESTORE=0` turns this off.
- `seed` on the SAE, transcoder, crosscoder and CLT trainers: the same seed and data give the same result.
- `refusal_check`: a `chat` tick box puts every request in the loaded model's own chat template.
- The scene's explanations are in a panel behind the **Legend** button (or `?`).
- `tests/test_vlm.py`: pytest checks on a tiny random LLaVA built in a temp directory (no download, CPU).
- [docs/VERIFICATION_VLM.md](docs/VERIFICATION_VLM.md): on `llava-hf/llava-interleave-qwen-0.5b-hf` the workbench matches plain Hugging Face (identical input ids, logits at every position, logit lens and greedy generation). [docs/RUNPOD_VLM_CHECK.md](docs/RUNPOD_VLM_CHECK.md) is the runbook for the 7B check, which is not run yet.
- Weight and tensor endpoints, `weight_edit` and `weight_mask` accept `model.layers.N...` names on any supported architecture; the name is mapped to the model's real parameter path (for example `transformer.h.N...` on GPT-2).

### Changed

- New dependencies: `torchvision` (the image processors of Qwen-VL, InternVL and Gemma need it; install the build that matches your torch) and `pillow`.
- `/` now opens the 3D interface. `/ui` still opens the same page.
- `/classic` was brought up to date with vision models.

### Removed

- The old interface that was at `/` and `/v2`. `/v2` now redirects to `/`.

### Fixed

- The **Trace** button in the web UI.
- Cancel stops a job in the middle of a step, not only between steps, and progress bars count finished work (a one-step job no longer shows 100 % while it runs).
- **Breaking:** Gemma 2/3/4 and OLMo 2: `attn_out` and `mlp_out` (and `vis_attn_out` / `vis_mlp_out` in Gemma 4's vision blocks) are now what is really added to the stream, after the norm that follows attention and the MLP. **SAEs, transcoders and vectors trained at those sites on these models before this version should be trained again.** `circuit_graph` and the neuron view had related mistakes on Gemma, fixed too.
- OPT: MLP edits and MLP neurons work; OPT-350m logit lens. GPT-2: MLP neuron width. MoE layers say clearly that they have no single set of MLP neurons.
- `chat` with LLaVA 1.5: its chat template ignored the prompt, so the model never saw the question.
- 3D PCA gives the same picture every time.
- Expanding a plot in the 3D interface fills the window again.
- `tests/regress.py` compares numbers with a tolerance, ignores ids, says what differs, and shows its progress.

## [0.1.0] - 2026-12-16

First release, on PyPI as `interpretability-workbench`.

- A local, browser-based workbench for looking inside a Hugging Face text causal language model (default `Qwen/Qwen3-0.6B`), editing it and seeing what the edit did. FastAPI backend, three.js and Plotly front end with no CDN or account. Three front ends on one API: `/ui` (3D), `/` (previous) and `/classic` (form-based).
- 77 tools: logit lens, attention maps, activation patching, head ablation, SAEs, transcoders, crosscoders, steering, LoRA, rotations between models, mixture-of-experts conversion and training, judge calibration, and more. Long tools run as background jobs with progress and cancel.
- The **Stack**: weight edits, pruning, neuron zeroing, per-head scaling, steering vectors, block skipping and MoE results applied as forward hooks, so stored weights stay unchanged and every edit can be toggled, paused or removed.
- 3D views of the model (model, layer and component levels), residual tiles, weight matrices you can zoom and edit, and "See through" for neuron and weight activity.
- Python API (`import interpretability_workbench as iwb`): `load`, `read`, `run`, `stack`, `preview_stack`, `start_server`, `session`, in sync with the web app.
- Verification against TransformerLens on Qwen3-0.6B: 48 of 48 comparisons within tolerance ([docs/VERIFICATION.md](docs/VERIFICATION.md)).
- The in-app Learning tab with lessons, and guides for every tool.

[Unreleased]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v2.1.1...HEAD
[2.1.1]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.5.1...v2.0.0
[1.5.1]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.4.1...v1.5.0
[1.4.1]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.3.2...v1.4.0
[1.3.2]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/Death-Raider/Interpretability-Workbench/releases/tag/v0.1.0
