# Changelog

All notable changes to this project are written here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) (the workbench is a research tool, so saved formats and interfaces may still change between 0.x releases).

## [Unreleased]

### Added

- **Vision-language models (LLaVA-style), steps L0-L4 of [ROADMAP.md](ROADMAP.md).** Models whose config has a `vision_config` now load with `AutoModelForImageTextToText` and `AutoProcessor`, with the language model at `model.language_model`. Text-only prompts work with every existing tool. Guide: [docs/VISION.md](docs/VISION.md).
- `iwb.set_image(path_or_image_or_bytes)` (and the **Model > Set image** tool): sets the active image. Each `<image>` in a prompt becomes that image's tokens, labelled `<img r,c>` by patch-grid position. `set_image(None)` clears it, and loading a new model clears it too.
- Vision sites for hooks, `iwb.read` and the Stack: `vis_resid_pre`, `vis_resid_post`, `vis_attn_out`, `vis_mlp_out`, `vis_mlp_neurons` (vision-encoder blocks) and `proj_out` (the projector output the language model is fed).
- Vision tools (group **Vision**): `image_lens` (logit lens on every image patch), `vision_layers` (size and rewrite of the encoder's residual stream per block, and which block the projector reads), `image_attention` (attention from a text token to each patch, with a per-head chart), `patch_activations` (per-patch norm or one unit of any site) and `occlusion_scan` (block-by-block patch ablation at `proj_out`, drawn as a change in log-probability over the picture). Each has in-app help.
- Stack `positions` accepts the keywords `image` (every image-token position in the prompt) and `text` (every other position), so an edit can target the picture or the text only.
- 3D scene: a vision-encoder column.
- `tests/test_vlm.py`: pytest checks on a tiny random LLaVA built in a temp directory (no download, CPU).
- [docs/VERIFICATION_VLM.md](docs/VERIFICATION_VLM.md): on `llava-hf/llava-interleave-qwen-0.5b-hf` the workbench matches plain Hugging Face (identical input ids, logits at every position, logit lens and greedy generation). [docs/RUNPOD_VLM_CHECK.md](docs/RUNPOD_VLM_CHECK.md) is the runbook for the 7B check, which is not run yet.
- Weight and tensor endpoints, `weight_edit` and `weight_mask` accept `model.layers.N...` names on any supported architecture; the name is mapped to the model's real parameter path (for example `transformer.h.N...` on GPT-2).

### Changed

- New dependencies: `torchvision` (the image processors of Qwen-VL, InternVL and Gemma need it; install the build that matches your torch) and `pillow`.

### Fixed

- The **Trace** button in the web UI.

## [0.1.0] - 2026-12-16

First release, on PyPI as `interpretability-workbench`.

- A local, browser-based workbench for looking inside a Hugging Face text causal language model (default `Qwen/Qwen3-0.6B`), editing it and seeing what the edit did. FastAPI backend, three.js and Plotly front end with no CDN or account. Three front ends on one API: `/ui` (3D), `/` (previous) and `/classic` (form-based).
- 77 tools: logit lens, attention maps, activation patching, head ablation, SAEs, transcoders, crosscoders, steering, LoRA, rotations between models, mixture-of-experts conversion and training, judge calibration, and more. Long tools run as background jobs with progress and cancel.
- The **Stack**: weight edits, pruning, neuron zeroing, per-head scaling, steering vectors, block skipping and MoE results applied as forward hooks, so stored weights stay unchanged and every edit can be toggled, paused or removed.
- 3D views of the model (model, layer and component levels), residual tiles, weight matrices you can zoom and edit, and "See through" for neuron and weight activity.
- Python API (`import interpretability_workbench as iwb`): `load`, `read`, `run`, `stack`, `preview_stack`, `start_server`, `session`, in sync with the web app.
- Verification against TransformerLens on Qwen3-0.6B: 48 of 48 comparisons within tolerance ([docs/VERIFICATION.md](docs/VERIFICATION.md)).
- The in-app Learning tab with lessons, and guides for every tool.

[Unreleased]: https://github.com/Death-Raider/Interpretability-Workbench/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Death-Raider/Interpretability-Workbench/releases/tag/v0.1.0
