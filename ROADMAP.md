# Roadmap

Version 1.0.0 (PyPI) released text causal language models (decoder-only, Hugging Face) and vision-language models together. Image diffusion comes next, and text diffusion comes after 2.0. This file is the plan from here.

| Version | Focus | Status |
|---------|-------|--------|
| 1.0, 1.1 | Text and vision-language models (LLaVA, InternVL, Qwen-VL, Gemma 4) | **released; gaps below** |
| 1.1.1 | README and roadmap | released |
| 1.2.0 | UNet image diffusion and denoising steps ([docs/DIFFUSION.md](docs/DIFFUSION.md)) | released |
| 1.2.1 | Open any model file (GGUF, safetensors, ComfyUI-style checkpoints) and view it without running it ([docs/MODEL_FILES.md](docs/MODEL_FILES.md)) | released |
| 1.3.0 | A VAE trained on any layer, next to SAEs and transcoders, always compared with PCA ([docs/VAE.md](docs/VAE.md)) | released |
| 1.3.1 | Image VAEs: encode, view and edit the latent, decode ([docs/IMAGE_VAE.md](docs/IMAGE_VAE.md)) | done |
| 1.3.2 | Steering through the latent of a trained VAE; VAE, PCA, SAE and transcoder compared at one point ([docs/VAE.md](docs/VAE.md)) | done |
| 1.4.0 | Text to image: Qwen-Image 2.1 with its text encoder and VAE, on 4 GB of GPU memory ([docs/TEXT_TO_IMAGE.md](docs/TEXT_TO_IMAGE.md)) | done |
| 1.4.1 | MOSS-Image, next to Qwen-Image 2.1 | done |
| 1.5.0 | Text to video: LTX 2.5 with its text encoder and VAE, on 4 GB of GPU memory ([docs/TEXT_TO_VIDEO.md](docs/TEXT_TO_VIDEO.md)) | done |
| 1.5.1 | MiniMax H3, next to LTX 2.5 | done |
| 2.0.0 | Full text-to-image in one scene: prompt, text encoder, transformer or UNet over steps, VAE, picture; text-guided UNets; image LoRAs ([docs/ONE_SCENE.md](docs/ONE_SCENE.md)) | done |
| 2.0.1 | SAEs and steering on UNets and image transformers ([docs/IMAGE_TOOLS.md](docs/IMAGE_TOOLS.md)) | done |
| 2.0.2 | Transcoders, crosscoders, cross-layer transcoders, VAEs and LoRAs on UNets and image transformers | this release |
| 2.0.x | The existing tools on every model type they can work on: circuits and views, weights and comparison | in progress |
| 2.1 | Text diffusion ([docs/DIFFUSION_PLAN.md](docs/DIFFUSION_PLAN.md)) | planned |

## Checks per model family

A family is done only when each check has passed. "Opens" and "looks clean" are checked in the 3D view from the file alone (1.2.1); "matches a reference" means the unpacked weights until the model can run.

| Model family | Planned | Opens | Looks clean | Matches a reference | Runs at size | Time and memory |
|--------------|---------|-------|-------------|---------------------|--------------|-----------------|
| Small DDPM UNet (`google/ddpm-cifar10-32`) | 1.2.0 | yes | yes | yes, equal to the `diffusers` DDIM and DDPM pipelines | 32×32 | 20 steps in about 1 s on a laptop RTX 2050 |
| Flux2 VAE | 1.3.1 | yes | yes | yes, equal to `diffusers` with the same weights | 256 and 512 px | 0.6 / 1.4 GB of GPU memory |
| Qwen-Image 2.1 VAE | 1.3.1 | yes | yes | yes, equal to `diffusers` with the same weights | 256 and 512 px | 1.1 / 2.5 GB of GPU memory |
| Text encoders (Qwen3-VL, Qwen3.5, Gemma 4) | 1.4.x | yes | yes | nvfp4 weights equal a reference decoder | Qwen3-VL 8B and Qwen3.5 9B, with their image models | 14–19 s per new prompt |
| Qwen-Image 2.1 | 1.4.0 | yes | yes | yes, equal to the `diffusers` pipeline on a tiny model; GGUF weights equal the `gguf` package | 256 and 512 px | 4.2 / 7.2 s per step, 2.8 / 3.0 GB of GPU memory |
| MOSS-Image | 1.4.1 | yes | yes | yes, one call equals the official code (two blocks with real weights); int8 weights within 1% of the bf16 file | 256 and 512 px | int8: 2.8 / 5.8 s per step, 2.6 / 2.8 GB of GPU memory |
| LTX 2.5 | 1.5.0 | yes | yes | GGUF weights equal the `gguf` package; the loop equals a plain loop on a tiny model; not compared with the official pipeline | 256 px with 17 frames, 384 px with 9 | about 11 s per step, 2.4 GB of GPU memory, about 15 GB of RAM |
| MiniMax H3 | 1.5.1 | yes | yes | the loop equals a plain loop on a tiny model; not compared with the official pipeline | 256 px with 22 and 39 frames | 8 / 11 s per step, 2.5 GB of GPU memory, about 19 GB of RAM |
| Text-guided UNet (`segmind/tiny-sd`) | 2.0.0 | yes | yes | yes, equal to the `diffusers` pipeline on a tiny model; 0.3% difference with real weights in half precision | 256 and 512 px | 2.2 / 6.0 s for 20 steps, 1.0 / 1.4 GB of GPU memory |
| Wan 2.1 14B (view only for now) | 1.2.1 | yes | yes | GGUF weights equal the `gguf` package | not yet | not yet |

## Open 1.x items

No version is set for these. In this order:

1. Longer vision SAE / transcoder runs on Qwen-VL and Gemma 4: training works on the real models (small test runs, 2026-12-22), but nothing has been trained long enough to study.
2. The 7B LLaVA check on a rented GPU ([docs/RUNPOD_VLM_CHECK.md](docs/RUNPOD_VLM_CHECK.md)).
3. Dead features in vision SAEs.
4. Parity of `/classic` with the 3D interface.

## 1.x: text models

- [ ] Harden the core tools and Stack edits: edge cases, clearer errors, coverage of common workflows.
- [ ] Better MoE support and views (routers, experts and expert-level edits are partly there). Run Qwen3-30B-A3B properly (needs an 80 GB GPU).
- [x] Text model families against plain transformers (`tests/test_text_families.py`, tiny random models): Llama, Mistral, Qwen2, Qwen3, Gemma 2, Gemma 3, SmolLM3, OLMo 2, Phi-3, Granite, GPT-2, GPT-NeoX, OPT, Mixtral, Qwen3-MoE. `tests/verify/verify_text.py` does the same on real weights.
- [ ] Real Llama and Mistral weights (not downloaded yet). The HiPO circuit study (Qwen → Llama → Mistral) doubles as this test.
- [ ] More lessons, guides and examples.
- [ ] Speed and memory for larger models and long prompts.
- [ ] Extend `docs/VERIFICATION.md` to more models, prompts and tools.
- [ ] Packaging polish: error messages, install experience, issue templates.

## 1.x: vision-language models

Goal: see and edit the vision encoder, the projector and the language model in one view.

Order: **LLaVA-style** (vision encoder + MLP projector + decoder LLM) → **InternVL** (InternViT, tiling, pixel unshuffle) →
**Qwen-VL** (own ViT, dynamic resolution, merger, M-RoPE). Optional later: Q-Former / BLIP-2, and cross-attention or
early-fusion models.

### LLaVA action plan

Each step ships on its own and keeps every text-model feature working.

- [x] **L0 Load.** Models whose config has a `vision_config` load with `AutoModelForImageTextToText` and `AutoProcessor`.
  The language model is found at `model.language_model`. Hidden size and head counts come from the text config.
  Text-only prompts work with every existing tool. Tested on a tiny random LLaVA built from config (no download).
- [x] **L1 Images in prompts.** `set_image` (tool) / `iwb.set_image()` holds the active image. Each `<image>` in a prompt
  becomes that image's tokens, so every tool that runs a prompt sees the image. Image tokens are labelled
  `<img r,c>` with their patch-grid position.
- [x] **L2 Vision sites.** Hooks on the vision-encoder layers (residual per patch) and on the projector output.
  Read, capture and logit-lens image tokens ("which word does this patch mean to the LLM"). Sites `vis_resid_pre/post`,
  `vis_attn_out`, `vis_mlp_out`, `vis_mlp_neurons`, `proj_out`; tools `image_lens`, `vision_layers`. Verified on the 0.5B
  LLaVA (captures are (729, d); zeroing vis_attn_out or scaling proj_out by 0 changes generation).
- [x] **L3 Patch-grid views.** Heatmaps over the image: per-patch activations (`patch_activations`: norm or one unit of any
  decoder or vision site), attention from a text token to the patches (`image_attention`), logit lens per patch (`image_lens`).
  Not yet in the web UI beyond the generic tool forms; anyres / multi-image grids are listed rather than drawn.
- [x] **L4 Edits on vision.** Stack edits that target image positions (zero, scale, ablate, patch) and vision-encoder
  layers. An occlusion / patch-ablation scan as a circuit tool. *Code done 2026-12-20: stack `positions` `image` / `text`; tool `occlusion_scan` (block x block ablation at proj_out, zero or mean, drawn as a delta-log-prob overlay). Live run on the 0.5B LLaVA 2026-12-21: works, but no block-level localisation (log P saturated at 0.97; with `metric="logit"` no single 5x5/9x9 block moves the answer by more than about 0.5 of 22, no circle > square > background pattern); added `metric` option.*
- [x] **L5 3D scene.** A vision-encoder column and a projector bridge into the residual stream. *Done and browser-checked
  2026-12-21 (LLaVA 0.5B): vision column with staged block opening, per-head weights, Stack edits lit on vision blocks,
  tool results painted on the 3D picture (fly-to close-up, "show" patch boxes), vision_layers tint, vision coders anchored to
  their block, vision residual panel (27×27 patch-norm map per block + one patch's vector).*
- [ ] **L6 Real-model check.** *0.5B done 2026-12-20: identical to HF (docs/VERIFICATION_VLM.md); 7B pending.* A small real LLaVA (e.g. `llava-hf/llava-interleave-qwen-0.5b-hf`, about 1.8 GB), compared
  against plain Hugging Face outputs; then `llava-hf/llava-1.5-7b-hf` on a GPU pod. Results go in `docs/VERIFICATION_VLM.md`.
- [x] **L7 Gemma 4.** Same `model.language_model` layout, with per-layer embedding inputs, post-block norms and KV-shared
  layers. *`google/gemma-4-E2B-it` loads and runs in the web UI. It matched HF on CPU fp32 on 2026-12-21
  (docs/VERIFICATION_VLM.md), and the logit lens applies the final-logit softcap. Added since: the image grid and picture
  are drawn, the 3D scene groups the per-layer input, and a tiny random test model is in `tests/test_patch_vlm.py`.*

### InternVL and Qwen-VL

- [x] **InternVL.** `OpenGVLab/InternVL3-1B-hf` loads and runs in the web UI. Several tiles are listed, not drawn.
- [x] **Qwen-VL.** `Qwen/Qwen3-VL-2B-Instruct` loads and runs in the web UI, with its variable patch grid.
- [x] `<image>` in a prompt works for all four families; `set_image` shrinks big pictures (`max_side`, default 1024).
- [x] Vision SAEs and transcoders for variable-size pictures (Qwen-VL, Gemma 4): tested on tiny random models (`tests/test_patch_vlm.py`) and with small runs on real ones on 2026-12-22: an SAE on Qwen3-VL-2B; SAEs, a transcoder and a feature graph on Gemma 4 E2B. The Qwen-VL transcoder and graph were run on tiny models only.

Needs from the start: 2-D (patch grid) awareness in views and positions, high-resolution / many-token images, and Stack
edits that can target image tokens.

## Diffusion

Harder than VLMs: UNet or DiT blocks, timestep conditioning, a denoising trajectory, spatial latents.
Image diffusion comes first, starting with UNets in 1.2.0, and 2.0.0 puts the whole text-to-image path in one scene.
Text diffusion (`diffusion_gemma`) reuses the token view plus a step axis. It is planned for 2.1.

## Risks

- Many VLM layouts: each family needs its own paths and token rules.
- Vision encoders add memory and compute.
- Fewer independent references to verify against than TransformerLens gives for text.
- Showing patch grids and the residual stream together can clutter the 3D view.
