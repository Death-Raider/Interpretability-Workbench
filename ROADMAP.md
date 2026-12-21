# Roadmap

Version 0.1.0 handles text causal language models (decoder-only, Hugging Face). This file is the plan from here.

| Line | Focus | Status |
|------|-------|--------|
| 1.x | Stabilise and deepen the text-only experience | ongoing |
| 2.x | Vision-language models: LLaVA-style, then InternVL, then Qwen-VL | **started: LLaVA** |
| 3.x | Diffusion models, after the spatial and step-by-step views from 2.x exist | later |

## 1.x: text models

- [ ] Harden the core tools and Stack edits: edge cases, clearer errors, coverage of common workflows.
- [ ] Better MoE support and views (routers, experts and expert-level edits are partly there). Run Qwen3-30B-A3B properly (needs an 80 GB GPU).
- [ ] Test more model families: Llama, Mistral, Gemma, SmolLM. The HiPO circuit study (Qwen → Llama → Mistral) doubles as this test.
- [ ] More lessons, guides and examples.
- [ ] Speed and memory for larger models and long prompts.
- [ ] Extend `docs/VERIFICATION.md` to more models, prompts and tools.
- [ ] Packaging polish: error messages, install experience, issue templates.

## 2.x: vision-language models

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
  their block, vision residual panel (27×27 patch-norm map per block + one patch's vector). Grids for InternVL / Qwen-VL /
  Gemma are listed, not drawn.*
- [ ] **L6 Real-model check.** *0.5B done 2026-12-20: identical to HF (docs/VERIFICATION_VLM.md); 7B pending.* A small real LLaVA (e.g. `llava-hf/llava-interleave-qwen-0.5b-hf`, about 1.8 GB), compared
  against plain Hugging Face outputs; then `llava-hf/llava-1.5-7b-hf` on a GPU pod. Results go in `docs/VERIFICATION_VLM.md`.
- [ ] **L7 Gemma 4.** Same `model.language_model` layout. Extra care for per-layer embedding inputs, post-block norms and
  KV-shared layers. *2026-12-21: gemma-4-E2B-it loads and matches HF exactly (diff 0, CPU fp32); logit lens applies the
  final-logit softcap. Open: image grid not drawn (tokens listed), no tiny test builder, not checked in the browser.*

Needs from the start: 2-D (patch grid) awareness in views and positions, high-resolution / many-token images, and Stack
edits that can target image tokens.

## 3.x: diffusion

Harder than VLMs: UNet or DiT blocks, timestep conditioning, a denoising trajectory, spatial latents.
Text diffusion (`diffusion_gemma`) reuses the token view plus a step axis, so it comes first. Image diffusion follows
once the spatial views from 2.x are mature. Not in the same major version as VLM support.

## Risks

- Many VLM layouts: each family needs its own paths and token rules.
- Vision encoders add memory and compute.
- Fewer independent references to verify against than TransformerLens gives for text.
- Showing patch grids and the residual stream together can clutter the 3D view.
