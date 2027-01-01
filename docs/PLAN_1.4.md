# Plan for 1.4.0: a text-to-image transformer (Qwen-Image 2.1)

Scope: load Qwen-Image 2.1 from single model files, make small pictures from a prompt on a 4 GB GPU plus RAM, look at any block at any step, edit any
block at any step, and see what the edit did to the picture. Not in 1.4.0: picture inputs (editing), LoRAs, SAEs / VAEs on these activations,
other image transformers, `/classic` forms.

Rule zero from `DEFINITION_OF_DONE.md` holds: every other kind of model looks, behaves and computes exactly as before.

## Words

- **Kind** `"dit"`. A *layer* is one transformer block (32). Blocks are all alike, so this kind follows the text-model path: it has no units
  (`has_units` is False).
- **Tokens** of one model call: `[prompt tokens | picture tokens]`. Picture tokens are a grid, row by row, `grid = (h, w)`, one per 16 x 16 pixels.
  The system part of the template is cut off before the model, as in the original pipeline.
- **Step** = index into the sampling loop, 0 = noisiest. **Guidance**: each step makes two calls, `cond` (the prompt) and `uncond` (the negative prompt).

## Sites

| site | what | where |
|---|---|---|
| `resid_pre`, `resid_post` | the stream before / after the block | block input / output |
| `attn_out`, `mlp_out` | raw output of attention / MLP, **before** the block's time-dependent gate | `attn`, `img_mlp` output |
| `attn_heads` | 32 heads before the output projection | `attn.to_out[0]` input |
| `mlp_neurons` | 12288 gated neurons | `img_mlp.out` input |

Positions: `all`, `text` (prompt tokens), `image` (picture tokens), or a list. Numbers in a list count through the joined sequence of the `cond` call;
in the `uncond` call numbers that mean a picture token point to the same picture token, and numbers that mean a prompt token are skipped.
`last`, `prompt`, `gen`: a clear ValueError. Stack edits apply to both calls.

## Backend contract

`core/stream.py`: weights that stay compressed.
- `StreamLinear(nn.Module)`: has `in_features`, `out_features`, `bias=None`, keeps the stored bytes (pinned RAM, or the GPU) and unpacks them on the
  device for every call. `.weight` (property) gives the unpacked matrix. Formats: GGUF Q4_0, Q4_1, Q8_0, Q6_K, BF16, F16, F32; others: a clear error.
- `place(modules, budget_bytes)`: keep as many blocks as fit on the GPU (still compressed), the rest in RAM. It leaves room for a 512 px run.
- Weight views work. `weight_edit` / `weight_mask` / `bypass` work the same as on a text model, and leave nothing behind when the run ends.

`core/dit.py`
- `find_parts(path)`: given the image model file, finds the text encoder (Qwen3-VL 8B: width 4096, 36 layers) and the VAE (64 latent channels) in its
  sibling folders and in `WB_MODEL_DIRS`, by shapes, never by file name alone. Returns paths or what is missing, in plain words.
- `encode(prompts)`: reads the encoder one layer at a time, unpacks on the GPU, frees it. Results are cached in memory and in `WB_DATA/text_cache`
  (key = encoder file, size, time, template, prompt), so a prompt is encoded once.
- `sample(prompt, negative, size, steps, guidance, seed, use_stack, extra, progress, keep)` -> `Run` with `xs` (steps + 1 latents), `x0s` (the clean
  latent predicted at every step), `tokens` (prompt tokens as text), `grid`. Progress and cancel like `core/diffusion.py`. size: 256-512, a multiple of 32.
- `decode(latent)` -> picture in [-1, 1]. The VAE is loaded on demand and moved off the GPU afterwards.
- `features(step, pairs, which="cond")`, `attention(step, layers, tokens)`.
- With an empty Stack the result equals `diffusers`' `QwenImage21Pipeline` at the same seed and settings (checked on a tiny random model).

`core/session.py`
- `load(path, run=True)` on a Qwen-Image 2.1 file -> kind `"dit"`; on a VAE file as before. Anything else: what is supported, in one sentence.
- `info()`: the usual keys, `"kind": "dit"`, `d_model` 4096, `n_heads` 32, `vocab` None, `text_encoder` and `vae` (file names), `blocks_on_gpu`.

Routes (`server.py`), shaped like `/api/diffusion/*`:
- `GET /api/dit/state` -> `{"run": null}` or `{"run": {prompt, negative, size, steps, guidance, seed, grid, tokens: [str], timesteps, edits, seconds}, "version"}`
- `GET /api/dit/frame?step=&which=x|x0|plain` -> PNG. step -1 = the finished picture. `plain` = the finished picture without the Stack, 404 if not made.
- `GET /api/dit/maps?step=` -> `{step, blocks: [{index, h, w, lo, hi, data}], text: [[rms per prompt token] per block]}`: RMS of what each block
  **adds** to the stream (resid_post - resid_pre), per picture token, 8-bit as in `/api/diffusion/maps`.
- `GET /api/dit/words?step=&layers=a-b` -> `{tokens, h, w, maps: [{token, lo, hi, data}]}`: how much each picture token looks at each prompt token,
  mean over heads and the chosen blocks.
- `GET /api/modelfile/can_run` -> `{"kind": "image_vae" | "dit" | null, "missing": [str], "parts": {text_encoder, vae}}` for the open file.

## Tools (group "Text to image", kinds=("dit",))

| tool | what |
|---|---|
| `text_to_image` | prompt, negative, size, steps, guidance, seed. With a Stack: also the plain picture and the difference |
| `dit_step_lens` | the picture the model is heading for at chosen steps |
| `word_maps` | where the picture looks at each word, over chosen blocks and steps |
| `dit_block_scan` | switch each block (or its attention / MLP) off in parts of the run: how much does the picture change |

Stack tools (add, weight edit, weight mask, bypass, save, load), load_model and model_info also work.

## Front end (`/`)

- Top bar: the button that says "Run this VAE" says "Run this model" on a Qwen-Image file. If a part is missing it says which one.
- Scene: the blocks in a straight line, as for a text model. In front: the prompt tokens as a column and the noisy picture. Behind: the predicted
  picture. Plate of a block = the map of what it adds to the picture at this step.
- A bar at the bottom: prompt, negative prompt, size, steps, guidance, seed, Generate, and a step slider with play. Time estimate before a run.
- Hover a word: its map on the picture. Click a word: keep it. Click a picture token: its position number is filled into the focused positions field.
- Everything that stands still today stays where it is.

## Done when

- Tiny random model: equal to the `diffusers` pipeline; scale by 1 changes nothing; an edit on steps 6-11 leaves steps 0-5 identical; no trace after a run.
- Real files: 256 px, 12 steps makes the right picture on a 4 GB GPU, peak under 3.8 GB, no more than 40 s after the prompt is encoded.
- Text, vision, UNet and VAE models: tests unchanged.
