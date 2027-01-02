# 2.0.0: the whole text-to-image path in one scene

Prompt → **text encoder** → UNet or transformer over the steps → **VAE decoder** → picture: one scene, one Stack.
Covers text UNets (`SESSION._pipe`), Qwen-Image 2.1 and MOSS-Image. Video models: the boxes say "view and edits: not yet".
Not here: text diffusion (2.1), lessons and `/classic` forms (2.0.1).

## Words

A **part** is `""` (the UNet / transformer, as today), `"text"` or `"vae"`. Layer numbers count inside a part.
`vae` is the decoder only, its units in running order (the units of `image_vae.build_units`, decoder side, renumbered from 0).

## Backend

`Intervention.part: str = ""`. Old saved Stacks load unchanged. `describe()`, save / load and the Stack keys include it. Items with a part
are never registered on the main model, and items without one never on the others.

| | text | vae |
|---|---|---|
| sites | `resid_post`, `attn_out`, `mlp_out` | `block_out` |
| positions | `all`, or token numbers of the prompt (skipped for the negative prompt) | `all`, or row * W + col |
| kinds | add, scale, zero, set_dims, bypass (`layer`, `attn`, `mlp`) | add, scale, zero, set_dims, bypass (only if the shape stays the same) |

- `steps` with a part: a clear ValueError (both run once). Any other kind, a wrong layer, site or width: a clear ValueError when it is added.
- New `core/parts.py`: layer lists, structure, `hooks(part)` context manager, captures. Reuse `HookManager._apply`; do not write the edit maths again.
- The transformers' text encoders are read one layer at a time (`dit_models._read_encoder`): the edits attach to each layer after it is read.
- Text caches (memory and `text_cache` on disk): the key includes the enabled text edits. Edited results stay in memory, never on disk.
- Editing only the VAE does not need new denoising: the plain and the edited picture come from the same latents if nothing else is in the Stack.
- `use_stack=False` means plain in all parts. With an empty Stack every picture stays bit-identical to before.
- Memory: both parts stay on the CPU between calls, as now.

Routes (404 with a plain sentence when the model has no parts):
- `GET /api/parts` → `{"text": P, "vae": P}`, `P = {name, class, n, width, sites, layers: [{index, label, width, h, w, type, modules: [{name, shape, params}]}], note}`.
  `h`, `w`: vae only, for the last picture size. Cheap: shapes only, nothing is loaded on the GPU.
- `GET /api/parts/text?which=x|plain` → `{tokens: [str], layers: [[float per token]], lo, hi}`: RMS of what each layer adds. Captured while encoding;
  a prompt taken from the disk cache has none yet: `{tokens, layers: null, note}`.
- `GET /api/parts/vae?which=x|plain` → `{units: [{index, h, w, lo, hi, data}]}`: RMS over channels of each unit's output for the finished picture,
  at most 64 × 64, 8-bit base64 as in `/api/diffusion/maps`. Made on request by decoding once, then cached.
- `GET /api/parts/weight?part=&layer=&name=` → the same JSON as `/api/model/tensor` for the whole matrix.

Tools: `stack_add` and `stack_bypass` get `part` (select: model, text, vae; default model). Help text says what it means. No new tools.

## Front end (`/`)

New `static/ui/js/parts.js`, used by both `unet.js` and `scene.js` / `dit.js`.
- Two closed boxes: **Text encoder · 12 layers** before the model, **VAE decoder · 15 units** between the model and the picture. Everything else stays exactly where it is.
- A click unfolds a box in place into a row of plates, one per layer; a click on the heading or Esc folds it. One is open at a time. The camera moves only then.
- Text plates show one bar per prompt token (how much the layer adds to it); hovering a bar names the word, and the kept word is marked in all of them.
  VAE plates show the unit's map for the finished picture.
- A plate opens the inspector: facts, modules with weight views, actions `stack_add` and `stack_bypass` filled in with part and layer. Object ids: `part:text`, `part:text:5`, `part:vae:3`.
- A plate with an active edit is coloured like an edited layer. In the Stack panel its place reads `T5` or `VAE 3`.
- Legend entries for both. Phone width works. No part of the UI moves when a box opens, apart from the camera.

## Done when

- Tiny models (UNet pipeline, Qwen-like, MOSS-like): empty Stack bit-identical; scale by 1 identical; an edit in each part changes the picture; removing it gives the exact original back;
  encoder layer `bypass` equals a hand-made pass without that layer; VAE `scale` equals a hand-made hook.
- Real `segmind/tiny-sd`: 512 px under 10 s on a 4 GB GPU with an edit in all three parts.
- Text, vision, UNet, VAE and video tests unchanged. Chrome pass on desktop and at 390 px.
