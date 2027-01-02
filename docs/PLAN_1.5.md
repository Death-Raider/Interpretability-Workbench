# Plan for 1.5.0: text to video (LTX 2.5)

A video transformer is a text-to-image transformer with one more axis: time. So it stays kind `"dit"`, a new family next to Qwen-Image and
MOSS-Image in `core/dit_models.py`, and everything that works on those must work here. Proven by a prototype: 256x256, 17 frames, 8 steps in
86 s, 2.5 GB of GPU memory.

## Words

- **Frame**: a picture of the finished video. **Latent frame**: one slice of the latent; LTX 2.5 packs 8 frames into one (the first stands alone), so
  17 frames = 3 latent frames. `grid = (F, h, w)`, tokens run latent frame by latent frame, row by row. One token = 32 x 32 pixels x 8 frames.
- Image models keep `grid = (h, w)`. Code that needs the count uses `prod(grid)`.
- **The prompt is not in the stream.** It enters every block through cross-attention (`attn2`). So the stream holds picture tokens only: position
  numbers start at the first picture token, `image` = `all`, `text` = a clear ValueError that says where the text enters.
- Audio runs along inside the model and is thrown away in this version (the file's video blocks were trained with it).

## Sites

The usual six on the video path: `attn_out` = `attn1` output, `mlp_out` = `ff` output, `attn_heads`, `mlp_neurons`, `resid_pre/post` = the video
stream. New: `cross_out` = `attn2` output, what the prompt adds (raw, before its gate). Only families with cross-attention have it.

## Backend

- `core/stream.py`: Q4_K; `mapped=True` keeps the bytes in the file (memory-mapped) instead of pinned RAM, chosen when the file is larger than half of
  the free RAM. Layers with a bias keep it.
- Family object `LTX`: files by shapes (Gemma 4 12B encoder with the two projections, LTX 2.5 video decoder), `video = True`, `steps = 8`,
  `guidance = 1` (distilled: no uncond call), `frames = 17`, fixed sigma list; other step counts pick evenly from the same curve.
- `sample(..., frames=17)`: frames = 1 + 8k, 9..49; size 256..512, a multiple of 32. Image families refuse `frames`.
- `Run.xs` / `x0s`: `(steps+1, C, F, h, w)`. `Run.frames`, `Run.fps = 24`.
- `decode(latent)` -> `(frames, 3, H, W)`. Decoding takes seconds, so results are cached, and the noisy latent at a step is shown by a quick
  preview: a linear map latent -> colour, fitted once on the finished video of the run. The step's prediction (`x0`) is decoded for real.
- `attention()` = `attn2`: picture tokens on the prompt's tokens. New `frame_attention(step, layers)` = `attn1`: how much each latent frame looks at each
  other one, `(layers, F, F)`, rows sum to 1.
- `maps(step)`: `(blocks, F, h, w)`, no prompt part.

Routes: `/api/dit/state` gets `video`, `frames`, `fps`, `latent_frames`; `/api/dit/frame` gets `t` (frame number); `/api/dit/maps` and `/words` get
`f` (latent frame); new `/api/dit/clip?which=x|plain` -> animated WebP of the finished video.

## Tools

| tool | what |
|---|---|
| `text_to_video` | prompt, size, frames, steps, seed. Strip of frames; with a Stack also the plain video and the difference per frame |
| `frame_maps` | which latent frame looks at which, per block |
| `dit_step_lens`, `word_maps`, `dit_block_scan` | the same tools; strips show frames, maps show latent frames |

`text_to_image` is hidden on a video model and `text_to_video` on an image model (a tool may ask for `video` True / False besides its kinds).

## Front end

The bar gets **frames** beside size and, after a run, a second slider **frame** with its own play button that loops the video in the front picture. Block
maps and word maps follow the frame (its latent frame). A **save** button downloads the clip. No image model shows any of this. Phone: same card.

## Done when

- Tiny random model: `sample` equals a plain loop; scale by 1 changes nothing; an edit on late steps leaves early ones identical; `text` is refused;
  nothing is left behind; image families: tests unchanged.
- Real files: 17 frames at 256 px show the prompt, under 3.8 GB of GPU memory, at least 4 GB of RAM stay free.
- Browser with mouse and keyboard, desktop and phone width.
