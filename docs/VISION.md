# Vision-language models (LLaVA)

The workbench can load LLaVA-style vision-language models: a vision encoder, a projector, and a decoder language model. The image becomes a block of ordinary token positions in the prompt, so most tools that work on text work on the picture too. This guide covers what is supported today (steps L0-L4 of [ROADMAP.md](../ROADMAP.md)).

Not done yet: the vision encoder and projector in the 3D scene (L5), the 7B model check (L6), Gemma 4 (L7), InternVL and Qwen-VL. Images that the processor splits into several tiles (anyres) or several images in one prompt are listed rather than drawn on a grid.

## Which models work

| Model | Status |
|-------|--------|
| `llava-hf/llava-interleave-qwen-0.5b-hf` (SigLIP + Qwen2 0.5B, about 1.8 GB) | Checked against plain Hugging Face: input ids, logits at every position, logit lens and greedy generation are identical ([VERIFICATION_VLM.md](VERIFICATION_VLM.md)). Runs on CPU. |
| `llava-hf/llava-1.5-7b-hf` | Same code path, **not yet verified**. Needs a GPU. |
| Other LLaVA-layout checkpoints | Should load if the config has a `vision_config` and the language model sits at `model.language_model`. Untested. |

A text-only model still works exactly as before. Vision tools and sites on a text-only model give an error that says so.

## Load a model

Same as any model: the `load_model` tool, `WB_MODEL`, or from Python:

```python
import interpretability_workbench as iwb

iwb.load("llava-hf/llava-interleave-qwen-0.5b-hf")
```

Loading a new model clears the Stack and the active image.

## Set an image

**Web app:** Model > **Set image**. Upload a file (or give a local path) and press Run. The result shows the picture as the model sees it (after the processor's resize and crop) with the patch grid drawn on. An empty `file` clears the image.

**Python:**

```python
iwb.set_image("circle_square.png")      # a path, a PIL image or bytes; set_image(None) clears it
```

The image is uploaded to the server the same way as the page's button, so the web app sees it too. One image is active at a time, and every tool that runs a prompt uses it.

## The `<image>` placeholder and `<img r,c>` labels

Put `<image>` in a prompt where the picture goes. The workbench expands it to the image's tokens: on the 0.5B model, one image is **729 tokens**, a 27x27 patch grid.

```python
prompt = "<image>\nWhat color is the circle?"
iwb.run("generate", prompt=prompt, chat=True)       # chat=True: wrap in the model's chat template
```

- Without `<image>` the prompt is text-only, even with an image set. Use that to compare with and without the picture.
- `<image>` with no image set is an error that tells you to run `set_image` first.
- In token lists and heatmaps, an image token is labelled `<img r,c>`: row and column of its patch, counted from `<img 0,0>` (top left) to `<img 26,26>`. If the tokens are not one plain grid (anyres, several images) they are labelled `<img i>` in order.
- With several `<image>` in a prompt, the image tools read the first one.

## Vision sites

Hooks can read and edit the vision encoder and the projector, not just the decoder.

| Site | What it is | Shape per patch |
|------|-----------|-----------------|
| `vis_resid_pre` | residual stream entering a vision block | encoder width |
| `vis_resid_post` | residual stream leaving a vision block | encoder width |
| `vis_attn_out` | the block's attention output | encoder width |
| `vis_mlp_out` | the block's MLP output | encoder width |
| `vis_mlp_neurons` | MLP hidden units (input of the down projection) | MLP width |
| `proj_out` | the projector's output: what the language model is fed | decoder width |

**Layer numbers.** For `vis_*` sites, `layer` counts **vision-encoder blocks** from 0, not decoder layers. Run `vision_layers` to see how many there are. `layers="all"` means every vision block. Negative numbers count from the end. For `proj_out` there is one projector, so `layer` is ignored (use `0`). Decoder sites (`resid_post`, `attn_out`, ...) keep their usual decoder numbering, so a Stack can mix both kinds.

Positions on a vision site are patch indices (`row * columns + column`, so patch `(2, 5)` on a 27-wide grid is 59). They are not positions in the prompt.

Two things to know about the encoder: the projector may read an earlier hidden state than the last one, in which case the later blocks run but their output is never used and edits there change nothing (`vision_layers` marks this). And the Stack's `positions` keywords `all`, `last`, `prompt`, `gen` refer to the prompt on decoder sites.

## The vision residual view (3D scene)

Switch **Residuals: on** in the top bar with an image set and each vision block gets two tiles at its boundary, next to the language model's own residual tiles. The **map** is the L2 norm of `vis_resid_post` at every patch (an R x C grid, e.g. 27 x 27, colour clipped at the 99th percentile; the chosen patch has a white frame). The **vector** below it is that one patch's residual at the block, drawn in the same 64-wide grid style as the language-model tiles, with a label `V3 resid · |x| ...` (the vector's norm). The embeddings (`vis_resid_pre` of block 0, tile `emb`) and the projector output (`proj`) get the same pair. A caption above the column states the grid, the patch (r,c) and how it was chosen. By default that is the patch with the largest final-block norm among the non-outliers (norm up to 4x the median), since a few outlier patches dominate the colour scale; **click a cell of any map** to pick another patch, or press a result table's "show" box (event `wb:showpatch`). The view follows the image, the model and the Stack (edits on vision sites show up in the maps). Towers without a square patch grid (and Qwen-VL / InternVL style tiled towers, for now) show a 1 x N strip or report that the view is unavailable. The data comes from `GET /api/model/vis_resid?patch=r,c`, which runs only the vision tower and projector once on the active image.

## The Vision tools

All of these need a vision-language model, an image, and a prompt containing `<image>`. They are in the **Vision** group, run as jobs with a progress bar, and respect the Stack unless you turn `use_stack` off.

**`vision_layers`**: size of the residual stream and how much each vision block rewrites it, and which block the projector reads.
```python
iwb.run("vision_layers", prompt="<image>\nWhat is in this picture?")
```

**`image_lens`**: the logit lens applied to the image tokens. Which word does the language model "read" in each patch? `site="proj_out"` is straight out of the projector; `site="resid_post"` with a `layer` is after that decoder layer. Set `target` to colour each patch by P(that word) instead.
```python
iwb.run("image_lens", prompt="<image>\nWhat color is the circle?", site="resid_post", layer=16, target=" red")
```

**`image_attention`**: how much one text token (default: the last token of the prompt) attends to each patch at one decoder layer, drawn over the picture, plus a per-head chart of how much attention lands on the image. `heads` takes `mean` or a list such as `3,7`; `query_text` picks the token by its text.
```python
iwb.run("image_attention", prompt="<image>\nWhat color is the circle?", chat=True, layer=18)
```
Most attention often goes to the first token (a sink), so small percentages on patches are normal. Look at where the brightest patches are.

**`patch_activations`**: per-patch size (or one `unit`) of any site, drawn over the picture. Decoder sites are read at the image tokens; `vis_*` sites on the encoder's patches. The norm scale is clipped at the 99th percentile so a few outlier patches do not hide the rest.
```python
iwb.run("patch_activations", prompt="<image>\nDescribe it.", site="vis_mlp_out", layer=10)
```

**`occlusion_scan`**: ablates the patches block by block at the projector output and measures how much a target token's log-probability drops. Red = the block mattered. `block` is the side of each square block in patches (default 3), `mode` is `zero` or `mean`, `metric` is `logprob` (default) or `logit` (the raw logit; it does not saturate when the model is already near-certain), and `target` is a token string (mind the leading space, e.g. `" Red"`); blank uses the model's own top-1 next token. It needs one plain patch grid.
```python
iwb.run("occlusion_scan", prompt="<image>\nWhat color is the circle?", chat=True, block=3)
```

Each result has a table (`r.df()`), plotly figures (`r.figures()`) and raw numbers (`r.data`), as for any tool. For a quick numpy read of any site, `iwb.read(prompt, layer, site)` works with vision sites too.

## Stack edits on images

Every Stack kind (`zero`, `scale`, `add`, `patch`, `ablate_dir`, ...) takes the vision sites, with `layers` counted as above.

The `positions` field also accepts two keywords:

- `image`: all the image-token positions in the prompt.
- `text`: every other position, including generated tokens.

They are resolved against the prompt when the run starts, so they need a prompt with image tokens. On a `vis_*` or `proj_out` site, `image` means every patch and `text` means nothing.

```python
# Stop the decoder from carrying image information in the middle layers
iwb.stack.push("scale", layers="10-14", site="resid_post", positions="image", factor=0)

# Silence the whole vision encoder's attention
iwb.stack.push("zero", layers="all", site="vis_attn_out")

# Blank one patch at the projector output
iwb.stack.push("zero", layers=0, site="proj_out", positions=[59])
```

In the web app this is **Stack > Add intervention**: choose the kind, the site, and type `image` in positions. Stack items can be toggled, saved and removed like any other. Use `with iwb.stack.scoped():` in Python to remove edits automatically.

## Worked example: which patches answer "What color is the circle?"

Make a test image, a red circle and a blue square on white:

```python
from PIL import Image, ImageDraw
img = Image.new("RGB", (384, 384), "white")
d = ImageDraw.Draw(img)
d.ellipse((50, 100, 170, 220), fill="red")
d.rectangle((220, 150, 340, 270), fill="blue")
img.save("circle_square.png")

import interpretability_workbench as iwb
iwb.load("llava-hf/llava-interleave-qwen-0.5b-hf")
iwb.set_image("circle_square.png")
prompt = "<image>\nWhat color is the circle?"
iwb.run("generate", prompt=prompt, chat=True)          # the model answers "Red" (or similar)
```

**1. Where does the last token look?** `image_attention` from the last token, decoder layers 16-20:

```python
for L in (16, 18, 20):
    iwb.run("image_attention", prompt=prompt, chat=True, layer=L)
```

On the 0.5B model, in these layers the last token attends to the circle's patches about **40 times** more than to the square's or the background's. So in these layers the answer is being read from the circle.

**2. Is that attention necessary?** `occlusion_scan` is the check from the other direction: ablating a block of image tokens should hurt the answer most where the model was looking. On this model and image it **does not show that**. Measured (target `Red`, `chat=False`, delta = clean minus ablated, mean over the circle / square / background region; positive = the block mattered):

| question, target | metric | mode | block | circle | square | background |
|---|---|---|---|---|---|---|
| circle, `Red` | log P | zero | 5 | about 0 | about 0 | about 0 |
| circle, `Red` | logit | zero | 5 | -0.20 | -0.26 | -0.27 |
| circle, `Red` | logit | mean | 5 | -0.05 | +0.01 | -0.01 |
| circle, `Red` | logit | zero | 9 | -0.12 | -0.24 | -0.43 |
| square, `Blue` | log P | zero | 9 | +0.10 | +0.10 | +0.08 |
| square, `Blue` | logit | zero | 9 | +0.31 | +0.42 | -0.03 |
| square, `Blue` | logit | mean | 9 | +0.08 | +0.12 | -0.14 |
| square, `Blue` | logit | zero | 5 | -0.04 | -0.06 | -0.06 |

Two things come out of it. First, log P is saturated (P("Red") = 0.97, so log P can barely move), which is why the `metric="logit"` option exists. Second, even on the logit (about 22) no single block moves the answer by more than about 0.5, and there is no circle > square > background pattern. Zeroing 5x5 blocks of the 729 image tokens does not change the answer, so the colour is carried redundantly (several blocks, and possibly through other image tokens), and a block-by-block scan is too weak to localise it in this model. Treat the scan as a tool that works mechanically (it runs, and the numbers are exact) but gave no localisation here; the attention result in step 1 is the evidence for where the model looks. A scan that ablates several blocks at once (or a larger block) is the next thing to try.

**3. What if the encoder cannot mix patches?** Zero the attention output of every vision block:

```python
iwb.stack.push("zero", layers="all", site="vis_attn_out")
iwb.run("generate", prompt=prompt, chat=True)
```

The model no longer describes the shapes and says something like "a wall". Without attention in the encoder, patches can no longer exchange information with each other, and the language model loses the picture. `iwb.stack.clear()` removes the edit.

**4. A caveat on the lens.** `image_lens` with `target=" red"` is weak here. Even after the middle layers, the patches over the circle do not read clearly as "red" at the unembedding, and the lens is a noisy read on a model this small. Use `image_attention` for this model (`occlusion_scan` gave no localisation here, see step 2), and treat the lens as a hint.

## Limits

- One image per prompt is the supported case. Anyres tiling and several images are listed in the tables, not drawn on a patch grid.
- Heatmaps are in the Vision tool results; there is no dedicated image panel in the 3D scene yet.
- Only the 0.5B model is verified against Hugging Face. Treat numbers from other checkpoints as unchecked until they appear in [VERIFICATION_VLM.md](VERIFICATION_VLM.md).
