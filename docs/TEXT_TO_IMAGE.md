# Text to image

Run a text-to-image transformer, look at every step, and edit it while it paints. Two models are supported, and both run on a 4 GB graphics card:

| Model | Blocks | Weights | Default |
|---|---|---|---|
| **Qwen-Image 2.1** | 32 | 7 billion | 12 steps, guidance 4 |
| **MOSS-Image** | 42 | 5 billion | 50 steps, guidance 3; 20 steps already look good |

## Load one

It needs the extra: `pip install "interpretability-workbench[diffusion]"`.

Three files are needed. Put them in folders beside each other, or name their folder in the environment variable `WB_MODEL_DIRS`:

| File | Formats |
|---|---|
| The model | `.gguf` (Q4_0, Q4_1, Q6_K, Q8_0, BF16, F16, F32) or `.safetensors` (int8, int8 rotated, BF16, F16, F32) |
| The text encoder: Qwen3-VL 8B for Qwen-Image, Qwen3.5 9B for MOSS-Image | `.safetensors`, also int8 |
| The VAE: Qwen-Image 2.1, or Flux2 (either decoder) for MOSS-Image | `.safetensors` |

Open the model in the Model files panel, then press **Run this model**. Or: **Load model** with the path and `run` on. The text encoder and the VAE are found by what is inside them, not by name. If one is missing, the message says which.

The tokenizer (`Qwen/Qwen3-VL-2B-Instruct` or `Qwen/Qwen3.5-9B`, a few MB) is downloaded once, with the first prompt.

## How it fits

- The weights stay compressed in RAM. As many blocks as fit are kept on the graphics card, and each matrix is unpacked there only while it is used.
- The text encoder is read one layer at a time and then freed. Its result is saved, so a prompt is read only once.
- The VAE goes to the graphics card last, for the picture alone.

On a laptop RTX 2050 (4 GB). A step is two calls, because guidance is above 1:

| | Qwen-Image Q4_0, 256 / 512 px | MOSS-Image int8, 256 / 512 px |
|---|---|---|
| A new prompt | 14–19 s | 16 s |
| One step | 4.2 / 7.2 s | 2.8 / 5.8 s |
| Finished picture | 2–4 s | 3–4 s |
| Peak GPU memory | 2.8 / 3.0 GB | 2.6 / 2.8 GB |

So 12 steps of Qwen-Image or 20 of MOSS-Image at 256 px take about a minute. Loading takes 10–15 s. Qwen-Image Q4_0 uses about 8 GB of RAM, and the BF16 file of MOSS-Image more.

## The view

- **Front**: the words of the prompt and the picture at this step. **Back**: what the model is heading for, its guess at the finished picture.
- **Each block** shows a map of what it adds to the picture at this step. Bright = a large change.
- **Residuals** (top bar): after every block, the residual stream at one square of the picture (the middle one until you click another) or at a picked word, at the slider's step, as a row of tiles above the blocks and their golden maps (hover one for its numbers). Not for video models yet.
- **Bar at the bottom**: prompt, size, steps, guidance, seed, and a slider through the steps.
- **Hover a word** to see where the picture looks at it. Click it to keep it.
- **Click a square of the picture** for its position number. It goes into the positions field you used last, or is copied.
- With edits in the Stack, the same picture is also made without them. Switch between **with edits**, **plain** and **difference**.

## Tools

| Tool | What it answers |
|---|---|
| Text to image | What does the model paint, with and without the Stack? |
| Step lens | What was it heading for at each step? |
| Word maps | Where does the picture look at each word, and in which block most? |
| Block scan | Which block matters, early, in the middle or late? |

The Stack works as on a text model: add or remove a direction, scale or zero neurons and heads, edit or mask weights, skip a block. Edits can be limited to some **steps**, and to **positions**: `text` (the prompt), `image` (the picture) or numbers.

## Good to know

- With an empty Stack, Qwen-Image equals `diffusers` at the same seed and settings, tested on a tiny model. For MOSS-Image, one call of the transformer equals the official code, tested with real weights in two blocks.
- In MOSS-Image the prompt's tokens change while the picture forms: the blocks let them look at the picture. In Qwen-Image they do not.
- In MOSS-Image the call with the negative prompt skips block 22, as in the official code.
- Use 8 steps or more. With guidance 4 and very few steps the picture is washed out.
- At guidance above 1, every step calls the model twice: with the prompt and with the negative prompt. Edits apply to both. The maps show the call with the prompt.
- Words get a tiny share of the attention. Most goes to the template around the prompt, such as `<|im_start|>`. This is normal, so each word map has its own colour scale.
- A word map shows where the picture looks, not what caused it. To test a cause, switch something off.

## Not yet

- Training a VAE or a transcoder on these blocks, and patching between two runs. SAEs and steering work since 2.0.1: [IMAGE_TOOLS.md](IMAGE_TOOLS.md).
- Logit lens and token tools: an image transformer has no output words.
- Editing an existing picture, and sizes above 512 px.
