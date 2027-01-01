# Text to image

Run a text-to-image transformer, look at every step, and edit it while it paints. The first supported model is **Qwen-Image 2.1**: 32 blocks, 7 billion weights, and it runs on a 4 GB graphics card.

## Load one

It needs the extra: `pip install "interpretability-workbench[diffusion]"`.

Three files are needed. Put them in folders beside each other, or name their folder in the environment variable `WB_MODEL_DIRS`:

| File | Formats |
|---|---|
| The model | `.gguf` (Q4_0, Q4_1, Q6_K, Q8_0, BF16, F16, F32) or `.safetensors` (BF16, F16, F32) |
| The text encoder, Qwen3-VL 8B | `.safetensors`, also int8 |
| The Qwen-Image 2.1 VAE | `.safetensors` |

Open the model in the Model files panel, then press **Run this model**. Or: **Load model** with the path and `run` on. The text encoder and the VAE are found by what is inside them, not by name. If one is missing, the message says which.

The tokenizer (`Qwen/Qwen3-VL-2B-Instruct`, a few MB) is downloaded once.

## How it fits

- The weights stay compressed in RAM. As many blocks as fit are kept on the graphics card, and each matrix is unpacked there only while it is used.
- The text encoder is read one layer at a time and then freed. Its result is saved, so a prompt is read only once.
- The VAE goes to the graphics card last, for the picture alone.

On a laptop RTX 2050 (4 GB) with the Q4_0 file:

| | 256 px | 512 px |
|---|---|---|
| A new prompt | 14–19 s | the same |
| One step (two calls, guidance above 1) | 4.2 s | 7.2 s |
| Finished picture | 2–4 s | 3 s |
| Peak GPU memory | 2.8 GB | 3.0 GB |

So 12 steps at 256 px take a little under a minute. Loading takes 10–15 s, and about 8 GB of RAM is used.

## The view

- **Front**: the words of the prompt and the picture at this step. **Back**: what the model is heading for, its guess at the finished picture.
- **Each block** shows a map of what it adds to the picture at this step. Bright = a large change.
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

- With an empty Stack the result equals `diffusers` at the same seed and settings. This is tested on a tiny model.
- Use 8 steps or more. With guidance 4 and very few steps the picture is washed out.
- At guidance above 1, every step calls the model twice: with the prompt and with the negative prompt. Edits apply to both. The maps show the call with the prompt.
- Words get a tiny share of the attention. Most goes to the template around the prompt, such as `<|im_start|>`. This is normal, so each word map has its own colour scale.
- A word map shows where the picture looks, not what caused it. To test a cause, switch something off.

## Not yet

- Training an SAE, a VAE or a transcoder on these blocks, and patching between two runs.
- Logit lens, residual matrix and token tools: an image transformer has no output words.
- Editing an existing picture, and sizes above 512 px.
