# The whole path in one scene (2.0.0)

Prompt → **text encoder** → UNet or transformer over the steps → **VAE decoder** → picture. All of it is drawn in one scene, and one Stack edits all of it.

Works with text-guided UNets (Stable Diffusion 1.x and its small versions), Qwen-Image 2.1 and MOSS-Image. For the two transformers, see [TEXT_TO_IMAGE.md](TEXT_TO_IMAGE.md).

## Load a text-guided UNet

```python
import interpretability_workbench as iwb
iwb.use_local()
iwb.run("load_model", source="segmind/tiny-sd")          # about 1 GB, downloaded once
iwb.run("text_to_image", prompt="a red apple on a wooden table", seed=0)
```

It needs the extra: `pip install "interpretability-workbench[diffusion]"`. In the UI: **Load model**, type the name, then **Generate**.

On a laptop RTX 2050 (4 GB), `segmind/tiny-sd` loads in 8 s. A 512 px picture with 20 steps takes 6 s and 1.4 GB of GPU memory.

## The view

- The UNet is drawn as a U. Click a unit to open it: resnet, attention over the picture (`attn1`), attention to the prompt (`attn2`), and MLP.
- **Hover a word** to see where the picture looks at it, on the picture and on every unit that reads the prompt. Click it to keep it.
- **Guidance** says how strongly the prompt steers. At 1 the model runs once per step, above 1 twice: with the prompt and with the negative prompt.

## The two parts beside the model

Two boxes, **Text encoder** and **VAE decoder**. Click one to unfold it into a row of 3D plates, one per layer, joined in running order (a snake of rows when there are many). The text encoder is drawn like a language model: an attention plate, an MLP plate and the residual stream at one word. Click its heading or press Esc to fold it again.

| Part | A plate shows | Names |
|---|---|---|
| Text encoder | one bar per token of the prompt: how much this layer adds to it. The kept word is marked in every layer | T0, T1, … |
| VAE decoder | the map of this unit for the finished picture | VAE 0, VAE 1, … |

The bars share one scale. A bar that fills its plate can be longer than shown: the first token is often hundreds of times larger than the words. Hover it for the number.

Click a plate for its facts, its weights, and its edits.

## Edit a part

`stack_add` and `stack_bypass` have a field `part`: `model` (the default), `text` or `vae`. Layer numbers count inside the part.

```python
iwb.run("stack_bypass", part="text", layers="11", skip="block")             # skip the last text layer
iwb.run("stack_add", part="vae", kind="scale", layers="3", site="block_out", factor=1.5)       # a stronger unit in the VAE
iwb.run("text_to_image", prompt="a red apple on a wooden table", seed=0)    # with and without the edits
```

| | Text encoder | VAE decoder |
|---|---|---|
| Kinds | add a direction, scale, zero, set numbers, skip | the same |
| Places | `resid_post`, `attn_out`, `mlp_out` | `block_out` |
| Positions | `all`, or token numbers of the prompt | `all`, or row × width + column |

- Both parts run once, so `steps` does not apply to them.
- Text edits by position leave the negative prompt alone. With `all`, they apply to both prompts.
- If only the VAE is edited, the picture is not painted again: the same latent is decoded twice.

## LoRAs for image models

**Import a LoRA** (`lora_import`) reads image LoRAs for UNets in the `diffusers` and kohya formats, for the UNet and the text encoder. Then **Apply LoRA** (`lora_apply`) switches it on, and every picture is made with and without it. Formats are tested with generated files.

## Good to know

- With an empty Stack, the picture equals the `diffusers` pipeline at the same seed on a tiny model. See [VERIFICATION_DIFFUSION.md](VERIFICATION_DIFFUSION.md).
- In half precision, a seed gives a different picture on the CPU than on the GPU, because the starting noise is drawn in another way. `diffusers` does the same. Compare runs made on the same device.

## Not yet

- Unfolding the parts of video models.
- Patching on image models; see the [roadmap](../ROADMAP.md). SAEs and steering work since 2.0.1: [IMAGE_TOOLS.md](IMAGE_TOOLS.md).
