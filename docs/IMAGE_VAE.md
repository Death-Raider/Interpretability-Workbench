# Image VAEs

An image VAE is the part of an image model that squeezes a picture into a small grid of numbers (the **latent**) and turns such a grid back into a picture. Image models do their work on the latent, not on pixels. Here you can run one, look inside it, change the latent and see what the picture does.

This is not the small VAE that you train on a layer of a model. That one is in [VAE.md](VAE.md).

## Load one

It needs the extra: `pip install "interpretability-workbench[diffusion]"`.

| What you have | How |
|---|---|
| One `.safetensors` file | Open it from the Model files panel, then press **Run this VAE**. Or: **Load model** with the path and `run` on |
| A `diffusers` folder or repo | **Load model** with its name. The VAE may be at the top or in `vae/` of a pipeline without a UNet |

Supported: `AutoencoderKL`, Flux2 (`AutoencoderKLFlux2`, also with the small decoder) and Qwen-Image 2.1 (`AutoencoderKLQwenImage21`, one picture, no video). Every weight in the file must find its place, otherwise loading stops and says which one did not.

Without `run`, a file opens for viewing only, as before.

## The view

From left to right: the picture, the encoder (plates get smaller and thicker), the latent as one tile per channel, the decoder (plates grow again), and the new picture. Click a plate for its weights, maps and edits. Click a latent tile to change that channel.

## Tools

| Tool | What it answers |
|---|---|
| Encode picture | How well does the VAE rebuild this picture? What does the latent look like? |
| Edit latent | What happens when channels are scaled, set or given noise, or when a region is blanked? |
| Blend latents | What lies between two pictures, in the latent and in plain pixels? |
| Latent channels | Which channels does this picture need? |
| Image VAE scan | Which block matters most for this picture? |

The Stack works too: scale, zero or push a block's output, edit or mask its weights, or switch a part off. An edit in the encoder changes the latent; an edit in the decoder changes only the picture.

**PSNR** is the measure of error, in dB. Higher is better; about 30 dB looks the same at a glance.

## Size, memory and quality

One photo on a laptop RTX 2050 (4 GB). The centre square of the picture is used.

| VAE | Latent at 256 px | PSNR 256 / 512 px | Peak GPU memory 256 / 512 px |
|---|---|---|---|
| Flux2 | 32 channels, 32×32 | 29.7 / 29.1 dB | 0.6 / 1.4 GB |
| Flux2, small decoder | 32 channels, 32×32 | 29.7 / 29.1 dB | 0.5 / 1.1 GB |
| Qwen-Image 2.1 | 64 channels, 16×16 | 28.7 / 27.9 dB | 1.1 / 2.5 GB |

If memory runs out, lower the size or load the model on the CPU.

## Good to know

- The latent shown is the mean. Turn on `sample` to draw one random sample around it, as in training.
- "Plain" means no Stack and no latent edits. "Edited" has both.
- Latent channels and Image VAE scan use the Stack but ignore latent edits.
- In the Qwen-Image VAE, switching a block off leaves the shortcut around the whole group running.

## Not yet

Video VAEs, audio VAEs, and training an SAE or a VAE on the blocks of an image VAE.
