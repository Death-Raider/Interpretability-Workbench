# VAE on activations

A variational autoencoder (VAE) squeezes the vectors of one point of the model into a few numbers (the latent) and rebuilds them.
Train one to see how few numbers that point needs, and to follow generations as paths in that small space.

**Latents of a VAE are not readable features.** A latent unit has no reason to mean one thing. To find features, train an SAE.

## Tools (group "VAE")

| Tool | What it does |
|---|---|
| `train_vae` | trains a VAE on one point and saves it |
| `vae_size_sweep` | one VAE and one PCA for each latent size, plotted against size |
| `vae_trajectory` | paths of several generations in the latent and in the raw activations |
| `stack_vae` | replaces the point by the VAE's reconstruction in every later run |
| `load_vae` | adds a saved VAE (folder or zip) to the library, no model needed |

Run a trainer with `confirm` off first: it only estimates time and GPU memory.

## From Python

```python
import interpretability_workbench as iwb
iwb.load("Qwen/Qwen3-0.6B")
r = iwb.run("train_vae", layer=14, in_site="resid_post", dataset="corpus_mix", d_lat=32, confirm=True)
print(r.text)
iwb.run("vae_trajectory", vae=r.data["artifact"], prompts="The capital of France is\nThe capital of Japan is")
```

## Moving a VAE

Download a VAE from the library to get a zip with `cfg.json` and `vae_weights.safetensors`. `load_vae` reads that zip, or a folder with
those two files (in the root or one folder down). It needs no model, and neither does looking at its parts and weights. Running text
through it needs a loaded model with that point at the same width. If it is not the model the VAE was trained on, such as a fine-tuned version, the
result says so.

## Points it can read and write

- **Same point** (`out_site` = `same`): an autoencoder.
- **In to out** (a later `out_layer` / `out_site`): it predicts a later point from an earlier one, like a transcoder.
- Text sites; vision-encoder sites (`vis_*`, with an image dataset); `block_out` of an image UNet (in to out needs two units of one resolution).

## Reading the numbers

Each VAE is measured next to two references, all through the same replacement:

- **PCA of the same size** (in to out: the best linear map of that rank). If it does as well, the VAE adds nothing, and the result says so.
- **The zeroed point**: how much damage there is to save.

Text points report held-out explained variance and next-token KL. Vision points report the error of the projector output, UNet points the
error of the final picture (activations and pictures come from 20-step DDIM runs).

**Active units** are the latent units that change with the input. None active means posterior collapse: lower `beta` or raise `free_bits`.

Position 0 and tokens with a norm above 8 times the median (attention sinks) are not trained on, and a replacement leaves them as they are.

## Limits

No image VAEs, no steering through the latent, and `vae_trajectory` works on text only.
