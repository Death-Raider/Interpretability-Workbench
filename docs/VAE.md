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
| `vae_steer` | steers through the latent, next to a plain steering vector of the same size of change |
| `compare_coders` | VAE, PCA, SAE and transcoder as replacements of one point |
| `latent_map` | the Latent pad: a map of one prompt's next word while its latent is moved |
| `latent_pick` | writes at one spot of that map, or adds the edit to the Stack |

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
error of the final picture. A UNet without a prompt uses 20-step DDIM runs unless `denoise_steps` is set. A UNet with a prompt
works like a text-to-image transformer: pictures of the dataset's prompts, and the change of the picture as the damage.

**Active units** are the latent units that change with the input. None active means posterior collapse: lower `beta` or raise `free_bits`.

Position 0 and tokens with a norm above 8 times the median (attention sinks) are not trained on, and a replacement leaves them as they are.

## Steering through the latent (`vae_steer`)

Take two sets of texts A and B, and let `d` be the difference of their mean latents. The edit is

    h' = h + decode(mu(h) + a*d) - decode(mu(h))

so `a` = 0 changes nothing and the VAE's reconstruction error is never added. Position 0 and very large norms are left alone, as with
the replacement. The VAE must read and write the same point of a text layer.

At every strength it is set against a plain steering vector (difference of means of the raw activations at that point), scaled so that
both change `h` by the same mean amount. For each the tool reports next-token KL from the unedited model (damage), the effect (log
probability of a target word against a foil, or the projection on the raw difference a few layers later) and a short generation.
A method is called better only when it is ahead by 10% at every damage level. There is no reason to expect the latent to win.
`add_to_stack` puts the latent edit on the Stack as `vae_steer`.

```python
iwb.run("vae_steer", vae=aid, contrast="contrast_sentiment", strengths="1,2,4")
```

## The Latent pad (`latent_map`)

A square you steer in. **x** goes from text set B to text set A in the latent, in multiples of the difference of their means. **y** is a
second direction at right angles to it: another contrast dataset, or by default the direction in which the latents of real tokens vary
most, in standard deviations. The centre is no change. Every cell is the `vae_steer` edit with direction `x*dx + y*dy`, computed once for
your prompt, so hovering asks nothing of the model.

Open it with **Latent pad** on a VAE's window or in its own 3D view, or run the tool (the result is the pad, also from History).

- **Hover**: the next words with the change against no edit, the damage (next-token KL), the target's score, and below the pad how the
  latent moves there (also as tiles on the 3D VAE).
- **Click or drag**: pins the spot and writes a short continuation next to the unedited one. **Add to Stack**, **Clear**. Keys: arrows move
  by one cell, Enter writes, Esc returns to the centre. On a phone, drag to look and lift the finger to pin.
- **Dots** are the latents of real tokens from the texts of the axes, placed relative to your prompt's last token (the ring at the centre).
  They are a flat shadow of a space with many more directions.
- **VAE latent / Plain vector**: the same map with plain steering, its axes built the same way from the raw activations and every cell
  scaled to change the activation by the same mean amount as the latent cell. Neither is better by nature: switch and see.

```python
m = iwb.run("latent_map", vae=aid, prompt="I think the weather today is", target="good", foil="bad")
iwb.run("latent_pick", run=m.run_id, x=2.4, y=-1.6)              # or what="add to Stack", method="plain"
```

Text layers only, on a VAE that reads and writes the same point. The map is computed without the Stack.

Vision-language models: put `<image>` in the prompt. The pad starts with positions `text`, so only the words are moved. That fits a VAE
trained on text, and the picture is read once for the whole map. `image` moves the picture's tokens and `all` both; these read the
picture again for every cell, which takes several times longer.

## Comparing with PCA, SAE and transcoder (`compare_coders`)

Give any of a VAE, an SAE and a transcoder that sit on the same pair of points (a transcoder reads `mlp_in` and writes `mlp_out`).
PCA of the VAE's latent size is fitted on the spot. Each replaces the point on held-out texts, all with the same rules.

- **Explained variance** and next-token **KL**; **relative KL** is 0 for no change and 1 for a zeroed point.
- **Numbers per token** (latent size, or mean active features) and **parameters**. An SAE or transcoder also needs the index of each
  active feature. VAE and PCA latents are not readable features.

Text layers only.

## Limits

No image VAEs, and `vae_trajectory` works on text only.
