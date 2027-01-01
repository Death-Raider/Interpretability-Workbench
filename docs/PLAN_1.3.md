# Plan 1.3.0: a VAE trained on any layer

One sentence: train a small variational autoencoder on the activations of one point of the model, to see how few numbers that point
really needs and to follow generations as paths in that small space. From the UI and from Python.

It is not an SAE. A latent of a VAE has no reason to mean one readable thing, and the UI says so.

## Object: `core/vae.py`

`class VAE(torch.nn.Module)`, `cfg["kind"] = "vae"`. Same calling style as `Transcoder`, so the replacement hook can use it:

- `encode(x) -> mu`, `encode_dist(x) -> (mu, logvar)`, `decode(z, x=None) -> y_hat` in model space, `forward(x) -> (y_hat, mu)`, `describe()`, `save(folder)`.
- Encoder `d_in -> hidden (GELU) -> mu, logvar`; decoder `d_lat -> hidden (GELU) -> d_out`. `hidden = 0` = linear.
- cfg: `layer, in_site, site (= in_site), out_layer, out_site, d_in, d_out, d_lat, hidden, input_scale, output_scale, beta, free_bits, outlier_norm,
  model, dataset, condition, seed, name`, plus `modality: "vision" | "unet"` when it is not text.
- Files: `cfg.json` + `vae_weights.safetensors`.
- Two modes. **same point**: output = input point. **in -> out**: reads one point, predicts a later one (like a transcoder).
- `train_vae(x_in, y, d_lat, hidden, beta, warmup, free_bits, steps, lr, batch, device, ctx, seed) -> (VAE, hist, metrics)`.
  Loss = squared error (scaled space, summed over dimensions) + beta(t) * KL. beta(t) rises linearly over the first `warmup` share of the steps.
  Free bits are per latent dimension, on the batch mean. All random draws come from one seeded generator.
  Metrics: `val_explained_variance`, `kl_nats`, `active_units` (Var(mu_i) over validation > 0.01), `n_val`.
- `linear_baseline(x_in, y, d_lat) -> VAE` with `cfg["baseline"] = "pca"`: PCA of the same size (same point), or the best rank-d_lat linear map
  (in -> out, reduced-rank regression). Fitted on the same training rows. Same object type, so every measurement treats both alike.

**Attention-sink tokens.** Training drops position 0 and tokens with a norm above 8x the median, as `collect_aligned` does. `outlier_norm` keeps
that limit, and a replacement leaves such tokens (and position 0) as they are. Results state the share of tokens left alone.

## Stack kind `vae_replace`

Params `{"tc": vae}`, goes through `_register_tc`. Same point and in -> out must both work, also with other edits at the same point (Stack order).
`load_artifact` takes the allowed types (default unchanged: sae, transcoder), so SAE tools given a VAE id fail with a clear message.
Saved stacks, restore after restart and export keep working (`persist.py`). UNet: allowed, in `UNET_KINDS`.

## Tools (`tools/vae_tools.py`, group "VAE")

| Tool | Inputs | Result |
|---|---|---|
| `train_vae` | layer, in_site, out_layer (-1 = same), out_site ("same" = same point), dataset, n_texts, max_tokens, max_length, d_lat 32, hidden 512, beta, warmup, free_bits, steps, lr, batch, seed, condition, confirm, name | artifact type `vae`. Held-out explained variance and next-token KL of the replacement: VAE, PCA of the same size, zeroed point. Loss curves. Estimate first unless `confirm` |
| `vae_size_sweep` | as above with `sizes` "4,8,16,32,64,128" | one collection pass, one VAE and one PCA per size; plots of explained variance and KL against size. Says in words where PCA does as well. Keeps only the VAE of `keep` (0 = none) |
| `vae_trajectory` | vae, prompts (one per line), new_tokens (0 = only read the prompt), compare_stack | paths per token in the latent and in the raw space |
| `stack_vae` | vae, positions | adds `vae_replace` to the Stack |

`vae_trajectory` details: greedy generation; activations of the VAE's input point per token; joint PCA of all paths, once on the latent means and
once on the raw vectors; distance to the first path per token in both spaces, each divided by the mean distance between random points of that
space; the first token where the texts differ; the latent's own uncertainty (mean posterior sd) as a floor; rank correlation of the two distance
curves. If it is above 0.95 the text says the latent shows nothing the raw space does not.
`data = {"vae", "layer", "site", "paths": [{"prompt", "stack", "tokens": [str], "n_prompt", "latent": [[3]], "raw": [[3]], "dist_latent": [..], "dist_raw": [..]}], "split": [int|null], "colors"}`.

Vision sites (`vis_*`, image dataset): as `train_transcoder` does it (projector error instead of KL). `vae_trajectory` there: clear error, later.
UNet blocks (`block_out`): activations from seeded denoising runs (`n_texts` = pictures, every step); measure = relative error of the final picture
against the unedited run, VAE vs PCA vs zero. View-only files: refused as for every tool that runs the model.

## UI (`/`)

- Library section "VAEs" (`vae`), eye like the SAE's, row text: point, `d_in → d_lat`, explained variance.
- Scene: a VAE sits in the coder lane of its layer: wide plate, small latent box, wide plate, with one line in and one line out. It must be told
  apart from a transcoder at a glance. Legend row. A running `train_vae` shows the dashed placeholder.
- Inspector of a VAE: facts; the sentence "Latents of a VAE are not readable features. To find those, train an SAE."; buttons `vae_trajectory`,
  `stack_vae`, `vae_size_sweep` prefilled with its point.
- Layer, MLP, attention, vision block and UNet block: a "Train VAE" button next to the train SAE / transcoder one, prefilled.
- A Stack item `vae_replace` colours its layer like other replacements.
- `out_site` follows the family of `in_site` in the form, as for the transcoder. `/classic` only needs its plain form to work.

## Load a saved VAE and view it on its own

A VAE can be brought in from its saved files and looked at by itself, without the model it was trained on.

- Tool `load_vae` (group "VAE", needs no model): input is a folder or zip with `cfg.json` and `vae_weights.safetensors` (the download of a
  `vae` artifact), and `name`. Result: a new artifact of type `vae`. Anything else is refused by name, including an SAE folder.
- UI: a VAE in the library opens a standalone view drawn from those two files alone: input width, hidden layer, latent units, hidden layer,
  output width, and the facts in `cfg.json` (model, point, beta, explained variance if present). It works with no model or another model loaded.
- Running text through it (`stack_vae`, `vae_trajectory`) needs a model with that point at the same width, otherwise a clear error. Another model of the same shape (a fine-tune) gets a note.
- SAEs are already loaded with `load_sae`; a standalone SAE view is not part of this.
- Checks: download, load, same output as the original; a wrong or incomplete folder is refused; the view opens with no model loaded.

## Checks before the PR

- Linear VAE, beta 0, d_lat = d: reconstruction error ~ 0. PCA baseline equals `torch.linalg.svd`. Rank-r map equals a hand computation.
- Replacement with an identity map changes no logit, at every site, same point and in -> out.
- Save, load, restore: same output. Same seed: same weights. Stack emptied: same logits as before.
- Collapse is reported: with a huge beta `active_units` is 0 and the text says so.
- Real run on Qwen3-0.6B and on the small vision model and UNet; one MoE smoke run.
- Chrome pass, phone width, text / vision / UNet / file models unchanged.

## Not in 1.3.0

Image VAEs (1.3.1), steering through the latent and VAE vs SAE vs transcoder (1.3.2), latent paths drawn inside the 3D scene, `vae_trajectory` on pictures.
