# Plan 1.3.1: image VAEs

Run the VAE of an image model: picture -> encoder -> latent -> decoder -> picture, look inside, edit the latent, decode again.
This is not the small VAE of 1.3.0 that is trained on a layer. In the app and the docs it is always called "image VAE".

## Model kind

`SESSION.kind == "image_vae"`. It reuses the UNet design: `SESSION._units` is a list of `core.diffusion.Unit`, one "layer" each, in
execution order: encoder units, then decoder units. `SESSION.has_units` is true for "unet" and "image_vae"; code that only means
"layers are units" asks that, code about denoising keeps asking `kind == "unet"`.

Unit meta = the UNet's keys (`label, stage, level, type, ch_in, ch_out, res, res_in, hw, hw_in`), with `stage` "enc" | "dec".
Labels: `E.in, E0.0, E0.1, E0 down, ..., E.mid0, E.mid1, E.out, D.in, D.mid0, D.mid1, D0.0, ..., D0 up, ..., D.out`.
Sites: the UNet's. `block_out` on every unit, the attention sites where there is attention.

Supported: diffusers `AutoencoderKL`, `AutoencoderKLFlux2`, `AutoencoderKLQwenImage21` (one frame). Two ways in:
- a Hugging Face id or folder whose config (root, or `vae/`) names one of these classes, when it has no `unet/` or language model;
- a single `.safetensors` file with a known layout (Flux2, Flux2-small, Qwen-Image 2.1, plain `AutoencoderKL`). `load_model` has a new
  field `run` (default false = open the file for viewing, as before). Every tensor must land (strict), else a clear error.

## State (`core/image_vae.py`)

One current picture: input `x`, latent mean and std, the edited latent `z`, the plain and the edited reconstruction, the edits, `VERSION`.
The encoder and the decoder run under the Stack. The latent shown is raw (not normalised for a diffusion model).

## HTTP

- `GET /api/imgvae/state` -> `{has_run, picture, size:[H,W], latent:{c,h,w}, sampled, edits:[{text, mode, channels, rows?, cols?}], stale, version, psnr, psnr_edited}`
- `GET /api/imgvae/picture?which=input|plain|edited|diff` -> PNG (`diff` = |edited - plain|, brightest = largest)
- `GET /api/imgvae/latent?which=mean|std|edited` -> `{c,h,w,dtype:"f32",data:<base64>,rms:[c],lo,hi}`
- `GET /api/imgvae/maps` -> `{units:[{h,w,lo,hi,data:<base64 u8>}]}`, the same shape as `/api/diffusion/maps`
- `GET /api/imgvae/site_out?layer=&site=&k=` -> the same shape as `/api/diffusion/site_out`
- `/api/model/structure` -> `kind:"image_vae"`, `layers` as for a UNet, and `image_vae:{latent:{c,h,w}, latent_after:<index of the last encoder unit>, sample_size, class}`

## Tools (group "Image VAE", kinds=("image_vae",))

- `encode_picture`: picture (upload / choices), size (128-1024, default 256, centre crop to a square), sample from the latent or use its
  mean, seed. Shows input, reconstruction, error map, PSNR, latent statistics, and the latent's first three principal components as colours.
- `latent_edit`: `mode` = scale channels | set channels | blank a region | add noise; `add_to_last` keeps the earlier edits. Before, after, difference.
- `latent_blend`: two pictures, n steps between their latents, decoded as a strip, next to plain pixel blending.
- `latent_channels`: replace each channel by its mean, decode, rank channels by how much the picture changes.
- `image_vae_scan`: switch each unit off (`bypass`), measure the change of the reconstruction.
Existing tools that work on units (`stack_add`, `stack_weight_edit`, `stack_weight_mask`, `stack_bypass`, stack save/load, `model_info`) also accept "image_vae".

## View

A row: input picture, encoder plates getting smaller, the latent as a grid of channel tiles, decoder plates getting larger, output picture.

## Not in 1.3.1

Video and audio VAEs (with the video models), training SAEs or VAEs on image VAE units.
