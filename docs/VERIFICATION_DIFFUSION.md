# How the image and video models were checked

Every check in the first table runs with the tests, on tiny random models. The second table was run by hand with real weights, on a laptop RTX 2050 (4 GB).

## In the tests

| Model | Compared with | Result |
|---|---|---|
| UNet without a prompt | the `diffusers` DDIM and DDPM pipelines | equal |
| UNet with a prompt | the `diffusers` Stable Diffusion pipeline, guidance and negative prompt included | equal |
| Qwen-Image 2.1 | the `diffusers` pipeline | equal |
| Image VAEs | `diffusers` with the same weights | equal |
| LTX 2.5, MiniMax H3 | a plain loop written in the test; for H3 also the `diffusers` transformer and video decoder | equal |
| GGUF weights | the `gguf` package | equal |
| Empty Stack, and scale by 1, in every part | the run without a Stack | bit-identical |
| Skipping a text encoder layer | a pass without that layer, made by hand | equal |
| Removing an edit | the picture before it | bit-identical |

## With real weights

| Model | Check | Result |
|---|---|---|
| `segmind/tiny-sd` | latent after 20 steps at 512 px against `diffusers`, both in half precision | relative difference 0.3% |
| `segmind/tiny-sd` | scale by 1, and removing edits, in all three parts | identical |
| MOSS-Image | one call against the official code, two blocks | equal |
| MOSS-Image | int8 weights against the bf16 file | within 1% |
| Flux2 and Qwen-Image 2.1 VAE | `diffusers` with the same weights | equal |

## Not compared

- LTX 2.5 and MiniMax H3 with their official pipelines.
- A whole MOSS-Image picture with the official code.
- An image LoRA from the internet: the file formats are tested with generated files.
