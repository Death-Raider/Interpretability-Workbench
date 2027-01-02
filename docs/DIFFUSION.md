# Image UNets without a prompt

Look inside an unconditional pixel diffusion model: its units, its denoising steps, and what your edits do to the picture.

## Load one

```
pip install "interpretability-workbench[diffusion]"
```

Then `load_model` with `google/ddpm-cifar10-32` (a 32x32 CIFAR model), a local folder, or any repo whose UNet is a `diffusers` `UNet2DModel`. It runs in float32.

```python
import interpretability_workbench as iwb
iwb.use_local()
iwb.run("load_model", source="google/ddpm-cifar10-32")
iwb.run("denoise", seed=0, steps=20, n_images=4)
```

## Words

- **Unit**: what is called a layer elsewhere. One list in the order they run: down path, middle, up path (ddpm-cifar10-32 has 28).
  A unit is a resnet (with its attention, if any) or a down / up sampler.
- **Step**: position in the sampling loop. 0 is the first and noisiest call; it is not the training timestep `t`.
- A feature map `(B, C, H, W)` is treated as positions x channels: position = row * W + column, a channel is a "neuron".

## Tools

| tool | what you get |
|---|---|
| `denoise` | 1-16 pictures from seeded noise; with a Stack also the plain ones and the difference |
| `step_lens` | at a few steps: the noisy picture and the predicted clean picture |
| `feature_maps` | the strongest channels of one site of one unit at one step |
| `block_scan` | every unit switched off (block, attention or skip) in each group of steps; heatmap of the effect |

## Sites on a unit

| site | what |
|---|---|
| `block_in` / `block_out` | input / output of the unit |
| `res_out` | what the resnet adds to its shortcut |
| `res_neurons` | channels after the second normalisation and activation |
| `attn_out` | what the attention adds (units with attention) |
| `attn_heads` | attention heads before the output projection |
| `skip_in` | only the skip part of an up unit's input |

Asking for a site a unit does not have gives an error that lists the ones it has.

## Editing

Use `stack_add` as usual (add, set_proj, ablate_dir, scale, zero, set_dims, ablate_heads), `stack_weight_edit`, `stack_weight_mask` and `stack_bypass`.
`steps` limits an edit to part of the loop: empty = all, `0-4`, `3,7`.

```python
iwb.run("stack_add", kind="zero", layers="25-27", site="skip_in", steps="10-19")
iwb.run("denoise", seed=0, steps=20)          # edited, plain and difference
```

The same seed, steps and scheduler give the same starting noise, so differences come from the edits. With an empty Stack the pictures match
`diffusers`' own DDIM / DDPM pipelines.

## Limits

- This page is about unconditional pixel models (`UNet2DModel`). For UNets with a prompt, see [ONE_SCENE.md](ONE_SCENE.md).
- SAEs and steering: see [IMAGE_TOOLS.md](IMAGE_TOOLS.md). No attention maps yet. `/classic` shows the same tools as plain forms, without the U view.
- Language-model tools are hidden for a UNet.
- `block_scan` runs units x step groups full loops; on a CPU use few steps. With 20 steps and 4 groups on ddpm-cifar10-32, `part=block` takes about 70 s on a laptop RTX 2050.
- A difference on one seed is one example. Repeat with other seeds.
