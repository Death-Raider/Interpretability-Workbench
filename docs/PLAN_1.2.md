# Plan for 1.2.0: UNets and denoising steps

Scope: unconditional pixel UNets (`diffusers` `UNet2DModel`, e.g. `google/ddpm-cifar10-32`). You load one, see it as a real U, run a seeded
denoising loop, look at any block at any step, edit any block at any step, and see what the edit did to the picture.
Not in 1.2.0: text-guided and latent UNets (1.4), SAEs on UNet activations, attention maps, `/classic` forms.

Rule zero from `DEFINITION_OF_DONE.md` holds: text and vision-language models look, behave and compute exactly as before.

## Words

- **Unit** = what the workbench calls a *layer* on a UNet. One ordered list in execution order:
  down path (each resnet, with the attention that follows it; each downsampler), middle (resnet + attention, resnet), up path (each resnet,
  with its attention; each upsampler). ddpm-cifar10-32 has 28.
- A feature map `(B, C, H, W)` is treated as `(B, H*W, C)`: position = row * W + col is the "token", a channel is the "neuron / dim".
- **Step** = index into the sampling loop, 0 = first (noisiest) model call. Not the training timestep `t`.

## Sites on a unit

| site | what | shape | where |
|---|---|---|---|
| `block_in` | input of the unit (up units: hidden + skip, joined) | 4-D | pre-hook, first module |
| `block_out` | output of the unit, after its attention | 4-D | last module |
| `res_out` | what the resnet adds to its shortcut | 4-D | `conv2` output |
| `res_neurons` | channels after `norm2` + activation | 4-D | `conv2` input |
| `attn_out` | what the attention adds | (B, HW, C) | `to_out[0]` output |
| `attn_heads` | heads before the output projection | (B, HW, heads*head_dim) | `to_out[0]` input |
| `skip_in` | only the skip part of an up unit's input (last `skip_ch` channels) | 4-D | pre-hook, up resnet |

Aliases on a UNet: `resid_pre`=`block_in`, `resid_post`=`block_out`, `mlp_out`=`res_out`, `mlp_neurons`=`res_neurons`.
A site a unit does not have (attention on a plain unit, anything but block_in/out on a sampler) gives a clear `ValueError` naming the sites it has.

## Backend contract

`core/session.py`
- `SESSION.kind`: `"lm"` | `"vlm"` | `"unet"` (property; `"lm"` when nothing is loaded).
- `load()` detects a UNet from `config.json` `_class_name == "UNet2DModel"` (repo root, a local folder, or `unet/` with `model_index.json`) before any
  tokenizer work. Other diffusers classes: a clear error that says which release is planned. Missing `diffusers`:
  "pip install interpretability-workbench[diffusion]". Same swap-on-success and free-the-old-model-first behaviour. UNets load in float32 (float16 only
  if asked for); `tok` and `processor` stay None. `hfcache._complete` accepts a diffusers folder (no tokenizer needed).
- `SESSION.layers` = list of `Unit` (an `nn.Module` wrapper whose children `resnet` / `attn` / `sampler` ARE the model's own modules, so
  `named_parameters()` gives live weights). `SESSION.unet_units()` gives the metadata dicts below.
- `real_name("model.layers.3.resnet.conv1.weight")` -> `down_blocks.1.resnets.0.conv1.weight`.
- `site_dim(site, layer=None)`; on a UNet the layer is required. `module_for(layer, site)` as in the table.
- `info()` on a UNet: the usual keys (`n_layers` = units, `d_model` = widest channel count, `n_heads`/`vocab` None) plus `"kind": "unet"`,
  `sample_size`, `in_channels`, `scheduler`. Text and VL models: info() unchanged (no new key).
- Activity: `ACT["layer"]` = running unit, `forwards` counts model calls, plus `step` and `n_steps` while sampling.

`core/hooks.py`
- `_apply` handles 4-D (view as (B, HW, C), edit, back). Position lists = flat positions. `"prompt"`/`"gen"`/`"last"`/`"image"`/`"text"` on a UNet: ValueError.
- `Intervention.steps`: `None` = every step, or a list of step indices. `describe()` has `"steps"` only when it is not None.
  `core/persist.py` saves and restores it; older saved Stacks load unchanged.
- `STACK.run(..., step=None)`: items whose `steps` does not contain `step` are left out of that run. The sampling loop enters `run()` once per step, so
  steps work for every kind, weight edits included.
- Weight edits / masks on a 4-D conv weight: rows = out channels, cols = in * kh * kw (`w.flatten(1)`), the same view the weight viewer shows.
- Bypass on a UNet: `block` = resnet and attention add nothing (the shortcut still runs), `attn`, `mlp` = the resnet part. Samplers: clear error.

`core/registry.py`
- `tool(..., kinds=("lm",))`. `"lm"` covers text and VL models. Tools with `needs_model=False` run on anything. Running a tool on a kind it does not
  support: `ValueError("<title> works on language models; the loaded model is an image UNet")`. `schema()` has `"kinds"` (and `null` for any).
- On UNets: load_model, model_info, stack_add, stack_weight_edit, stack_weight_mask, stack_bypass, stack_save, stack_load, and the new tools.
- `stack_add` gets `steps: str = ""` ("" = all, "0-4", "3,7"), schema extra `"only_kind": "unet"`. Its UNet kinds: add, set_proj, ablate_dir, scale, zero,
  set_dims, ablate_heads. Directions `random`, `dim:i` and pasted numbers are built at the site's width; the others are refused with a reason when widths differ.

`core/diffusion.py`
```python
@dataclass
class Run:            # everything on CPU, float32
    seed: int; n: int; scheduler: str; use_stack: bool
    timesteps: list[int]                     # S entries
    xs: Tensor                               # (S+1, n, C, H, W): xs[0] = the noise, xs[s+1] = after step s
    x0s: Tensor                              # (S, n, C, H, W): the clean picture predicted at step s
def sample(seed=0, steps=20, n=1, scheduler="ddim", use_stack=True, extra=None, progress=None, keep=False) -> Run
    # noise from torch.Generator("cpu").manual_seed(seed); ddim (eta 0) | ddpm (fresh noise from the same generator, as diffusers does).
    # With an empty Stack the result equals diffusers' DDIMPipeline / DDPMPipeline at the same seed. keep=True stores it as LAST.
LAST: Run | None      # cleared on load / unload
def features(step, pairs: list[tuple[int, str]], use_stack=True, i=0) -> dict[tuple[int, str], Tensor]
    # one model call on LAST.xs[step] (image i), captures after the edits; each (C, H, W). Runs sample() with defaults first when there is no LAST.
def to_uint8(x) -> np.ndarray                # (C,H,W) or (n,C,H,W) in [-1, 1] -> HWC uint8, grey for 1 channel
def png_b64(img) -> str                      # "data:image/png;base64,..."
```

`core/structure.py`: for a UNet returns
```
{"kind": "unet", "model": info, "embed": node(conv_in), "final_norm": node(conv_norm_out), "unembed": node(conv_out), "sites": {...},
 "layers": [{"index", "same_as_0": false, "modules": [node...], "adds_after": [], "unit": {...}}],
 "unet": {"time": [node...], "skips": [{"from": -1|unit, "to": unit, "channels"}], "sample_size", "in_channels", "out_channels", "train_steps", "scheduler", "levels"}}
unit = {"label": "D0.1"|"D0 down"|"M.0"|"U3.2"|"U0 up", "stage": "down"|"mid"|"up", "level": 0.. (0 = full size), "type": "res"|"res+attn"|"down"|"up",
        "res": H of its output, "res_in", "ch_in", "ch_out", "skip_ch": 0|n, "heads": null|n, "sites": [...]}
```
Nodes are the existing `_node` dicts with relative names (`resnet`, `attn`, `sampler`, children `resnet.conv1`, ...), and `params` keep real shapes (4-D for convs).

`server.py` (all need a UNet, else 404 with a plain message; `_locked` where the model runs)
- `GET /api/diffusion/state` -> `{"has_run", "seed", "n", "scheduler", "n_steps", "timesteps", "use_stack", "stale", "version"}`; stale = the Stack changed since.
- `GET /api/diffusion/frame?step=&which=x|x0&i=0` -> PNG. step 0..S for `x` (0 = noise, S = final), 0..S-1 for `x0`.
- `GET /api/diffusion/maps?step=&i=0` -> `{"step", "t", "units": [{"index", "h", "w", "lo", "hi", "data": b64 uint8}]}`: RMS over channels of `block_out` per position.
- `GET /api/diffusion/site_out?layer=&site=&step=&k=24&i=0` -> `{"h", "w", "n_channels", "rms": [per channel], "channels": [{"c", "rms", "lo", "hi", "data": b64 float32}]}` strongest k first.
- The weight endpoints (`tensor`, `tensor_top`, `tensor_img`) show a 4-D conv weight as out x (in*kh*kw).

## New tools (`tools/diffusion_tools.py`, group "Diffusion", kinds=("unet",), long=True)

Pictures are plotly `image` traces with a data-URI `source` and `zsmooth: false`, so both front ends and the Python API show them.

- `denoise` (seed, steps=20, n_images=1..16, scheduler, compare_stack=True): final pictures; with an active Stack also the plain ones and the difference. Stores LAST.
- `step_lens` (seed, steps, scheduler, show=8): for evenly spaced steps the noisy picture and the predicted clean picture, with and without the Stack; curve of how far
  each prediction is from the final picture.
- `feature_maps` (layer, site, step, k=12): strongest channels as maps + RMS per channel.
- `block_scan` (seed, steps, part = block|attn|skip, step_groups=4, metric = rms difference of the final picture): switch each unit off in each group of steps.
  Heatmap units x step groups, table of the strongest, `data.scan = {"units": [...], "groups": [[...]], "values": [[...]]}` for the 3D view.

## 3D view (`static/ui/js/unet.js`)

Its own scene next to `scene.js`, shown when `structure.kind === "unet"`; `scene.js` then draws nothing and its controls are hidden.

- The U: x = execution order, y = level (deeper = lower). Plate size = resolution (square root scale, so 4x4 stays visible), thickness = channels.
  Pink = attention part, green = resnet, sand = samplers. Skips are arcs across the U. Noise enters left, the picture leaves right (real frames from `/api/diffusion/frame`).
- Step bar at the bottom: slider, play / pause, step and t, x or predicted picture. Moving it updates both pictures and the maps.
- "See through": blocks -> feature maps (the unit's map at this step on the plate) -> weights (first conv).
- Click a unit: it opens into its parts, and the inspector shows facts, weights, a feature-map panel for every site, and "edit this" shortcuts. Ids stay
  `mod:<unit>:<path>`.
- Stack items light up their unit (same colours as text layers), a badge shows the steps when they are limited. `block_scan` results tint the plates. Glow follows `/api/activity`.
- Tools whose `kinds` exclude the loaded kind are hidden in the tool list; fields with `only_kind` show only on that kind.

## Done when

- No edits: same picture as plain `diffusers` at the same seed (ddim and ddpm), max difference 0 on CPU float32.
- scale x1 changes nothing; an edit limited to steps 5-9 leaves xs[0..5] identical and changes xs[6..].
- Zeroing `skip_in` / `attn_out` / `res_out` equals a hand-written hook on the same module.
- Text, MoE and VL models: suites unchanged and green, UI unchanged.
- Chrome pass with mouse and keyboard, desktop and phone width, no console errors.
