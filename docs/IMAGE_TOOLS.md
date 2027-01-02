# The tools on image models (2.1)

The tools you know from text models also work on UNets and on image transformers (Qwen-Image 2.1, MOSS-Image). Three ideas change:

| On a text model | On an image model |
|---|---|
| a dataset of texts | a dataset of **prompts**; each one makes a picture with its own seed |
| a token | a **place** in the picture (row, column) at one denoising step |
| how likely the next word is | how much the **picture changes** |

Forms show only the fields that fit the loaded model. In the 3D view, open a unit or a block to find these tools with the layer filled in. A dataset you do not set is the built-in `picture_prompts`, 200 short prompts that need no download.

## Find features with an SAE

```python
import interpretability_workbench as iwb
iwb.use_local()
iwb.run("load_model", source="segmind/tiny-sd")
a = iwb.run("collect_activations", dataset="my prompts", layer=8, site="block_out", steps=12, per_picture=400)
s = iwb.run("train_sae", acts=a["artifacts"][0], expansion=4)
iwb.run("feature_search", sae=s["artifacts"][0], prompt="a photo of a dog in the snow", place="18,16")
```

1. **Collect activations** makes the pictures and keeps the vectors of some places at some steps. It makes 50 pictures unless you set `max_texts`.
2. **Train SAE** works as on text.
3. **Feature browser** shows the pictures where a feature is strongest, with its map over each picture, and the steps it fires at.
4. **Feature search** shows the strongest features for one prompt, over the whole picture or at one `place`.
5. **Clamp a feature**: `stack_add` with `kind="sae_clamp"`. 0 switches it off. Then make the picture again.

An SAE works only at the layer and site it was trained at.

*Example.* 50 pictures of ten things in five places, `segmind/tiny-sd`, layer 8: collecting and training took 4.5 minutes on a laptop RTX 2050 (4 GB). With "a photo of a dog in the snow", switching off one feature found at the dog's face removed its nose and left the rest nearly the same. 45% of the features never fired: 50 pictures are few. Use more for real work. On MOSS-Image, 12 pictures at 256 px took 9 minutes to collect and 35 seconds to train; switching off a feature changed the dog's mouth and added a collar.

![The same dog in the snow twice: plain, and with one feature switched off, without its nose](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.0/docs/img/sae-clamp.jpg)

## Steer with a direction

- **Make direction**: two lists of prompts, A minus B, with the same seeds. The table says how well each layer separates them, and the text says how far apart the lists are: the strength to start with.
- **Steering sweep**: one picture per strength, side by side, with how much each one changed.
- **Steer with a per-layer curve**: a strength for each layer, before and after.
- **Edit effect**: the picture with and without the Stack, and the change per layer and step.

Strengths are a share of the layer's usual size (`units` = norm; a Stack edit takes the raw strength, which **Make direction** gives too). The right one differs a lot between models, so start with the one **Make direction** suggests, on one layer, or divided over several.

*Example.* "in winter, covered in snow" minus "in summer, green and sunny", on a cottage by a lake:

| | `segmind/tiny-sd` | MOSS-Image, 256 px |
|---|---|---|
| Prompts per list | 8 | 4 |
| Time for the direction | 1 min | 5 min |
| Suggested strength | 0.63 on layer 5 | 0.06 on layer 20 |
| At that strength | bare trees, snow on the ground | the cottage stands in deep snow |
| Too strong | 0.6 on three layers: the picture breaks | 0.1: the picture fades to one colour |

![A cottage by a lake: very green at -0.02, plain at 0, in deep snow at +0.02](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.0/docs/img/steer-moss.jpg)

*MOSS-Image with the direction at three layers: -0.02, 0 and +0.02.*

The opposite sign makes both greener. A random direction of the same size does neither (tested on `segmind/tiny-sd`). Always compare with one.

## Train a block

| Tool | What it learns | Result on `segmind/tiny-sd`, layer 8, 256 px |
|---|---|---|
| **Train transcoder** | the input of a layer's feed-forward part to its output | 46 pictures, 3.3 min: explains 62% on new pictures |
| **Train crosscoder** | one set of features for several layers | 12 pictures, 50 s: 79% in both layers |
| **Train cross-layer transcoder** | features that write into later layers | 12 pictures, 48 s: 76% and 81% |
| **Train VAE** | a layer squeezed into a few numbers | 48 pictures, about 3 min: 640 channels into 32 explain 46% on new pictures; PCA of the same size 36% |

The crosscoder and the cross-layer transcoder are measured on places of the same pictures they were trained on, so expect less on new ones. With 16 pictures the transcoder explained only 42% on new pictures. On MOSS-Image, block 20, 10 pictures at 256 px took 8 minutes and gave 47%.

The VAE explains more than PCA here, but the picture changes as much with either in the model (0.091 and 0.084; 0.153 with the layer set to zero). With 20 pictures both did worse: 38% and 33%.

Each tool first says how long it takes. Tick `confirm` to train. Layers can be joined only if they have the same grid. An up- or down-sampling unit has no feed-forward part, so leave it out of a range.

The feature browsers show the pictures where a feature is strongest, with its map. To put a transcoder into the model, use `stack_add` with `kind="tc_replace"`. In the example this changed the pictures 63% as much as removing that part did, so it is a rough copy, not a replacement.

**Latent pad**: every cell is the picture at that spot of the VAE's latent. 5 × 5 cells took 1.5 minutes. Hover to look, click to pin a spot and add it to the Stack. The plain vector of the same size is shown beside each spot. In one small test, steering through the latent did no better than that vector.

![The Latent pad: 25 pictures of a house by a lake, green on the left and wintery on the right](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.0/docs/img/ui-picture-pad.jpg)

*"A house by a lake" on `segmind/tiny-sd`: to the left like "green grass, summer", to the right like "deep snow, winter". The far cells lose detail.*

## LoRAs

- `lora_import` and `lora_apply` work on UNets, Qwen-Image 2.1 and MOSS-Image. Compressed weights stay as they are.
- `lora_compare` shows the plain model and each LoRA side by side, with the same seeds.
- `distil_stack` turns the edits on the Stack into a LoRA. Text-guided UNets only.

*Example.* A winter direction on layer 5 of `segmind/tiny-sd`, 30 prompts, 300 steps: the LoRA copies 68% of the edit at each step, and the pictures come 19 to 25% closer to the edited ones. An edit with a weak effect on the picture does not carry over well.

![A park and a lake house: plain, with the winter edit, and with only the LoRA trained from it](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.0/docs/img/lora-winter.jpg)

*Left: plain. Middle: the edit. Right: only the LoRA.*

## Find what makes the picture

| Tool | Question |
|---|---|
| **Activation patching** | If prompt B gets one layer of prompt A, how far does the picture move to A? Per layer and step |
| **Attribution patching** | The same, estimated quickly; the strongest are checked for real |
| **Head ablation scan**, **Neuron attribution** | Which heads and neurons matter most? |
| **Circuit graph**, **Circuit diff** | Which parts matter with and without an edit? |
| **Attention maps** | Where does each head look from one place in the picture? |
| **Layer statistics**, **Activation PCA**, **Layer trajectories** | How large are the activations, and how do they move over layers or steps? |

*Example.* `segmind/tiny-sd` at 512 px, 12 steps, "a photo of a cat" into "a photo of a dog": 23 seconds for all 13 units. Unit U1.0, in the middle of the upward path, already brings 95% of the way to the cat.

![A cat, a dog, and the dog prompt with one layer copied from the cat: nearly the same cat](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.0/docs/img/patch-cat-dog.jpg)

*Right: the dog prompt with unit U2.0 copied from the cat at every step.*

Late layers always score high, because they carry everything that came before. Look for the first layer where the score jumps. `region` measures only a part of the picture.

## Compare weights, models and edits

| Tool | What you get |
|---|---|
| **Weight diff** | how far each weight of another version of the model is from the loaded one |
| **Snapshot**, **Compare snapshots** | layer-by-layer likeness of two models, or of one model with and without your edits, on the same prompts |
| **Weight direction**, **Compare weight directions** | a change of weights as one direction, and how alike two are |
| **Weight-perturbation landscape** | how fast the picture breaks when weights are pushed in two directions; UNets only, and the weights are put back |
| **Fit rotation map**, **Rotation spheres** | is one layer's space a rotated copy of another's? |
| **Direction transfer** | does a direction from one model work in another? |

*Example.* The two MOSS-Image files, bf16 and int8: no weight matrix differs by more than 1% (one minute for 42 blocks).

## Good to know

- The layers of a UNet differ in width and in grid. A direction or an SAE fits only layers of its own width.
- Only the call with the prompt is recorded, not the one with the negative prompt. Edits apply to both.
- On an image transformer, `all` positions means the picture's tokens for `sae_clamp`.
- Cancel stops between pictures, not in the middle of one.
- One seed is one example. Repeat with other seeds.

## Not yet

- Video models and image VAEs: see the [roadmap](../ROADMAP.md).
