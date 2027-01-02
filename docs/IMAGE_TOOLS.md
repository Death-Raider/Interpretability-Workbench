# SAEs and steering on image models (2.0.1)

The tools you know from text models also work on UNets and on image transformers (Qwen-Image 2.1, MOSS-Image). Three ideas change:

| On a text model | On an image model |
|---|---|
| a dataset of texts | a dataset of **prompts**; each one makes a picture with its own seed |
| a token | a **place** in the picture (row, column) at one denoising step |
| how likely the next word is | how much the **picture changes** |

Forms show only the fields that fit the loaded model. In the 3D view, open a unit or a block to find these tools with the layer filled in.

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

![The same dog in the snow twice: plain, and with one feature switched off, without its nose](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.0.1/docs/img/sae-clamp.jpg)

## Steer with a direction

- **Make direction**: two lists of prompts, A minus B, with the same seeds. The table says how well each layer separates them, and the text says how far apart the lists are: the strength to start with.
- **Steering sweep**: one picture per strength, side by side, with how much each one changed.
- **Steer with a per-layer curve**: a strength for each layer, before and after.
- **Edit effect**: the picture with and without the Stack, and the change per layer and step.

Strengths are a share of the layer's usual size (`units` = norm). The right one differs a lot between models, so start with the one **Make direction** suggests, on one layer, or divided over several.

*Example.* "in winter, covered in snow" minus "in summer, green and sunny", on a cottage by a lake:

| | `segmind/tiny-sd` | MOSS-Image, 256 px |
|---|---|---|
| Prompts per list | 8 | 4 |
| Time for the direction | 1 min | 5 min |
| Suggested strength | 0.63 on layer 5 | 0.06 on layer 20 |
| At that strength | bare trees, snow on the ground | the cottage stands in deep snow |
| Too strong | 0.6 on three layers: the picture breaks | 0.1: the picture fades to one colour |

![A cottage by a lake: very green at -0.02, plain at 0, in deep snow at +0.02](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.0.1/docs/img/steer-moss.jpg)

*MOSS-Image with the direction at three layers: -0.02, 0 and +0.02.*

The opposite sign makes both greener. A random direction of the same size does neither (tested on `segmind/tiny-sd`). Always compare with one.

## Good to know

- The layers of a UNet differ in width and in grid. A direction or an SAE fits only layers of its own width.
- Only the call with the prompt is recorded, not the one with the negative prompt. Edits apply to both.
- On an image transformer, `all` positions means the picture's tokens for `sae_clamp`.
- Cancel stops between pictures, not in the middle of one.
- One seed is one example. Repeat with other seeds.

## Not yet

- Video models and image VAEs.
- Trained blocks, patching, circuits and comparisons: see the [roadmap](../ROADMAP.md).
