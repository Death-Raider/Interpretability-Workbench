<h1 align="center">Interpretability Workbench</h1>

<p align="center">Look inside a language or vision-language model, edit it, and see what the edit did. It runs on your machine, in the browser.</p>

<p align="center">
  <a href="https://pypi.org/project/interpretability-workbench/"><img src="https://img.shields.io/pypi/v/interpretability-workbench?style=flat" alt="PyPI version"></a>
  <a href="https://pepy.tech/project/interpretability-workbench"><img src="https://img.shields.io/pepy/dt/interpretability-workbench?style=flat&label=pip%20downloads" alt="Total pip downloads"></a>
  <a href="https://pypi.org/project/interpretability-workbench/"><img src="https://img.shields.io/pypi/dm/interpretability-workbench?style=flat" alt="Downloads per month"></a>
  <a href="https://pypi.org/project/interpretability-workbench/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat" alt="Python 3.10+"></a>
  <a href="https://github.com/Death-Raider/Interpretability-Workbench/actions/workflows/tests.yml"><img src="https://github.com/Death-Raider/Interpretability-Workbench/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/LICENSE"><img src="https://img.shields.io/badge/license-GPL--2.0-blue?style=flat" alt="License: GPL-2.0"></a>
</p>

![Transcoders, a cross-layer transcoder and a feature graph drawn on the model](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-hero.jpg)

*Layers 21–23 of Qwen3-0.6B: one transcoder per layer, a cross-layer transcoder over all three, and the feature graph from layer 21 to layer 23.*

## 🚀 Install and run

```bash
pip install interpretability-workbench
interpretability-workbench      # starts the server
# then open http://localhost:8770
```

Python 3.10+. For CUDA, install torch from pytorch.org first. The first start downloads the default model, so it needs internet once.

## ✨ Latest update: 2.1, your tools on image models

**2.1.1 fixes 20 results that were wrong without an error**, mostly with Stack edits on. The [changelog](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/CHANGELOG.md) lists the tools.

The tools for language models now work on UNets and image transformers too (Qwen-Image 2.1, MOSS-Image).

- **Patch one picture into another**: keep the prompt "dog", copy one layer from the "cat" run, and see which layer makes it a cat.
- **Find features with an SAE**, see each one as a map over the pictures, and switch it off.
- **Steer with a direction** made from two lists of prompts, and compare strengths side by side.
- **Train transcoders, crosscoders, cross-layer transcoders, VAEs and LoRAs** on a layer.
- **See circuits, attention and paths in 3D**, and compare weights, models and edits.

![A cat, a dog, and the dog prompt with one layer copied from the cat: nearly the same cat](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/patch-cat-dog.jpg)

*Activation patching on `segmind/tiny-sd`. Left: "a photo of a cat". Middle: "a photo of a dog". Right: the dog prompt, with one late layer copied from the cat.*

How to use them: [docs/IMAGE_TOOLS.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/IMAGE_TOOLS.md).

### New in 2.0: the whole path in one scene

- **Prompt → text encoder → model → VAE → picture**, in one 3D scene. Click the **Text encoder** or the **VAE decoder** and it unfolds into its layers.
- **One Stack edits everything**: skip a text layer, scale a VAE unit, zero channels in the UNet, all in the same run, with the unedited picture beside it.
- **Text-guided UNets**, such as `segmind/tiny-sd`: a 512 px picture in 6 seconds on a 4 GB card. Hover a word to see where the picture looks at it.
- **Image LoRAs** for UNets: import one, switch it on and compare.

![The VAE decoder unfolded: 19 units turn a blurry latent into a picture of two apples](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-one-scene.jpg)

*The 19 units of the VAE decoder, from the first look at the latent to the finished picture.*

How to use 2.0: [docs/ONE_SCENE.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/ONE_SCENE.md). How it was checked: [docs/VERIFICATION_DIFFUSION.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/VERIFICATION_DIFFUSION.md).

### New in 1.5: text to video

- **Run LTX 2.5 or MiniMax H3 (new in 1.5.1) on a 4 GB graphics card** with 32 GB of RAM: about 20 frames at 256 px in under two minutes.
- **Every step and every frame**: one slider for the steps, one for the frames, and a play button.
- **See how time works inside**: which latent frame looks at which, and where each word is looked at, frame by frame.
- **Edit what the prompt adds** in any block, with the unedited video beside it.

| Tool | What it does |
|---|---|
| `text_to_video` | A video from a prompt, with and without the Stack |
| `frame_maps` | Which latent frame looks at which, block by block |

![LTX 2.5 making a fox video: the words of the prompt, the current frame, 48 blocks with their maps, and sliders for the step and the frame](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-text-to-video.jpg)

How to use it: [docs/TEXT_TO_VIDEO.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/TEXT_TO_VIDEO.md).

### New in 1.4: text to image

- **Run Qwen-Image 2.1 or MOSS-Image (new in 1.4.1) on a 4 GB graphics card**: open its file, press **Run this model**, type a prompt. A 256 px picture takes about a minute.
- **Watch it paint**: step through the run and see the noisy picture, what the model is heading for, and what each block adds.
- **Hover a word** to see where the picture looks at it.
- **Edit it**: skip a block, zero neurons, change weights, in all steps or only some. The same picture without the edit is made too, with the difference.
- **Four tools**: Text to image, Step lens, Word maps, and Block scan.

![Qwen-Image 2.1 painting a fox: the words of the prompt, the picture, 32 blocks with their maps, and the picture it is heading for](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-text-to-image.jpg)

*The last step of "a red fox sitting in the snow". The gold squares show where the picture looks at the word "fox". Each block shows what it adds.*

How to use it: [docs/TEXT_TO_IMAGE.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/TEXT_TO_IMAGE.md).

### New in 1.3.2

- **Latent pad**: a map you can move around in. Hover to see the next word and the damage at every spot, click to pin one and let the model write from it.
- **Compared honestly**: every spot has a plain steering vector of the same size beside it. Often the plain vector does as well, or better.
- **Steer through the VAE latent** at several strengths: effect against damage, with a short text for each.
- **Compare VAE, PCA, SAE and transcoder** at one point of the model with the same texts.

![The Latent pad: a coloured map of next words, with an arrow from the centre to the spot under the mouse, and the VAE in 3D beside it](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-latent-pad.jpg)

*Layer 14 of Qwen3-0.6B. Each colour is a next word, white dots are real tokens, and the arrow is the edit under the mouse.*

How to use it: [docs/VAE.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/VAE.md).

### New in 1.3.1

- **Run the VAE of an image model**: Flux2, Qwen-Image 2.1 or any `AutoencoderKL`, from a folder or straight from one `.safetensors` file.
- **See the squeeze**: the picture, the encoder, every latent channel, the decoder and the new picture in one row.
- **Edit the latent**: scale or blank a channel, blank a region, add noise, and compare the pictures.
- **Blend two pictures**, rank the latent channels, and find the block that matters most.

![An image VAE: the picture, the encoder, the latent channels, the decoder and the rebuilt picture](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-image-vae.jpg)

*The small Flux2 VAE: picture, encoder, 32 latent channels, decoder, picture again. One region of the latent is blanked (red boxes), and that part of the fox is gone.*

How to use it: [docs/IMAGE_VAE.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/IMAGE_VAE.md).

**Also new: [the tool reference](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/TOOLS.md).** Every tool on one page: what it does, its inputs, its outputs, what it changes in other tools, and how to run it in the app and in code.

### New in 1.3.0

- **Train a VAE on any layer**: squeeze one point of the model into a few numbers and rebuild it. Works on text layers, vision blocks and UNet blocks.
- **Is it worth it?** Every VAE is measured next to PCA of the same size. If PCA does as well, the result says so.
- **VAE size sweep**: how few numbers does this point need before the model breaks?
- **VAE trajectories**: follow several generations as paths in the small space and see where they part.
- **Replace a point with its VAE**: put it in the Stack and run any tool with it.
- **Load a saved VAE and open it on its own**: see its layers, latent and weights. No language model needed.

![Layer 14 of Qwen3-0.6B with a trained VAE drawn as a blue hourglass beside it](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-vae.jpg)

*A VAE on layer 14 of Qwen3-0.6B: 1024 numbers in, 32 in the middle.*

The latents of a VAE are not readable features. To find those, train an SAE. How to use it: [docs/VAE.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/VAE.md).

### New in 1.2

- **Image diffusion, first part**: load a small UNet such as `google/ddpm-cifar10-32`. It is drawn as a U, with the picture it gets on the left and the picture it makes on the right.
- **Step bar**: play the denoising steps and watch the feature maps change on the blocks.
- **Four tools**: Denoise, Step lens, Feature maps and Block scan (which block matters at which step?).
- **Open any model file (1.2.1)**: pick a `.safetensors` or `.gguf` file, for example from a ComfyUI `models` folder, and look at its blocks and real weights. Image and video models, text encoders, VAEs and LoRAs, also quantized ones. Only the parts you look at are read, so a 20 GB file opens in seconds. View only, except image VAEs: [docs/MODEL_FILES.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/MODEL_FILES.md).
- **Edits with a time window**: the Stack works on UNet blocks, and an edit can be limited to chosen steps.

![A diffusion UNet drawn as a U at step 14 of 20: the noisy input, feature maps on all 28 units, and the clean picture it already predicts](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-unet.jpg)

*`google/ddpm-cifar10-32` at step 14 of 20: the input is still noise, but the model already predicts a car.*

![The Flux2 VAE opened from a single file: encoder blocks, the latent, and decoder blocks](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-model-file.jpg)

*The Flux2 VAE, opened straight from its `.safetensors` file: encoder, latent, decoder.*

Diffusion models and GGUF files need one extra: `pip install "interpretability-workbench[diffusion]"`. How to use it: [docs/DIFFUSION.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/DIFFUSION.md).

### New in 1.1

- **Import a LoRA**: load a Hugging Face PEFT adapter from a folder or a repo, then switch it on or off and set its strength.
- **Compare LoRAs**: compare LoRAs with the plain model and with each other. No Stack is needed.
- **Patch trajectories**: follow image patches through the vision blocks and then the language model.
- **Neuron patterns**: drag to select neurons in the Output view, then use **Add to pattern** to give each group its own multiplier.
- **MoE expert neurons**: see one expert's neurons for each prompt token, and scale chosen ones.

![Patch trajectories: four patches of a picture followed through the 26 vision blocks and the 24 language layers of LLaVA 0.5B](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-patch-trajectories.jpg)

*Patch trajectories on LLaVA 0.5B: four patches of the picture, followed through the vision encoder and then the language model.*

Two correctness fixes were contributed by [@WillPastor](https://github.com/WillPastor). Thank you, WillPastor.

- "Last position" edits now apply while each target token is predicted, in token probabilities and the steering sweep ([#1](https://github.com/Death-Raider/Interpretability-Workbench/pull/1)).
- Overlapping pruning masks now remove each weight once, and pruning on BF16 and FP16 layers runs before rounding ([#2](https://github.com/Death-Raider/Interpretability-Workbench/pull/2)).

The full list is in the [changelog](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/CHANGELOG.md).

## 🧰 What can it do?

| | Job | Tools |
|---|---|---|
| 📂 | Open files | Model files list, Model file part, File report |
| 👀 | Look | Logit lens, Attention maps, Layer statistics, Token probabilities, Layer trajectories (3D) |
| 🔍 | Trace | Activation patching, Attribution patching, Head ablation scan, Neuron attribution, Circuit graph, Feature graph |
| ✂️ | Edit | Add intervention, Edit weights, Prune weights by size, Steer with a per-layer curve, Import a LoRA |
| 🏋️ | Train | Train SAE, Train transcoder, Train cross-layer transcoder, Train crosscoder, Train router / experts, Distil stack into LoRA |
| ⚖️ | Compare | What did the stack do?, Compare LoRAs, Compare two snapshots, Fit rotation map, Judge calibration |
| 🖼️ | Vision | Set image, Image logit lens, Image attention, Patch activations, Occlusion scan, Patch trajectories |
| 🎨 | Diffusion | Denoise, Step lens, Feature maps, Block scan |
| 🦊 | Text to image | Text to image, Step lens, Word maps, Block scan |
| 🗜️ | Image VAE | Encode picture, Edit latent, Blend latents, Latent channels, Image VAE scan |
| ⏳ | Compress | Train VAE, VAE size sweep, VAE trajectories, Latent pad, Steer through the VAE latent, Compare VAE, PCA, SAE, transcoder, Replace a point with its VAE, Load a saved VAE |
| 🐍 | Script from Python | `iwb.load`, `iwb.run`, `iwb.stack`, `iwb.lora` |

## Contents

- [Tool reference: every tool, its inputs and outputs](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/TOOLS.md)
- [Install and run](#-install-and-run)
- [Latest update](#-latest-update-21-your-tools-on-image-models)
- [What can it do?](#-what-can-it-do)
- [Road to 2.0](#-road-to-20)
- [Workflow](#workflow)
- [More views](#more-views)
- [Install from source](#install-from-source)
- [Python API](#python-api)
- [Use your own LoRA](#use-your-own-lora)
- [Supported models](#supported-models)

## 🛣 Road to 2.0

| Version | Plan |
|---|---|
| 1.2.0 ✅ | UNet image diffusion and denoising steps |
| 1.2.1 ✅ | Open any model file and view it without running it |
| 1.3.0 ✅ | A VAE trained on any layer |
| 1.3.1 ✅ | Image VAEs |
| 1.3.2 ✅ | Steering through the latent; VAE, SAE and transcoder compared |
| 1.4.0 ✅ | Text to image with Qwen-Image 2.1: transformer, text encoder and VAE |
| 1.4.1 ✅ | MOSS-Image |
| 1.5.0 ✅ | Text to video with LTX 2.5 |
| 1.5.1 ✅ | MiniMax H3 |
| 2.0.0 ✅ | Full text-to-image in one scene, text-guided UNets, image LoRAs |
| 2.1.0 ✅ | The tools for language models on UNets and image transformers |
| 2.1.1 ✅ | Fixes: results that were wrong without an error when Stack edits were on |
| 2.1.x | The same tools on video models |
| 2.2 | Text diffusion |

Versions with ✅ are built; the rest are plans. Details are in [ROADMAP.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/ROADMAP.md).

## What it is

The workbench works with transformer language models, with vision-language models (LLaVA, InternVL, Qwen-VL and Gemma 4) and with image and video models: UNets, Qwen-Image 2.1, MOSS-Image, LTX 2.5 and MiniMax H3. The model is drawn as a 3D stack of layers. You click a part, inspect it, run a tool on it, and the result is drawn back on the model.

It runs on your machine (FastAPI backend + three.js/Plotly front end, no CDN, no account). The default model is `Qwen/Qwen3-0.6B`, which loads on CPU or GPU, so it works straight after install. Other Hugging Face causal LMs can be loaded with `WB_MODEL` (SmolLM3-3B has been used with it).

There are two front ends on the same backend and the same API: **`/`** (the 3D view described below; `/ui` opens the same page) and **`/classic`** (a plain form-based one). The 3D screenshots in this README are from the 3D view; the tables and plots are the same in both.

## Workflow

**1. Look at the model.** There are three levels. *Model* shows every layer as one plate on the residual stream. *Layer* shows each layer's parts as plates (pink = attention, green = MLP, with the norms as small collars) and the stream passing through them. Slide through layers, zoom, or double-click to orbit a point. With **Residuals** on, the residual vector after every layer is drawn as a tile above the stream, and an edited block turns red. This is Qwen3-0.6B with a weight-pruning edit on layer 5.

![Layer view with residuals on](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-layer-residuals.jpg)

*Component* opens one attention or MLP block. The layer splits apart in place and its parts take the block's place, so you see how the stream is changed inside it: the projections, the norms, the heads or the experts, and the add node where the result rejoins the stream. Click a part for its weights.

![A dense MLP opened: gate_proj, up_proj, act_fn and down_proj; down_proj is red because it is edited](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-dense-bay.jpg)

![Attention opened: q, k and v projections, the norms, a ring of 16 heads and o_proj](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-attention-bay.jpg)

A mixture-of-experts block opens into its router and every expert; the lines are the router's weights for the chosen token, and the card shows the score of each expert for each token of a prompt you choose.

![A mixture-of-experts block opened: router and four experts](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-moe-bay.jpg)

**2. Pick a tool and run it.** There are over 100 tools, all described in the [tool reference](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/TOOLS.md) (logit lens, attention maps, activation patching, head ablation, SAEs, transcoders, crosscoders, steering, LoRA, rotations, mixture-of-experts, and more). Tool runs can also be queued: queued transcoders with the same settings collect their activations in one pass, and queued MoE trainings train jointly. Each has a form with a short "how do I read the result" note. Long ones run as background jobs with progress and cancel.

**3. Read the result on the model.** Results render as tables and plots in the inspector and, where it makes sense, directly above the model. This is the logit lens: a playhead sweeps the layers, and its card shows what the model would predict at that layer for "The capital of France is". Here the answer is " Paris" at 97% by layer 25; the full table and the probability-and-rank curves are in the inspector. While a tool is running, the layer being computed lights up and a pulse travels along the stream.

![Logit lens playhead at layer 25](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-logit-lens.jpg)

**4. Open any weight matrix.** Click a layer's component and open a tensor. Zoom and pan the full matrix, split it by attention head, click a single weight to change it, or drag the threshold slider to see only large weights. "Confirm weight limit" turns the slider into an edit (zero everything below the threshold, or invert to keep only the small weights), for the whole tensor or for one head.

The card of an MLP or attention part also has a **Weights / Output** switch. Output shows what that part produced for a prompt, one cell per MLP neuron or attention-head dimension, for one token or the largest over all tokens. Click to pick one cell, drag a box to pick many, right-drag to unpick, click a head's name for the whole head, or let the slider pick everything above a size, then "Add to Stack" scales the picks (×0 switches them off, as in neuron ablation), or everything except them. To give units different multipliers, "Add to pattern" keeps the picks (filled cells), and "Add to Stack" then adds them all as one item. The picture is read again with the Stack applied, and units the Stack already changes get a blue frame. In a mixture-of-experts model the experts part has the same switch: pick an expert to see its neurons, with the tokens the router really sent to it marked (for the others it shows what the expert would compute), and "Add to Stack" scales that expert's neurons only.

![Weight view: the attention output matrix of layer 5 split by head, only weights with |w| above 0.148 are drawn](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-weight-view.jpg)

**5. Edit the model without touching its weights, then compare.** Edits (weight edits, weight pruning, neuron zeroing, per-head scaling, steering vectors, skipping a whole block or its attention / MLP, MoE router and expert training results) go on a **Stack** in the left panel. In the 3D view the parts an edit touches are highlighted; queued work is outlined. They are applied as forward hooks, so stored weights stay unchanged and every edit can be toggled, paused or removed. Run `generate` with `compare_base` to see the output with and without the stack. "See through" shows neuron activity or weights inside each block, and "Residuals" shows the residual stream after every layer as a matrix, updating token by token while it generates.

![Stack, generate and residuals](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-stack-generate.jpg)

The example above prunes `mlp.down_proj` of layer 5 (77% of its weights have |w| < 0.03) and generates with and without that edit. With this threshold the output for this prompt is unchanged.

"See through" cycles the plates between blocks, neurons and weights. Neurons shows the prompt's activations on each box (attention heads, MLP neurons), and weights shows the box's own weights, drawn on the plate.

![See through: weights](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-see-weights.jpg)

![See through: neurons](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-see-neurons.jpg)

**6. Check a judge before you trust it.** A direction (or a second model, or a column of answers) can be used to sort replies into two kinds. `judge_calibration` compares it with your own labels and shows agreement, a calibration and a reliability plot, and the results for each kind of example. With two or three directions from one layer they are fitted together and drawn in 2D or 3D, colour for your label and marker shape for the case, with the cut-off as a line or plane. `judge_pick_vector` compares directions from different layers on a validation file.

![Judge calibration](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-judge-calibration.jpg)

Here two layer 14 directions are fitted together on made-up arithmetic replies. Diamonds are trick cases: prose that reasons properly, and numbered lines that lead nowhere. They sit much closer to the cut-off than the plain cases. These replies come from a few templates, so this shows how to use the tool, not how a judge does on real model output.

**7. Look at pictures too.** With a vision-language model loaded, the vision encoder (blue) and the projector are drawn in front of the text layers. Set a picture and put `<image>` in a prompt. Vision blocks open, show weights and neurons, and take Stack edits like the text layers.

![LLaVA-interleave 0.5B: the picture, 26 vision blocks, the projector and 24 text layers](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-vision.jpg)

With **Residuals** on, a strip shows the size of the residual stream at every patch after every vision block. Click a patch to follow it through the encoder.

![Vision residuals: one map per vision block, and the projector output of the chosen patch](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-vision-residuals.jpg)

## More views

**Layer trajectories.** How the last token's residual moves through the layers, for several prompts at once. Height and depth are the first two components of a joint PCA. The two "capital of" prompts stay together, and so do "I hate this so much" and "I love this so much".

![Layer trajectories](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-trajectories.jpg)

**Activation patching.** Run a clean and a corrupted prompt ("The Eiffel Tower is in the city of" / "The Colosseum is in the city of"), copy one clean activation into the corrupted run, and see how much of the answer comes back. Here patching the landmark's name recovers much of it up to about layer 19, and from about layer 20 the last token does.

![Activation patching](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-patching.jpg)

**Feature graph.** Features of cross-layer transcoder 67 at the layer 21 MLP input on the left, and at the layer 23 MLP input on the right, each labelled with its top tokens. A line shows how much the target's activation changes when the source is set to zero, and its thickness is the size of that change.

![Feature graph](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-feature-graph.jpg)

**Rotation between two models.** `fit_rotation` fits a rotation that maps one model's residual states onto another's, here Qwen3-0.6B to its pretrained base. Left: the full 1024 × 1024 matrix for layer 12. Right: its most rotated plane (106°) as a sphere, with held-out tokens moving from their state in one model to the mapped state. These two models are very close: leaving the states unchanged already matches 98.1% of held-out tokens, against 100% with the rotation, and this plane holds only about 2% of the state norm.

![Rotation](https://raw.githubusercontent.com/Death-Raider/Interpretability-Workbench/v2.1.1/docs/img/ui-rotation.jpg)

## More tools

| Tool | What it does |
|---|---|
| `edit_scan` | Tries many edits the same way (directions, attention heads or LoRA layers), scores each one, and tests the chosen edit on prompts the search did not see |
| `expert_report` | For each expert of a mixture-of-experts model: its share of tokens and routing weight, its top tokens, and what changes without it |
| `sae_feature_report`, `clt_feature_report` | For each feature: how strongly it fires, on which tokens and contexts, what it adds to the reconstruction and what removing it does |
| `distil_stack` | Trains LoRA weights that reproduce a Stack edit without hooks |

## Install from source

Python 3.10+ (developed on 3.11).

```bash
git clone https://github.com/Death-Raider/Interpretability-Workbench
cd Interpretability-Workbench
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt   # install torch from pytorch.org first if you want CUDA
python app.py
```

You can also install the clone as a package with `pip install -e .`, then start the server with `interpretability-workbench` or from Python (see [Python API](#python-api)).

Open <http://localhost:8770> (the form-based interface is at `/classic`). The first start downloads the default model from the Hugging Face Hub, so it needs internet once.

## Quick start

After the install above, a fresh workbench has the model and one tiny dataset (`country_capitals`). Add the rest once (needs internet; the tool is **Data → Add built-in dataset**, `dataset_builtin`):

| Key | What it is | Needed for |
|---|---|---|
| `corpus_mix` | wikitext + gsm8k + commonsense_qa + alpaca + arithmetic | SAE, transcoder, crosscoder training (use 300+ samples per source for real work) |
| `probe_words` | next-word probes: knowledge, refusal, neutral, reasoning | snapshots, token probabilities, comparing models |
| `contrast_sentiment` | positive vs negative sentence pairs | steering vectors |

To try judge calibration, run **Data → Add judge demo data** (`judge_demo_data`, no internet needed) and follow lesson 17. Copies of the files it makes are in [`examples/judge_demo/`](https://github.com/Death-Raider/Interpretability-Workbench/tree/v2.1.1/examples/judge_demo/).

You can also import your own text (txt, csv, jsonl, json, parquet) with the other Data tools.

Then open the **Learning** tab. A sensible first 10 minutes: lesson 0 (set up datasets), lesson 9 (logit lens), lesson 10 (heads and neurons), lesson 13 (train an SAE). *Tutorial* replays a lesson without running anything; *Learn* walks you through it and you press Run yourself.

## Python API

Everything the web app does can be scripted, and the web app shows what your script does.

```python
import interpretability_workbench as iwb

iwb.load("Qwen/Qwen3-0.6B")
iwb.start_server()                     # the web app, on this same model and Stack (opens the browser)

tokens, acts = iwb.read("The capital of France is", layer=4, site="mlp_neurons")   # numpy, tokens x neurons
iwb.stack.push("scale", layers=4, site="mlp_neurons", dims=[20, 274, 63, 116], factor=0)
iwb.preview_stack("The capital of France is")   # the Stack, and the output with it off and on
iwb.stack                              # every edit: push / toggle / enable / disable / remove / clear / scoped()

r = iwb.run("logit_lens", prompt="The capital of France is")   # any tool of the web app
r.df(), r.figures(), r.data            # its table as a DataFrame, its plots as plotly figures, its data
```

- `iwb.run(name, **inputs)` runs a tool exactly as its Run button does: the run is logged in History, and a long tool shows as a job with a progress bar (Ctrl+C cancels it). `iwb.list_tools()` lists the tools and `iwb.help(name)` shows their inputs. Python values are fine where the form takes text: `layers=4`, `dims=[3, 9]` or an array, `direction=<a vector>`.
- `iwb.stack.push(kind, ...)` takes the kinds of **Stack → Add intervention** (`add`, `scale`, `zero`, `ablate_heads`, `sae_clamp`, `patch`, ...) and also `bypass`, `weight_mask`, `weight_edit` and `head_curve`. Edits pushed inside `with iwb.stack.scoped():` are removed when the block ends.
- `iwb.session()` gives the loaded torch model and tokenizer for your own code (when the model runs in your process).

**Syncing with the web app.** On first use the API looks for a running server at `WB_URL` (default `http://127.0.0.1:8770`).
- If a server is running (`python app.py` or `interpretability-workbench`), every call goes to it, and its page shows each push and run within a few seconds.
- If no server is running, the model loads in your process. `iwb.start_server()` then serves the web app from that same process, so the page and your code share one model, one Stack and one job list: edits made on either side show on the other.

Runs and artifacts go to the same data folder either way. `WB_MODE=local` or `remote`, `iwb.connect(url)` and `iwb.use_local()` choose the mode yourself. A server started from Python stops when Python exits; end a script with `iwb.serve(block=True)` to keep it open. A longer example is in [`examples/pipeline.py`](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/examples/pipeline.py).

## Use your own LoRA

A normal Hugging Face PEFT LoRA (from your own training) can be attached to the loaded model and switched on and off.

In the web app:

1. Load the base model the LoRA was trained on.
2. Right panel, **LoRAs**, **Import a LoRA**. Give a folder or a repo id. If the repo keeps several adapters in subfolders, fill `subfolder` (one name, a comma list, or `all`). Tick `attach`, then Run.
3. The LoRA now shows in the left panel under **Stack**, with an on/off switch, a strength box (1 = as trained) and **detach**.

In Python:

```python
import interpretability_workbench as iwb
iwb.load("allenai/Olmo-3-7B-Instruct-SFT")
a = iwb.lora.add("your-name/your-loras", subfolder="1-Rq-only")   # imports, attaches, returns its id
iwb.lora.off(a); iwb.lora.on(a); iwb.lora.strength(a, 0.5)
print(iwb.run("generate", prompt="Explain how a vaccine works.").df())
```

`iwb.lora.list()` shows what is attached and `iwb.lora.remove(a)` detaches it. Several LoRAs can be on at once; their changes add up. **Compare LoRAs** (`lora_compare`, leave `stack` at 0) shows their answers next to the plain model's, how much each changes the predictions, where it changes the weights and how alike the changes are.

To compare base and LoRA inside one tool, use a tool with a version (condition) field, such as `circuit_diff`: put `base` for one side and `lora:<id>` for the other. `lora:<id>` is always that LoRA alone at strength 1.

Only plain LoRA on the decoder layers is supported. DoRA, bias terms, `modules_to_save`, embedding or output-head LoRA, vision-encoder modules and `.bin` files are refused with the reason.

## Supported models

The workbench loads any Hugging Face **text causal language model** that has a tokenizer and whose decoder layers sit at one of these paths: `model.layers` (Llama, Qwen, Mistral, Gemma, SmolLM), `transformer.h` (GPT-2), `gpt_neox.layers` (Pythia) or `model.decoder.layers` (OPT). Load one with `WB_MODEL`, the `load_model` tool, or a local folder or zip.

Vision-language models of the LLaVA, InternVL, Qwen-VL and Gemma 4 families load too (see [docs/VISION.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/VISION.md)).

Not supported: diffusion models, audio and image-only models, plain MLPs or other networks with no tokenizer, encoder-only models, and models that need `trust_remote_code`. If you try one, the error says which requirement failed, and your current model stays loaded.

To experiment with a tiny network, make a small Llama or GPT-2 style config (a few layers, small `hidden_size`) with a small tokenizer and save both with `save_pretrained`. It loads like any other model.

## Mixture-of-experts

MoE blocks are drawn with the router and every expert. Open a router or a MoE block and its inspector shows the score of every expert for every token of a prompt you choose; the picked experts are highlighted in 3D, and clicking an expert opens its weights. Viewing was tested with `ibm-granite/granite-3.1-1b-a400m-base` (32 experts, top-8) among others.

| What you can do | Tool | Notes |
|---|---|---|
| Turn a dense model into a MoE | `dense_to_moe` | Qwen3, Llama and Mistral. `upcycle` copies the MLP into every expert; `split` divides its neurons between experts. The router starts at zero. Saves a new model and reports how far its output moved. |
| Add or remove experts | `moe_add_experts`, `moe_remove_experts` | Applies to every MoE layer (the expert count is one model-wide setting). A new expert can be all zeros or a noisy copy. |
| Train only the router and / or chosen experts | `train_moe` | Targets such as `router:3`, `experts:5/0,2` or `router:2; experts:2`. Everything else is frozen. The result is a Stack item, so the stored weights are not rewritten. |
| Save a trained result as a normal model | `moe_bake` | Writes a Hugging Face folder. |

A model you convert has either identical experts (`upcycle`) or a router that sends every token the same way (zero router) until you train it. With identical experts the router has nothing to learn from, so train the experts too, or start from `split`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `WB_MODEL` | `Qwen/Qwen3-0.6B` | Hugging Face model id to load at start |
| `WB_DEVICE` | `cuda` if available, else `cpu` | Device for the model |
| `WB_PORT` | `8770` | Server port |
| `WB_AUTOLOAD` | `1` | Set to `0` to start without loading a model |
| `WB_HOST` | `0.0.0.0` | Address the server listens on |
| `WB_DATA` | `data/` in a clone, else `~/.interpretability_workbench` | Where runs, artifacts and datasets are stored |
| `WB_URL` | `http://127.0.0.1:8770` | Server the Python API looks for |
| `WB_MODE` | `auto` | Python API: `local` (model in your process) or `remote` (use the server at `WB_URL`) |

## Data

Everything the app creates (run history database, saved artifacts such as SAEs/LoRAs/transcoders, datasets, uploads) lives in `data/` (or `WB_DATA`; `~/.interpretability_workbench` for an installed package), which is created on first run and is not part of the repository. Artifacts you train show up in the Library on the right.

## Layout

- `app.py` – starts the server (`intr_wrkbnch/server.py` holds the FastAPI app and API routes)
- `interpretability_workbench/` – the package you import (`import interpretability_workbench as iwb`); `intr_wrkbnch/` – its internals, with the Python API in `intr_wrkbnch/api.py`
- `intr_wrkbnch/core/` – model session, hooks (the Stack), generation, datasets, database
- `intr_wrkbnch/tools/` – the tools, one module per family
- `intr_wrkbnch/static/ui/` – the 3D front end (scene, inspector, weight viewer); `intr_wrkbnch/static/index.html` – the form-based one; both use the same API
- `tests/` – static checks and regression tests
- `examples/` – small made-up files for the judge lesson, and `pipeline.py` (the Python API)
- `docs/` – screenshots and the verification report

## Verification

The numbers from the core tools are compared with [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), which implements the model separately, on Qwen3-0.6B. Results and how to rerun them: [docs/VERIFICATION.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/VERIFICATION.md). Tools not listed there have not been checked against an independent implementation.

## Limitations

- **Local, single user.** There is no login, and the server can run jobs and delete saved models. It listens on `0.0.0.0`, so other devices on your network (a phone, say) can open it: use it on networks you trust.
- **The Stack across restarts.** The Stack, the image and applied LoRAs come back when the server restarts, per model (`WB_RESTORE=0` turns this off). Loading a model yourself starts clean; save a stack if you want to keep it.
- **Dictionary training needs data.** SAEs, transcoders and crosscoders need tens of thousands of tokens or more. Small runs go ahead with a warning, and their features should not be trusted. The default `corpus_mix` is not present on a fresh install: add it with `dataset_builtin` (it downloads from the Hugging Face Hub), or import your own text. `country_capitals` is a small probe set, too small to train a dictionary on.
- **Small hardware.** It is developed on a 4 GB GPU with models of about 1B parameters. Larger models work only if they fit.
- **MoE expert weights cannot be edited by hand** in the weight viewer; change them by training. MoE training needs experts stored as one stacked tensor, as in current `transformers` MoE models.
- **Research tool.** Interfaces and saved formats may change.

## Future directions

The workbench handles text models and four families of vision-language models (LLaVA, InternVL, Qwen-VL, Gemma 4): load the model, set a picture with `set_image`, then put `<image>` in a prompt. [docs/VISION.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/docs/VISION.md) says what works on them, and the step-by-step plan is in [ROADMAP.md](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/ROADMAP.md). In short:

1. **Vision-language models: working, being polished.** The vision encoder has its own column in the 3D scene, hookable blocks and its own SAEs and transcoders. Checked on small checkpoints only (0.5B to 2B); larger ones still need a run on a bigger GPU.
2. **Image diffusion models** (UNets first, then DiTs), then video models. See [Road to 2.0](#-road-to-20).
   - Hooks on patch-token blocks, with a timestep axis everywhere: early steps tend to settle layout, later ones texture.
   - New metrics, because there are no next-token logits: concept classifiers, CLIP scores, or the change in the predicted clean image.
   - The text prompt enters through cross-attention or joint attention, which is the natural first place to look.
3. **Text diffusion models** (for example `diffusion_gemma` in `transformers`), planned for 2.2. They still have tokens and logits, so most tools carry over. Each view gains one new axis: the denoising step.
4. **Audio encoders.** They would follow the same pattern as the vision encoder. No version is set for them.

The main design change across all of these is that a position in the residual stream is no longer always a text token. Token type (text, image patch, noisy patch) becomes something every tool and view knows about.

Larger mixture-of-experts models such as Qwen3-30B-A3B already use a supported model class. What limits them is memory (about 61 GB in bf16) and the single-GPU loading.

## License

See [LICENSE](https://github.com/Death-Raider/Interpretability-Workbench/blob/v2.1.1/LICENSE).
