# Text to video

Run a text-to-video transformer, look at every step and every frame, and edit it while it works. Two models are supported, and both run on a 4 GB graphics card with 32 GB of RAM:

| Model | Blocks | Frames | Steps |
|---|---|---|---|
| **LTX 2.5**, distilled | 48 | 9, **17**, 25, 33, 41 or 49 | 8 |
| **MiniMax H3**, pruned, with its 8-step LoRA | 50 | **22**, 39 or 56 | 8 |

Only the picture is made; the sound is not.

Everything in [TEXT_TO_IMAGE.md](TEXT_TO_IMAGE.md) about loading, memory and the Stack holds here too. This page covers what is different.

## Load it

It needs the extra: `pip install "interpretability-workbench[diffusion]"`. The files are found by what is inside them, not by name:

| File | LTX 2.5 | MiniMax H3 |
|---|---|---|
| The model | `.gguf` (Q4_0, Q4_1, Q6_K, Q8_0, Q4_K) or `.safetensors` | `.safetensors`, also int8 rotated |
| The text encoder | Gemma 4 12B with the LTX 2.5 projections | Qwen3-VL 32B, also nvfp4 |
| The video VAE | LTX 2.5 | MiniMax H3 |
| A LoRA | not needed | the 8-step turbo LoRA |

Open the model in the Model files panel and press **Run this model**. The tokenizer of LTX 2.5 is inside its text encoder. MiniMax H3 uses that of `Qwen/Qwen3-VL-2B-Instruct`, a few MB, downloaded once.

## Time and memory

On a laptop RTX 2050 (4 GB), 8 steps:

| | LTX 2.5, 256 px, 17 frames | LTX 2.5, 384 px, 9 frames | MiniMax H3, 256 px, 22 frames |
|---|---|---|---|
| A new prompt | 28 s | 28 s | about 50 s |
| The video | 80–100 s | about 95 s | about 75 s |
| Peak GPU memory | 2.4 GB | 2.4 GB | 2.5 GB |

The first video after loading takes about 3 minutes, because the model file is read from disk. Loading takes about 10 s. LTX 2.5 uses about 15 GB of RAM, most of it the model file itself. MiniMax H3 takes what is free and leaves about 4 GB; blocks that do not fit are read from the file at every step, which is slower. 39 frames take about 86 s. Close other programs first. With edits in the Stack the video is made twice, so it takes twice as long.

## Frames

- A video plays at 24 frames per second.
- The model does not work on single frames. It works on **latent frames**, which hold a few frames each. In LTX 2.5 the first holds frame 0 and each further one 8 frames, so 17 frames are 3 latent frames. In MiniMax H3 every 17 frames are 5 latent frames of 1, 4, 4, 4 and 4.
- So the maps on the blocks are the same for all frames of one latent frame.

## The view

- Two sliders: **step** (from noise to the finished video) and **frame**. The play button next to the frame slider plays the clip.
- **Front**: this frame at this step. **Back**: what the model is heading for.
- On early steps the front picture is a rough colour preview. The picture at the back is a real decode.
- **Save clip** saves the video as an animated `.webp`.

## Tools

| Tool | What it answers |
|---|---|
| Text to video | What does the model make, with and without the Stack? |
| Step lens | What was it heading for at each step? |
| Word maps | Where does the video look at each word, in each latent frame? |
| Frame maps | Which latent frame looks at which, block by block? |
| Block scan | Which block matters, early, in the middle or late? |

## Edits

In MiniMax H3, as in an image transformer, the prompt and the picture are one list of tokens, so edits work as they do there. The LoRA counts as part of the weights.

In LTX 2.5 the blocks hold the video only, and the prompt comes in through its own attention layer, `attn2`. So:

- There is one more place to edit: **`cross_out`**, what the prompt adds to the video.
- The position `text` does not exist. Positions are `image` (the whole video) or numbers, latent frame by latent frame.

An experiment to try on LTX 2.5: make "A red fox walks through fresh snow, daylight" at 256 px, 17 frames, seed 0. Then scale `cross_out` to 0 in blocks 20–35 and make it again. In our run the fox was gone and the video showed something unrelated, a person talking. So for this prompt and seed, those 16 blocks carry much of what the prompt says.

## Good to know

- Both models run without guidance, so there is no negative prompt.
- The output has not been compared with the official pipeline. What is tested: for both models the sampling loop equals a plain loop on a tiny model; for LTX 2.5 the unpacked weights equal the `gguf` package.
- Word maps of a video are coarse: at 256 px a latent frame has only 8 × 8 squares.

## Not yet

- Starting from a picture, sound, and the upscaler.
- Training an SAE, a VAE or a transcoder on these blocks.
