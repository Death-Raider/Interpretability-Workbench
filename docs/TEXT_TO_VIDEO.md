# Text to video

Run a text-to-video transformer, look at every step and every frame, and edit it while it works. The first supported model is **LTX 2.5**: 48 blocks, and it runs on a 4 GB graphics card with 32 GB of RAM. Only the picture is made; its sound is not.

Everything in [TEXT_TO_IMAGE.md](TEXT_TO_IMAGE.md) about loading, memory and the Stack holds here too. This page covers what is different.

## Load it

It needs the extra: `pip install "interpretability-workbench[diffusion]"`. Three files, found by what is inside them:

| File | Formats |
|---|---|
| The LTX 2.5 model, distilled version | `.gguf` (Q4_0, Q4_1, Q6_K, Q8_0, Q4_K) or `.safetensors` |
| The text encoder: Gemma 4 12B with the LTX 2.5 projections | `.safetensors`, also int8 |
| The LTX 2.5 video VAE | `.safetensors` |

Open the model in the Model files panel and press **Run this model**. The tokenizer is inside the text encoder, so nothing is downloaded.

## Time and memory

On a laptop RTX 2050 (4 GB), 8 steps:

| | 256 px, 17 frames | 384 px, 9 frames |
|---|---|---|
| A new prompt | 28 s | the same |
| The video | about 100 s | about 95 s |
| Peak GPU memory | 2.4 GB | 2.4 GB |

The first video after loading takes about 3 minutes, because the model file is read from disk. Loading takes about 10 s. The process uses about 15 GB of RAM, most of it the model file itself. With edits in the Stack the video is made twice, so it takes twice as long.

## Frames

- A video has **9, 17, 25, 33, 41 or 49 frames**, at 24 per second.
- The model does not work on single frames. It works on **latent frames**: the first holds frame 0, each further one holds 8 frames. 17 frames are 3 latent frames.
- So the maps on the blocks are the same for the 8 frames of one latent frame.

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

In an image transformer the prompt and the picture are one list of tokens. Here the blocks hold the video only, and the prompt comes in through its own attention layer, `attn2`. So:

- There is one more place to edit: **`cross_out`**, what the prompt adds to the video.
- The position `text` does not exist. Positions are `image` (the whole video) or numbers, latent frame by latent frame.

An experiment to try: make "A red fox walks through fresh snow, daylight" at 256 px, 17 frames, seed 0. Then scale `cross_out` to 0 in blocks 20–35 and make it again. In our run the fox was gone and the video showed something unrelated, a person talking. So for this prompt and seed, those 16 blocks carry much of what the prompt says.

## Good to know

- The distilled model runs without guidance, so there is no negative prompt.
- The output has not been compared with the official pipeline. What is tested: the sampling loop equals a plain loop on a tiny model, and the unpacked weights equal the `gguf` package.
- Word maps of a video are coarse: at 256 px a latent frame has only 8 × 8 squares.

## Not yet

- Starting from a picture, sound, and the upscaler.
- Training an SAE, a VAE or a transcoder on these blocks.
