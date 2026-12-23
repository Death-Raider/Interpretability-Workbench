# Verification: vision-language models

The first LLaVA support (ROADMAP.md, steps L0-L1) checked against plain Hugging Face `transformers` on
`llava-hf/llava-interleave-qwen-0.5b-hf` (SigLIP encoder + Qwen2 0.5B, 24 layers), CPU, float32, 2026-12-20.

Prompt: `<image>\nWhat color is the circle? Answer in one word.` in the chat template, with a 400x300 picture of a
red circle on white. One image = 729 tokens (27x27 patch grid), labelled `<img 0,0>` ... `<img 26,26>`.

| Check | Result |
|-------|--------|
| Input ids: workbench `encode` vs the HF processor | identical |
| Logits at every position, workbench vs HF | max abs diff 0.0, same argmax everywhere |
| Tools that build input ids themselves (pixels supplied by the session's pre-hook) vs the processor path | max abs diff 0.0 |
| Logit lens at the last layer vs the model's logits | max abs diff 0.0 |
| Greedy generation, 8 tokens | HF `'Red'`, workbench `'Red'` |
| Text-only prompt on the same model | `' Paris.'` for "The capital of France is" |

The sections below compare all four families (LLaVA, InternVL, Qwen-VL, Gemma 4) with plain Hugging Face. [VISION.md](VISION.md)
describes the vision-encoder tools. 7B LLaVA (step L6) is still unchecked: it needs a GPU pod.

Rerun: `.venv\Scripts\python tests/verify/verify_llava.py <scratch dir>`


## OpenGVLab/InternVL3-1B-hf (2026-12-21)

Device `cpu`, dtype `float32`, tolerance 0.001. Command: `python tests/verify/verify_llava.py <scratch> --model OpenGVLab/InternVL3-1B-hf --device cpu --dtype float32`

```
EXPECTED image tokens: not derivable from the config (merged/tiled encoder); will count the processor's image-token ids
PROMPT TEXT '<|im_start|>user\n<IMG_CONTEXT>\nWhat color is the circle? Answer in one word.<|im_end|>\n<|im_start|>assistant\n'
EXPECTED image tokens (counted in HF input ids, id 151667 ): 256
HF class InternVLForConditionalGeneration | n input ids 278
LOAD {'class': 'InternVLForConditionalGeneration', 'n_layers': 24, 'd_model': 896, 'n_heads': 14, 'vlm': True, 'image_token': '<IMG_CONTEXT>'}
SET Image set: red_circle.png. Put <IMG_CONTEXT> in a prompt where the image goes, e.g. "<IMG_CONTEXT>\nWhat is in this picture?". One image = 258 tokens (16x16 patch grid).
PROMPT TEXT identical (workbench format_prompt vs HF side): True
TOKENS 278 | image tokens found 256 | expected 256 | first/last ['<img 0,0>'] ['<img 15,15>']
SAME INPUT IDS True
LOGITS max|diff| vs HF 0.0 | argmax same at every position: True
HOOK path max|diff| 0.0
LENS last layer == logits: 0.0
GEN HF        : 'Red'
GEN workbench : 'Red'
TEXT ONLY     : ' Paris. It is the largest'
PASS: OpenGVLab/InternVL3-1B-hf cpu float32 | max|logit diff| 0 (tol 0.001) | prompt text=ok, input ids=ok, image tokens=ok, argmax=ok, logit diff < 0.001=ok, greedy text=ok
```


## llava-hf/llava-interleave-qwen-0.5b-hf (2026-12-21)

Device `cpu`, dtype `float32`, tolerance 0.001. Command: `python tests/verify/verify_llava.py <scratch> --model llava-hf/llava-interleave-qwen-0.5b-hf --device cpu --dtype float32`

```
EXPECTED image tokens: 384 px / patch 14 = 27x27 = 729 (no CLS in this encoder) -> 729
NOTE: list-style content adds image wrapper tokens; using it for both sides (workbench fed the formatted text)
PROMPT TEXT '<|im_start|>user\n<image>\nWhat color is the circle? Answer in one word.<|im_end|>\n<|im_start|>assistant\n'
HF class LlavaForConditionalGeneration | n input ids 749
LOAD {'class': 'LlavaForConditionalGeneration', 'n_layers': 24, 'd_model': 1024, 'n_heads': 16, 'vlm': True, 'image_token': '<image>'}
SET Image set: red_circle.png. Put <image> in a prompt where the image goes, e.g. "<image>\nWhat is in this picture?". One image = 729 tokens (27x27 patch grid).
PROMPT TEXT identical (workbench format_prompt vs HF side): True
TOKENS 749 | image tokens found 729 | expected 729 | first/last ['<img 0,0>'] ['<img 26,26>']
SAME INPUT IDS True
LOGITS max|diff| vs HF 0.0 | argmax same at every position: True
HOOK path max|diff| 0.0
LENS last layer == logits: 0.0
GEN HF        : 'Red'
GEN workbench : 'Red'
TEXT ONLY     : ' Paris.'
PASS: llava-hf/llava-interleave-qwen-0.5b-hf cpu float32 | max|logit diff| 0 (tol 0.001) | prompt text=ok, input ids=ok, image tokens=ok, argmax=ok, logit diff < 0.001=ok, greedy text=ok
```


## Qwen/Qwen3-VL-2B-Instruct (2026-12-21)

Device `cpu`, dtype `float32`, tolerance 0.001. Command: `python tests/verify/verify_llava.py <scratch> --model Qwen/Qwen3-VL-2B-Instruct --device cpu --dtype float32`

```
EXPECTED image tokens: not derivable from the config (merged/tiled encoder); will count the processor's image-token ids
NOTE: list-style content adds image wrapper tokens; using it for both sides (workbench fed the formatted text)
PROMPT TEXT '<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What color is the circle? Answer in one word.<|im_end|>\n<|im_start|>assistant\n'
EXPECTED image tokens (counted in HF input ids, id 151655 ): 144
HF class Qwen3VLForConditionalGeneration | n input ids 165
LOAD {'class': 'Qwen3VLForConditionalGeneration', 'n_layers': 28, 'd_model': 2048, 'n_heads': 16, 'vlm': True, 'image_token': '<|image_pad|>'}
SET Image set: red_circle.png. Put <|image_pad|> in a prompt where the image goes, e.g. "<|image_pad|>\nWhat is in this picture?". One image = 144 tokens (12x12 patch grid).
PROMPT TEXT identical (workbench format_prompt vs HF side): True
TOKENS 165 | image tokens found 144 | expected 144 | first/last ['<img 0,0>'] ['<img 11,11>']
SAME INPUT IDS True
LOGITS max|diff| vs HF 0.0 | argmax same at every position: True
HOOK path max|diff| 0.0
LENS last layer == logits: 0.0
GEN HF        : ' red'
GEN workbench : ' red'
TEXT ONLY     : ' Paris, and the capital of'
PASS: Qwen/Qwen3-VL-2B-Instruct cpu float32 | max|logit diff| 0 (tol 0.001) | prompt text=ok, input ids=ok, image tokens=ok, argmax=ok, logit diff < 0.001=ok, greedy text=ok
```


## google/gemma-4-E2B-it (2026-12-21)

Device `cpu`, dtype `float32`, tolerance 0.001. Command: `python tests/verify/verify_llava.py <scratch> --model google/gemma-4-E2B-it --device cpu --dtype float32`

```
EXPECTED image tokens: not derivable from the config (merged/tiled encoder); will count the processor's image-token ids
NOTE: list-style content adds image wrapper tokens; using it for both sides (workbench fed the formatted text)
PROMPT TEXT '<bos><|turn>user\n<|image|>What color is the circle? Answer in one word.<turn|>\n<|turn>model\n'
EXPECTED image tokens (counted in HF input ids, id 258880 ): 256
HF class Gemma4ForConditionalGeneration | n input ids 278
LOAD {'class': 'Gemma4ForConditionalGeneration', 'n_layers': 35, 'd_model': 1536, 'n_heads': 8, 'vlm': True, 'image_token': '<|image|>'}
SET Image set: red_circle.png. Put <|image|> in a prompt where the image goes, e.g. "<|image|>\nWhat is in this picture?". One image = 258 tokens.
PROMPT TEXT identical (workbench format_prompt vs HF side): True
TOKENS 278 | image tokens found 256 | expected 256 | first/last ['<img 0>'] ['<img 255>']
SAME INPUT IDS True
LOGITS max|diff| vs HF 0.0 | argmax same at every position: True
HOOK path max|diff| 0.0
LENS last layer == logits: 0.0
GEN HF        : 'Red'
GEN workbench : 'Red'
TEXT ONLY     : ' France is France is France is'
PASS: google/gemma-4-E2B-it cpu float32 | max|logit diff| 0 (tol 0.001) | prompt text=ok, input ids=ok, image tokens=ok, argmax=ok, logit diff < 0.001=ok, greedy text=ok
```
