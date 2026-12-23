# RunPod runbook: LLaVA-1.5 7B check (workbench vs plain Hugging Face)

Goal: show the workbench matches plain `transformers` on `llava-hf/llava-1.5-7b-hf`, then append the result to
`docs/VERIFICATION_VLM.md`. The script computes the HF reference first, frees that model, then loads the workbench,
so only one 7B copy is on the GPU at a time (fp32 needs about 28 GB).

## Pod

- One 48 GB GPU (A40, L40S, RTX A6000) is enough for fp32. 24 GB works with `--dtype bfloat16` (looser tolerance).
- 60 GB container disk (the model is about 14 GB in fp16 files). PyTorch image with CUDA 12.x.

## Steps

```bash
git clone <your repo> interp_workbench && cd interp_workbench   # or upload the project folder
pip install -e .
export HF_HUB_DISABLE_XET=1                                      # Xet stalls on some networks
huggingface-cli download llava-hf/llava-1.5-7b-hf
python tests/verify/verify_llava.py /workspace/scratch \
    --model llava-hf/llava-1.5-7b-hf --device cuda --dtype float32 --write
```

Leave `HF_HUB_OFFLINE` unset or `1` after the download; the script defaults it to `1`.

## Reading the output

- `EXPECTED image tokens: 336 px / patch 14 = 24x24 = 576` must equal `image tokens found 576`.
- `SAME INPUT IDS True`, `argmax same at every position: True`, and `LOGITS max|diff|` below 1e-3 (fp32).
- `GEN HF` and `GEN workbench` give the same text (likely `'Red'`).
- Last line starts with `PASS:` (exit code 0). Any `FAILED` item after `FAIL:` names the check that broke.
- With `--dtype bfloat16` the tolerance is 0.1; report the diff as it is printed.
- A `NOTE: chat template drops plain-string content` line is expected for llava-1.5: both sides then use the same
  list-style prompt text, which the script feeds to the workbench already formatted.

`--write` appends a section titled with the model name and date to `docs/VERIFICATION_VLM.md`; copy that file back.
Stop the pod when done.
