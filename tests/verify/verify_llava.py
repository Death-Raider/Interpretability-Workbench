"""Workbench vs plain Hugging Face on a LLaVA-style vision-language model.

Usage (from the repo root):
    .venv\\Scripts\\python tests/verify/verify_llava.py <scratch dir> [--model ID] [--device cpu|cuda] [--dtype float32|bfloat16|float16] [--write]

Needs the model in the HF cache (HF_HUB_OFFLINE=1 is set unless you export HF_HUB_OFFLINE=0 yourself).
Order matters for memory: the plain-HF reference (logits, input ids, greedy text) is computed and saved first, then the
HF model is deleted and the CUDA cache emptied, then the workbench loads the model and is compared. One copy at a time.
Prints a final PASS/FAIL line. --write appends a section to docs/VERIFICATION_VLM.md (never overwrites).
"""
import argparse, datetime, gc, os, sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scratch", help="scratch directory (workbench data + the test image)")
ap.add_argument("--model", default="llava-hf/llava-interleave-qwen-0.5b-hf")
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
ap.add_argument("--image", help="image file to use instead of the generated red circle")
ap.add_argument("--write", action="store_true", help="append the results to docs/VERIFICATION_VLM.md")
args = ap.parse_args()

sp, M = args.scratch, args.model
os.makedirs(sp, exist_ok=True)
os.environ.update(WB_MODE="local", WB_DATA=sp + "/wbdata_vlm", WB_DEVICE=args.device, WB_AUTOLOAD="0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.getcwd())
import torch
from PIL import Image, ImageDraw
from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText

DT = getattr(torch, args.dtype)
TOL = 1e-3 if args.dtype == "float32" else 0.1
REPO = Path(__file__).resolve().parents[2]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


if args.image:
    img = Image.open(args.image).convert("RGB")
    img.save(sp + "/red_circle.png")
else:
    img = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(img).ellipse((120, 70, 280, 230), fill=(220, 20, 20))
    img.save(sp + "/red_circle.png")
QUESTION = "What color is the circle? Answer in one word."
Q = None   # set below once the processor's image token is known

# ---------------- 1. plain HF reference (computed first, then freed) ----------------
cfg = AutoConfig.from_pretrained(M)
proc = AutoProcessor.from_pretrained(M)
IMG = getattr(proc, "image_token", None) or "<image>"      # <image> (LLaVA), <IMG_CONTEXT> (InternVL), <|image_pad|> (Qwen-VL)
Q = IMG + "\n" + QUESTION
vc = cfg.vision_config
patch = getattr(proc, "patch_size", None) or getattr(vc, "patch_size", None)
strategy = getattr(proc, "vision_feature_select_strategy", None) or getattr(cfg, "vision_feature_select_strategy", "default")
expected = None
if isinstance(getattr(vc, "image_size", None), int) and isinstance(patch, int):
    side = vc.image_size // patch
    has_cls = "siglip" not in str(getattr(vc, "model_type", ""))      # SigLIP has no CLS token; CLIP does
    keep_cls = has_cls and strategy == "full"
    expected = side * side + (1 if keep_cls else 0)
    say(f"EXPECTED image tokens: {vc.image_size} px / patch {patch} = {side}x{side} = {side * side}"
        f"{' + CLS (strategy full)' if keep_cls else (' (CLS dropped, strategy ' + repr(strategy) + ')' if has_cls else ' (no CLS in this encoder)')}"
        f" -> {expected}")
else:
    say("EXPECTED image tokens: not derivable from the config (merged/tiled encoder); will count the processor's image-token ids")


def chat_text(tok, content):
    kw = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tok.apply_chat_template([{"role": "user", "content": content}], enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template([{"role": "user", "content": content}], **kw)


# Same call the workbench's format_prompt makes (processor.tokenizer, plain-string content).
hf_text = chat_text(proc.tokenizer, Q) if getattr(proc.tokenizer, "chat_template", None) else Q
wb_chat = True
obj = proc if getattr(proc, "chat_template", None) else proc.tokenizer
try:
    list_text = chat_text(obj, [{"type": "image"}, {"type": "text", "text": QUESTION}])
except Exception:
    list_text = None
if QUESTION not in hf_text or IMG not in hf_text:
    # Templates that only take structured content (llava-1.5) silently drop a plain string: build the text with
    # list-style content instead, and feed it to the workbench already formatted (chat=False) so both sides match.
    hf_text = list_text
    wb_chat = False
    say("NOTE: chat template drops plain-string content; using list-style content for both sides (workbench fed the formatted text)")
elif list_text and list_text != hf_text and IMG in list_text:
    # Templates that wrap the image in extra tokens only for list-style content (Qwen-VL <|vision_start|>...): use that form.
    hf_text = list_text
    wb_chat = False
    say("NOTE: list-style content adds image wrapper tokens; using it for both sides (workbench fed the formatted text)")
say("PROMPT TEXT", repr(hf_text))

dev = torch.device(args.device)
ref = AutoModelForImageTextToText.from_pretrained(M, dtype=DT, attn_implementation="eager").to(dev).eval()
enc = proc(text=[hf_text], images=[img], return_tensors="pt").to(dev)
if "pixel_values" in enc:
    enc["pixel_values"] = enc["pixel_values"].to(DT)
with torch.no_grad():
    hf_logits = ref(**enc).logits[0].float().cpu()
    out_hf = ref.generate(**enc, max_new_tokens=8, do_sample=False)
hf_ids = enc["input_ids"][0].cpu().tolist()
if expected is None:
    _tid = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)
    expected = sum(1 for i in hf_ids if i == _tid)
    say("EXPECTED image tokens (counted in HF input ids, id", _tid, "):", expected)
hf_gen = proc.tokenizer.decode(out_hf[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
say("HF class", type(ref).__name__, "| n input ids", len(hf_ids))
del ref, enc, out_hf
gc.collect()
if dev.type == "cuda":
    torch.cuda.empty_cache()
    say("HF model freed; CUDA allocated MB:", round(torch.cuda.memory_allocated() / 2**20))

# ---------------- 2. workbench ----------------
import interpretability_workbench as iwb
from intr_wrkbnch.core.session import SESSION
from intr_wrkbnch.core.gen import format_prompt, forward, generate

info = iwb.run("load_model", source=M, device=args.device, dtype=args.dtype).data
say("LOAD", {k: info.get(k) for k in ("class", "n_layers", "d_model", "n_heads", "vlm", "image_token")})
say("SET", iwb.set_image(sp + "/red_circle.png").text)
wb_in = Q if wb_chat else hf_text
text_same = (format_prompt(Q, chat=True) == hf_text) if wb_chat else True
say("PROMPT TEXT identical (workbench format_prompt vs HF side):", text_same)
logits, _, toks = forward(wb_in, use_stack=False, chat=wb_chat)
import re
img_labels = [t for t in toks if re.fullmatch(r"<img \d+(,\d+)?>", t)]   # not the literal <img> / </img> wrapper tokens
n_img = len(img_labels)
say("TOKENS", len(toks), "| image tokens found", n_img, "| expected", expected, "| first/last", img_labels[:1], img_labels[-1:])

ids_same = hf_ids == SESSION.encode(hf_text)["input_ids"][0].cpu().tolist()
say("SAME INPUT IDS", ids_same)
diff = float((hf_logits - logits).abs().max())
argmax_same = bool((hf_logits.argmax(-1) == logits.argmax(-1)).all())
say("LOGITS max|diff| vs HF", diff, "| argmax same at every position:", argmax_same)
with torch.no_grad():
    hook = SESSION.model(**SESSION.encode(hf_text)).logits[0].float().cpu()
say("HOOK path max|diff|", float((hook - logits).abs().max()))
_, cap, _ = forward(wb_in, use_stack=False, chat=wb_chat, capture=[(SESSION.n_layers - 1, "resid_post")])
lens = SESSION.logits_from_resid(cap[(SESSION.n_layers - 1, "resid_post")].to(SESSION.device)).float().cpu()
say("LENS last layer == logits:", float((lens - logits).abs().max().detach()))
wb_gen = generate(wb_in, max_new_tokens=8, use_stack=False, chat=wb_chat)
say("GEN HF        :", repr(hf_gen))
say("GEN workbench :", repr(wb_gen))
gen_same = hf_gen.strip() == wb_gen.strip()
iwb.set_image(None)
say("TEXT ONLY     :", repr(generate("The capital of France is", max_new_tokens=6, use_stack=False)))

checks = {"prompt text": text_same, "input ids": ids_same, "image tokens": n_img == expected,
          "argmax": argmax_same, f"logit diff < {TOL}": diff < TOL, "greedy text": gen_same}
ok = all(checks.values())
verdict = f"{'PASS' if ok else 'FAIL'}: {M} {args.device} {args.dtype} | max|logit diff| {diff:.3g} (tol {TOL}) | " + \
    ", ".join(f"{k}={'ok' if v else 'FAILED'}" for k, v in checks.items())
say(verdict)

# ---------------- 3. optional write-up ----------------
if args.write:
    doc = REPO / "docs" / "VERIFICATION_VLM.md"
    sec = [f"\n\n## {M} ({datetime.date.today().isoformat()})\n",
           f"Device `{args.device}`, dtype `{args.dtype}`, tolerance {TOL}. Command: "
           f"`python tests/verify/verify_llava.py <scratch> --model {M} --device {args.device} --dtype {args.dtype}`\n",
           "```", *LOG, "```\n"]
    with open(doc, "a", encoding="utf-8") as f:
        f.write("\n".join(sec))
    print("appended to", doc)
sys.exit(0 if ok else 1)
