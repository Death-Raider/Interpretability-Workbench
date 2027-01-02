"""Text-guided (Stable-Diffusion-1.x-style) UNets, on a tiny random pipeline built here.
Run:  .venv\\Scripts\\python -m pytest tests/test_text_unet.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("diffusers")

import intr_wrkbnch.tools  # noqa: E402,F401
from intr_wrkbnch.core import db  # noqa: E402
from intr_wrkbnch.core import diffusion as D  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.registry import JOBS, TOOLS, run_tool as start  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402

PROMPT, NEGATIVE = "a red cat, a dog", "dog"
KW = dict(seed=3, steps=6, prompt=PROMPT, negative=NEGATIVE, guidance=3.0)
LETTERS = "abcdefghijklmnopqrstuvwxyz,"


def save_pipeline(out: Path, mid: bool = True, per_block: int = 1, **unet_kw) -> str:
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
    torch.manual_seed(0)
    words = ["<|startoftext|>", "<|endoftext|>", *LETTERS, *(c + "</w>" for c in LETTERS), "re", "red</w>"]
    vocab = {w: i for i, w in enumerate(words)}
    files = out.parent / f"{out.name}_tok"
    files.mkdir()
    (files / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (files / "merges.txt").write_text("#version: 0.2\nr e\nre d</w>\n", encoding="utf-8")
    tok = CLIPTokenizer(str(files / "vocab.json"), str(files / "merges.txt"))
    tok.model_max_length = 24
    text = CLIPTextModel(CLIPTextConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, max_position_embeddings=24, bos_token_id=0,
                                        eos_token_id=1, pad_token_id=1))
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 8, 8, 8), norm_num_groups=4,
                        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4, sample_size=64)
    args = dict(sample_size=8, in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1,
                norm_num_groups=8, attention_head_dim=2, cross_attention_dim=16, transformer_layers_per_block=per_block,
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"))
    if not mid:
        args["mid_block_type"] = None
    unet = UNet2DConditionModel(**{**args, **unet_kw})
    sched = DDIMScheduler(beta_start=.00085, beta_end=.012, beta_schedule="scaled_linear", clip_sample=False,
                          set_alpha_to_one=False, steps_offset=1)
    StableDiffusionPipeline(vae, text, tok, unet, sched, None, None, requires_safety_checker=False).save_pretrained(out)
    return str(out)


@pytest.fixture(scope="module")
def pipe_dir(tmp_path_factory):
    return save_pipeline(tmp_path_factory.mktemp("sd") / "tiny")


@pytest.fixture(autouse=True)
def model(pipe_dir):
    STACK.clear()
    if SESSION.source != pipe_dir:
        SESSION.load(pipe_dir, device="cpu")
    D.reset()
    yield
    STACK.clear()


def run_tool(name, inputs):
    import time
    res = start(name, inputs)
    if "job" not in res:
        return res
    while JOBS[res["job"]].status == "running":
        time.sleep(.02)
    got = json.loads((db.DATA / "runs" / f"{res['run_id']}.json").read_text(encoding="utf-8"))
    return {**got, "status": JOBS[res["job"]].status}


def ok(name, **inputs):
    res = run_tool(name, inputs)
    assert res["status"] == "done", res.get("error")
    return res


def unit(label):
    return next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == label)


def samp(**kw):
    return D.sample(**{**KW, **kw})


def test_load_info_and_sites():
    info = SESSION.info()
    assert info["kind"] == "unet" and info["text"] and info["size"] == 64 and info["guidance"] == 7.5
    units = {u["label"]: u for u in SESSION.unet_units()}
    assert units["D0.0"]["type"] == "res+attn" and {"attn_out", "attn_heads", "cross_out", "ff_out"} <= set(units["D0.0"]["sites"])
    assert "cross_out" not in units["D1.0"]["sites"] and "M.0" in units
    from intr_wrkbnch.core.structure import structure
    assert "cross_out" in structure()["sites"]
    L = unit("D0.0")
    block = SESSION.layers[L].attn.transformer_blocks[-1]
    assert SESSION.module_for(L, "attn_out") is block.attn1.to_out[0]
    assert SESSION.module_for(L, "cross_out") is block.attn2.to_out[0]
    assert SESSION.module_for(L, "ff_out") is block.ff
    assert all(SESSION.site_dim(s, L) == 32 for s in ("attn_out", "attn_heads", "cross_out", "ff_out"))


@pytest.mark.parametrize("guidance", [3.0, 1.0])
def test_same_picture_as_diffusers(pipe_dir, guidance):
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(pipe_dir)
    pipe.set_progress_bar_config(disable=True)
    want = pipe(PROMPT, negative_prompt=NEGATIVE, num_inference_steps=6, guidance_scale=guidance, output_type="pt",
                generator=torch.Generator("cpu").manual_seed(3)).images
    run = samp(guidance=guidance, keep=True)
    got = D.pictures(run.xs[-1]) / 2 + .5
    assert got.shape == want.shape == (1, 3, 64, 64)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    assert (run.neg is None) == (guidance == 1)


def test_scale_by_one_and_edits_from_a_step():
    base = samp()
    L = unit("D0.0")
    for site in ("attn_out", "cross_out", "ff_out"):
        assert torch.equal(samp(extra=[Intervention("scale", L, site, "all", {"factor": 1.0})]).xs, base.xs)
        late = samp(extra=[Intervention("scale", L, site, "all", {"factor": 5.0}, steps=[3, 4, 5])])
        assert torch.equal(late.xs[:4], base.xs[:4]) and not torch.equal(late.xs[4], base.xs[4]), site
    for part in ("attn", "block"):
        off = samp(extra=[Intervention("bypass", L, "attn_out", "all", {"part": part})])
        assert not torch.equal(off.xs, base.xs)


def test_without_cross_attention_the_prompt_does_not_matter():
    other = dict(prompt="zebra", guidance=1.0)
    assert not torch.equal(samp(guidance=1.0).xs, samp(**other).xs)
    off = [Intervention("scale", l, "cross_out", "all", {"factor": 0.0})
           for l, u in enumerate(SESSION.unet_units()) if "cross_out" in u["sites"]]
    assert torch.equal(samp(guidance=1.0, extra=off).xs, samp(**other, extra=off).xs)


def test_word_maps_are_the_attention_probabilities():
    run = samp(keep=True)
    assert run.words == ["a", "red", "cat", ",", "a", "dog"]
    assert run.spans[1] == [2] and run.spans[2] == [3, 4, 5]
    L, step = unit("D0.0"), 2
    block = SESSION.layers[L].attn.transformer_blocks[0]
    seen = {}
    h = block.attn2.register_forward_pre_hook(lambda m, a, k: seen.update(h=a[0], e=k["encoder_hidden_states"]),
                                              with_kwargs=True)
    D.call(run, run.xs[step], run.timesteps[step])
    h.remove()
    a = block.attn2
    q, k = (m(x)[0].reshape(x.shape[1], a.heads, -1).transpose(0, 1) for m, x in ((a.to_q, seen["h"]), (a.to_k, seen["e"])))
    probs = (q @ k.transpose(1, 2) / q.shape[-1] ** .5).softmax(-1).mean(0)          # (HW, T)
    want = torch.stack([probs[:, s].sum(-1) for s in run.spans]).reshape(6, 8, 8)
    torch.testing.assert_close(D.word_attention(step, [L], list(range(6)))[0], want.detach())

    res = ok("word_maps", blocks=str(L), at=str(step))
    assert res["data"]["words"] == run.words and res["data"]["blocks"] == [L]
    torch.testing.assert_close(torch.tensor(res["data"]["maps"]), want.detach())
    assert [r[1] for r in res["table"]["rows"]] == run.words
    every = ok("word_maps", words="cat,dog")["data"]
    assert every["words"] == ["cat", "dog"] and np.array(every["maps"]).shape == (2, 8, 8)
    assert every["blocks"] == [l for l, u in enumerate(SESSION.unet_units()) if "cross_out" in u["sites"]]


def test_tools():
    res = ok("text_to_image", prompt=PROMPT, negative=NEGATIVE, steps=4, guidance=2.0)
    assert res["data"]["size"] == 64 and res["data"]["guidance"] == 2.0 and len(res["plots"]) == 1
    st = D.state()
    assert (st["prompt"], st["negative"], st["guidance"], st["words"][2]) == (PROMPT, NEGATIVE, 2.0, "cat")
    ok("stack_add", kind="scale", layers=str(unit("D0.0")), site="cross_out", factor=0)
    res = ok("text_to_image", prompt=PROMPT, size=256, steps=3)
    assert res["data"]["rms_difference"] > 0 and res["data"]["guidance"] == 7.5
    ok("text_to_image", prompt=PROMPT, negative=NEGATIVE, steps=4, guidance=2.0)
    assert "plain" in ok("denoise", steps=3)["plots"][1]["layout"]["title"]["text"]
    assert D.LAST.prompt == PROMPT and D.LAST.negative == NEGATIVE and D.LAST.guidance == 2.0      # the last run's
    ok("step_lens", steps=3, show=2)
    assert ok("dit_step_lens")["data"]["rms_to_final"]
    maps = ok("feature_maps", layer=unit("D0.0"), site="ff_out")
    assert maps["data"]["channels"] and len(maps["plots"][0]["data"][0]["z"]) == 8
    ok("block_scan", steps=2, step_groups=1, part="attn")


def test_server_routes():
    from fastapi.testclient import TestClient
    from intr_wrkbnch.server import app
    c = TestClient(app)
    samp(keep=True)
    st = c.get("/api/diffusion/state").json()
    assert st["prompt"] == PROMPT and st["words"][1] == "red"
    assert c.get("/api/diffusion/frame?step=6").content[:4] == b"\x89PNG"
    assert "cross_out" in [x["value"] for x in c.get("/api/choices/sites").json()]
    assert len(c.get("/api/diffusion/maps?step=1").json()["units"]) == SESSION.n_layers


def test_no_mid_block_and_two_transformer_blocks(tmp_path):
    SESSION.load(save_pipeline(tmp_path / "nomid", mid=False, per_block=2), device="cpu")
    assert not [u for u in SESSION.unet_units() if u["stage"] == "mid"]
    L = unit("D0.0")
    assert SESSION.module_for(L, "cross_out") is SESSION.layers[L].attn.transformer_blocks[1].attn2.to_out[0]
    assert D.pictures(samp(keep=True).xs[-1]).shape == (1, 3, 64, 64)
    assert D.word_attention(0, [L], [0]).shape == (1, 1, 8, 8)


@pytest.mark.parametrize("config, message", [
    ({"addition_embed_type": "text_time", "addition_time_embed_dim": 8, "projection_class_embeddings_input_dim": 64},
     "SDXL"), ({"num_class_embeds": 4}, "class-conditional"), ({"in_channels": 9}, "inpainting")])
def test_unsupported(tmp_path, config, message):
    path = save_pipeline(tmp_path / "no", **config)
    before = SESSION.model
    with pytest.raises(ValueError, match=message):
        SESSION.load(path, device="cpu")
    assert SESSION.model is before


def test_text_tools_refuse_an_unconditional_unet(tmp_path):
    from diffusers import UNet2DModel
    UNet2DModel(sample_size=8, block_out_channels=(8, 8), layers_per_block=1, norm_num_groups=4,
                down_block_types=("DownBlock2D",) * 2, up_block_types=("UpBlock2D",) * 2).save_pretrained(tmp_path)
    SESSION.load(str(tmp_path), device="cpu")
    assert "text" not in SESSION.info() and "prompt" not in D.state()
    for name in ("text_to_image", "word_maps", "dit_step_lens"):
        assert TOOLS[name].schema()["text"] and "prompt" in run_tool(name, {})["error"]


def test_text_encoder_residual_route():
    from fastapi.testclient import TestClient
    from intr_wrkbnch.server import app
    samp(keep=True)
    got = TestClient(app).get("/api/parts/text/resid").json()
    assert got["tokens"][got["word"]] != "<|endoftext|>" and len(got["layers"]) == 2
    pipe = SESSION._pipe
    ids = pipe.tokenizer(PROMPT, padding="max_length", max_length=pipe.tokenizer.model_max_length, return_tensors="pt").input_ids
    with torch.no_grad():
        own = pipe.text_encoder(ids, output_hidden_states=True).hidden_states[-1][0, got["word"]]
    assert got["layers"][-1]["n"] == own.numel()
    assert got["layers"][-1]["norm"] == pytest.approx(float(own.norm()), rel=1e-5)


def test_default_word_is_the_prompts_last_word():
    from intr_wrkbnch.core.parts import _last_word
    chat = ["<|im_start|>", "user", "\n", "a", " wooden", " tab", "le", "<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"]
    assert _last_word(chat, "a wooden table.") == 6
    assert _last_word(["<|startoftext|>", "a", "red", "cat", "<|endoftext|>"], "a red cat") == 3
    assert _last_word(["<|im_start|>", "a", "\n"], "") == 1
