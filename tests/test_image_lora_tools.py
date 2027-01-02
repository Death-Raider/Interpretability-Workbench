"""Image LoRAs through the LoRA tools (lora_import, lora_apply) on a tiny random text-guided pipeline. No downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_image_lora_tools.py -q
"""
import json

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("diffusers")

from test_text_unet import PROMPT, SESSION, D, Intervention, STACK, db, ok, run_tool, save_pipeline, samp, unit  # noqa: E402

from intr_wrkbnch.core import image_lora as IL  # noqa: E402
from intr_wrkbnch.core import lora as LR  # noqa: E402
from intr_wrkbnch.core import persist, text_unet  # noqa: E402

ATTN = "down_blocks.0.attentions.0.transformer_blocks.0."
UNET = [ATTN + "attn2.to_k", ATTN + "attn1.to_out.0", "down_blocks.0.attentions.0.proj_in", "down_blocks.0.resnets.0.conv1"]
TE = ["encoder.layers.0.self_attn.q_proj", "encoder.layers.1.mlp.fc1"]
T2I = dict(prompt=PROMPT, steps=4, guidance=2.0, seed=5)


@pytest.fixture(scope="module")
def pipe_dir(tmp_path_factory):
    return save_pipeline(tmp_path_factory.mktemp("sd") / "tiny")


@pytest.fixture(autouse=True)
def model(pipe_dir):
    STACK.clear()
    LR.remove()
    if SESSION.source != pipe_dir:
        SESSION.load(pipe_dir, device="cpu")
    D.reset()
    yield
    STACK.clear()
    LR.remove()


def modules(which):
    m = SESSION.model if which == "unet" else SESSION._pipe.text_encoder
    named = dict(m.named_modules())
    return {n.removeprefix("text_model."): v for n, v in named.items()}


def weights(seed, unet=UNET, te=TE, r=2):
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.randn(*s, generator=g) * 0.3
    out = {}
    for which, names in (("unet", unet), ("te", te)):
        for n in names:
            m = modules("unet" if which == "unet" else "text_encoder")[n]
            if isinstance(m, torch.nn.Linear):
                out[which, n] = rand(r, m.in_features), rand(m.out_features, r)
            else:
                out[which, n] = rand(r, m.in_channels, *m.kernel_size), rand(m.out_channels, r, 1, 1)
    return out


def lora_file(path, w, form):
    sd = {}
    for (which, name), (down, up) in w.items():
        full = ("text_model." if which == "te" else "") + name
        if form == "kohya":
            base = f"lora_{which}_{full.replace('.', '_')}"
            sd |= {f"{base}.lora_down.weight": down, f"{base}.lora_up.weight": up, f"{base}.alpha": torch.tensor(1.0)}
        else:                                           # PEFT, alpha = rank
            base = f"{'unet' if which == 'unet' else 'text_encoder'}.{full}"
            sd |= {f"{base}.lora_A.weight": down, f"{base}.lora_B.weight": up}
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path))
    return str(path)


def merge(w, scale):
    """Add the weight change to the live weights; returns the undo."""
    old = []
    for (which, name), (down, up) in w.items():
        p = modules("unet" if which == "unet" else "text_encoder")[name].weight
        old.append((p, p.detach().clone()))
        with torch.no_grad():
            p += scale * (up.flatten(1) @ down.flatten(1)).reshape(p.shape)
    SESSION._pipe.cache.clear()

    def undo():
        with torch.no_grad():
            for p, o in old:
                p.copy_(o)
        SESSION._pipe.cache.clear()
    return undo


def picture():
    ok("text_to_image", **T2I)
    return D.LAST.xs.clone()


def close(a, b):
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("form, scale", [("kohya", 0.5), ("peft", 1.0)])
def test_import_apply_off(tmp_path, form, scale):
    w = weights(1)
    base = picture()
    res = ok("lora_import", source=lora_file(tmp_path / f"{form}.safetensors", w, form))
    rep = res["data"]["reports"][0]
    assert (rep["format"], rep["ranks"], rep["n_unet"], rep["n_text_encoder"], rep["unmatched"]) == (form, [2], 4, 2, [])
    assert {b["label"] for b in rep["blocks"]} == {"D0.0"} and "D0.0" in res["text"]
    assert not LR.ACTIVE
    aid = res["data"]["loras"][0]
    assert ok("lora_import", source=str(tmp_path / f"{form}.safetensors"))["data"]["loras"] == [aid]
    assert db.get_artifact(aid, "lora")["meta"]["layers"] == [unit("D0.0")]

    assert not D.state()["stale"]
    version = D.state()["version"]
    ok("lora_apply", lora=aid)
    assert D.state()["stale"] and D.state()["version"] > version
    on = picture()
    assert not torch.equal(on, base) and not D.state()["stale"]
    ok("lora_apply", action="disable", lora=aid)
    assert D.state()["stale"] and torch.equal(picture(), base)
    undo = merge(w, scale)
    close(on, picture())
    undo()
    ok("lora_apply", action="enable", lora=aid)
    assert torch.equal(picture(), on)
    ok("lora_apply", action="remove", lora=aid)
    assert torch.equal(picture(), base)


def test_two_at_once_and_strength(tmp_path):
    a, b = weights(1), weights(2, te=[])
    ids = [ok("lora_import", source=lora_file(tmp_path / f"{n}.safetensors", w, "peft"))["data"]["loras"][0]
           for n, w in (("a", a), ("b", b))]
    ok("lora_apply", lora=ids[0])
    ok("lora_apply", lora=ids[1], strength=-0.5)
    got = samp().xs
    LR.remove()
    SESSION._pipe.cache.clear()
    merge(a, 1.0)
    undo = merge(b, -0.5)
    close(got, samp().xs)
    undo()
    SESSION.load(SESSION.source, device="cpu")          # the merged copy of `a` goes


def test_text_encoder_lora_changes_the_prompt(tmp_path):
    base = text_unet.encode([PROMPT])[0][0]
    ok("lora_import", source=lora_file(tmp_path / "te.safetensors", weights(3, unet=[]), "kohya"), attach=True)
    assert not torch.equal(text_unet.encode([PROMPT])[0][0], base)
    (aid,) = LR.ACTIVE
    ok("lora_apply", action="disable", lora=aid)
    assert torch.equal(text_unet.encode([PROMPT])[0][0], base)


def test_features_and_word_maps_follow_the_lora(tmp_path):
    L = unit("D0.0")
    samp(keep=True)
    maps, out = D.word_attention(2, [L], [1]), D.features(2, [(L, "cross_out")])[(L, "cross_out")]
    ok("lora_import", source=lora_file(tmp_path / "te.safetensors", weights(3, unet=[]), "kohya"), attach=True)
    assert D.state()["stale"]
    assert not torch.equal(D.word_attention(2, [L], [1]), maps)
    assert not torch.equal(D.features(2, [(L, "cross_out")])[(L, "cross_out")], out)     # UNet unchanged: the prompt moved


def test_stack_edits_as_on_merged_weights(tmp_path):
    L, w = unit("D0.0"), weights(1, unet=UNET + [ATTN + "attn2.to_out.0"])
    width = SESSION.site_dim("cross_out", L)
    edits = [Intervention("scale", L, "cross_out", "all", {"factor": 3.0}),
             Intervention("ablate_dir", L, "attn_out", "all", {"vector": torch.ones(width)}),
             Intervention("add", L, "block_out", "all", {"vector": torch.ones(width), "coef": 0.7}),
             Intervention("ablate_heads", L, "attn_heads", "all", {"heads": [0], "mode": "zero"})]
    aid = ok("lora_import", source=lora_file(tmp_path / "s.safetensors", w, "peft"))["data"]["loras"][0]
    LR.apply(aid)
    got = samp(extra=edits).xs
    LR.remove()
    plain = samp(extra=edits).xs
    merge(w, 1.0)
    close(got, samp(extra=edits).xs)
    assert not torch.allclose(got, plain)
    SESSION.load(SESSION.source, device="cpu")


def test_peft_folder_and_wrong_files(tmp_path):
    (tmp_path / "adapter").mkdir()
    lora_file(tmp_path / "adapter" / "adapter_model.safetensors", weights(1, te=[]), "peft")
    (tmp_path / "adapter" / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4}))
    ok("lora_import", source=str(tmp_path / "adapter"), attach=True)
    (handle,) = LR.ACTIVE.values()
    assert handle.n_params() > 0
    assert IL.parse(db.get_artifact(next(iter(LR.ACTIVE)), "lora")["path"], SESSION.model).entries[0].scale == 2.0
    save_file({"model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(2, 4),
               "model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(4, 2)}, str(tmp_path / "llm.safetensors"))
    assert "LLM" in run_tool("lora_import", {"source": str(tmp_path / "llm.safetensors")})["error"]
    text = db.add_artifact("text lora", "lora", "some/llm", {"modules": []}, "")
    assert "does not fit" in run_tool("lora_apply", {"lora": text})["error"]


def test_unload_and_restore(tmp_path, pipe_dir):
    aid = ok("lora_import", source=lora_file(tmp_path / "u.safetensors", weights(4), "kohya"))["data"]["loras"][0]
    persist.enable()
    try:
        ok("lora_apply", lora=aid, strength=0.5)
        on = samp().xs
        persist.flush()
        old = SESSION.model
        SESSION.unload()
        assert not LR.ACTIVE and not any(m._forward_hooks for m in old.modules())
        SESSION.load(pipe_dir, device="cpu")
        assert persist.restore()["loras"] == 1 and LR.ACTIVE[aid].strength == 0.5
        assert torch.equal(samp().xs, on)
    finally:
        persist.disable()


def test_refused_on_an_unconditional_unet(tmp_path):
    from diffusers import UNet2DModel
    UNet2DModel(sample_size=8, block_out_channels=(8, 8), layers_per_block=1, norm_num_groups=4,
                down_block_types=("DownBlock2D",) * 2, up_block_types=("UpBlock2D",) * 2).save_pretrained(tmp_path)
    SESSION.load(str(tmp_path), device="cpu")
    for name in ("lora_import", "lora_apply"):
        assert "takes no prompt" in run_tool(name, {})["error"]
    assert "language models" in run_tool("lora_compare", {})["error"]
