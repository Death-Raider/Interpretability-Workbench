"""Image-model LoRAs (core/image_lora.py) on a tiny random UNet2DConditionModel and CLIPTextModel. No downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_image_lora.py -q
"""
import copy
import json

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("diffusers")

from intr_wrkbnch.core import image_lora as IL  # noqa: E402

# one module of each kind
LIN = "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k"
OUT = "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0"
CONV1 = "down_blocks.0.attentions.0.proj_in"
CONV3 = "down_blocks.0.resnets.0.conv1"
STRIDE = "down_blocks.0.downsamplers.0.conv"
MID = "up_blocks.0.resnets.0.conv1"
UNET = [LIN, OUT, CONV1, CONV3, STRIDE, MID]
TE = ["encoder.layers.0.self_attn.q_proj", "encoder.layers.0.self_attn.out_proj", "encoder.layers.0.mlp.fc1"]


@pytest.fixture(scope="module")
def models():
    from diffusers import UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel
    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8,
                                cross_attention_dim=32, attention_head_dim=8,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D")).eval()
    te = CLIPTextModel(CLIPTextConfig(vocab_size=99, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, bos_token_id=0, eos_token_id=1, pad_token_id=1)).eval()
    return unet, te


def module(models, which, name):
    named = dict(models[which == "te"].named_modules())
    return named[name] if name in named else named[name.removeprefix("text_model.")]


def weights(models, seed=1, r=3, mid_on=(MID,)):
    """{(which, name): (down, up, mid, alpha)}"""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.randn(*s, generator=g) * 0.3
    out = {}
    for which, names in (("unet", UNET), ("te", TE)):
        for n in names:
            m, mid = module(models, which, n), None
            if isinstance(m, torch.nn.Linear):
                down, up = rand(r, m.in_features), rand(m.out_features, r)
            elif n in mid_on:
                down, up = rand(r, m.in_channels, 1, 1), rand(m.out_channels, r + 1, 1, 1)
                mid = rand(r + 1, r, *m.kernel_size)
            else:
                down, up = rand(r, m.in_channels, *m.kernel_size), rand(m.out_channels, r, 1, 1)
            out[which, n] = down, up, mid, 2.0
    return out


def write(w, form, alpha=True):
    """The same LoRA in one naming form."""
    sd = {}
    for (which, name), (down, up, mid, a) in w.items():
        te = which == "te"
        full = ("text_model." if te else "") + name
        prefix = "text_encoder" if te else "unet"
        parts = {"down": down, "up": up, "mid": mid}
        if form == "kohya":
            base = f"lora_{'te' if te else 'unet'}_{full.replace('.', '_')}"
            keys = {k: f"{base}.lora_{k}.weight" for k in parts}
        elif form == "peft":
            base = f"{prefix}.{full}"
            keys = {"down": f"{base}.lora_A.weight", "up": f"{base}.lora_B.weight", "mid": f"{base}.lora.mid.weight"}
        elif form == "diffusers":
            base = f"{prefix}.{full}"
            tag = "lora_linear_layer" if te else "lora"
            keys = {k: f"{base}.{tag}.{k}.weight" for k in parts}
        else:                                              # "processor": attention only has this older form
            if ".attn" in full:
                head, last = full.removesuffix(".0").rsplit(".", 1)
                base = f"{prefix}.{head}.processor.{last}_lora"
            elif "self_attn" in full:
                head, last = full.rsplit(".", 1)
                base = f"{prefix}.{head}.to_{last.removesuffix('_proj')}_lora"
            else:
                base = f"{prefix}.{full}.lora"
            keys = {k: f"{base}.{k}.weight" for k in parts}
        sd.update({keys[k]: t.clone() for k, t in parts.items() if t is not None})
        if alpha:
            sd[f"{base}.alpha"] = torch.tensor(a)
    return sd


def run(models):
    unet, te = models
    g = torch.Generator().manual_seed(7)
    p = next(unet.parameters())
    with torch.no_grad():
        x = torch.randn(1, 4, 8, 8, generator=g).to(p.dtype)
        ctx = torch.randn(1, 5, 32, generator=g).to(p.dtype)
        ids = torch.tensor([[0, 5, 9, 2, 1]])
        return unet(x, 10, ctx).sample, te(ids).last_hidden_state


def merged(models, parsed, strength=1.0):
    m = copy.deepcopy(models)
    for e in parsed.entries:
        w = module(m, "te" if e.model == "text_encoder" else "unet", e.name).weight
        with torch.no_grad():
            w += IL.delta(e) * strength
    return run(m)


def close(a, b):
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=2e-4, rtol=1e-4)


def same(a, b):
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("name", UNET + TE)
def test_hooks_equal_merged_weights_per_module(models, name):
    which = "te" if name in TE else "unet"
    parsed = IL.parse(write({(which, name): weights(models)[which, name]}, "kohya"), *models)
    base = run(models)
    h = IL.attach(parsed, 0.7)
    try:
        got = run(models)
    finally:
        h.remove()
    assert max((a - b).abs().max() for a, b in zip(got, base)) > 1e-3
    close(got, merged(models, parsed, 0.7))
    same(run(models), base)


def test_strength_enabled_remove_and_two_loras(models):
    base = run(models)
    p1 = IL.parse(write(weights(models, 1), "kohya"), *models)
    p2 = IL.parse(write(weights(models, 2, r=2, mid_on=(CONV3,)), "peft"), *models)
    assert not p1.unmatched and not p1.mismatched and len(p1.entries) == len(p2.entries) == len(UNET + TE)
    m = copy.deepcopy(models)                  # before attaching: a deep copy would carry the hooks along
    for p, s in ((p1, 1.0), (p2, 0.5)):
        for e in p.entries:
            with torch.no_grad():
                module(m, "te" if e.model == "text_encoder" else "unet", e.name).weight += s * IL.delta(e)
    only2 = merged(models, p2, 0.5)
    a, b = IL.attach(p1), IL.attach(p2, 0.5)
    close(run(models), run(m))
    a.set_strength(0)
    b.enabled = False
    same(run(models), base)
    b.enabled = True
    close(run(models), only2)
    a.remove()
    b.remove()
    same(run(models), base)
    assert all(not mod._forward_hooks for model in models for mod in model.modules())
    with pytest.raises(ValueError, match="finite"):
        IL.attach(p1, float("nan"))


def test_dtype_change_after_attach(models):
    m = copy.deepcopy(models)
    parsed = IL.parse(write(weights(m), "kohya"), *m)
    want = merged(models, IL.parse(write(weights(models), "kohya"), *models))
    h = IL.attach(parsed)
    for x in m:
        x.double()
    out = run(m)
    assert out[0].dtype == torch.float64
    close([o.float() for o in out], want)
    h.remove()


def test_later_prepended_hook_sees_the_lora(models):
    from intr_wrkbnch.core.hooks import STACK
    parsed = IL.parse(write({("unet", LIN): weights(models)["unet", LIN]}, "kohya"), *models)
    mod = parsed.entries[0].module
    x = torch.randn(1, mod.in_features)
    base = mod(x)
    h = IL.attach(parsed)
    seen = []
    tap = STACK._output_hook(mod, lambda m, i, o: seen.append(o.detach()))
    mod(x)
    tap.remove()
    h.remove()
    torch.testing.assert_close(seen[0] - base, x @ IL.delta(parsed.entries[0]).T)


@pytest.mark.parametrize("alpha", [True, False])
def test_every_naming_form_parses_the_same(models, alpha, tmp_path):
    w = weights(models, mid_on=())
    ref = None
    for form in ("kohya", "peft", "diffusers", "processor"):
        path = tmp_path / f"{form}.safetensors"
        save_file(write(w, form, alpha), str(path))
        p = IL.parse(path, *models)
        assert not p.unmatched and not p.mismatched, (form, p.unmatched, p.mismatched)
        assert p.format == {"processor": "diffusers"}.get(form, form)
        got = {(e.model, e.name): (e.down, e.up, e.scale, e.rank) for e in p.entries}
        assert {s for *_, s, _ in got.values()} == {2 / 3 if alpha else 1.0}
        ref = ref or got
        assert got.keys() == ref.keys()
        for k in got:
            assert torch.equal(got[k][0], ref[k][0]) and torch.equal(got[k][1], ref[k][1]) and got[k][2:] == ref[k][2:]


def test_alpha_from_diffusers_metadata(models, tmp_path):
    path = tmp_path / "m.safetensors"
    meta = {"unet.r": 3, "unet.lora_alpha": 6, "unet.alpha_pattern": {"attn2.to_k": 12}}
    save_file(write(weights(models), "peft", alpha=False), str(path), {"lora_adapter_metadata": json.dumps(meta)})
    got = {(e.model, e.name): e.scale for e in IL.parse(path, *models).entries}
    assert got["unet", LIN] == 4 and got["unet", CONV3] == 2 and got["text_encoder", TE[2]] == 1


def test_summary(models):
    p = IL.parse(write(weights(models), "kohya"), *models)
    s = json.loads(json.dumps(IL.summary(p)))
    assert (s["format"], s["ranks"], s["n_unet"], s["n_text_encoder"]) == ("kohya", [3], len(UNET), len(TE))
    e, row = p.entries[0], s["modules"][0]
    assert row["relative"] == pytest.approx((IL.delta(e).norm() / e.module.weight.norm()).item())


def test_unmatched_and_mismatched_are_reported(models):
    sd = write(weights(models), "kohya")
    sd["lora_unet_nowhere.lora_down.weight"] = sd["lora_unet_nowhere.lora_up.weight"] = torch.zeros(2, 2)
    sd["stray"] = torch.zeros(1)
    sd[f"lora_unet_{LIN.replace('.', '_')}.lora_down.weight"] = torch.zeros(3, 5)
    p = IL.parse(sd, *models)
    assert sorted(p.unmatched) == ["lora_unet_nowhere.lora_down.weight", "lora_unet_nowhere.lora_up.weight", "stray"]
    assert [m["module"] for m in p.mismatched] == [LIN] and len(p.entries) == len(UNET + TE) - 1
    only_unet = IL.parse(write(weights(models), "kohya"), models[0])
    assert len(only_unet.entries) == len(UNET) and all(k.startswith("lora_te_") for k in only_unet.unmatched)


@pytest.mark.parametrize("keys, says", [
    (["lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight", "lora_unet_input_blocks_4_1.alpha"], "SDXL"),
    (["lora_unet_double_blocks_0_img_attn_proj.lora_down.weight"], "Flux"),
    (["transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight"], "Flux"),
    (["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"], "LLM"),
    (["lora_unet_mid_block_attentions_0_proj_in.hada_w1_a"], "LoHa"),
    (["lora_unet_mid_block_attentions_0_proj_in.lokr_w1"], "LoKr"),
    (["something"], "not a LoRA"),
])
def test_foreign_files(models, keys, says):
    with pytest.raises(ValueError, match=says):
        IL.parse({k: torch.zeros(2, 2) for k in keys}, *models)


def test_other_refusals(models, tmp_path):
    k = f"lora_unet_{LIN.replace('.', '_')}"
    sd = {f"{k}.lora_down.weight": torch.zeros(2, 1024), f"{k}.lora_up.weight": torch.zeros(32, 2)}
    with pytest.raises(ValueError, match="other shapes"):
        IL.parse(sd, *models)
    with pytest.raises(ValueError, match="DoRA"):
        IL.parse({**sd, f"{k}.dora_scale": torch.zeros(1)}, *models)
    with pytest.raises(ValueError, match="safetensors"):
        IL.parse(tmp_path / "x.ckpt", *models)


def test_against_diffusers_loader(models):
    pytest.importorskip("peft")
    w = {k: v for k, v in weights(models, mid_on=()).items() if k[0] == "unet"}
    sd = write(w, "peft", alpha=False)
    alphas = {f"unet.{n}.alpha": a for (_, n), (*_, a) in w.items()}
    other = copy.deepcopy(models)
    other[0].load_lora_adapter(dict(sd), prefix="unet", network_alphas=alphas)
    parsed = IL.parse(write(w, "peft"), *models)
    h = IL.attach(parsed)
    try:
        got = run(models)
    finally:
        h.remove()
    close(got, run(other))
