"""VAE and LoRA tools on pictures (docs/PLAN_JOIN.md, 2.0.2): tiny random UNets and a tiny random Qwen-Image transformer,
CPU only, no downloads.
Run:  .venv\\Scripts\\python -m pytest tests/test_picture_vae_lora.py -q
"""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("diffusers")

from intr_wrkbnch import tools  # noqa: E402,F401
from intr_wrkbnch.core import datasets as Ds  # noqa: E402
from intr_wrkbnch.core import db, dit, registry  # noqa: E402
from intr_wrkbnch.core import diffusion as D  # noqa: E402
from intr_wrkbnch.core import image_lora as IL  # noqa: E402
from intr_wrkbnch.core import lora as LR  # noqa: E402
from intr_wrkbnch.core import picture_acts as PA  # noqa: E402
from intr_wrkbnch.core import pictures as PI  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.sae import load_artifact  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from test_dit import files  # noqa: E402,F401
from test_picture_sae import dirs  # noqa: E402,F401
from test_picture_sae import PROMPTS  # noqa: E402

TEXTS = ["a red cat", "a dog", "a red dog", "a cat", "red", "a dog and a cat", "a red red cat", "cat dog"]


@pytest.fixture(params=["text", "plain", "dit"])
def model(request):
    """name, the point of the VAE, and short settings for the tools' picture fields."""
    STACK.clear()
    LR.remove()
    if "pvl_texts" not in {d["name"] for d in Ds.list_all()}:
        Ds.add_inline("pvl_texts", "corpus", "\n".join(TEXTS))
    if request.param == "dit":
        source = request.getfixturevalue("files")["model"]
        if SESSION.source != source:
            SESSION.load(source, device="cpu", dtype="float32", run=True)
        dit.reset()
        yield {"name": "dit", "point": (1, "resid_post"), "kw": {"steps": 2, "size": 256, "guidance": 1.0}}
    else:
        source = request.getfixturevalue("dirs")[request.param]
        if SESSION.source != source:
            SESSION.load(source, device="cpu")
        D.reset()
        text = request.param == "text"
        layer = next(i for i, u in enumerate(SESSION.unet_units()) if u["label"] == ("D0.0" if text else "D1.0"))
        yield {"name": request.param, "point": (layer, "block_out"), "kw": {"steps": 2, "guidance": 1.0} if text else {"steps": 2}}
    STACK.clear()
    LR.remove()


def tool(tool_name, **inputs):
    spec = registry.TOOLS[tool_name]
    spec.check_kind()
    ctx = registry.Ctx()
    res = spec.fn(spec.Inputs(**inputs), ctx) or {}
    for done in ctx.cleanup:
        done()
    json.dumps(res, allow_nan=False, default=lambda x: x.tolist())
    return res


def prompt(m):
    return "" if m["name"] == "plain" else "a red cat"


def shot(m, **kw):
    return PI.render(prompt(m), seed=1, **{**m["kw"], **kw})


def train(m, **kw):
    layer, site = m["point"]
    return tool("train_vae", layer=layer, in_site=site, dataset="pvl_texts", n_texts=3, max_tokens=600, d_lat=4, hidden=16,
                steps=30, batch=32, confirm=True, **kw)


def test_train_sweep_stack_and_the_pad(model):
    m, (layer, site) = model, model["point"]
    est = tool("train_vae", layer=layer, in_site=site, dataset="pvl_texts", n_texts=3, max_tokens=600, steps=30)
    assert est["data"]["estimate"]
    res = train(m)
    aid, data = res["artifacts"][0], res["data"]
    if m["name"] == "dit":
        assert data["change_replace"] >= 0 and data["noise_err_zero"] > 0 and "picture change" in res["text"]
        assert db.get_artifact(aid)["meta"]["modality"] == "dit"
    else:
        assert data["rel_err_zero" if m["name"] == "plain" else "change_zero"] > 0
    sweep = tool("vae_size_sweep", layer=layer, in_site=site, dataset="pvl_texts", n_texts=2, max_tokens=300, sizes="2,4",
                 hidden=8, steps=10, batch=16, confirm=True)
    assert sweep["data"]["sizes"] == [2, 4]

    base = shot(m).picture
    tool("stack_vae", vae=aid)
    assert STACK.stack[0].positions == ("image" if m["name"] == "dit" else "all")
    assert not np.array_equal(shot(m).picture, base)
    STACK.clear()
    assert np.array_equal(shot(m).picture, base)

    # steering: coefficient 0 changes nothing
    vae = load_artifact(aid, "cpu", types=("vae",))
    zero = Intervention("vae_steer", layer, site, "image" if m["name"] == "dit" else "all",
                        {"tc": vae, "direction": torch.ones(4), "coef": 0.0})
    assert np.array_equal(shot(m, extra=[zero]).picture, base)

    traj = tool("vae_trajectory", vae=aid, prompts="a red cat\na dog", seeds="0,1", **m["kw"])
    paths = traj["data"]["paths"]
    assert len(paths) == (2 if m["name"] == "plain" else 4) and len(paths[0]["latent"]) == 2
    tool("vae_trajectory", vae=aid, prompts="a red cat", place="1,1", **m["kw"])

    cmp_ = tool("compare_coders", vae=aid, dataset="pvl_texts", pictures=3, max_tokens=300)
    assert {"VAE", "PCA"} <= set(cmp_["data"]["methods"]) and cmp_["data"]["change_zero"] > 0
    if m["name"] == "plain":
        return
    sides = {"source": "two prompts", "prompt_a": "a red cat", "prompt_b": "a dog"}
    steer = tool("vae_steer", vae=aid, strengths="-1,1", prompts="a cat", pictures=1, add_to_stack=1.0, **sides, **m["kw"])
    assert len(steer["data"]["rows"]) == 4 and STACK.stack[0].kind == "vae_steer"
    STACK.clear()
    kw = {"vae": aid, "prompt": "a red cat", "grid": 5, "seed": 1, **sides, **m["kw"]}
    res = registry.TOOLS["latent_map"].fn(registry.TOOLS["latent_map"].Inputs(**kw), registry.Ctx())
    d = res["data"]
    assert d["kind"] == "latent_map_picture" and d["methods"]["latent"]["change"][2][2] == 0
    assert max(map(max, d["methods"]["latent"]["change"])) > 0
    run = db.insert("INSERT INTO runs(tool,inputs,stack,model,status,started) VALUES(?,?,?,?,?,?)",
                    ("latent_map", "{}", "[]", SESSION.source, "done", 0))
    path = db.DATA / "runs" / f"{run}.json"
    db.write_text_atomic(path, json.dumps(res))
    db.q("UPDATE runs SET result_path=? WHERE id=?", (str(path), run))
    assert tool("latent_pick", run=run)["data"]["change"] == 0
    assert tool("latent_pick", run=run, x=4, method="plain")["data"]["change"] > 0
    tool("latent_pick", run=run, x=1, what="add to Stack")
    assert STACK.stack[0].kind == "vae_steer"


def adapter(m, path, seed=0):
    """A LoRA file on two Linear layers, named as files for the model name them; -> (path, {module: (down, up)})."""
    g = torch.Generator().manual_seed(seed)
    if m["name"] == "dit":
        names, pre = ["transformer_blocks.1.attn.to_q", "transformer_blocks.1.img_mlp.out"], "diffusion_model."
    else:
        attn = "down_blocks.0.attentions.0.transformer_blocks.0."
        names, pre = [attn + "attn1.to_q", attn + "attn2.to_k"], "unet."
    w, sd = {}, {}
    for n in names:
        mod = SESSION.model.get_submodule(n)
        w[n] = down, up = torch.randn(2, mod.in_features, generator=g) * .3, torch.randn(mod.out_features, 2, generator=g) * .3
        sd |= {f"{pre}{n}.lora_A.weight": down, f"{pre}{n}.lora_B.weight": up}
    save_file(sd, str(path))
    return str(path), w


def test_lora_import_apply_compare(model, tmp_path):
    m = model
    if m["name"] == "plain":
        with pytest.raises(ValueError):
            registry.TOOLS["lora_import"].check_kind()
        return
    base = shot(m).latent
    file, w = adapter(m, tmp_path / "a.safetensors", seed=len(m["name"]))
    res = tool("lora_import", source=file)
    aid = res["data"]["loras"][0]
    assert res["data"]["reports"][0]["n_unet"] == 2 and not res["data"]["reports"][0]["unmatched"]
    tool("lora_apply", lora=aid, strength=0.0)
    assert torch.equal(shot(m).latent, base)
    tool("lora_apply", action="strength", lora=aid, strength=1.0)
    hooked = shot(m).latent
    assert not torch.equal(hooked, base)

    mods = {n: SESSION.model.get_submodule(n) for n in w}
    if m["name"] == "dit":                  # hooks on compressed weights: the same layer output as the merged matrix
        x = torch.randn(3, mods["transformer_blocks.1.attn.to_q"].in_features)
        mod, (down, up) = mods["transformer_blocks.1.attn.to_q"], w["transformer_blocks.1.attn.to_q"]
        with torch.no_grad():
            got = mod(x)
            tool("lora_apply", action="remove", lora=aid)
            torch.testing.assert_close(got, torch.nn.functional.linear(x, mod.weight + up @ down), atol=1e-4, rtol=1e-4)
    else:
        tool("lora_apply", action="remove", lora=aid)
        old = {n: p.weight.detach().clone() for n, p in mods.items()}
        with torch.no_grad():
            for n, (down, up) in w.items():
                mods[n].weight += up @ down
        SESSION._pipe.cache.clear()
        merged = shot(m).latent
        with torch.no_grad():
            for n, p in mods.items():
                p.weight.copy_(old[n])
        torch.testing.assert_close(hooked, merged, atol=1e-4, rtol=1e-4)
    assert not LR.ACTIVE and torch.equal(shot(m).latent, base)

    cmp_ = tool("lora_compare", loras=str(aid), prompts="a red cat\na dog", **m["kw"])
    assert len(cmp_["plots"]) == 2 and cmp_["data"]["loras"][aid]["picture_change"] > 0 and not LR.ACTIVE


def test_distil(model, monkeypatch):
    m = model
    if m["name"] == "plain":
        with pytest.raises(ValueError):
            registry.TOOLS["distil_stack"].check_kind()
        return
    if m["name"] == "dit":
        with pytest.raises(ValueError, match="cannot be trained here"):
            tool("distil_stack")
        return
    unit = m["point"][0]
    STACK.add(Intervention("scale", unit, "attn_out", "all", {"factor": 3.0}))
    kw = dict(train_dataset="pvl_texts", anchor_dataset="pvl_texts", n_train=3, anchor_weight=0.1, rank=4, alpha=8.0,
              steps=150, lr=1e-2, batch=2, denoise_steps=2, guidance=1.0)
    from intr_wrkbnch.tools import train as T
    real, used = T._items, {}
    monkeypatch.setattr(T, "_items", lambda *a: used.setdefault(a[-1], a[1]) and real(*a))
    assert tool("distil_stack", **kw)["data"]["trainable_params"] > 0
    assert not set(used["anchor pictures"]) & set(used["edited pictures"])          # one dataset for both: other rows
    if "pvl_anchor" not in {d["name"] for d in Ds.list_all()}:
        Ds.add_inline("pvl_anchor", "corpus", "\n".join(["a house", "a tree", "a green house", "a tall tree"]))
    res = tool("distil_stack", confirm=True, **{**kw, "anchor_dataset": "pvl_anchor"})
    ev, aid = res["data"]["eval"], res["artifacts"][0]
    assert ev["edit_vs_lora"] < ev["edit_vs_base"]
    STACK.clear()
    base = shot(m).latent
    tool("lora_apply", lora=aid)
    assert not torch.equal(shot(m).latent, base)
    tool("lora_apply", action="remove", lora=aid)
    assert torch.equal(shot(m).latent, base)


def test_prompts_and_picture_settings_reach_the_data(model, monkeypatch):
    m, (layer, site) = model, model["point"]
    if m["name"] == "plain":
        return
    if "pvl_other" not in {d["name"] for d in Ds.list_all()}:
        Ds.add_inline("pvl_other", "corpus", "\n".join(["a house", "a tree", "a green house", "a tall tree"]))
    seen, real = [], PA.collect

    def spy(prompts, pairs, **kw):
        out = real(prompts, pairs, **kw)
        seen.append((list(prompts), kw, out[0]))
        return out
    monkeypatch.setattr(PA, "collect", spy)
    kw = dict(layer=layer, in_site=site, n_texts=2, max_tokens=300, steps=10, denoise_steps=3, size=m["kw"].get("size", 0),
              guidance=1.0, record="1")
    count = lambda: len(db.q("SELECT id FROM artifacts"))
    before = count()
    for data in ("pvl_texts", "pvl_texts", "pvl_other"):
        assert tool("train_vae", dataset=data, **kw)["data"]["eval_sec"] > 0
    assert count() == before
    (p1, got, x1), (_, _, x2), (p3, _, x3) = seen
    assert p1 != p3 and torch.equal(x1, x2) and not torch.equal(x1, x3)
    assert got["steps"] == 3 and got["record"] == [1] and got["guidance"] == 1.0 and got["size"]
