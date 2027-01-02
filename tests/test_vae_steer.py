"""vae_steer and compare_coders (docs/VAE.md) on a tiny random Llama; the tokenizer is the cached Qwen/Qwen3-0.6B one.
Run:  .venv\\Scripts\\python -m pytest tests/test_vae_steer.py -q
"""
import pytest
import torch

from conftest import TOK
from intr_wrkbnch import tools  # noqa: F401  registers every tool
from intr_wrkbnch.core import db, persist
from intr_wrkbnch.core import vae as V
from intr_wrkbnch.core.gen import generate
from intr_wrkbnch.core.hooks import STACK, Intervention
from intr_wrkbnch.core.sae import SAE, load_artifact
from intr_wrkbnch.core.session import SESSION
from intr_wrkbnch.tools.sae_tools import _new_artifact_dir
from test_vae import PROMPT, identity, logits, run

D = 32


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A loaded tiny model, a corpus, and saved artifacts on layer 1."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig
    try:
        tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{TOK} tokenizer is not in the local HF cache ({type(e).__name__})")
    torch.manual_seed(0)
    path = str(tmp_path_factory.mktemp("tiny"))
    AutoModelForCausalLM.from_config(LlamaConfig(vocab_size=len(tok), hidden_size=D, intermediate_size=64, num_hidden_layers=3,
                                                 num_attention_heads=4, num_key_value_heads=2, initializer_range=0.15,
                                                 tie_word_embeddings=False)).save_pretrained(path)
    tok.save_pretrained(path)
    STACK.clear()
    SESSION.load(path, device="cpu", dtype="float32")
    words = "river city market stone garden winter music letter bridge forest".split()
    run("dataset_paste", name="steer_corpus", kind="corpus",
        text="\n".join(f"the {a} and the {b} near the old {c} number {i}" for i, (a, b, c) in
                       enumerate(zip(words * 9, words[3:] * 12, words[7:] * 25))))
    ids = {}

    def save(kind, name, obj):
        aid, folder = _new_artifact_dir(kind, name, dict(obj.cfg), SESSION.source)
        obj.save(folder)
        ids[name] = aid

    def vae(li, si, lo, so, d=D, n=6):
        torch.manual_seed(1)
        v = V.VAE({"d_in": d, "d_out": d, "d_lat": n, "hidden": 16, "layer": li, "in_site": si, "out_layer": lo, "out_site": so,
                   "outlier_norm": None})
        return v.eval().requires_grad_(False)

    def sae(cls_cfg, n=40):
        g = torch.Generator().manual_seed(2)
        return SAE(torch.randn(D, n, generator=g) * .1, torch.zeros(n), torch.randn(n, D, generator=g) * .1, torch.zeros(D), cls_cfg)

    from intr_wrkbnch.core.sae import Transcoder
    save("vae", "same", vae(1, "resid_post", 1, "resid_post"))
    save("vae", "span", vae(1, "mlp_in", 1, "mlp_out"))
    save("vae", "wide", vae(1, "resid_post", 1, "resid_post", d=D * 2))
    save("sae", "sae", sae({"layer": 1, "site": "resid_post", "activation": "topk", "k": 4}))
    save("sae", "sae0", sae({"layer": 0, "site": "resid_post", "activation": "relu"}))
    save("sae", "vis", sae({"layer": 1, "site": "resid_post", "activation": "relu", "modality": "vision"}))
    g = torch.Generator().manual_seed(3)
    save("transcoder", "tc", Transcoder(torch.randn(D, 40, generator=g) * .1, torch.zeros(40), torch.randn(40, D, generator=g) * .1,
                                        torch.zeros(D), {"layer": 1, "activation": "topk", "k": 4}, torch.zeros(D)))
    yield ids
    STACK.clear()


def steer(v, a, d, positions="all"):
    return Intervention("vae_steer", v.cfg["out_layer"], v.cfg["out_site"], positions, {"tc": v, "direction": d, "coef": a})


def test_hook(made):
    v = load_artifact(made["same"], "cpu", types=("vae",))
    d = torch.randn(v.cfg["d_lat"], generator=torch.Generator().manual_seed(0))
    enc = SESSION.encode(PROMPT)
    key = (1, "resid_post")
    base, cap = logits(enc, capture=[key])
    h = cap[key][0][0]
    zero, cap = logits(enc, [steer(v, 0.0, d)], capture=[key])
    assert torch.equal(zero, base) and torch.equal(cap[key][0][0], h)
    h2 = logits(enc, [steer(v, 2.0, d)], capture=[key])[1][key][0][0]
    mu = v.encode(h)
    assert torch.equal(h2[0], h[0])                                                       # position 0
    assert torch.allclose(h2[1:], (h + v.decode(mu + 2 * d) - v.decode(mu))[1:], atol=1e-5)
    last = logits(enc, [steer(v, 2.0, d, "last")], capture=[key])[1][key][0][0]
    assert torch.equal(last[:-1], h[:-1]) and not torch.equal(last[-1], h[-1])
    lim = float(h[1:].norm(dim=-1).median())
    v.cfg["outlier_norm"] = lim
    left = logits(enc, [steer(v, 2.0, d)], capture=[key])[1][key][0][0]
    v.cfg["outlier_norm"] = None
    assert torch.equal(left[h.norm(dim=-1) > lim], h[h.norm(dim=-1) > lim]) and not torch.equal(left, h)
    with pytest.raises(ValueError, match="same point"):
        logits(enc, [steer(load_artifact(made["span"], "cpu", types=("vae",)), 1.0, d)])


def test_tool_and_stack(made):
    enc = SESSION.encode(PROMPT)
    plain = logits(enc)
    kw = dict(vae=made["same"], source="two prompts", prompt_a="the river and the garden", prompt_b="a letter about winter music",
              prompts="the old city\nthe stone bridge near", strengths="-1,0,2", max_new_tokens=3)
    res = run("vae_steer", **kw)
    rows = res["data"]["rows"]
    assert [(r["strength"], r["method"]) for r in rows] == [(s, m) for s in (-1, 0, 2) for m in ("latent", "plain")]
    for a, b in zip(rows[::2], rows[1::2]):
        assert b["size"] == pytest.approx(a["size"], rel=1e-3, abs=1e-9)
    assert rows[0]["size"] > 0 and rows[2]["size"] == 0 and rows[2]["kl"] == 0 and rows[3]["effect"] == 0
    assert rows[2]["generation"] == res["data"]["unedited"] and set(res["data"]["verdicts"]) == {"toward A", "toward B"}
    assert not STACK.stack and torch.equal(logits(enc), plain)
    assert "log P('city')" in run("vae_steer", **{**kw, "target": "city", "foil": "stone", "positions": "gen"})["data"]["measure"]

    run("vae_steer", **{**kw, "add_to_stack": 3.0})
    assert [i.kind for i in STACK.stack] == ["vae_steer"]
    edited = logits(enc)
    assert not torch.equal(edited, plain)
    sid = run("stack_save", name="steered", safety_eval=False)["artifacts"][0]
    STACK.remove(STACK.stack[0].id)
    assert torch.equal(logits(enc), plain)
    run("stack_load", stack=sid)
    assert torch.equal(logits(enc), edited)
    packed = persist.unpack_item(persist._plain(persist.pack_item(STACK.stack[0])), {})
    STACK.clear()
    assert torch.equal(logits(enc, [packed]), edited)


def test_default_neutral_texts():
    from intr_wrkbnch.tools.vae_steer import VAESteerIn
    assert len(VAESteerIn().prompts.splitlines()) == 8


def test_tool_refusals(made):
    with pytest.raises(ValueError, match="input point = output point"):
        run("vae_steer", vae=made["span"])
    with pytest.raises(ValueError, match="wide"):
        run("vae_steer", vae=made["wide"])
    with pytest.raises(ValueError, match="same mean"):
        run("vae_steer", vae=made["same"], source="two prompts", prompt_a="the city", prompt_b="the city")
    with pytest.raises(ValueError, match="needs a target"):
        run("vae_steer", vae=made["same"], foil="x")


def test_compare_coders(made):
    enc = SESSION.encode(PROMPT)
    plain = logits(enc)
    kw = dict(dataset="steer_corpus", n_texts=40, max_tokens=2000)
    res = run("compare_coders", vae=made["same"], sae=made["sae"], **kw)
    f = res["data"]["methods"]
    assert list(f) == ["VAE", "PCA", "SAE"] and res["data"]["point"] == [1, "resid_post", 1, "resid_post"]
    assert f["PCA"]["numbers_per_token"] == f["VAE"]["numbers_per_token"] == 6 and 0 < f["SAE"]["numbers_per_token"] <= 4
    assert f["SAE"]["parameters"] == 40 * D * 2 + 40 + D and f["PCA"]["parameters"] == D * 6 + D
    assert f["PCA"]["explained_variance"] > f["VAE"]["explained_variance"]               # the VAE here is untrained
    assert all(m["relative_kl"] == pytest.approx(m["kl"] / res["data"]["kl_zero"]) for m in f.values())
    assert "index" in res["text"] and "not readable" in res["text"]
    assert list(run("compare_coders", vae=made["span"], transcoder=made["tc"], **kw)["data"]["methods"]) == ["VAE", "PCA", "transcoder"]
    one = run("compare_coders", sae=made["sae"], **kw)
    assert list(one["data"]["methods"]) == ["SAE"] and "No PCA" in one["text"]
    assert torch.equal(logits(enc), plain) and not STACK.stack


def test_compare_relative_kl_of_zero_is_one(made):
    v = V.zero_map(D, D)
    v.cfg.update(layer=1, in_site="resid_post", out_layer=1, out_site="resid_post")
    aid, folder = _new_artifact_dir("vae", "zero", dict(v.cfg), SESSION.source)
    v.save(folder)
    f = run("compare_coders", vae=aid, dataset="steer_corpus", n_texts=40, max_tokens=2000)["data"]["methods"]
    assert f["VAE"]["relative_kl"] == pytest.approx(1.0, abs=1e-6)


def test_compare_refusals(made):
    def refused(match, **kw):
        with pytest.raises((ValueError, KeyError), match=match):
            run("compare_coders", dataset="steer_corpus", n_texts=40, **kw)
    refused("at least one")
    refused("same pair of points", vae=made["same"], sae=made["sae0"])
    refused("same pair of points", vae=made["same"], transcoder=made["tc"])
    refused("wide", vae=made["wide"])
    refused("vision", sae=made["vis"])
    refused("sae|SAE", sae=made["tc"])
    assert db.get_artifact(made["tc"])["type"] == "transcoder"


def test_identity_vae_steer_is_add_at_every_site(made):
    """With decode = encode = identity the latent edit is exactly h + a*d, at every site, and also while generating."""
    enc = SESSION.encode(PROMPT)
    d = torch.randn(D, generator=torch.Generator().manual_seed(4))
    for site in ("resid_pre", "attn_out", "mlp_in", "mlp_out", "resid_post"):
        v = identity(D, 1, site)
        add = Intervention("add", 1, site, "all", {"vector": d, "coef": 0.5, "keep_sink": True})
        assert torch.allclose(logits(enc, [steer(v, 0.5, d)]), logits(enc, [add]), atol=1e-4), site
        assert torch.equal(logits(enc, [steer(v, 0.0, d)]), logits(enc)), site
    gen = lambda iv: generate(PROMPT, 5, use_stack=False, extra=[iv])
    assert gen(steer(identity(D, 1, "resid_post"), 3.0, d)) == gen(
        Intervention("add", 1, "resid_post", "all", {"vector": d, "coef": 3.0, "keep_sink": True}))
