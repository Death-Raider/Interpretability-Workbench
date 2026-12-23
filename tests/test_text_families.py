"""Text model families: the workbench must agree with plain transformers on tiny random models (CPU, fp32, no downloads).

Every model is built from its config with the cached Qwen/Qwen3-0.6B tokenizer (as conftest.py does for the tiny LLaVA),
saved to a temp folder and loaded twice: through iwb.run("load_model") and as a plain transformers model. The plain model
is edited with independent hooks (tests/verify/verify_text.py).
"""
from types import SimpleNamespace

import pytest
import torch

from conftest import TOK
# the plain-HF side: hooks that know nothing about the workbench's own module lookup (also used on real models)
from verify.verify_text import _hf_hook, _hf_logits, _layers, _site

D, NH, NL = 32, 4, 2
PROMPT = "The capital of France is"
BASE = dict(hidden_size=D, intermediate_size=64, num_hidden_layers=NL, num_attention_heads=NH, num_key_value_heads=2,
            tie_word_embeddings=False, initializer_range=0.15, pad_token_id=151643, bos_token_id=151643,
            eos_token_id=151645)
HD = dict(BASE, head_dim=12)               # head_dim != d / n_heads, fewer key/value heads
MOE = dict(num_experts_per_tok=2)

FAMILIES = {
    "llama": ("llama", HD),
    "mistral": ("mistral", HD),
    "qwen2": ("qwen2", BASE),
    "qwen3": ("qwen3", HD),
    "gemma2": ("gemma2", dict(HD, query_pre_attn_scalar=12, final_logit_softcapping=2.0)),
    "gemma3": ("gemma3_text", dict(HD, query_pre_attn_scalar=12, final_logit_softcapping=2.0,
                                   layer_types=["full_attention", "sliding_attention"])),
    "smollm3": ("smollm3", dict(HD, layer_types=["full_attention"] * NL)),
    "olmo2": ("olmo2", HD),
    "phi3": ("phi3", BASE),
    "granite": ("granite", dict(HD, logits_scaling=3.0, residual_multiplier=0.5, embedding_multiplier=4.0,
                                attention_multiplier=0.2)),
    "gpt2": ("gpt2", dict(n_embd=D, n_layer=NL, n_head=NH, n_inner=64, initializer_range=0.15,
                          bos_token_id=151643, eos_token_id=151645)),
    "gpt_neox": ("gpt_neox", dict({k: v for k, v in BASE.items() if k != "num_key_value_heads"},
                                  use_parallel_residual=True)),
    "opt": ("opt", dict(hidden_size=D, ffn_dim=64, num_hidden_layers=NL, num_attention_heads=NH, word_embed_proj_dim=D,
                        init_std=0.15, pad_token_id=151643, bos_token_id=151643, eos_token_id=151645)),
    "mixtral": ("mixtral", dict(HD, num_local_experts=4, **MOE)),
    "qwen3_moe": ("qwen3_moe", dict(HD, num_experts=4, moe_intermediate_size=48, decoder_sparse_step=1,
                                    mlp_only_layers=[], **MOE)),
}
MOES = ("mixtral", "qwen3_moe")            # no single MLP down projection: the neuron tools must say so


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module", params=list(FAMILIES))
def fam(request, iwb, tmp_path_factory):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{TOK} tokenizer is not in the local HF cache ({type(e).__name__})")
    name = request.param
    kind, kw = FAMILIES[name]
    out = str(tmp_path_factory.mktemp(name))
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, vocab_size=len(tok), **kw)).save_pretrained(out)
    tok.save_pretrained(out)
    iwb.run("load_model", source=out, device="cpu", dtype="float32")
    from intr_wrkbnch.core.session import SESSION
    hf = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="eager").eval()
    ids = SESSION.encode(PROMPT)["input_ids"]
    return {"name": name, "hf": hf, "ids": ids, "S": SESSION, "iwb": iwb}


def _close(a, b, what, tol=1e-4):
    d = float((a.float() - b.float()).abs().max())
    assert d < tol, f"{what}: max diff {d:.3g}"


# ---------------------------------------------------------------- numbers
def test_logits_captures_and_lens(fam):
    from intr_wrkbnch.core import gen
    S, hf, ids = fam["S"], fam["hf"], fam["ids"]
    keys = [(l, s) for l in range(NL) for s in ("resid_pre", "resid_post", "attn_out", "mlp_out")]
    logits, cap, _ = gen.forward(PROMPT, capture=keys)
    _close(logits, _hf_logits(hf, ids), "logits, empty stack")
    with torch.no_grad():
        ref = hf(input_ids=ids, output_hidden_states=True, use_cache=False)
        for l in range(NL):
            post = cap[(l, "resid_post")]
            if l == NL - 1:                                    # HF's last hidden state is after the final norm
                post = S.final_norm(post[None])[0]
            _close(post, ref.hidden_states[l + 1][0], f"resid_post L{l}")
            scale = getattr(S.cfg, "residual_multiplier", 1.0)  # Granite adds scale * (module output)
            total = cap[(l, "resid_pre")] + scale * (cap[(l, "attn_out")] + cap[(l, "mlp_out")])
            _close(total, cap[(l, "resid_post")], f"resid_pre + attn + mlp, L{l}")
        _close(S.logits_from_resid(cap[(NL - 1, "resid_post")]), logits, "logit lens, last layer")


def test_edits_match_independent_hooks(fam):
    from intr_wrkbnch.core import gen
    from intr_wrkbnch.core.hooks import Intervention
    S, hf, ids, name = fam["S"], fam["hf"], fam["ids"], fam["name"]
    base = _hf_logits(hf, ids)
    sites = ["resid_pre", "resid_post", "attn_out", "mlp_out", "mlp_in", "attn_heads", "mlp_neurons"]
    if name in MOES:
        sites.remove("mlp_neurons")
        with pytest.raises(ValueError, match="mixture-of-experts"):
            S.module_for(1, "mlp_neurons")
    for site in sites:
        for kind, params, fn in (("zero", {}, lambda h: h * 0), ("scale", {"factor": 2.5}, lambda h: h * 2.5)):
            got = gen.forward(PROMPT, extra=[Intervention(kind, 0, site, "all", dict(params))])[0]
            ref = _hf_logits(hf, ids, [(0, site, fn)])
            post = hasattr(_layers(hf)[0], "post_feedforward_layernorm")
            if not (post and site in ("attn_heads", "mlp_neurons") and kind == "scale"):     # the post-norm undoes a plain rescaling
                assert float((ref - base).abs().max()) > 1e-3, f"{kind} {site}: the edit does nothing"
            _close(got, ref, f"{kind} {site}")
    # a transcoder edit reads at mlp_in and writes at mlp_out, two different modules on post-norm models and OPT
    tc = SimpleNamespace(cfg={"layer": 0, "in_site": "mlp_in", "out_site": "mlp_out"}, encode=lambda x: x, decode=lambda z, x: x * 0)
    got = gen.forward(PROMPT, extra=[Intervention("tc_replace", 0, "mlp_out", "all", {"tc": tc})])[0]
    _close(got, _hf_logits(hf, ids, [(0, "mlp_out", lambda h: h * 0)]), "transcoder replace")
    hd = S.head_dim

    def head_off(h):
        h = h.clone()
        h[..., hd:2 * hd] = 0
        return h
    got = gen.forward(PROMPT, extra=[Intervention("ablate_heads", 0, "attn_heads", "all", {"heads": [1]})])[0]
    _close(got, _hf_logits(hf, ids, [(0, "attn_heads", head_off)]), "head 1 off")


def test_generate_and_batches_with_an_edit(fam):
    from intr_wrkbnch.core import gen
    from intr_wrkbnch.core.hooks import Intervention
    S, hf, ids = fam["S"], fam["hf"], fam["ids"]
    for site in ("resid_post", "mlp_out"):
        iv = Intervention("scale", 0, site, "all", {"factor": 3.0})
        h = _hf_hook(hf, 0, site, lambda x: x * 3.0)
        try:
            out = hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=6,
                              pad_token_id=S.tok.pad_token_id)
        finally:
            h.remove()
        assert gen.generate(PROMPT, 6, extra=[iv]) == S.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    # left-padded batch = one text at a time, also for "last"
    iv = Intervention("scale", 0, "mlp_out", "last", {"factor": 3.0})
    texts = [PROMPT, "Hi"]
    one = torch.stack([gen.last_logits([t], extra=[iv])[0] for t in texts])
    _close(gen.last_logits(texts, extra=[iv]), one, "batched edit", 1e-3)


def test_weight_edit(fam):
    from intr_wrkbnch.core import gen
    S, hf, ids, iwb = fam["S"], fam["hf"], fam["ids"], fam["iwb"]
    mod = _site(hf, 1, "attn_heads")[0]
    pname = next(n for n, m in hf.named_modules() if m is mod) + ".weight"
    iwb.run("stack_weight_edit", param=pname, edits="0,1,2.0; 3,2,-1.5")
    old = mod.weight.detach().clone()
    try:
        with torch.no_grad():
            mod.weight[0, 1] += 2.0
            mod.weight[3, 2] -= 1.5
        _close(gen.forward(PROMPT)[0], _hf_logits(hf, ids), "weight edit")
        iwb.stack.clear()
        iwb.run("stack_weight_mask", param=pname, threshold=0.1)
        with torch.no_grad():
            mod.weight.copy_(old * (old.abs() >= 0.1))
        _close(gen.forward(PROMPT)[0], _hf_logits(hf, ids), "weight mask")
    finally:
        with torch.no_grad():
            mod.weight.copy_(old)
        iwb.stack.clear()
    _close(gen.forward(PROMPT)[0], _hf_logits(hf, ids), "after clearing")


def test_structure_weight_names(fam):
    from intr_wrkbnch.core.structure import structure
    S = fam["S"]
    st = structure()
    n = 0
    for node in (st["embed"], st["final_norm"], st["unembed"]):
        for k in node["params"]:
            S.model.get_parameter(f"{node['name']}.{k}")
    for L in st["layers"]:
        for top in L["modules"]:
            for node in [top] + top["children"]:
                for k in node["params"]:
                    S.model.get_parameter(S.real_name(f"model.layers.{L['index']}.{node['name']}.{k}"))
                    n += 1
        assert len(L["adds_after"]) == 2, L["adds_after"]
    assert n
    assert S.site_dim("attn_heads") == S.n_heads * S.head_dim
    if fam["name"] not in MOES:
        assert S.site_dim("mlp_neurons") == 64
    assert any(m.get("moe") for m in st["layers"][0]["modules"]) == (fam["name"] in MOES)


# ---------------------------------------------------------------- tools
def test_tools_run(fam):
    iwb = fam["iwb"]
    pair = dict(clean="The sky is", corrupt="The sun is", target=" blue", foil=" red")
    one = dict(prompt=PROMPT, target=" Paris", foil=" Rome")
    iwb.run("logit_lens", prompt=PROMPT, target=" Paris")
    iwb.run("attention", prompt=PROMPT, layer=1)
    iwb.run("layer_stats", prompt=PROMPT)
    iwb.run("activation_patching", **pair)
    iwb.run("attribution_patching", **pair)
    iwb.run("head_ablation_scan", **one, mode="mean", mean_texts=2, mean_dataset="contrast_sentiment")
    if fam["name"] in MOES:
        with pytest.raises(Exception, match="mixture-of-experts"):
            iwb.run("neuron_attribution", **one, top_k=3)
    else:
        iwb.run("neuron_attribution", **one, top_k=3)
    iwb.run("make_direction", source="two prompts", layer=1, name=f"fam_{fam['name']}")
    iwb.run("steer_curve", direction="random", layers="0-1", push_to_stack=False, max_new_tokens=3)
    iwb.stack.push("scale", layers=1, site="mlp_out", factor=2.0)
    iwb.run("edit_effect", prompt=PROMPT)
    iwb.stack.clear()


def test_circuit_graph_heads_add_up_to_the_attention_output(fam):
    """Each head's share must sum to what attention really adds to the stream, also behind Gemma's post-attention norm."""
    if fam["name"] not in ("llama", "qwen3", "gemma2", "gemma3"):
        pytest.skip("one plain and one post-norm design are enough")
    from intr_wrkbnch.core.hooks import STACK
    from intr_wrkbnch.tools import circuit_graph as G
    S, ids = fam["S"], fam["ids"]
    out = G._sender_outputs(ids)
    with torch.no_grad(), STACK.run(capture=[(l, "attn_out") for l in range(NL)]) as cap:
        S.model(input_ids=ids)
    for l in range(NL):
        _close(sum(out[f"L{l}.H{h}"] for h in range(NH)), cap[(l, "attn_out")][0][0].float(), f"heads of L{l}")
    want = "pre_feedforward_layernorm" if "gemma" in fam["name"] else "post_attention_layernorm"
    assert all(m is getattr(L, want) for (_, m), L in zip(G._norm_mods()[0], S.layers))
    fam["iwb"].run("circuit_graph", clean="The sky is", corrupt="The sun is", target=" blue", foil=" red", verify=3)


def test_neuron_writes_uses_the_real_post_mlp_scale(fam):
    if fam["name"] not in ("llama", "gemma2", "gemma3", "olmo2"):
        pytest.skip("covers the plain and the post-norm designs")
    from intr_wrkbnch import server
    S = fam["S"]
    L = S.layers[1]
    norm = getattr(L, "post_feedforward_layernorm", None)
    if norm is not None:
        with torch.no_grad():
            norm.weight.add_(torch.linspace(0.1, 0.9, D))        # not the all-equal scale of a fresh model
    v = L.mlp.down_proj.weight[:, 3].detach()
    if norm is not None:
        v = v * (norm.weight.detach() + (1 if "gemma" in fam["name"] else 0))
    server._UNIT_CACHE.clear()
    r = server.model_unit_tokens(1, 3)
    assert r["top"][0]["v"] == pytest.approx(float((S.unembed.weight @ v).max()), rel=1e-3)
