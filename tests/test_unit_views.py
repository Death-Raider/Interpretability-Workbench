"""The neuron / weight inspector endpoints (unit_tokens, tensor_top) on tiny random models: Llama, Gemma 4 and Qwen3-MoE, on CPU.

    .venv\\Scripts\\python -m pytest tests/test_unit_views.py -q
Skipped if the Qwen3 tokenizer is not in the local HF cache.
"""
import pytest
import torch
from fastapi import HTTPException

TOK = "Qwen/Qwen3-0.6B"
DIMS = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            vocab_size=151936, tie_word_embeddings=False)


def _save(out, model_cls, cfg, tok, norm):
    """Random model + tokenizer; the named norm gets a random weight (fresh norms are all ones, which would hide a missing scale)."""
    torch.manual_seed(0)
    m = model_cls(cfg)
    with torch.no_grad():
        for layer in m.model.layers:
            getattr(layer, norm).weight.uniform_(.2, 3.0)
    m.save_pretrained(out)
    tok.save_pretrained(out)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    import transformers as T
    try:
        tok = T.AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{TOK} tokenizer is not in the local HF cache ({type(e).__name__})")
    out = {k: str(tmp_path_factory.mktemp(f"tiny_{k}")) for k in ("llama", "gemma", "moe")}
    _save(out["llama"], T.LlamaForCausalLM, T.LlamaConfig(**DIMS), tok, "post_attention_layernorm")
    _save(out["gemma"], T.Gemma4ForCausalLM, T.Gemma4TextConfig(**DIMS, hidden_size_per_layer_input=32, vocab_size_per_layer_input=151936,
                                                              layer_types=["sliding_attention", "full_attention"]), tok, "post_feedforward_layernorm")
    _save(out["moe"], T.Qwen3MoeForCausalLM, T.Qwen3MoeConfig(**DIMS, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
                                                              decoder_sparse_step=1, mlp_only_layers=[]), tok, "post_attention_layernorm")
    return out


@pytest.fixture
def load(iwb, dirs):
    def go(kind):
        from intr_wrkbnch.core.session import SESSION
        if SESSION.source != dirs[kind] or SESSION.model is None:
            iwb.run("load_model", source=dirs[kind], device="cpu", dtype="float32")
        return SESSION
    return go


def _by_hand(S, layer, unit, norm=None, k=8):
    block = S.layers[layer]
    v = block.mlp.down_proj.weight[:, unit].detach()
    if norm:
        v = v * getattr(block, norm).weight.detach()
    scores = S.unembed.weight.detach() @ v
    return scores.topk(k), (-scores).topk(k)


def _check(S, got, layer, unit, norm):
    from intr_wrkbnch.tools.inspect_tools import _tok
    hi, lo = _by_hand(S, layer, unit, norm)
    assert got["norm"] == pytest.approx(float(S.layers[layer].mlp.down_proj.weight[:, unit].detach().norm()), rel=1e-5)
    assert [x["v"] for x in got["top"]] == pytest.approx(hi.values.tolist(), rel=1e-4)
    assert [x["v"] for x in got["bottom"]] == pytest.approx((-lo.values).tolist(), rel=1e-4)
    assert [x["t"] for x in got["top"]] == [_tok(i) for i in hi.indices]
    assert [x["t"] for x in got["bottom"]] == [_tok(i) for i in lo.indices]


def test_unit_tokens_llama_ignores_the_pre_mlp_norm(load):
    from intr_wrkbnch import server
    S = load("llama")
    got = server.model_unit_tokens(layer=1, unit=5)
    assert got["layer"] == 1 and got["unit"] == 5
    _check(S, got, 1, 5, None)
    wrong, _ = _by_hand(S, 1, 5, "post_attention_layernorm")
    assert [x["v"] for x in got["top"]] != pytest.approx(wrong.values.tolist(), rel=1e-4)


def test_unit_tokens_gemma4_includes_the_post_mlp_norm(load):
    from intr_wrkbnch import server
    S = load("gemma")
    got = server.model_unit_tokens(layer=0, unit=7)
    _check(S, got, 0, 7, "post_feedforward_layernorm")
    assert "post_feedforward_layernorm" in got["note"]
    bare, _ = _by_hand(S, 0, 7, None)
    assert [x["v"] for x in got["top"]] != pytest.approx(bare.values.tolist(), rel=1e-4)


def _is_400(**kw):
    from intr_wrkbnch import server
    with pytest.raises(HTTPException) as e:
        server.model_unit_tokens(**kw)
    assert e.value.status_code == 400 and e.value.detail


def test_unit_tokens_bad_inputs(load):
    load("llama")
    for kw in (dict(layer=2, unit=0), dict(layer=-1, unit=0), dict(layer=0, unit=128), dict(layer=0, unit=-1), dict(layer=0, unit=0, site="attn_heads")):
        _is_400(**kw)
    load("moe")
    _is_400(layer=0, unit=0)


def _check_top(got, m, k=8):
    """m = the 2-D matrix the endpoint should have looked at."""
    R, C = m.shape
    assert got["view"] == [R, C]
    best = m.abs().reshape(-1).topk(k)
    assert [abs(v) for _, _, v in got["weights"]] == pytest.approx(best.values.tolist(), rel=1e-6)
    assert [r * C + c for r, c, _ in got["weights"]] == best.indices.tolist()
    assert all(v == pytest.approx(float(m[r, c]), rel=1e-6) for r, c, v in got["weights"])
    for key, dim, mid in (("rows", 1, "row_median"), ("cols", 0, "col_median")):
        norms = m.double().norm(dim=dim)
        want = norms.topk(min(k, norms.numel()))
        assert [i for i, _ in got[key]] == want.indices.tolist()
        assert [v for _, v in got[key]] == pytest.approx(want.values.tolist(), rel=1e-5)
        assert got[mid] == pytest.approx(float(norms.median()), rel=1e-5)
    assert got["mean_abs"] == pytest.approx(float(m.abs().mean()), rel=1e-5)


def test_tensor_top_matrix_and_vector(load):
    from intr_wrkbnch import server
    S = load("llama")
    name = "model.layers.0.mlp.down_proj.weight"
    _check_top(server.model_tensor_top(name=name), S.layers[0].mlp.down_proj.weight.detach())
    vec = S.layers[0].input_layernorm.weight.detach()              # 64 numbers: shown as 8 x 8
    with torch.no_grad():
        vec.copy_(torch.randn(64))
    _check_top(server.model_tensor_top(name="model.layers.0.input_layernorm.weight"), vec.reshape(8, 8))


def test_tensor_top_in_chunks(load):
    """The embedding (151936 x 64 = 9.7M weights) is read in more than one chunk."""
    from intr_wrkbnch import server
    S = load("llama")
    _check_top(server.model_tensor_top(name="model.embed_tokens.weight"), S.embed.weight.detach())


def test_tensor_top_follows_in_place_changes(load):
    from intr_wrkbnch import server
    S = load("llama")
    name = "model.layers.1.mlp.up_proj.weight"
    server.model_tensor_top(name=name)
    w = S.layers[1].mlp.up_proj.weight
    with torch.no_grad():
        w[3, 4] = 99.0
    assert server.model_tensor_top(name=name)["weights"][0] == [3, 4, 99.0]


def test_tensor_top_moe_expert(load):
    from intr_wrkbnch import server
    S = load("moe")
    name, p = next((n, p) for n, p in S.model.named_parameters() if p.dim() == 3 and n.startswith("model.layers.0."))
    for e in (0, 2):
        _check_top(server.model_tensor_top(name=name, expert=e), p[e].detach())
