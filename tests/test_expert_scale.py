"""Stack kind `expert_scale` (scale hidden neurons of one MoE expert) and the expert Output view's numbers.

    .venv\\Scripts\\python -m pytest tests/test_expert_scale.py -q

Reference: a copy of the model whose down_proj columns for those neurons are multiplied by the factor.
"""
import base64
import copy

import numpy as np
import pytest
import torch

PROMPT = "The capital of France is"
ATOL = 1e-5                     # float32: (W diag f) a against W a + W ((f - 1) a)
TOK = "Qwen/Qwen3-0.6B"
CACHED = ["Qwen3Moe", "Mixtral", "Olmoe", "Qwen2Moe"]
L, DIMS, FACTORS = 0, [5, 1, 9], [0.0, -1.5, 3.0]


@pytest.fixture(scope="module")
def local_moe(tmp_path_factory):
    """Tiny random Qwen3 MoE (4 experts, top 2, 32 neurons each); layer 1 is dense."""
    import transformers as T
    try:
        tok = T.AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{TOK} tokenizer is not in the local HF cache ({type(e).__name__})")
    out = str(tmp_path_factory.mktemp("tiny_moe"))
    torch.manual_seed(0)
    T.Qwen3MoeForCausalLM(T.Qwen3MoeConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                                           num_key_value_heads=2, head_dim=16, vocab_size=len(tok), num_experts=4,
                                           num_experts_per_tok=2, moe_intermediate_size=32, decoder_sparse_step=1,
                                           mlp_only_layers=[1])).save_pretrained(out)
    tok.save_pretrained(out)
    return out


def _load(iwb, source):
    from intr_wrkbnch.core.hooks import STACK
    from intr_wrkbnch.core.session import SESSION
    try:
        iwb.run("load_model", source=source, device="cpu", dtype="float32")
    except Exception as e:
        pytest.skip(f"{source} is not available offline ({type(e).__name__})")
    STACK.clear()
    return SESSION


@pytest.fixture(scope="module")
def local_gpt_oss(tmp_path_factory, local_moe):
    """Tiny random gpt-oss (its own expert layout); the cached tiny-random one has a smaller vocabulary than its tokenizer."""
    import transformers as T
    tok = T.AutoTokenizer.from_pretrained(local_moe)
    out = str(tmp_path_factory.mktemp("tiny_gpt_oss"))
    torch.manual_seed(0)
    T.GptOssForCausalLM(T.GptOssConfig(hidden_size=64, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                                       num_key_value_heads=2, head_dim=16, vocab_size=len(tok), num_local_experts=4,
                                       num_experts_per_tok=2, pad_token_id=tok.pad_token_id)).save_pretrained(out)
    tok.save_pretrained(out)
    return out


@pytest.fixture
def moe(iwb, local_moe):
    return _load(iwb, local_moe)


def _iv(expert, dims=DIMS, factors=None, factor=None, positions="all", layer=L, **extra):
    from intr_wrkbnch.core.hooks import Intervention
    p = {"expert": expert, "dims": dims, **({"factors": factors} if factors is not None else {"factor": factor}), **extra}
    return Intervention("expert_scale", layer, "mlp_out", positions, p)


def _run(S, ivs=(), prompt_len=None, model=None):
    """(logits, mlp_out of layer L) with exactly these edits; `model`: run this model instead, without edits."""
    from intr_wrkbnch.core.hooks import STACK
    enc = S.encode(PROMPT)
    if model is None:
        with torch.no_grad(), STACK.run(use_stack=False, extra=list(ivs), capture=[(L, "mlp_out")], prompt_len=prompt_len) as cap:
            logits = S.model(**enc).logits
        return logits, cap[(L, "mlp_out")][0]
    got = {}
    h = model.model.layers[L].mlp if hasattr(model.model.layers[L], "mlp") else model.model.layers[L].block_sparse_moe
    handle = h.register_forward_hook(lambda _m, _a, out: got.__setitem__("y", (out[0] if isinstance(out, tuple) else out).detach().float()))
    with torch.no_grad():
        logits = model(**enc).logits
    handle.remove()
    return logits, got["y"]


def _edited(S, edits):
    """A copy of the model with down_proj of expert e scaled: edits = [(e, {neuron: factor})]."""
    from intr_wrkbnch.core.experts import experts_of
    m = copy.deepcopy(S.model)
    ex = m.get_submodule(next(n for n, q in S.model.named_modules() if q is experts_of(L)[0]))
    for e, fs in edits:
        for d, f in fs.items():
            with torch.no_grad():
                if isinstance(ex, torch.nn.ModuleList):
                    ex[e].down_proj.weight[:, d] *= f
                elif hasattr(ex, "gate_up_proj_bias"):          # gpt-oss stores (E, neurons, H)
                    ex.down_proj[e, d, :] *= f
                else:
                    ex.down_proj[e, :, d] *= f
    return m


def _busiest(S):
    """(expert that gets the most tokens of PROMPT in layer L, tokens sent to it, tokens not)."""
    from intr_wrkbnch.core.experts import experts_of
    got = {}
    h = experts_of(L)[0].register_forward_pre_hook(lambda _m, a: got.__setitem__("idx", a[1].clone()))
    _run(S)
    h.remove()
    idx = got["idx"]
    e = int(torch.bincount(idx.flatten()).argmax())
    on = (idx == e).any(-1)
    return e, on


def _check(S, iv_list, edits):
    want = _run(S, model=_edited(S, edits))
    got = _run(S, iv_list)
    plain = _run(S)
    assert torch.allclose(got[1], want[1], atol=ATOL, rtol=ATOL) and torch.allclose(got[0], want[0], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(got[1], plain[1], atol=ATOL * 10, rtol=0), "the edit changed nothing"


def _check_all(S):
    e, on = _busiest(S)
    _check(S, [_iv(e, factors=FACTORS)], [(e, dict(zip(DIMS, FACTORS)))])
    _check(S, [_iv(e, factor=0.0, dims=None)], [(e, {d: 0.0 for d in range(_n(e))})])
    plain, one = _run(S), _run(S, [_iv(e, factor=1.0, dims=None)])
    assert torch.equal(one[0], plain[0]) and torch.equal(one[1], plain[1])
    got = _run(S, [_iv(e, factor=0.0, dims=None)])
    assert torch.equal(got[1][..., ~on, :], plain[1][..., ~on, :]), "tokens that were not sent to the expert changed"


def _n(e):
    from intr_wrkbnch.core.experts import expert_unit
    return expert_unit(L, e).n


@pytest.mark.parametrize("family", CACHED)
def test_equals_edited_down_proj(iwb, family):
    _check_all(_load(iwb, f"hf-internal-testing/tiny-random-{family}ForCausalLM"))


def test_local_equals_edited_down_proj(moe):
    _check_all(moe)


def test_gpt_oss_equals_edited_down_proj(iwb, local_gpt_oss):
    _check_all(_load(iwb, local_gpt_oss))


class _ListExperts(torch.nn.ModuleList):
    """The older layout: one MLP module per expert."""

    def __init__(self, ex):
        n, E, H = ex.down_proj.shape[2], ex.num_experts, ex.down_proj.shape[1]
        mlps = []
        for e in range(E):
            m = torch.nn.Module()
            m.gate_proj, m.up_proj, m.down_proj = (torch.nn.Linear(a, b, bias=False) for a, b in ((H, n), (H, n), (n, H)))
            with torch.no_grad():
                m.gate_proj.weight.copy_(ex.gate_up_proj[e, :n])
                m.up_proj.weight.copy_(ex.gate_up_proj[e, n:])
                m.down_proj.weight.copy_(ex.down_proj[e])
            mlps.append(m)
        super().__init__(mlps)
        self.__dict__["act"] = ex.act_fn               # not a member of the list

    def forward(self, x, idx, w):
        out = torch.zeros_like(x)
        for e, m in enumerate(self):
            tok, k = torch.where(idx == e)
            y = m.down_proj(self.act(m.gate_proj(x[tok])) * m.up_proj(x[tok]))
            out.index_add_(0, tok, y * w[tok, k, None])
        return out


class _SeparateExperts(torch.nn.Module):
    """Stacked, with gate and up as two 3-D parameters."""

    def __init__(self, ex):
        super().__init__()
        n = ex.down_proj.shape[2]
        self.gate_proj = torch.nn.Parameter(ex.gate_up_proj[:, :n].detach().clone())
        self.up_proj = torch.nn.Parameter(ex.gate_up_proj[:, n:].detach().clone())
        self.down_proj = torch.nn.Parameter(ex.down_proj.detach().clone())
        self.act = ex.act_fn

    def forward(self, x, idx, w):
        out = torch.zeros_like(x)
        for e in range(self.down_proj.shape[0]):
            tok, k = torch.where(idx == e)
            a = self.act(x[tok] @ self.gate_proj[e].T) * (x[tok] @ self.up_proj[e].T)
            out.index_add_(0, tok, a @ self.down_proj[e].T * w[tok, k, None])
        return out


@pytest.mark.parametrize("layout", [_ListExperts, _SeparateExperts])
def test_other_layouts(moe, layout):
    block = moe.model.model.layers[L].mlp
    before = _run(moe)[0]
    old = block.experts
    block.experts = layout(old)
    try:
        assert torch.allclose(_run(moe)[0], before, atol=1e-5)
        _check_all(moe)
    finally:
        block.experts = old


@pytest.mark.parametrize("positions", ["last", "prompt", "gen", [0, -1]])
def test_positions(moe, positions):
    e, on = _busiest(moe)
    T = on.shape[0]
    mask = torch.zeros(T, dtype=torch.bool)
    for i in {"last": [T - 1], "prompt": range(3), "gen": range(3, T)}.get(str(positions), [0, 2]):   # [0, -1] with a 3-token prompt
        mask[i] = True
    plain, want = _run(moe, prompt_len=3)[1], _run(moe, model=_edited(moe, [(e, {d: 0.0 for d in range(32)})]))[1]
    got = _run(moe, [_iv(e, factor=0.0, dims=None, positions=positions)], prompt_len=3)[1]
    assert torch.equal(got[0, ~mask], plain[0, ~mask])
    assert torch.allclose(got[0, mask], want[0, mask], atol=ATOL)


def test_image_text_and_keep_sink(moe):
    from intr_wrkbnch.core.hooks import STACK
    STACK._batch, STACK._offset, STACK._sink, STACK._img = 2, 0, torch.tensor([1, 0]), torch.tensor([False, True, False])
    try:
        F = STACK.expert_factors([_iv(0, dims=[1], factor=2.0, positions="image")], 4, 6, "cpu")
        assert F[:, 1].tolist() == [1, 2, 1, 1, 2, 1] and torch.all(F[:, [0, 2, 3]] == 1)
        F = STACK.expert_factors([_iv(0, dims=[1], factor=2.0, keep_sink=True)], 4, 6, "cpu")
        assert F[:, 1].tolist() == [2, 1, 2, 1, 2, 2]
    finally:
        STACK._batch, STACK._sink, STACK._img = 1, None, None


def test_items_compose_as_products_and_experts_are_separate(moe):
    e, _ = _busiest(moe)
    other = (e + 1) % 4
    _check(moe, [_iv(e, dims=[1, 2], factor=0.5), _iv(e, dims=[2, 3], factors=[-2.0, 3.0]), _iv(other, dims=[4], factor=0.0)],
           [(e, {1: 0.5, 2: -1.0, 3: 3.0}), (other, {4: 0.0})])


def test_cached_generation(moe):
    from intr_wrkbnch.core.hooks import STACK
    e, _ = _busiest(moe)
    enc = moe.encode(PROMPT)
    kw = dict(**enc, max_new_tokens=5, do_sample=False, output_logits=True, return_dict_in_generate=True, pad_token_id=0)
    with torch.no_grad():
        want = _edited(moe, [(e, {d: 0.0 for d in range(32)})]).generate(**kw)
        with STACK.run(use_stack=False, extra=[_iv(e, factor=0.0, dims=None)], prompt_len=enc["input_ids"].shape[1]):
            got = moe.model.generate(**kw)
    assert torch.equal(got.sequences, want.sequences)
    assert torch.allclose(torch.stack(got.logits), torch.stack(want.logits), atol=1e-4)


def test_stack_add_errors_and_save_load(moe, iwb):
    from intr_wrkbnch.core.hooks import STACK
    add = lambda **kw: iwb.run("stack_add", **{"kind": "expert_scale", "layers": "0", "expert": 1, "site": "vis_mlp_out", **kw})
    for kw, msg in [(dict(layers="1"), "not a mixture-of-experts"), (dict(layers="0,2"), "exactly one layer"), (dict(layers="9"), "out of range"),
                    (dict(expert=4), "experts 0-3"), (dict(expert=-1), "experts 0-3"), (dict(dims="32"), "neurons 0-31"),
                    (dict(dims="-1"), "neurons 0-31"), (dict(dims="", factors="2"), "needs dims"), (dict(dims="1,2", factors="1,2,3"), "3 factors")]:
        with pytest.raises(Exception, match=msg):
            add(**kw)
    assert STACK.stack == []
    add(dims="3,4", factors="0,2")
    add(factor=0.5, positions="last")
    iwb.stack.push("expert_scale", layers=2, expert=0, dims=[7], factor=2)
    params = [(i.kind, i.layer, i.positions, i.params, i.label) for i in STACK.stack]
    assert params[0][3] == {"expert": 1, "dims": [3, 4], "factors": [0.0, 2.0]} and params[1][3] == {"expert": 1, "dims": None, "factor": 0.5}
    assert all(f"L{p[1]} expert {p[3]['expert']}" in p[4] for p in params)
    before = _run(moe, STACK.stack)[0]
    aid = iwb.run("stack_save", name="experts", safety_eval=False).data["artifact"]
    STACK.clear()
    iwb.run("stack_load", stack=aid)
    assert [(i.kind, i.layer, i.positions, i.params, i.label) for i in STACK.stack] == params
    assert torch.equal(_run(moe, STACK.stack)[0], before)
    STACK.clear()
    pat = iwb.run("stack_save", name="p", pattern='{"kind":"expert_scale","expert":2,"layers":"0","positions":"all","dims":"1,2","factors":"0,3"}')
    assert STACK.stack == []
    iwb.run("stack_load", stack=pat.data["artifact"])
    assert STACK.stack[0].kind == "expert_scale" and STACK.stack[0].params == {"expert": 2, "dims": [1, 2], "factors": [0.0, 3.0]}


def test_unsupported_layout(moe):
    from intr_wrkbnch.core.experts import expert_unit
    ex = moe.model.model.layers[L].mlp.experts
    ex.extra = torch.nn.Parameter(torch.zeros(4, 64))
    try:
        with pytest.raises(ValueError, match="unsupported expert layout"):
            expert_unit(L, 0)
    finally:
        del ex.extra


def _decode(d, *shape):
    return torch.from_numpy(np.frombuffer(base64.b64decode(d["b64"]), np.float16).astype(np.float32).reshape(shape))


def test_endpoint_matches_hand_computation(moe):
    from intr_wrkbnch import server
    from intr_wrkbnch.core.hooks import STACK
    block = moe.model.model.layers[L].mlp
    got = {}
    h = block.experts.register_forward_pre_hook(lambda _m, a: got.update(x=a[0].clone(), idx=a[1].clone(), w=a[2].clone()))
    _run(moe)
    h.remove()
    x, T = got["x"], got["x"].shape[0]
    e, _ = _busiest(moe)
    gu = block.experts.gate_up_proj[e].detach()
    a = torch.nn.functional.silu(x @ gu[:32].T) * (x @ gu[32:].T)
    routed = [float(got["w"][t][got["idx"][t] == e].sum()) if e in got["idx"][t] else None for t in range(T)]

    d = server.model_moe_expert_act(layer=L, prompt=PROMPT, expert=e)
    assert (d["T"], d["n"], d["n_experts"], d["expert"], len(d["tokens"])) == (T, 32, 4, e, T)
    assert torch.allclose(_decode(d, T, 32), a, rtol=2e-3, atol=1e-4)           # sent as float16
    assert [r is None for r in d["routed"]] == [r is None for r in routed]
    assert [r for r in d["routed"] if r is not None] == pytest.approx([r for r in routed if r is not None])
    one = server.model_moe_expert_act(layer=L, prompt=PROMPT, token=1)          # the older shape: all experts, one token
    assert torch.allclose(_decode(one, 4, 32)[e], a[1], rtol=2e-3, atol=1e-4) and one["token"] == 1

    STACK.add(_iv(e, dims=[3, 4], factors=[0.0, 2.0], positions="last"))        # with the Stack: scaled units, at those positions only
    want = a.clone()
    want[-1, 3] *= 0
    want[-1, 4] *= 2
    assert torch.allclose(_decode(server.model_moe_expert_act(layer=L, prompt=PROMPT, expert=e), T, 32), want, rtol=2e-3, atol=1e-4)
    assert torch.allclose(_decode(server.model_moe_expert_act(layer=L, prompt=PROMPT), 4, 32)[e], want[-1], rtol=2e-3, atol=1e-4)
    off = server.model_moe_expert_act(layer=L, prompt=PROMPT, expert=e, use_stack=False)
    assert torch.allclose(_decode(off, T, 32), a, rtol=2e-3, atol=1e-4)
    with pytest.raises(ValueError, match="not a mixture-of-experts"):
        server.model_moe_expert_act(layer=1, prompt=PROMPT, expert=0)
    with pytest.raises(ValueError, match="experts 0-3"):
        server.model_moe_expert_act(layer=L, prompt=PROMPT, expert=7)
