"""Training losses, the logit lens and weight edits with the Stack on, against a one-text-at-a-time calculation."""
import math

import pytest
import torch
import torch.nn.functional as F
from truth_common import SESSION, STACK, Intervention, ids, iwb, load, logits

TEXTS = ["Hi", "The cat sat on the mat", "A much longer sentence about the weather in the north of the country"]
EDITS = ["last", [-2]]


def zero(positions):
    return Intervention("zero", 1, "resid_post", positions)


def kl(t, s):
    t, s = t.log_softmax(-1), s.log_softmax(-1)
    return (t.exp() * (t - s)).sum(-1)


@pytest.mark.parametrize("positions", EDITS)
def test_distil_kls_are_those_of_each_text_alone(positions):
    load()
    from intr_wrkbnch.tools import train as T
    from intr_wrkbnch.core import lora as LR
    lora = LR.LoRA(LR.target_modules([2], ["down"]), 2, 2.0)
    ivs = [zero(positions)]
    rows = []
    for t in TEXTS:
        with STACK.run(use_stack=False, extra=ivs, prompt_len=ids(t).shape[1]):
            ed = logits(ids(t))[0]
        rows.append(kl(ed, logits(ids(t))[0]))
    want = float(torch.cat(rows).mean())
    got = T._eval_kls(lora.attach(), ivs, TEXTS, 64)["edit_vs_base"]
    lora.detach()
    assert math.isclose(got, want, rel_tol=1e-4)


def test_distil_refuses_an_edit_on_generated_tokens_only():
    load()
    from intr_wrkbnch.tools import train as T
    with pytest.raises(ValueError, match="generated"):
        T._teacher(T._enc(TEXTS, 64), [zero("gen")])


def _pairs():
    return [{"input": t, "target": " dog ran away"} for t in TEXTS] * 2


@pytest.mark.parametrize("positions", EDITS)
def test_moe_retraining_measures_the_loss_of_each_row_alone(positions):
    load("moe")
    from intr_wrkbnch.core import gen, moe_train as M
    iv = STACK.add(zero(positions))
    _, m = M.train(M.parse_targets("router:2"), _pairs(), steps=1, lr=0.0, batch=4, max_len=64, balance=0.0, seed=0)
    # each row scored as the target scorer does it (an edit at "last" follows generation)
    n = len(gen.SESSION.tok(" dog ran away", add_special_tokens=False)["input_ids"])
    per = {t: -gen.target_logprob(t, " dog ran away")["seq_logprob"] / n for t in TEXTS}
    STACK.remove(iv.id)
    import random
    data = M.encode_rows(_pairs(), 64)
    random.Random(0).shuffle(data)
    ev = data[:max(1, min(8, len(data) // 5))]
    names = {tuple(SESSION.ids(t)): per[t] for t in TEXTS}
    losses = [names[tuple(i[:-n])] for i, _ in ev]
    want = sum(sum(losses[a:a + 4]) / len(losses[a:a + 4]) for a in range(0, len(losses), 4)) / len(range(0, len(losses), 4))
    assert math.isclose(m["eval_loss_before"], want, rel_tol=1e-4)


@pytest.mark.parametrize("kind", ["weight_edit", "weight_mask"])
def test_the_lens_reads_through_an_edited_head(kind):
    load()
    from intr_wrkbnch.tools import compare as C
    params = ({"module": "lm_head", "edits": [(r, 0, 3.0) for r in range(100, 400)]} if kind == "weight_edit" else
              {"module": "lm_head", "r0": 0, "r1": 5000, "c0": 0, "c1": 16, "threshold": 1e9})
    iv = Intervention(kind, 3, "weights", params=params)
    STACK.add(iv)
    r = iwb.run("logit_lens", prompt=TEXTS[1])
    assert r.data["check"] < 1e-5
    snap = C._collect(TEXTS, [1], True, 64, _Ctx(), want_logits=True)
    from intr_wrkbnch.core import gen
    for i, t in enumerate(TEXTS):
        lp = gen.forward(t)[0][-1].log_softmax(-1)
        torch.testing.assert_close(snap["top_lp"][i], lp.topk(snap["top_lp"].shape[1]).values)
    STACK.clear()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind", ["weight_edit", "weight_mask"])
def test_a_zeroed_module_stays_zero_with_a_weight_edit_added_later(dtype, kind):
    load(dtype=dtype)
    name = "model.layers.1.self_attn.o_proj"
    params = ({"module": name, "edits": [(0, 0, 5.0)]} if kind == "weight_edit" else
              {"module": name, "r0": 0, "r1": 32, "c0": 0, "c1": 32, "threshold": 1e9})
    extra = [Intervention("zero", 1, "attn_out", "all"), Intervention(kind, 1, "weights", params=params)]
    with STACK.run(use_stack=False, extra=extra, capture=[(1, "attn_out")]) as cap:
        SESSION.model(input_ids=ids(TEXTS[1]))
    assert float(cap[(1, "attn_out")][0].abs().max()) == 0.0


class _Ctx:
    def progress(self, it, **kw):
        return it

    def log(self, *a):
        pass


def test_a_zeroed_output_projection_that_is_the_site_stays_zero():
    """OPT's mlp_out is the Linear fc2 itself, so a weight edit and the zero sit on one module."""
    import tempfile
    from transformers import AutoTokenizer, OPTConfig, OPTForCausalLM
    from truth_common import TOK
    tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    torch.manual_seed(0)
    out = tempfile.mkdtemp(prefix="wb_truth_opt_")
    OPTForCausalLM(OPTConfig(vocab_size=len(tok), hidden_size=32, ffn_dim=64, num_hidden_layers=2, num_attention_heads=4,
                             word_embed_proj_dim=32, pad_token_id=0, bos_token_id=1, eos_token_id=2)).save_pretrained(out)
    tok.save_pretrained(out)
    iwb.run("load_model", source=out, device="cpu", dtype="float32")
    STACK.clear()
    name = "model.decoder.layers.1.fc2"
    assert SESSION.module_for(1, "mlp_out") is SESSION.model.get_submodule(name)
    for params, kind in (({"module": name, "edits": [(0, 0, 5.0)]}, "weight_edit"),
                         ({"module": name, "r0": 0, "r1": 32, "c0": 0, "c1": 64, "threshold": 1e9}, "weight_mask")):
        extra = [Intervention("zero", 1, "mlp_out", "all"), Intervention(kind, 1, "weights", params=params)]
        with STACK.run(use_stack=False, extra=extra, capture=[(1, "mlp_out")]) as cap:
            SESSION.model(input_ids=ids(TEXTS[1]))
        assert float(cap[(1, "mlp_out")][0].abs().max()) == 0.0, kind
    from intr_wrkbnch.core import lora as LR
    lora = LR.LoRA({name: SESSION.model.get_submodule(name)}, 2, 2.0)
    with torch.no_grad():
        lora.B[name] += 1.0
    lora.attach()
    with STACK.run(use_stack=False, extra=[Intervention("zero", 1, "mlp_out", "all")], capture=[(1, "mlp_out")]) as cap:
        seen = []
        h = SESSION.model.get_submodule(name).register_forward_hook(lambda m, a, o: seen.append(o.detach()))
        SESSION.model(input_ids=ids(TEXTS[1]))
        h.remove()
    lora.detach()
    # what the capture shows is what the model goes on with, and a zeroed module is zero with its LoRA too
    assert float(seen[0].abs().max()) == 0.0 and float(cap[(1, "mlp_out")][0].abs().max()) == 0.0


def test_a_saved_stack_keeps_its_denoising_steps():
    load()
    STACK.add(Intervention("zero", 1, "resid_post", "all", steps=[1, 2]))
    res = iwb.run("stack_save", name="steps", safety_eval=False)
    STACK.clear()
    from intr_wrkbnch.tools.train import _load_stack_ivs
    assert _load_stack_ivs(res.artifacts[0])[0].steps == [1, 2]


def test_batched_target_losses_use_an_edited_head():
    load()
    from intr_wrkbnch.core import gen
    from intr_wrkbnch.core.scorers import nll_rows
    iv = Intervention("weight_edit", 3, "weights", params={"module": "lm_head", "edits": [(r, 0, 3.0) for r in range(100, 400)]})
    t = SESSION.tok(" dog ran away", add_special_tokens=False)["input_ids"]
    got = nll_rows([(SESSION.ids(x), t) for x in TEXTS], [iv], False, 3)
    STACK.add(iv)
    for x, (loss, _) in zip(TEXTS, got):
        assert math.isclose(loss, -gen.target_logprob(x, " dog ran away")["seq_logprob"], rel_tol=1e-4)
    STACK.clear()
