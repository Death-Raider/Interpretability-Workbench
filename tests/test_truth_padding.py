"""Tools that work on several texts at once, and teacher-forced scores, against one text at a time."""
import math

import torch
from truth_common import SESSION, STACK, Intervention, gen, ids, iwb, load

LAST = {"kind": "zero", "layers": "1", "site": "resid_post", "positions": "last"}
TEXTS = ["Hi", "The cat sat on the mat", "A much longer sentence about the weather in the north of the country"]


def resid(text, layer=1):
    """Layer output of one text alone with the Stack on."""
    x = ids(text)
    return gen.forward(text, capture=[(layer, "resid_post")])[1][(layer, "resid_post")], x


def test_snapshot_applies_a_last_position_edit_to_every_text():
    load()
    from intr_wrkbnch.tools import compare as C
    STACK.add(Intervention("zero", 1, "resid_post", "last"))
    r = C._collect(TEXTS, [1], True, 64, _Ctx())
    for i, t in enumerate(TEXTS):
        h, _ = resid(t)
        torch.testing.assert_close(r["last"][i, 0], h[-1])
        torch.testing.assert_close(r["mean"][i, 0], h.mean(0))
    STACK.clear()


def test_collected_activations_carry_a_last_position_edit():
    load()
    STACK.add(Intervention("zero", 1, "resid_post", "last"))
    from safetensors.torch import load_file
    from intr_wrkbnch.core import db
    r = iwb.run("collect_activations", dataset=_corpus(), layer=1, use_stack=True, batch_size=3, skip_first_token=False)
    acts = load_file(db.get_artifact(r.artifacts[0])["path"] + "/acts.safetensors")
    for i in range(len(TEXTS)):
        mine = acts["acts"][acts["text_idx"] == i]
        assert float(mine[-1].abs().max()) == 0.0
    STACK.clear()


def test_target_scores_of_a_batch_follow_generation():
    load()
    from intr_wrkbnch.core.scorers import nll_rows
    from intr_wrkbnch.tools.weights_tools import _probe_batch, _score
    iv = STACK.add(Intervention("zero", 1, "resid_post", "last"))
    rows = [{"input": t, "target": " dog ran away"} for t in TEXTS]
    tok = lambda s: SESSION.tok(s, add_special_tokens=False)["input_ids"]
    want = [gen.target_logprob(r["input"], r["target"]) for r in rows]
    got = _score(_probe_batch(rows), True)
    nll = nll_rows([(SESSION.ids(r["input"]), tok(r["target"])) for r in rows], None, True, 3)
    for w, f, s, (loss, n) in zip(want, got["first_prob"], got["seq_logprob"], nll):
        assert math.isclose(f, w["first_token_prob"], rel_tol=1e-4)
        assert math.isclose(s, w["seq_logprob"], rel_tol=1e-4)
        assert math.isclose(loss, -w["seq_logprob"], rel_tol=1e-4) and n == w["n_target_tokens"]
    ref = torch.stack([gen.forward(r["input"])[0][-1].log_softmax(-1) for r in rows])
    torch.testing.assert_close(got["last_lp"], ref)
    STACK.remove(iv.id)


class _Ctx:
    def progress(self, it, **kw):
        return it

    def log(self, *a):
        pass


def _corpus():
    iwb.run("dataset_paste", name="truth_corpus", kind="corpus", text="\n".join(TEXTS))
    return "truth_corpus"


def test_kl_on_continuations_follows_generation_for_a_last_position_edit():
    load()
    from intr_wrkbnch.tools.train import _cont_kl
    prompt = "The cat sat on the"
    iv = Intervention("zero", 1, "resid_post", "last")
    full = prompt + gen.generate(prompt, 8, use_stack=False, extra=[iv])
    x, n = ids(full), ids(prompt).shape[1]
    # during generation every token from the prompt's last one on was edited
    want = gen.forward(full, use_stack=False,
                       extra=[Intervention("zero", 1, "resid_post", list(range(n - 1, x.shape[1])))])[0]
    base = gen.forward(full, use_stack=False)[0]
    # forward() has no prompt length, so its numbers are absolute, as meant
    p, q = want[n - 1:].log_softmax(-1), base[n - 1:].log_softmax(-1)
    kl = float((p.exp() * (p - q)).sum(-1).mean())
    got = _cont_kl([full], [prompt], [iv], 64)[0]
    assert math.isclose(got, kl, rel_tol=1e-3), (got, kl)
