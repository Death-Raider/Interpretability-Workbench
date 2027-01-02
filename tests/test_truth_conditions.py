"""A tool told to read "the model version with this Stack" must read it with the Stack."""
import random
from types import SimpleNamespace

import torch
from truth_common import SESSION, STACK, Intervention, iwb, load, logits

OFF = Intervention("zero", 3, "resid_post", "all")          # the last layer gives nothing: every token is equally likely


def test_make_direction_reads_the_stack_of_its_condition():
    load()
    STACK.add(Intervention("zero", 1, "resid_post", "all"))
    from intr_wrkbnch.core.vectors import load_vector
    r = iwb.run("make_direction", source="two prompts", prompt_a="I love this", prompt_b="I hate this", layer=1,
                condition="current", normalise=False)
    assert float(load_vector(r.artifacts[0]).abs().max()) == 0.0
    STACK.clear()


class _Ctx:
    def progress(self, it, **kw):
        return it


def test_rotation_patch_test_keeps_the_stack_of_model_b():
    load()
    STACK.add(Intervention("zero", 3, "resid_post", "all"))
    from intr_wrkbnch.tools.rotation_tools import _patch_test
    prompts = [{"text": t, "answer": a} for t, a in
               [("One is", " a"), ("Two is", " the"), ("Red is", " of"), ("Blue is", " and")]]
    encs = [SESSION.encode(p["text"]) for p in prompts]
    out, _ = _patch_test(prompts, encs, [0] * 4, [0, 1, 2, 3], torch.randn(4, 1, 32), {i: i for i in range(4)}, [1],
                         {1: 0}, "resid_post", {1: torch.eye(32)}, {1: 1.0}, {}, "current",
                         SimpleNamespace(patch_pairs=6), _Ctx(), random.Random(0))
    uniform = 1 / SESSION.unembed.weight.shape[0]
    for p in (out["p_before"], out["layers"][1]["p_mapped"], out["layers"][1]["p_identity"]):
        assert abs(p - uniform) < uniform * 1e-3
    STACK.clear()
