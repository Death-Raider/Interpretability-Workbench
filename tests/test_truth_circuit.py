"""The circuit graph's senders against what actually reaches the final norm, with edits on."""
import pytest
import torch
from truth_common import STACK, SESSION, Intervention, ids, iwb, load

O = "model.layers.1.self_attn.o_proj"
EDITS = {"none": None,
         "weight_edit": Intervention("weight_edit", 1, "weights", params={"module": O, "edits": [(r, c, 2.0) for r in range(8) for c in range(8)]}),
         "weight_mask": Intervention("weight_mask", 1, "weights", params={"module": O, "r0": 0, "r1": 32, "c0": 0, "c1": 16, "threshold": 1e9}),
         "ablate_heads": Intervention("ablate_heads", 1, "attn_heads", params={"heads": [1]}),
         "bypass_attn": Intervention("bypass", 1, "weights", params={"part": "attn"}),
         "bypass_block": Intervention("bypass", 1, "weights", params={"part": "block"}),
         "bypass_mlp": Intervention("bypass", 1, "weights", params={"part": "mlp"}),
         "zero_mlp": Intervention("zero", 1, "mlp_out")}


@pytest.mark.parametrize("name", list(EDITS))
def test_the_senders_add_up_to_the_residual_stream(name):
    load()
    from intr_wrkbnch.tools import circuit_graph as G
    if EDITS[name] is not None:
        STACK.add(EDITS[name])
    x = ids("The cat sat on the mat")
    seen = []
    h = SESSION.model.model.norm.register_forward_pre_hook(lambda m, a: seen.append(a[0][0].detach().float()))
    out = G._sender_outputs(x)
    h.remove()
    STACK.clear()
    torch.testing.assert_close(sum(out.values()), seen[0], atol=1e-4, rtol=1e-4)


def test_an_edit_after_the_heads_are_summed_is_refused():
    load()
    from intr_wrkbnch.tools import circuit_graph as G
    STACK.add(Intervention("zero", 1, "attn_out"))
    with pytest.raises(ValueError, match="cannot split"):
        G._sender_outputs(ids("Hi there"))
    STACK.clear()
