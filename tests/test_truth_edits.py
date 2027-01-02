"""Stack edits against the same edit made with plain PyTorch."""
import pytest
import torch
from truth_common import SESSION, STACK, Intervention, ids, iwb, load, logits


def run(x, ivs):
    with STACK.run(extra=ivs):
        return logits(x)


def test_two_expert_masks_on_one_layer_both_hold():
    load("moe")
    x = ids("The cat sat on the")
    mask = lambda e: Intervention("expert_mask", 1, "mlp_out", params={"experts": e})
    want = run(x, [mask([0, 1])])
    assert not torch.equal(want, run(x, [mask([1])]))
    assert torch.equal(run(x, [mask([0]), mask([1])]), want)
    assert torch.equal(run(x, [mask([1]), mask([0])]), want)


@pytest.mark.parametrize("heads", ["4", "-1", ""])
def test_a_head_that_does_not_exist_is_refused(heads):
    load()
    with pytest.raises(Exception, match="heads 0..3"):
        iwb.run("stack_add", kind="ablate_heads", layers="1", site="attn_heads", heads=heads)
    assert not STACK.stack


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_weight_edit_is_not_applied_after_rounding(dtype):
    load(dtype="bfloat16" if dtype == torch.bfloat16 else "float16")
    name = "model.layers.3.mlp.down_proj"
    mod = SESSION.model.get_submodule(name)
    old = mod.weight.detach().clone()
    big = 256.0 if dtype == torch.bfloat16 else 2048.0          # big + 1 rounds to big
    x = torch.zeros(1, mod.in_features, dtype=dtype)
    x[0, :2] = 1
    try:
        with torch.no_grad():
            mod.weight[0].zero_()
            mod.weight[0, 0], mod.weight[0, 1] = big, 1.0
        cut = Intervention("weight_edit", 3, "weights", params={"module": name, "edits": [(0, 0, -big)]})
        with torch.no_grad(), STACK.run(extra=[cut]):
            assert mod(x)[0, 0].item() == 1.0
        # two edits of one row, one of which undoes the other
        pair = [Intervention("weight_edit", 3, "weights", params={"module": name, "edits": [(0, 0, d)]}) for d in (big, -big)]
        with torch.no_grad():
            plain = mod(x)
            with STACK.run(extra=pair):
                assert torch.equal(mod(x), plain)
    finally:
        with torch.no_grad():
            mod.weight.copy_(old)


class _Doubler:
    """A transcoder that replaces an MLP's output by twice what its input says."""
    cfg = {"layer": 0, "in_site": "vis_mlp_in", "out_site": "vis_mlp_out"}

    def encode(self, x):
        return x

    def decode(self, z, x=None):
        return 2 * z


def test_vision_transcoder_on_image_positions_reaches_every_patch(vlm):
    enc = SESSION.encode("<image> a")
    seen = {}

    def last(h):
        seen["h"] = h.clone()

    def out(positions):
        with torch.no_grad(), STACK.run(extra=[Intervention("tc_replace", 0, "vis_mlp_out", positions, {"tc": _Doubler()})],
                                        capture=[(0, "vis_mlp_out", last)], prompt_len=enc["input_ids"].shape[1]):
            SESSION.model(**enc)
        return seen["h"]
    assert torch.equal(out("image"), out("all"))          # a vision block holds only picture patches


class _TooLong:
    """A cross-layer transcoder from a deeper model: it reaches past this model's last layer."""
    layers = [2, 3, 4]

    def sites(self, L):
        return "mlp_in", "mlp_out"

    def encode(self, L, x):
        return x

    def decode_to(self, L, z):
        return torch.zeros_like(z[L])


def test_an_edit_that_fails_to_attach_leaves_nothing_behind():
    load()
    x = ids("The cat sat on the")
    base = logits(x)
    with pytest.raises(IndexError):
        run(x, [Intervention("clt_replace", 2, "mlp_out", params={"clt": _TooLong()})])
    assert torch.equal(logits(x), base)
