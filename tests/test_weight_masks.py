"""Offline regression tests for overlapping pruning masks."""
import unittest

import torch
from torch import nn

from intr_wrkbnch.core.hooks import HookManager, Intervention
from intr_wrkbnch.core.session import ModelSession


def mask(threshold, rows=(0, 3), cols=(0, 4), invert=False, module="proj"):
    return Intervention("weight_mask", 0, "weights", params={
        "module": module, "threshold": threshold, "invert": invert,
        "r0": rows[0], "r1": rows[1], "c0": cols[0], "c1": cols[1],
    })


class WeightMaskTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Module()
        self.model.proj = nn.Linear(4, 3)
        self.weight = torch.tensor([[1., -2., 3., -4.], [-2., 3., -4., 1.], [3., 4., -1., 2.]])
        self.bias = torch.tensor([2., -1., 3.])
        with torch.no_grad():
            self.model.proj.weight.copy_(self.weight)
            self.model.proj.bias.copy_(self.bias)
        self.stack = HookManager(ModelSession(model=self.model))

    def check_weights(self, expected, **kwargs):
        # The identity input exposes every coefficient, including untouched ones.
        with self.stack.run(**kwargs):
            for x in (torch.eye(4), torch.tensor([[[1., 2., -3., 4.]]])):
                actual = self.model.proj(x)
                torch.testing.assert_close(actual, nn.functional.linear(x, expected, self.bias))
                self.assertTrue(torch.equal(self.model.proj.weight, self.weight))
        torch.testing.assert_close(self.model.proj(torch.eye(4)), self.weight.T + self.bias)

    def test_repeated_full_mask_preserves_bias(self):
        self.stack.add(mask(5))
        self.stack.add(mask(5))
        self.check_weights(torch.zeros_like(self.weight))

    def test_complementary_masks_on_the_same_block(self):
        self.stack.add(mask(3))
        self.stack.add(mask(3, invert=True))
        self.check_weights(torch.zeros_like(self.weight))

    def test_overlapping_blocks_and_inverted_threshold(self):
        # The regions overlap, but each selects only some weights within its region.
        a = mask(4, rows=(0, 2), cols=(0, 3))
        b = mask(3, rows=(1, 3), cols=(1, 4), invert=True)
        c = mask(2, cols=(2, 4))
        expected = torch.tensor([[0., 0., 0., -4.], [0., 0., 0., 0.], [3., 0., 0., 2.]])
        for order in ([a, b, c], [c, b, a]):
            with self.subTest(thresholds=[iv.params["threshold"] for iv in order]):
                self.check_weights(expected, extra=order)

    def test_toggling_and_temporary_masks(self):
        first = self.stack.add(mask(3))
        second = self.stack.add(mask(4))
        small = self.weight.masked_fill(self.weight.abs() < 3, 0)
        large = self.weight.masked_fill(self.weight.abs() < 4, 0)
        self.check_weights(large)
        self.stack.toggle(second.id, False)
        self.check_weights(small)
        self.check_weights(large, extra=[mask(4)])
        self.check_weights(small, use_stack=False, extra=[mask(3)])
        self.stack.remove(first.id)
        self.check_weights(self.weight)

    def test_masks_preserve_independent_weight_edits(self):
        self.stack.add(mask(3))
        self.stack.add(Intervention("weight_edit", 0, "weights", params={
            "module": "proj", "edits": [(0, 0, 7.)],
        }))
        self.stack.add(mask(4))
        expected = self.weight.masked_fill(self.weight.abs() < 4, 0)
        expected[0, 0] += 7
        self.check_weights(expected)

    def test_masks_are_local_to_each_module(self):
        self.model.other = nn.Linear(4, 3, bias=False)
        with torch.no_grad():
            self.model.other.weight.copy_(self.weight)
        self.stack.add(mask(5))
        self.stack.add(mask(5, module="other"))
        with self.stack.run():
            self.assertTrue(torch.equal(self.model.other(torch.eye(4)), torch.zeros(4, 3)))

    def test_prune_before_rounding(self):
        # 256 + 1 rounds to 256 in BF16. Subtracting 256 afterwards loses the 1.
        for dtype, large in [(torch.bfloat16, 256), (torch.float16, 2048)]:
            with self.subTest(dtype=dtype):
                proj = self.model.proj = nn.Linear(2, 1, bias=False, dtype=dtype)
                with torch.no_grad():
                    proj.weight.copy_(torch.tensor([[large, 1.]]))
                x = torch.ones(1, 2, dtype=dtype)
                cut = mask(128, rows=(0, 1), cols=(0, 2), invert=True)
                with self.stack.run(extra=[cut]):
                    self.assertEqual(proj(x).item(), 1.)
                with self.stack.run(extra=[mask(large + 1, rows=(0, 1), cols=(0, 2))]):
                    self.assertEqual(proj(x).item(), 0.)

    def test_low_precision_masks_preserve_other_hooks_and_stored_weights(self):
        first = mask(4, rows=(0, 2))
        edit = Intervention("weight_edit", 0, "weights", params={
            "module": "proj", "edits": [(0, 0, 7.)],
        })
        extra = mask(3, cols=(1, 4), invert=True)
        for dtype in (torch.bfloat16, torch.float16):
            proj = self.model.proj.to(dtype)
            original = proj.weight
            expected = torch.tensor([[7., 0., 0., 0.], [0., 0., 0., 0.], [3., 0., -1., 2.]], dtype=dtype)
            x = torch.eye(4, dtype=dtype)
            # A pre-existing hook must see the edited projection in either Stack order.
            for order in ([first, edit, extra], [edit, first, extra]):
                with self.subTest(dtype=dtype, first=order[0].kind):
                    with proj.register_forward_hook(lambda module, args, out: out * 2), self.stack.run(extra=order):
                        torch.testing.assert_close(proj(x), (x @ expected.T + proj.bias) * 2, rtol=0, atol=0)
                        self.assertIs(proj.weight, original)
                        self.assertTrue(torch.equal(proj.weight.float(), self.weight))
                    self.assertFalse(self.stack._own_hooks)
                    self.assertFalse(proj._forward_hooks)

    def test_bfloat16_gradients_after_inference(self):
        proj = self.model.proj.bfloat16()
        x = torch.ones(1, 4, dtype=torch.bfloat16, requires_grad=True)
        keep = proj.weight.detach().abs() >= 3
        with self.stack.run(extra=[mask(3)]):
            with torch.no_grad():
                proj(x)
            for _ in range(2):
                dx, dw = torch.autograd.grad(proj(x).sum(), (x, proj.weight))
                torch.testing.assert_close(dx, (proj.weight * keep).sum(0, keepdim=True))
                torch.testing.assert_close(dw, keep.to(dw.dtype))

    def test_bfloat16_cache_tracks_weight_changes(self):
        proj = self.model.proj.bfloat16()
        x = torch.eye(4, dtype=torch.bfloat16)
        with torch.no_grad(), self.stack.run(extra=[mask(3)]):
            original = proj(x)
            torch.testing.assert_close(proj(x), original)
            replacement = torch.full_like(proj.weight, 4.)
            for value in (4., 1.):
                replacement.fill_(value)
                result = torch.func.functional_call(proj, {"weight": replacement}, (x,))
                expected = replacement.masked_fill(replacement.abs() < 3, 0)
                torch.testing.assert_close(result, expected.T + proj.bias)
            torch.testing.assert_close(proj(x), original)
