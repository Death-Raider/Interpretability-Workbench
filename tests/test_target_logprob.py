"""Offline checks for target scoring with generation-time interventions."""
import math
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from intr_wrkbnch.core import gen
from intr_wrkbnch.core.hooks import HookManager, Intervention
from intr_wrkbnch.core.session import ModelSession


def _tokenize(text, **kwargs):
    return {"input_ids": [int(t) for t in text.split()]}


class TargetLogprobTests(unittest.TestCase):
    def setUp(self):
        config = LlamaConfig(vocab_size=19, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                             pad_token_id=0, eos_token_id=None)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.model = LlamaForCausalLM(config).eval()
        session = ModelSession(model=self.model, tok=_tokenize, dtype=torch.float32,
                               _paths=("model.layers", "model.norm", "model.embed_tokens"))
        self.stack = HookManager(session)
        local = patch.multiple(gen, SESSION=session, STACK=self.stack)
        local.start()
        self.addCleanup(local.stop)

    def test_last_scores_the_prediction_not_the_answer(self):
        self.stack.add(Intervention("zero", 1, positions="last"))
        result = gen.target_logprob("1 2 3", "4")
        # Zeroing the final residual makes the bias-free output head uniform.
        self.assertAlmostEqual(result["first_token_prob"], 1 / self.model.config.vocab_size)
        self.assertEqual(result["first_token_prob"], result["seq_prob"])

    def test_last_follows_generation_with_and_without_cache(self):
        # An edit below the final layer can affect later predictions through cached keys.
        self.stack.add(Intervention("zero", 0, positions="last"))
        for cache in (False, True):
            with self.subTest(use_cache=cache):
                self.model.generation_config.use_cache = cache
                with self.stack.run(prompt_len=3):
                    generated = self.model.generate(input_ids=torch.tensor([[1, 2, 3]]), max_new_tokens=4,
                                                    do_sample=False, return_dict_in_generate=True, output_logits=True)
                ids = generated.sequences[0, 3:].tolist()
                expected = [row[0].log_softmax(-1)[t].item() for row, t in zip(generated.logits, ids, strict=True)]
                result = gen.target_logprob("1 2 3", " ".join(map(str, ids)))
                self.assertEqual(result["n_target_tokens"], 4)
                self.assertAlmostEqual(result["first_token_prob"], math.exp(expected[0]), places=6)
                self.assertAlmostEqual(result["seq_logprob"], sum(expected), places=5)
                self.assertAlmostEqual(result["seq_prob"], math.exp(sum(expected)), places=9)

    def test_temporary_last_applies_even_with_stack_off(self):
        self.stack.add(Intervention("zero", 1, positions="all"))
        before = self.stack.describe()
        extra = Intervention("scale", 1, positions="last", params={"factor": -1.0})
        # Negating the last residual negates the logits after RMSNorm and the bias-free head.
        with torch.no_grad():
            logits = self.model(input_ids=torch.tensor([[1, 2, 3, 4]])).logits[0]
        expected = (-logits).log_softmax(-1)
        result = gen.target_logprob("1 2 3", "4 5", use_stack=False, extra=[extra])
        self.assertAlmostEqual(result["seq_logprob"], float(expected[2, 4] + expected[3, 5]), places=5)
        self.assertEqual(extra.positions, "last")
        self.assertEqual(self.stack.describe(), before)

    def test_noop_comparison_uses_matching_prefixes(self):
        # Different input shapes can introduce a spurious probability delta in reduced precision.
        self.stack.add(Intervention("scale", 0, positions="last", params={"factor": 1.0}))
        lengths = []

        def record(module, args):
            lengths.append(args[0].shape[1])

        with self.model.model.embed_tokens.register_forward_pre_hook(record):
            base = gen.target_logprob("1 2 3", "4 5", use_stack=False, match_stack=True)
            base_lengths = lengths.copy()
            lengths.clear()
            edited = gen.target_logprob("1 2 3", "4 5")
        self.assertEqual(base_lengths, lengths)
        self.assertEqual(base, edited)

    def test_first_only_scores_just_the_prompt(self):
        extra = [Intervention("zero", 1, positions="last")]
        expected = gen.target_logprob("1 2 3", "4", extra=extra)
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            result = gen.target_logprob("1 2 3", "4 5 6", extra=extra, first_only=True)
        forward.assert_called_once()
        self.assertEqual(forward.call_args.kwargs["input_ids"].tolist(), [[1, 2, 3]])
        self.assertEqual(result, expected)

    def test_disabled_and_prompt_relative_edits(self):
        base = gen.target_logprob("1 2 3", "4 5")
        iv = self.stack.add(Intervention("zero", 1, positions="last"))
        self.assertEqual(gen.target_logprob("1 2 3", "4 5", use_stack=False), base)
        iv.enabled = False
        self.assertEqual(gen.target_logprob("1 2 3", "4 5"), base)
        # An explicit -1 stays on the final prompt token, so only the first prediction changes.
        self.stack.add(Intervention("zero", 1, positions=[-1]))
        result = gen.target_logprob("1 2 3", "4 5")
        second = base["seq_logprob"] - math.log(base["first_token_prob"])
        self.assertAlmostEqual(result["seq_logprob"], second - math.log(self.model.config.vocab_size), places=6)

    def test_cached_steps_pass_no_attention_mask(self):
        # Qwen-VL builds one position per mask entry, so a full-length mask breaks its one-token cached steps.
        self.stack.add(Intervention("zero", 1, positions="last"))
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            gen.target_logprob("1 2 3", "4 5 6")
        self.assertEqual([c.kwargs["input_ids"].shape[1] for c in forward.call_args_list], [3, 1, 1])
        self.assertTrue(all(c.kwargs.get("attention_mask") is None for c in forward.call_args_list))

    def test_empty_inputs(self):
        self.stack.add(Intervention("zero", 0, positions="last"))
        self.assertEqual(gen.target_logprob("1", ""), {
            "first_token_prob": 0.0, "seq_logprob": 0.0, "seq_prob": 1.0, "n_target_tokens": 0,
        })
        with self.assertRaisesRegex(ValueError, "prompt token"):
            gen.target_logprob("", "4")
