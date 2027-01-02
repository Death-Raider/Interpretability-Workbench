"""Shared helpers of the test_truth_*.py files: tiny random models loaded into the workbench session (CPU)."""
import os
import sys
import tempfile

os.environ.update(WB_MODE="local", WB_DEVICE="cpu", WB_AUTOLOAD="0", HF_HUB_OFFLINE="1")
os.environ.setdefault("WB_DATA", tempfile.mkdtemp(prefix="wb_truth_"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

import interpretability_workbench as iwb  # noqa: E402
from intr_wrkbnch.core import gen  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402

iwb.use_local()
TOK = "Qwen/Qwen3-0.6B"
_DIRS: dict = {}


def build(kind: str) -> str:
    """Folder of a tiny random model: 'text' (Qwen3, 4 layers, d=32) or 'moe' (Qwen3-MoE, 4 experts, top 2)."""
    if kind not in _DIRS:
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
        tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
        kw = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
        torch.manual_seed(0)
        if kind == "moe":
            m = Qwen3MoeForCausalLM(Qwen3MoeConfig(**kw, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
                                                   mlp_only_layers=[]))
        else:
            m = Qwen3ForCausalLM(Qwen3Config(**kw))
        out = tempfile.mkdtemp(prefix=f"wb_truth_{kind}_")
        m.save_pretrained(out)
        tok.save_pretrained(out)
        _DIRS[kind] = out
    return _DIRS[kind]


def load(kind: str = "text", dtype: str = "float32"):
    iwb.run("load_model", source=build(kind), device="cpu", dtype=dtype)
    STACK.clear()
    return SESSION.model


def ids(text: str) -> torch.Tensor:
    return torch.tensor([SESSION.ids(text)])


def logits(input_ids, **kw) -> torch.Tensor:
    with torch.no_grad():
        return SESSION.model(input_ids=input_ids, use_cache=False, **kw).logits.float()


def snapshot() -> dict:
    return {k: v.detach().clone() for k, v in SESSION.model.state_dict().items()}


def unchanged(before: dict) -> bool:
    return all(torch.equal(v, before[k]) for k, v in SESSION.model.state_dict().items())


def hooks_left() -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in SESSION.model.modules())
