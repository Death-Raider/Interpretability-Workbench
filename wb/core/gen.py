"""Shared generation / scoring helpers that respect the intervention stack."""
from __future__ import annotations

import torch

from .hooks import STACK, Intervention
from .session import SESSION


def format_prompt(prompt: str, chat: bool = False) -> str:
    """chat=True wraps the prompt in the model's chat template (thinking off for Qwen3)."""
    if not chat or not getattr(SESSION.tok, "chat_template", None):
        return prompt
    kw = {"tokenize": False, "add_generation_prompt": True}
    try:
        return SESSION.tok.apply_chat_template([{"role": "user", "content": prompt}], enable_thinking=False, **kw)
    except TypeError:
        return SESSION.tok.apply_chat_template([{"role": "user", "content": prompt}], **kw)


@torch.no_grad()
def generate(prompt: str, max_new_tokens: int = 40, use_stack: bool = True, chat: bool = False,
             extra: list[Intervention] | None = None, do_sample: bool = False, temperature: float = 1.0, on_token=None) -> str:
    text = format_prompt(prompt, chat)
    enc = SESSION.encode(text)
    n = enc["input_ids"].shape[1]
    kw = {"do_sample": do_sample, "max_new_tokens": max_new_tokens, "pad_token_id": SESSION.tok.pad_token_id}
    if do_sample:
        kw["temperature"] = temperature
    if on_token is not None:                       # progress + cancel: called once per generated token; returning True stops generation
        from transformers import StoppingCriteria, StoppingCriteriaList

        class _Tick(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return bool(on_token(input_ids.shape[1] - n, max_new_tokens))
        kw["stopping_criteria"] = StoppingCriteriaList([_Tick()])
    with STACK.run(use_stack=use_stack, extra=extra, prompt_len=n):
        out = SESSION.model.generate(**enc, **kw)
    return SESSION.tok.decode(out[0, n:], skip_special_tokens=True)


@torch.no_grad()
def forward(text: str, use_stack: bool = True, extra=None, capture=None, chat: bool = False):
    """One forward pass. Returns (logits (T, vocab) float cpu, captured dict, token strings)."""
    text = format_prompt(text, chat)
    enc = SESSION.encode(text)
    n = enc["input_ids"].shape[1]
    with STACK.run(use_stack=use_stack, extra=extra, capture=capture, prompt_len=n) as cap:
        logits = SESSION.model(**enc).logits[0].float().cpu()
    toks = [SESSION.tok.decode([i]) for i in enc["input_ids"][0].tolist()]
    return logits, {k: v[0][0] for k, v in cap.items()}, toks   # captures: (T, d)


@torch.no_grad()
def target_logprob(prompt: str, target: str, use_stack: bool = True, extra=None) -> dict:
    """log P(target | prompt): first-token prob and full-sequence prob (sum of token logprobs)."""
    tok = SESSION.tok
    p_ids = tok(prompt)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p_ids + t_ids], device=SESSION.device)
    with STACK.run(use_stack=use_stack, extra=extra, prompt_len=len(p_ids)):
        logits = SESSION.model(input_ids=ids).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    tok_lp = [lp[len(p_ids) - 1 + i, t].item() for i, t in enumerate(t_ids)]
    return {"first_token_prob": float(torch.tensor(tok_lp[0]).exp()) if tok_lp else 0.0,
            "seq_logprob": float(sum(tok_lp)), "seq_prob": float(torch.tensor(sum(tok_lp)).exp()),
            "n_target_tokens": len(t_ids)}
