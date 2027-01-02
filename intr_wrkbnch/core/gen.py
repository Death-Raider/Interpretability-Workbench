"""Shared generation / scoring helpers that respect the intervention stack."""
from __future__ import annotations

import inspect

import torch

from .hooks import STACK, Intervention
from .session import SESSION


def chat_text(tok, messages: list[dict], **kw) -> str:
    """apply_chat_template as text. Some templates (LLaVA 1.5) only read content given as a list of parts and silently drop
    a plain string, so when a message is missing from the result it is rendered again with parts."""
    def render(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False, **kw)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, **kw)

    text = render(messages)
    if all(m["content"].strip() in text for m in messages):
        return text
    try:
        parts = render([dict(m, content=[{"type": "text", "text": m["content"]}]) for m in messages])
    except Exception:       # a template that only takes strings and rewrites them (e.g. escapes)
        return text
    return parts if all(m["content"].strip() in parts for m in messages) else text


def format_prompt(prompt: str, chat: bool = False) -> str:
    """chat=True wraps the prompt in the model's chat template (thinking off for Qwen3)."""
    if not chat or not getattr(SESSION.tok, "chat_template", None):
        return prompt
    text = chat_text(SESSION.tok, [{"role": "user", "content": prompt}], add_generation_prompt=True)
    # as with Llama 3: the template writes the start token and the tokenizer adds one of its own; the model's format has one
    bos = getattr(SESSION.tok, "bos_token", None)
    if bos and text.startswith(bos) and SESSION.tok("a")["input_ids"][0] == SESSION.tok.bos_token_id:
        text = text[len(bos):]
    return text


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
    toks = SESSION.token_labels(enc["input_ids"][0].tolist())
    return logits, {k: v[0][0] for k, v in cap.items()}, toks   # captures: (T, d)


def _score_steps(ids: torch.Tensor, prompt_len: int, targets: list[int], keep_rows: list | None = None) -> list[float]:
    """Feed the known continuation one step at a time so 'last' follows generation. keep_rows collects each step's
    log-probabilities over the vocabulary."""
    use_cache = SESSION.model.generation_config.use_cache is not False
    # As in generation, avoid projecting the entire prefix onto the vocabulary when possible.
    params = inspect.signature(SESSION.model.forward).parameters
    only_last = {"logits_to_keep": 1} if "logits_to_keep" in params else {}
    # No attention mask: one unpadded prompt needs none, and Qwen-VL derives wrong cached positions from a full-length one.
    cache = {}
    scores = []
    for end, token in enumerate(targets, start=prompt_len):
        # With a KV cache earlier edits persist. Without one, generation recomputes the prefix.
        step = ids[:, end - 1:end] if cache else ids[:, :end]
        out = SESSION.model(input_ids=step, use_cache=use_cache, **cache, **only_last)
        if use_cache:
            # Transformers versions differ in how they name the cache.
            key = "cache" if hasattr(out, "cache") else "past_key_values"
            past = getattr(out, key, None)
            cache = {key: past} if past is not None else {}
        row = torch.log_softmax(out.logits[0, -1].float(), -1)
        scores.append(row[token].item())
        if keep_rows is not None:
            keep_rows.append(row.cpu())
        del out
    return scores


@torch.no_grad()
def target_logprob(prompt: str, target: str, use_stack: bool = True, extra=None, *,
                   match_stack: bool = False, first_only: bool = False) -> dict:
    """Score the continuation, truncated to one token if first_only.

    For an unedited comparison, match_stack uses the edited run's forward shapes
    without applying its interventions.
    """
    tok = SESSION.tok
    p_ids = SESSION.ids(prompt)
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    if first_only:
        t_ids = t_ids[:1]
    if not p_ids:
        raise ValueError("Scoring a target requires at least one prompt token")
    # Each target is predicted by its predecessor. The final target is never an input.
    ids = torch.tensor([p_ids + t_ids[:-1]], device=SESSION.device)
    extra = list(extra or [])
    has_last = any(iv.positions == "last" for iv in extra) or (
        (use_stack or match_stack) and any(iv.enabled and iv.positions == "last" for iv in STACK.stack))
    with STACK.run(use_stack=use_stack, extra=extra, prompt_len=len(p_ids)):
        if has_last and len(t_ids) > 1:
            tok_lp = _score_steps(ids, len(p_ids), t_ids)
        else:
            logits = SESSION.model(input_ids=ids).logits[0, len(p_ids) - 1:].float()
            lp = torch.log_softmax(logits, -1)
            tok_lp = [lp[i, t].item() for i, t in enumerate(t_ids)]
    return {"first_token_prob": float(torch.tensor(tok_lp[0]).exp()) if tok_lp else 0.0,
            "seq_logprob": float(sum(tok_lp)), "seq_prob": float(torch.tensor(sum(tok_lp)).exp()),
            "n_target_tokens": len(t_ids)}


@torch.no_grad()
def target_rows(p_ids: list[int], t_ids: list[int], use_stack: bool = True, extra=None) -> torch.Tensor:
    """(len(t_ids), vocab) cpu log-probabilities predicting each target token, one prompt, as generation would."""
    rows: list = []
    ids = torch.tensor([p_ids + t_ids[:-1]], device=SESSION.device)
    with STACK.run(use_stack=use_stack, extra=extra, prompt_len=len(p_ids)):
        _score_steps(ids, len(p_ids), t_ids, rows)
    return torch.stack(rows)


def padding_safe(use_stack: bool = True, extra=None) -> bool:
    """May right-padded or teacher-forced texts share one forward pass? Not with edits placed relative to a text's end
    or to the prompt: they would land on padding, or miss the tokens that predict the target."""
    ivs = ([i for i in STACK.stack if i.enabled] if use_stack else []) + list(extra or [])
    return all(i.positions == "all" or (isinstance(i.positions, (list, tuple)) and all(p >= 0 for p in i.positions))
               for i in ivs if not i.part)


# ---------------- batched (left padded) helpers ----------------
def _left_batch(texts: list[str]):
    tok = SESSION.tok
    old = tok.padding_side
    tok.padding_side = "left"
    try:
        return SESSION.encode(list(texts))            # expands <image> on vision-language models
    finally:
        tok.padding_side = old


def batchable(ivs) -> bool:
    """Left padding shifts absolute token indices, so edits tied to positive positions must run one text at a time."""
    for i in ivs:
        if i.kind == "patch":
            return False
        if isinstance(i.positions, (list, tuple)) and any(p >= 0 for p in i.positions):
            return False
        if i.positions in ("image", "text"):          # resolved from row 0's tokens; padding would shift the other rows
            return False
    return True


def _groups(texts, use_stack, extra, batch_size):
    ivs = ([i for i in STACK.stack if i.enabled] if use_stack else []) + list(extra or [])
    bs = batch_size if batchable(ivs) else 1
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))        # similar lengths together: less padding
    for a in range(0, len(order), bs):
        idx = order[a:a + bs]
        yield idx, _left_batch([texts[i] for i in idx])


@torch.no_grad()
def last_logits(texts: list[str], use_stack: bool = True, extra=None, batch_size: int = 16, capture=None):
    """Next-token logits (N, vocab) float cpu for already formatted texts. With capture=[(layer, site)] also returns
    a function result per batch: (indices, attention_mask cpu, {key: (B, T, d)})."""
    out, caps = [None] * len(texts), []
    for idx, enc in _groups(texts, use_stack, extra, batch_size):
        mask = enc["attention_mask"]
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with STACK.run(use_stack=use_stack, extra=extra, capture=capture, prompt_len=mask.shape[1],
                       sink=mask.long().argmax(-1)) as cap:
            lg = SESSION.model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
        for j, i in enumerate(idx):
            out[i] = lg[j]
        if capture:
            caps.append((idx, mask.cpu(), {k: v[0] for k, v in cap.items()}))
    res = torch.stack(out)
    return (res, caps) if capture else res


@torch.no_grad()
def generate_batch(texts: list[str], max_new_tokens: int = 64, use_stack: bool = True, extra=None,
                   batch_size: int = 16) -> list[str]:
    """Greedy replies to already formatted texts, several at a time."""
    out = [""] * len(texts)
    for idx, enc in _groups(texts, use_stack, extra, batch_size):
        n = enc["input_ids"].shape[1]
        with STACK.run(use_stack=use_stack, extra=extra, prompt_len=n, sink=enc["attention_mask"].long().argmax(-1)):
            ids = SESSION.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                         pad_token_id=SESSION.tok.pad_token_id)
        for j, i in enumerate(idx):
            out[i] = SESSION.tok.decode(ids[j, n:], skip_special_tokens=True)
    return out
