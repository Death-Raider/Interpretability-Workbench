"""Train only the router and/or chosen experts of a fused-expert MoE, without rewriting the stored weights.

Targets, separated by ';':    router:3        the router of layer 3
                              router:all      every router
                              experts:5/0,2   experts 0 and 2 of layer 5
                              experts:7-9/all every expert of layers 7..9
All targets of one run are trained jointly. The result is a "moe_patch" artifact: per-tensor row deltas, applied
through a Stack item (added in place for the duration of a forward pass, then the exact originals are restored).
"""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from . import db
from .session import SESSION


def moe_layers() -> dict[int, tuple[str, dict]]:
    """layer -> (full module path of its MoE block, moe info)."""
    from .structure import moe_info
    out = {}
    pre = SESSION._paths[0]
    for L, layer in enumerate(SESSION.layers):
        for name, mod in layer.named_children():
            mi = moe_info(mod)
            if mi:
                out[L] = (f"{pre}.{L}.{name}", mi)
                break
    return out


def _numbers(s: str, valid: list[int], what: str) -> list[int]:
    s = s.strip().lower()
    if s in ("", "all"):
        return list(valid)
    out = []
    for part in s.split(","):
        a, _, b = part.strip().partition("-")
        out += range(int(a), int(b or a) + 1)
    bad = [x for x in out if x not in valid]
    if bad:
        raise ValueError(f"{what} {bad} not available (choose from {valid[0]}..{valid[-1]})")
    return out


def parse_targets(spec: str) -> dict[str, list[int]]:
    """spec -> {parameter name: rows (first dim) to train}."""
    blocks = moe_layers()
    if not blocks:
        raise ValueError("the loaded model has no MoE layers")
    params = dict(SESSION.model.named_parameters())
    rows: dict[str, set] = {}
    for item in re.split(r"[;\n]+", spec):
        item = item.strip().replace(" ", "")
        if not item:
            continue
        m = re.fullmatch(r"(router|experts?):([^/]*)(?:/(.*))?", item)
        if not m:
            raise ValueError(f"bad target '{item}' (use router:3 or experts:5/0,2)")
        kind, layers, which = m.groups()
        for L in _numbers(layers, sorted(blocks), "MoE layer"):
            path, mi = blocks[L]
            E = mi["num_experts"]
            if kind == "router":
                names = [f"{path}.{mi['router']}.{n}" for n in ("weight", "bias")]
                chosen = range(E)
            else:
                if not mi["fused"]:
                    raise ValueError("experts stored as separate modules are not supported for training yet")
                names = [f"{path}.{mi['experts']}.{n}" for n in params_of(path, mi)]
                chosen = _numbers(which or "all", list(range(E)), "expert")
            for n in names:
                if n in params and params[n].shape[0] == E:
                    rows.setdefault(n, set()).update(chosen)
    if not rows:
        raise ValueError("no targets given")
    return {n: sorted(v) for n, v in rows.items()}


def params_of(path: str, mi: dict) -> list[str]:
    exp = SESSION.model.get_submodule(f"{path}.{mi['experts']}")
    return [n for n, p in exp.named_parameters(recurse=False) if p.shape[0] == mi["num_experts"]]


# ---------------- applying a saved patch ----------------
_CACHE: dict[int, dict] = {}


def load_patch(aid: int) -> dict:
    if aid not in _CACHE:
        a = db.get_artifact(aid)
        if a["type"] != "moe_patch":
            raise ValueError(f"artifact #{aid} is not an MoE training result")
        _CACHE[aid] = torch.load(a["path"], weights_only=True)
    return _CACHE[aid]


@torch.no_grad()
def apply_patch(aid: int):
    """Add the deltas in place; returns an undo() that puts the exact original rows back."""
    params = dict(SESSION.model.named_parameters())
    saved = []
    for name, it in load_patch(aid)["items"].items():
        p = params.get(name)
        if p is None or p.shape[1:] != it["delta"].shape[1:] or p.shape[0] <= max(it["rows"]):
            for q, ix, old in reversed(saved):
                q[ix] = old
            raise ValueError(f"MoE patch #{aid} does not fit the loaded model ({name})")
        ix = torch.tensor(it["rows"], device=p.device)
        old = p[ix].clone()
        saved.append((p, ix, old))
        p[ix] = (old.float() + it["delta"].to(p.device)).to(p.dtype)

    def undo():
        with torch.no_grad():
            for q, ix, old in reversed(saved):
                q[ix] = old
    return undo


# ---------------- training ----------------
def encode_rows(rows: list[dict], max_len: int) -> list[tuple[list[int], list[int]]]:
    """(input ids, labels). Corpus text: every token is a target. input/target pairs: only the target tokens."""
    tok, out = SESSION.tok, []
    for r in rows:
        if "input" in r and "target" in r:
            p, t = tok(r["input"])["input_ids"], tok(r["target"], add_special_tokens=False)["input_ids"]
            ids, lab = p + t, [-100] * len(p) + t
            ids, lab = ids[-max_len:], lab[-max_len:]
        else:
            for text in ([r["text"]] if "text" in r else [r["input"]] if "input" in r else [r.get("a"), r.get("b")]):
                if text:
                    ids = tok(text)["input_ids"][:max_len]
                    if len(ids) > 1:
                        out.append((ids, list(ids)))
            continue
        if len(ids) > 1 and any(x != -100 for x in lab[1:]):
            out.append((ids, lab))
    return out


def _batch(items):
    T = max(len(i) for i, _ in items)
    pad = SESSION.tok.pad_token_id or SESSION.tok.eos_token_id or 0
    ids = torch.tensor([i + [pad] * (T - len(i)) for i, _ in items], device=SESSION.device)
    mask = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i, _ in items], device=SESSION.device)
    lab = torch.tensor([l + [-100] * (T - len(l)) for _, l in items], device=SESSION.device)
    return ids, mask, lab


def identical_experts(targets: dict) -> bool:
    """True if every MoE layer whose router is trained has all experts equal (then the LM loss cannot move the router)."""
    blocks = moe_layers()
    params = dict(SESSION.model.named_parameters())
    hit = []
    for L, (path, mi) in blocks.items():
        if f"{path}.{mi['router']}.weight" in targets and mi["fused"]:
            ps = [params[f"{path}.{mi['experts']}.{n}"] for n in params_of(path, mi)]
            hit.append(all(bool((p == p[:1]).all()) for p in ps))
    return bool(hit) and all(hit)


def train(targets: dict, rows: list[dict], steps: int, lr: float, batch: int, max_len: int, balance: float,
          seed: int, progress=None, use_stack: bool = True) -> tuple[dict, dict]:
    """Returns (patch items, metrics). `progress(range)` wraps the step loop."""
    from torch.func import functional_call
    from .gen import padding_safe
    from .hooks import STACK
    import dataclasses
    import random
    model = SESSION.model
    data = encode_rows(rows, max_len)
    if len(data) < 2:
        raise ValueError("the dataset gave fewer than 2 usable rows")
    rng = random.Random(seed)
    rng.shuffle(data)
    safe = padding_safe(use_stack)
    ivs = [i for i in STACK.stack if i.enabled and not i.part] if use_stack else []
    if any(i.positions in ("last", "gen") for i in ivs) and any(lab[0] != -100 for _, lab in data):
        raise ValueError("the Stack edits only the last or the generated tokens, which no loss on plain training text reads: "
                         "give the edit positions all, use input / target rows, or switch the Stack off")
    n_eval = max(1, min(8, len(data) // 5))
    ev, tr = data[:n_eval], data[n_eval:]
    params = dict(model.named_parameters())
    old_grad = {n: p.requires_grad for n, p in params.items()}
    deltas = {n: torch.zeros((len(ix),) + tuple(params[n].shape[1:]), dtype=torch.float32, device=params[n].device,
                             requires_grad=True) for n, ix in targets.items()}
    # router modules whose logits feed the load-balancing term
    blocks = moe_layers()
    logits_seen, hooks = [], []
    for L, (path, mi) in blocks.items():
        if f"{path}.{mi['router']}.weight" in targets:
            def hook(_m, _a, out, mi=mi):
                lg = out[0] if isinstance(out, (tuple, list)) else out
                logits_seen.append((lg.float().reshape(-1, mi["num_experts"]), mi["top_k"] or 2))
            hooks.append(model.get_submodule(f"{path}.{mi['router']}").register_forward_hook(hook))

    def overrides():
        out = {}
        for n, ix in targets.items():
            base = params[n].detach()
            i = torch.tensor(ix, device=base.device)
            out[n] = base.index_add(0, i, deltas[n].to(base.dtype))
        return out

    def call(ids, mask):
        return functional_call(model, overrides(), args=(), kwargs=dict(input_ids=ids, attention_mask=mask, use_cache=False)).logits

    def lm_loss(items):
        if safe:
            ids, mask, lab = _batch(items)
            sel = lab[:, 1:] != -100
            return F.cross_entropy(call(ids, mask)[:, :-1][sel].float(), lab[:, 1:][sel])
        # edits placed relative to a text's end or to the prompt: one row at a time, "last" following generation
        got, want = [], []
        for item in items:
            ids, mask, lab = _batch([item])
            n = ids.shape[1]
            p = max(1, sum(x == -100 for x in item[1]))                     # prompt length (a plain text is all prompt)
            p = p if item[1][0] == -100 else n
            here = [dataclasses.replace(i, positions=list(range(p - 1, n))) if i.positions == "last" else i for i in ivs]
            with STACK.run(use_stack=False, extra=here, prompt_len=p):
                logits = call(ids, mask)
            sel = lab[:, 1:] != -100
            got.append(logits[:, :-1][sel].float())
            want.append(lab[:, 1:][sel])
        return F.cross_entropy(torch.cat(got), torch.cat(want))

    @torch.no_grad()
    def evaluate():
        return sum(float(lm_loss(ev[i:i + batch])) for i in range(0, len(ev), batch)) / len(range(0, len(ev), batch))

    losses = []
    try:
        for p in params.values():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(list(deltas.values()), lr=lr, weight_decay=0.0)
        with STACK.run(use_stack=use_stack and safe):
            before = evaluate()
            order = []
            for _ in (progress(range(steps)) if progress else range(steps)):
                if len(order) < batch:
                    order = list(range(len(tr)))
                    rng.shuffle(order)
                items = [tr[order.pop()] for _ in range(min(batch, len(order)))]
                logits_seen.clear()
                loss = lm_loss(items)
                total = loss
                if balance and logits_seen:
                    aux = 0.0
                    seen = [(torch.cat([lg for lg, _ in logits_seen[i::len(hooks)]]), logits_seen[i][1])
                            for i in range(len(hooks))]                      # one entry per router, whatever the rows per call
                    for lg, k in seen:
                        prob = lg.softmax(-1)
                        chosen = F.one_hot(lg.topk(k, -1).indices, lg.shape[-1]).sum(1).float()
                        aux = aux + lg.shape[-1] * (chosen.mean(0) * prob.mean(0)).sum() / k - 1
                    total = loss + balance * aux / len(seen)
                opt.zero_grad()
                total.backward()
                opt.step()
                losses.append(float(loss.detach()))
            logits_seen.clear()
            after = evaluate()
    finally:
        for h in hooks:
            h.remove()
        for n, p in params.items():
            p.requires_grad_(old_grad[n])
    items = {n: {"rows": ix, "delta": deltas[n].detach().cpu()} for n, ix in targets.items()}
    return items, {"eval_loss_before": before, "eval_loss_after": after, "losses": losses,
                   "n_train": len(tr), "n_eval": len(ev), "n_params": int(sum(d.numel() for d in deltas.values()))}


def save_patch(name: str, items: dict, meta: dict) -> int:
    aid = db.add_artifact(name, "moe_patch", SESSION.source, meta, "")
    path = db.artifact_dir("moe_patch") / f"{aid}.pt"
    torch.save({"items": items}, path)
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    return aid


# ---------------- saved model folders as library artifacts ----------------
def sync_models():
    """Every folder under data/models with a config.json is listed as a 'model' artifact; rows whose folder is gone are dropped."""
    import json
    root = db.DATA / "models"
    have = {a["path"]: a for a in db.list_artifacts("model")}
    found = set()
    for cfg in sorted(root.glob("*/config.json")):
        folder = str(cfg.parent)
        found.add(folder)
        if folder in have:
            continue
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        meta = {"model_type": c.get("model_type"), "layers": c.get("num_hidden_layers"),
                "experts": c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts"),
                "top_k": c.get("num_experts_per_tok")}
        db.add_artifact(cfg.parent.name, "model", "", meta, folder)
    for path, a in have.items():
        if path not in found:
            db.q("DELETE FROM artifacts WHERE id=?", (a["id"],))
