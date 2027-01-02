"""Inspect tools: logit lens, attention maps, per-layer residual stats, probe-set probabilities,
and reading any direction through the unembedding. All respect the intervention stack
(`use_stack`), so every view can be taken on the edited model as well as the base one."""
from __future__ import annotations

import torch
from pydantic import BaseModel, Field

from ..core import datasets as DS
from ..core import plots as P
from ..core.gen import format_prompt, target_logprob
from ..core.hooks import STACK
from ..core import picture_acts as PA
from ..core.picture_form import KINDS, LM, PICTURE, _PictureIn
from ..core.registry import tool
from ..core.session import SESSION
from ..core.vectors import resolve_direction
from . import view_pictures as VP


def _tok(i: int) -> str:
    """Printable token string (newlines/tabs escaped so heatmap cells stay one line)."""
    return SESSION.tok.decode([int(i)]).replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def _labels(ids) -> list[str]:
    """Token labels unique per position (plotly merges duplicate category labels)."""
    return [f"{k}:{_tok(i)}" for k, i in enumerate(ids)]


def _stack_note(use_stack: bool) -> str:
    n = sum(i.enabled for i in STACK.stack) if use_stack else 0
    return f"stack on ({n} active)" if use_stack and n else "no intervention"


# =====================================================================================
# 1. logit lens
# =====================================================================================
class LensIn(BaseModel):
    prompt: str = Field("The capital of France is", json_schema_extra={"multiline": True})
    chat: bool = Field(False, description="wrap the prompt in the chat template")
    top_k: int = Field(5, description="tokens per layer in the table (last position)")
    target: str = Field("", description="optional token/word; plots its probability and rank per layer at the last position")
    use_stack: bool = True


@tool("logit_lens", "Inspect", "Logit lens",
      "Decode the residual stream at every layer through the final norm + unembedding.", LensIn)
def logit_lens(inp: LensIn, ctx):
    n_layers, tok = SESSION.n_layers, SESSION.tok
    text = format_prompt(inp.prompt, inp.chat)
    enc = SESSION.encode(text)
    ids = enc["input_ids"][0].tolist()
    T = len(ids)
    cap_keys = [(l, "resid_post") for l in range(n_layers)]
    with torch.no_grad():
        with STACK.run(use_stack=inp.use_stack, capture=cap_keys, prompt_len=T) as cap:
            real = SESSION.model(**enc).logits[0, -1].float().cpu()

        tid = None
        if inp.target.strip():
            t_ids = tok(inp.target, add_special_tokens=False)["input_ids"]
            if not t_ids:
                raise ValueError("target tokenises to nothing")
            tid = t_ids[0]
            if len(t_ids) > 1:
                ctx.log(f"target has {len(t_ids)} tokens; tracking the first: {_tok(tid)!r}")

        top1_p, top1_t, rows, tgt_p, tgt_rank = [], [], [], [], []
        last_top = []                      # per layer: [[token, prob] x 5+] at the last position (drawn above the model in 3D)
        last_lens = None
        k = max(1, inp.top_k)
    # under the Stack again: edits on the output layer or final norm are part of the lens, as of the model's own output
    with torch.no_grad(), STACK.run(use_stack=inp.use_stack, prompt_len=T):
        for l in ctx.progress(range(n_layers), desc="logit lens"):
            h = cap[(l, "resid_post")][0][0].to(SESSION.device, SESSION.dtype)       # (T, d)
            logits = SESSION.logits_from_resid(h).float().cpu()                       # (T, V)
            probs = torch.softmax(logits, -1)
            p1, i1 = probs.max(-1)
            top1_p.append(p1.tolist())
            top1_t.append([_tok(i) for i in i1.tolist()])
            tp, ti = probs[-1].topk(max(k, 5))
            last_top.append([[_tok(i), round(p, 5)] for p, i in zip(tp.tolist(), ti.tolist())])
            rows.append([l] + [f"{_tok(i)}  {p:.3f}" for p, i in zip(tp.tolist()[:k], ti.tolist()[:k])])
            if tid is not None:
                tgt_p.append(float(probs[-1, tid]))
                tgt_rank.append(int((logits[-1] > logits[-1, tid]).sum()) + 1)
            last_lens = logits[-1]
        check = float((last_lens - real).abs().max())

    labels = _labels(ids)
    plots = [P.heatmap(top1_p, x=labels, y=[f"L{l}" for l in range(n_layers)], text=top1_t,
                       title=f"Logit lens: top-1 probability (cell = top-1 token) - {_stack_note(inp.use_stack)}",
                       xlabel="token position", ylabel="layer", zmin=0, zmax=1,
                       height=max(420, 22 * n_layers + 120))]
    if tid is not None:
        plots.append(P.lines({"P(target)": tgt_p}, x=list(range(n_layers)),
                             title=f"P({_tok(tid)!r}) at last position", xlabel="layer", ylabel="probability"))
        plots.append(P.lines({"rank (1 = top)": tgt_rank}, x=list(range(n_layers)),
                             title=f"Rank of {_tok(tid)!r} at last position", xlabel="layer", ylabel="rank"))
    data = {"check": check, "tokens": [_tok(i) for i in ids], "stack": _stack_note(inp.use_stack),
            "last_layer_top1": top1_t[-1][-1],
            # for the 3D scene (a line above the layers): the prompt, top-1 probability and top tokens of the last position per layer
            "prompt": inp.prompt, "last_top1_p": [p[-1] for p in top1_p], "last_top": last_top, "target": _tok(tid) if tid is not None else None}
    if tid is not None:
        data.update({"target_prob": tgt_p, "target_rank": tgt_rank})
    return {"text": f"last-layer lens vs real logits: max|diff| = {check:.3e}. Final top-1 at last position: "
                    f"{top1_t[-1][-1]!r}. {_stack_note(inp.use_stack)}.",
            "table": P.table(["layer"] + [f"top{i + 1}" for i in range(k)], rows),
            "plots": plots, "data": data}


# =====================================================================================
# 2. attention
# =====================================================================================
class AttnIn(_PictureIn):
    prompt: str = Field("The quick brown fox jumps over the lazy dog",
                        json_schema_extra={"multiline": True, "picture_default": "a photo of a cat"})
    chat: bool = Field(False, json_schema_extra=LM)
    layer: int = Field(14, json_schema_extra={"picture_default": -1})
    heads: str = Field("all", description="'all' or e.g. 0,3,5 (max 16 plotted)")
    use_stack: bool = True
    place: str = Field("", description="the place to look from: row,col on the layer's grid (blank = the centre)",
                       json_schema_extra=PICTURE)
    record: str = Field("", description="the one denoising step to look at (blank = the middle of the run)",
                        json_schema_extra=PICTURE)


@tool("attention", "Inspect", "Attention maps",
      "The model's own attention weights for chosen heads of one layer. Image models: where one place of the picture looks, "
      "as a map per head over the picture (layer -1 = the last one with attention).", AttnIn, kinds=KINDS)
def attention(inp: AttnIn, ctx):
    if PA.is_picture_model():
        return VP.attention(inp, ctx)
    n = SESSION.n_layers
    layer = inp.layer % n if inp.layer < 0 else inp.layer
    if not 0 <= layer < n:
        raise ValueError(f"layer {inp.layer} out of range 0..{n - 1}")
    enc = SESSION.encode(format_prompt(inp.prompt, inp.chat))
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        with STACK.run(use_stack=inp.use_stack, prompt_len=len(ids)):
            out = SESSION.model(**enc, output_attentions=True)
    if not out.attentions or out.attentions[layer] is None:
        raise RuntimeError("model returned no attention weights (needs attn_implementation='eager')")
    A = out.attentions[layer][0].float().cpu()          # (H, T, T)
    H = A.shape[0]
    spec = inp.heads.strip().lower()
    heads = list(range(H)) if spec in ("", "all") else [int(x) for x in inp.heads.replace(" ", "").split(",") if x]
    bad = [h for h in heads if not 0 <= h < H]
    if bad:
        raise ValueError(f"heads {bad} out of range 0..{H - 1}")
    skipped = max(0, len(heads) - 16)
    heads = heads[:16]
    labels = _labels(ids)
    plots = []
    for h in ctx.progress(heads, desc="heads"):
        fig = P.heatmap(A[h].tolist(), x=labels, y=labels, colorscale="Blues", zmin=0, zmax=1,
                        title=f"Layer {layer} head {h} - {_stack_note(inp.use_stack)}",
                        xlabel="key (attended to)", ylabel="query", height=480)
        fig["layout"]["yaxis"]["autorange"] = "reversed"
        plots.append(fig)
    # per-head summary: mean attention on the first token (sink) and on the previous token
    T = A.shape[-1]
    sink = A[:, :, 0].mean(1).tolist()
    prev = [float(A[h].diagonal(-1).mean()) if T > 1 else 0.0 for h in range(H)]
    rows = [[h, round(sink[h], 3), round(prev[h], 3), _tok(ids[int(A[h, -1].argmax())])] for h in heads]
    note = f" ({skipped} more heads not plotted)" if skipped else ""
    return {"text": f"layer {layer}, {len(heads)} head(s) plotted of {H}{note}; {_stack_note(inp.use_stack)}",
            "table": P.table(["head", "mean attn to first token", "mean attn to previous token",
                              "last query attends most to"], rows),
            "plots": plots, "data": {"layer": layer, "n_heads": H, "tokens": [_tok(i) for i in ids]}}


# =====================================================================================
# 3. layer stats
# =====================================================================================
class StatsIn(_PictureIn):
    prompt: str = Field("The capital of France is",
                        json_schema_extra={"multiline": True, "picture_default": "a photo of a cat"},
                        description="used when dataset is blank")
    dataset: str = Field("", description="optional dataset (blank = use the prompt)",
                         json_schema_extra={"optional": True, "choices": "datasets", **LM})
    n_texts: int = Field(20, description="first N texts of the dataset", json_schema_extra=LM)
    max_tokens: int = Field(128, description="truncate each dataset text", json_schema_extra=LM)
    chat: bool = Field(False, json_schema_extra=LM)
    exclude_first_token: bool = Field(True, description="drop position 0 from means (attention-sink token has a huge norm)",
                                      json_schema_extra=LM)
    use_stack: bool = True


@tool("layer_stats", "Inspect", "Layer statistics",
      "Per layer: residual norm, attn/mlp update norms, cosine between consecutive residuals. Image models: the size of each "
      "layer's output per denoising step.", StatsIn, long=True, kinds=KINDS)
def layer_stats(inp: StatsIn, ctx):
    if PA.is_picture_model():
        return VP.layer_stats(inp, ctx)
    n = SESSION.n_layers
    keys = [(0, "resid_pre")] + [(l, s) for l in range(n) for s in ("resid_post", "attn_out", "mlp_out")]
    texts = DS.texts(inp.dataset, inp.n_texts) if inp.dataset.strip() else [inp.prompt]
    single = len(texts) == 1
    acc = {k: [] for k in ("resid", "attn", "mlp", "cos")}
    pos_norm = None
    for t in ctx.progress(texts, desc="layer stats"):
        enc = SESSION.encode(format_prompt(t, inp.chat), max_length=inp.max_tokens)
        T = enc["input_ids"].shape[1]
        with torch.no_grad():
            with STACK.run(use_stack=inp.use_stack, capture=keys, prompt_len=T) as cap:
                SESSION.model(**enc)
        sl = slice(1, None) if (inp.exclude_first_token and T > 1) else slice(None)
        g = lambda l, s: cap[(l, s)][0][0]                                    # (T, d)
        post = [g(l, "resid_post") for l in range(n)]
        pre = [g(0, "resid_pre")] + post[:-1]
        acc["resid"].append([float(post[l][sl].norm(dim=-1).mean()) for l in range(n)])
        acc["attn"].append([float(g(l, "attn_out")[sl].norm(dim=-1).mean()) for l in range(n)])
        acc["mlp"].append([float(g(l, "mlp_out")[sl].norm(dim=-1).mean()) for l in range(n)])
        acc["cos"].append([float(torch.cosine_similarity(pre[l][sl], post[l][sl], dim=-1).mean()) for l in range(n)])
        if single:
            pos_norm = [post[l].norm(dim=-1).tolist() for l in range(n)]
            toks = enc["input_ids"][0].tolist()
    mean = {k: torch.tensor(v).mean(0).tolist() for k, v in acc.items()}
    xs = list(range(n))
    plots = [
        P.lines({"residual (resid_post)": mean["resid"]}, x=xs, title="Mean residual norm per layer",
                xlabel="layer", ylabel="L2 norm"),
        P.lines({"attn_out": mean["attn"], "mlp_out": mean["mlp"]}, x=xs,
                title="Mean norm of the attention / MLP update", xlabel="layer", ylabel="L2 norm"),
        P.lines({"cos(resid_{l-1}, resid_l)": mean["cos"]}, x=xs,
                title="Cosine similarity between consecutive residuals", xlabel="layer", ylabel="cosine"),
    ]
    if single:
        c0 = 1 if (inp.exclude_first_token and len(toks) > 1) else 0
        plots.append(P.heatmap([row[c0:] for row in pos_norm], x=_labels(toks)[c0:], y=[f"L{l}" for l in range(n)],
                               title="Residual norm: layer x position", xlabel="token position", ylabel="layer",
                               height=max(420, 22 * n + 120)))
    rows = [[l, round(mean["resid"][l], 3), round(mean["attn"][l], 3), round(mean["mlp"][l], 3),
             round(mean["cos"][l], 4)] for l in range(n)]
    return {"text": f"{len(texts)} text(s); {_stack_note(inp.use_stack)}",
            "table": P.table(["layer", "resid norm", "attn_out norm", "mlp_out norm", "cos(prev, this)"], rows),
            "plots": plots, "data": {"resid_norm": mean["resid"], "attn_norm": mean["attn"],
                                     "mlp_norm": mean["mlp"], "cos_consecutive": mean["cos"]}}


# =====================================================================================
# 4. token probabilities
# =====================================================================================
class ProbIn(BaseModel):
    dataset: str = Field("probe_words", description="probe dataset (ignored when 'input' is filled)",
                         json_schema_extra={"choices": "datasets:probe"})
    limit: int = Field(200, description="max rows")
    input: str = Field("", description="single pair: prompt", json_schema_extra={"multiline": True})
    target: str = Field("", description="single pair: target continuation (mind the leading space)")
    compare_base: bool = Field(True, description="also score with the stack switched off")
    use_stack: bool = True


@tool("token_probs", "Inspect", "Token probabilities",
      "P(target | input) for a probe set: first-token and sequence probability, base vs stack.", ProbIn, long=True)
def token_probs(inp: ProbIn, ctx):
    rows_in = ([{"input": inp.input, "target": inp.target, "category": "single"}] if inp.input.strip()
               else DS.rows(inp.dataset, inp.limit))
    base_on = inp.compare_base or not inp.use_stack
    out_rows, by_cat = [], {}
    for r in ctx.progress(rows_in, desc="probabilities"):
        cat = r.get("category", "default")
        # Different forward shapes can produce a visible delta even for an identity edit in bfloat16.
        base = target_logprob(r["input"], r["target"], use_stack=False, match_stack=inp.use_stack) if base_on else None
        edit = target_logprob(r["input"], r["target"], use_stack=True) if inp.use_stack else None
        b1, b2 = (base["first_token_prob"], base["seq_prob"]) if base else (None, None)
        e1, e2 = (edit["first_token_prob"], edit["seq_prob"]) if edit else (None, None)
        d1 = e1 - b1 if (base and edit) else None
        d2 = e2 - b2 if (base and edit) else None
        out_rows.append([cat, r["input"], r["target"], b1, e1, d1, b2, e2, d2])
        by_cat.setdefault(cat, []).append((b1, e1, b2, e2))

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    cats = list(by_cat)
    mb = [mean([x[0] for x in by_cat[c]]) for c in cats]
    me = [mean([x[1] for x in by_cat[c]]) for c in cats]
    traces = []
    if base_on:
        traces.append({"type": "bar", "name": "base", "x": cats, "y": mb})
    if inp.use_stack:
        traces.append({"type": "bar", "name": "stack", "x": cats, "y": me})
    fig = {"data": traces, "layout": {"title": {"text": "Mean first-token probability by category"},
                                      "barmode": "group", "yaxis": {"title": {"text": "probability"}},
                                      "margin": {"l": 60, "r": 20, "t": 40, "b": 60}}}
    def r4(v):
        return None if v is None else round(v, 5)
    table_rows = [[r[0], r[1], r[2]] + [r4(v) for v in r[3:]] for r in out_rows]
    cat_rows = [[c, len(by_cat[c]), r4(mb[i]), r4(me[i]),
                 r4(me[i] - mb[i]) if (mb[i] is not None and me[i] is not None) else None]
                for i, c in enumerate(cats)]
    return {"text": f"{len(out_rows)} row(s); {_stack_note(inp.use_stack)}",
            "table": P.table(["category", "input", "target", "first-tok p (base)", "first-tok p (stack)", "delta",
                              "seq p (base)", "seq p (stack)", "delta seq"], table_rows),
            "plots": [fig],
            "data": {"by_category": {"categories": cats, "n": [len(by_cat[c]) for c in cats],
                                     "mean_first_base": mb, "mean_first_stack": me},
                     "category_table": cat_rows}}


# =====================================================================================
# 5. direction -> tokens
# =====================================================================================
class DirIn(BaseModel):
    direction: str = Field("random", description="vector:<id> | sae:<id>:<feature> | random[:seed] | dim:<i> | paste",
                           json_schema_extra={"choices": "directions"})
    pasted: str = Field("", description="numbers when direction = paste", json_schema_extra={"multiline": True})
    top_k: int = 25
    through_final_norm: bool = Field(False, description="apply the final norm to the vector before the unembedding "
                                                        "(RMS-rescales and applies the norm weights)")


@tool("direction_tokens", "Inspect", "Direction -> tokens",
      "Read any vector / SAE feature / steering direction through the unembedding: top and bottom tokens.", DirIn)
def direction_tokens(inp: DirIn, ctx):
    v = resolve_direction(inp.direction, inp.pasted)
    with torch.no_grad():
        x = v.to(SESSION.device, SESSION.dtype)
        if inp.through_final_norm:
            x = SESSION.final_norm(x)
        scores = (SESSION.unembed.weight @ x).float().cpu()   # linear map, no bias (direction has no offset)
    k = max(1, inp.top_k)
    hi, hi_i = scores.topk(k)
    lo, lo_i = (-scores).topk(k)
    rows = [[r + 1, _tok(hi_i[r]), round(float(hi[r]), 4), _tok(lo_i[r]), round(float(-lo[r]), 4)] for r in range(k)]
    return {"text": f"{inp.direction}: |v| = {float(v.norm()):.4f}; score mean {float(scores.mean()):.4f}, "
                    f"std {float(scores.std()):.4f}"
                    f"{' (through final norm)' if inp.through_final_norm else ''}",
            "table": P.table(["rank", "top token", "score", "bottom token", "score"], rows),
            "data": {"top": [[_tok(i), float(s)] for s, i in zip(hi, hi_i)],
                     "bottom": [[_tok(i), float(-s)] for s, i in zip(lo, lo_i)],
                     "norm": float(v.norm())}}
