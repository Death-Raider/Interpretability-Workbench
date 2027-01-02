"""Vision-language model tools (ROADMAP.md, LLaVA steps L2-L3).

image_lens     which word the language model reads in every image patch: the logit lens applied to the image tokens,
               at the projector's output or after any decoder layer, drawn over the picture.
vision_layers  how the vision encoder's residual stream grows block by block, and which block the projector reads.
image_attention  how much a chosen text token attends to each image patch, at one decoder layer, drawn over the picture.
patch_activations  per-patch size (or one unit) of any site: decoder sites at the image tokens, or the vision encoder's.
occlusion_scan  (L4) ablate the image patches block by block at the projector output and see which ones the answer needs.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core.gen import forward, format_prompt
from ..core.hooks import STACK, Intervention
from ..core.registry import tool
from ..core.session import SESSION
from .model import image_figure
from .stack import Site, site_layers

G = "Vision"


def _need_image():
    SESSION.require()
    if not SESSION.is_vlm:
        raise ValueError(f"{SESSION.source} is a text-only model: these tools need a vision-language model (e.g. LLaVA).")
    if SESSION.image is None:
        raise ValueError("no image set: run 'set_image' first.")


def _clean(t: str) -> str:
    return t.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r").strip() or repr(t)


_NORM32: list = [None, None]          # [the model's final norm, its float32 copy]


@torch.no_grad()
def _logits_fp32(h: torch.Tensor) -> torch.Tensor:
    """Logits (vocab,) float32 on the CPU for one residual vector h (d,), final norm + lm_head done in float32.
    Same maths as SESSION.logits_from_resid, which runs in the model's dtype (bf16: logits come in steps of 0.125)."""
    import copy
    S = SESSION
    norm = S.final_norm
    if norm._forward_hooks or S.unembed._forward_hooks:       # a Stack edit (or LoRA) there: go through the modules
        return S.logits_from_resid(h.to(S.unembed.weight.device, S.dtype)[None])[0].float().cpu()
    if _NORM32[0] is not norm:
        _NORM32[0], _NORM32[1] = norm, copy.deepcopy(norm).float()
    W = S.unembed.weight
    x = _NORM32[1](h.to(W.device).float()[None])
    out = torch.cat([x @ W[i:i + 16384].float().T for i in range(0, W.shape[0], 16384)], -1)
    b = getattr(S.unembed, "bias", None)
    out = out + b.float() if b is not None else out
    sc = getattr(S.cfg, "logits_scaling", None)
    out = out / sc if sc else out
    cap = getattr(S.cfg, "final_logit_softcapping", None)
    out = cap * torch.tanh(out / cap) if cap else out
    return out[0].float().cpu()


def _image_positions(prompt: str, chat: bool) -> tuple[list[int], tuple[int, int] | None]:
    """Positions of the first image's tokens in the formatted prompt, and its (rows, cols) grid."""
    ids = SESSION.encode(format_prompt(prompt, chat))["input_ids"][0].tolist()
    tid = SESSION.image_token_id
    pos = [i for i, t in enumerate(ids) if t == tid]
    if not pos:
        raise ValueError(f"the prompt has no image: put <image> in it.")
    grid = SESSION.image_grid()
    if grid and len(pos) >= grid[0] * grid[1]:
        pos = pos[:grid[0] * grid[1]]           # several <image> in the prompt: the first one
    else:
        grid = None
    return pos, grid


def _title(main: str, sub: str = "") -> dict:
    """A plot title that fits a ~300 px panel: a short first line, details (small) on a second line."""
    return {"text": main + (f"<br><sup>{sub}</sup>" if sub else ""), "font": {"size": 13}, "x": 0.02, "xanchor": "left"}


def _short(s: str, n: int = 14) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def _nice_ticks(vmax: float, n: int = 5) -> tuple[list[float], float]:
    """Round tick values 0..top (step 1, 2 or 5 x 10^k) covering [0, vmax] in about n steps, and the top."""
    if not vmax or not math.isfinite(vmax) or vmax <= 0:
        return [0.0, 1.0], 1.0
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    k = math.ceil(vmax / step - 1e-9)
    ticks = [round(i * step, 10) for i in range(k + 1)]
    return ticks, ticks[-1]


def _overlay(z, grid, title, colorscale="Viridis", zmin=None, zmax=None, hover=None, colorbar_title="") -> dict:
    """A (rows x cols) heatmap drawn partly transparent over the image. No per-cell text (729 cells would be unreadable):
    the value / word is in the hover. Axes show exactly the patch grid, with square cells, filling the panel's width."""
    import base64
    import io
    r, c = grid
    ip = getattr(SESSION.processor, "image_processor", None)
    size = getattr(ip, "crop_size", None) or getattr(ip, "size", None)
    img = SESSION.image
    if isinstance(size, dict) and size.get("height") and size.get("width"):
        img = img.resize((size["width"], size["height"]))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    tr = {"type": "heatmap", "z": z, "x": list(range(c)), "y": list(range(r)), "colorscale": colorscale, "opacity": .55,
          "xgap": 0, "ygap": 0, "hoverongaps": False,
          "colorbar": {"thickness": 8, "len": 0.9, "xpad": 2, "tickfont": {"size": 9}, "title": {"text": colorbar_title, "font": {"size": 9}}},
          "hovertemplate": "patch (%{y}, %{x})<br>%{customdata}<extra></extra>"}
    tr["customdata"] = hover if hover else [[f"{v:.4g}" for v in row] for row in z]
    if zmin is not None:
        tr["zmin"], tr["zmax"] = zmin, zmax
    # no fixed height: the plot fills its box (panel, or the expanded view); constrain="domain" on both axes keeps the
    # cells square by shrinking the drawn area (never by padding the axis ranges, which squashed the picture)
    return {"data": [tr], "layout": {
        "title": title if isinstance(title, dict) else _title(title), "margin": {"l": 28, "r": 8, "t": 58, "b": 22},
        "xaxis": {"range": [-.5, c - .5], "showgrid": False, "zeroline": False, "constrain": "domain", "constraintoward": "center",
                  "tickfont": {"size": 9}, "side": "bottom"},
        "yaxis": {"range": [r - .5, -.5], "showgrid": False, "zeroline": False, "scaleanchor": "x", "scaleratio": 1,
                  "constrain": "domain", "constraintoward": "middle", "tickfont": {"size": 9}},
        "images": [{"source": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), "xref": "x",
                    "yref": "y", "x": -.5, "y": -.5, "sizex": c, "sizey": r, "xanchor": "left", "yanchor": "top",
                    "sizing": "stretch", "layer": "below"}]}}


def _plain(title: dict | str) -> str:
    t = title["text"] if isinstance(title, dict) else title
    return t.replace("<br>", " - ").replace("<sup>", "").replace("</sup>", "")


def _patch_grid(values, grid, label, diverging=False, pos0=None, vmin=None, vmax=None):
    """Machine-readable per-patch grid for the UI's 3D image plane (data["patch_grid"]); None when there is no plain grid."""
    if not grid:
        return None
    r, c = grid
    vals = [float(x) for x in values]
    if len(vals) < r * c:
        return None
    pg = {"rows": r, "cols": c, "values": [vals[i * c:(i + 1) * c] for i in range(r)], "label": label, "diverging": bool(diverging)}
    if pos0 is not None:
        pg["pos0"] = int(pos0)                 # prompt position of patch (0, 0): patch (i, j) is token pos0 + i * cols + j
    if vmin is not None and vmax is not None:
        pg["vmin"], pg["vmax"] = float(vmin), float(vmax)
    return pg


class LensIn(BaseModel):
    prompt: str = Field("<image>\nWhat is in this picture?", json_schema_extra={"multiline": True},
                        description="must contain <image> (the first image in it is read)")
    chat: bool = Field(True, description="wrap in the chat template, as the model is used")
    site: Literal["proj_out", "resid_post"] = Field(
        "resid_post", description="proj_out = straight out of the projector, before any decoder layer; "
                                  "resid_post = the image tokens' residual after decoder layer `layer`")
    layer: int = Field(-1, description="decoder layer for resid_post (-1 = the last)",
                       json_schema_extra={"show_if": {"site": ["resid_post"]}})
    target: str = Field("", description="optional word: show P(word) per patch instead of each patch's top word")
    use_stack: bool = True


@tool("image_lens", G, "Image logit lens",
      "Which word the language model reads in each image patch: the logit lens on the image tokens, drawn over the picture.",
      LensIn, long=True)
def image_lens(inp: LensIn, ctx):
    _need_image()
    pos, grid = _image_positions(inp.prompt, inp.chat)
    layer = 0 if inp.site == "proj_out" else inp.layer % SESSION.n_layers
    key = (layer, inp.site)
    _, cap, toks = forward(inp.prompt, use_stack=inp.use_stack, chat=inp.chat, capture=[key])
    h = cap[key].float()
    h = h if inp.site == "proj_out" else h[pos]           # projector output = the image tokens only
    h = h[:len(pos)]
    with torch.no_grad(), STACK.run(use_stack=inp.use_stack):
        lp = torch.log_softmax(SESSION.logits_from_resid(h.to(SESSION.device, SESSION.dtype)).float(), -1).cpu()
    where = "projector output" if inp.site == "proj_out" else f"after decoder layer {layer}"
    notes = []
    if inp.target:
        tid = SESSION.tok(inp.target, add_special_tokens=False)["input_ids"]
        if not tid:
            raise ValueError(f"target {inp.target!r} tokenises to nothing")
        if len(tid) > 1:
            notes.append(f"{inp.target!r} is {len(tid)} tokens; using the first, {SESSION.tok.decode([tid[0]])!r}")
        val = lp[:, tid[0]].exp()
        title = _title(f"P({_short(SESSION.tok.decode([tid[0]]))!r}) per patch", where)
        z = val.tolist()
    else:
        top_p, top_i = lp.max(-1)
        val = top_p.exp()
        title = _title("Top word per patch", f"{where}; colour = its probability")
        z = val.tolist()
    top3 = lp.topk(3, -1)
    hov = [" · ".join(f"{_clean(SESSION.tok.decode([i]))} {p:.2f}" for i, p in zip(ii, pp.exp().tolist()))
           for ii, pp in zip(top3.indices.tolist(), top3.values)]
    if inp.target:
        hov = [f"P({_short(SESSION.tok.decode([tid[0]]))!r}) = {v:.3f}<br>top: {h}" for v, h in zip(z, hov)]
    plots = []
    if grid:
        plots.append(_overlay(_sh(z, grid), grid, title, hover=_sh(hov, grid), colorbar_title="P"))
    else:
        notes.append("the image tokens are not one plain grid here, so they are listed in order instead of drawn over the image")
    wins = Counter(_clean(SESSION.tok.decode([i])) for i in lp.argmax(-1).tolist())
    rows = [[w, n, f"{100 * n / len(pos):.1f}%"] for w, n in wins.most_common(15)]
    text = (f"{len(pos)} image tokens ({grid[0]}x{grid[1]} patches) read {where}. " if grid else f"{len(pos)} image tokens read {where}. ") + \
        f"Most common top words: {', '.join(f'{w!r} ({n})' for w, n in wins.most_common(5))}." + \
        ("\n" + "\n".join(notes) if notes else "")
    return {"text": text, "plots": plots, "table": {"columns": ["top word", "patches", "share"], "rows": rows},
            "data": {"grid": grid, "site": inp.site, "layer": layer, "target": inp.target or None,
                     "patch_grid": _patch_grid(z, grid, _plain(title), pos0=pos[0], vmin=0.0, vmax=max(max(z), 1e-6))}}


class VisLayersIn(BaseModel):
    prompt: str = Field("<image>\nWhat is in this picture?", json_schema_extra={"multiline": True})
    chat: bool = True


@tool("vision_layers", G, "Vision encoder layers",
      "Per vision-encoder block: residual size, how much the block rewrote it, and which block the projector reads.",
      VisLayersIn, long=True)
def vision_layers(inp: VisLayersIn, ctx):
    _need_image()
    n = len(SESSION.vision_layers)
    keys = [(l, "vis_resid_post") for l in range(n)] + [(0, "vis_resid_pre")]
    _, cap, _ = forward(inp.prompt, use_stack=True, chat=inp.chat, capture=keys)
    xs = [cap[(0, "vis_resid_pre")].float()] + [cap[(l, "vis_resid_post")].float() for l in range(n)]
    norm = [float(x.norm(dim=-1).mean()) for x in xs]
    cos = [None] + [float(torch.nn.functional.cosine_similarity(xs[i], xs[i - 1], dim=-1).mean()) for i in range(1, n + 1)]
    used = set((SESSION.vision_info() or {}).get("feature_layers") or [])
    rows = [[("embeddings" if i == 0 else f"block {i - 1}"), round(norm[i], 2),
             "" if cos[i] is None else round(1 - cos[i], 3), "← projector reads this" if i in used else ""]
            for i in range(n + 1)]
    x = ["emb"] + [str(i) for i in range(n)]
    rew = [None if c is None else 1 - c for c in cos]
    ticks, top = _nice_ticks(max([v for v in rew if v is not None] or [0]), 5)
    fig = {"data": [{"type": "bar", "x": x, "y": norm, "name": "mean |residual|"},
                    {"type": "scatter", "x": x, "y": rew, "name": "1 − cos to previous",
                     "yaxis": "y2", "mode": "lines+markers"}],
           "layout": {"title": _title("Vision encoder", f"{SESSION.vision_info().get('type')}, {n} blocks"),
                      "xaxis": {"title": {"text": "block"}}, "yaxis": {"title": {"text": "mean |residual|"}},
                      "yaxis2": {"overlaying": "y", "side": "right", "title": {"text": "rewrite"}, "range": [0, top],
                                 "tickmode": "array", "tickvals": ticks, "showgrid": False},
                      "shapes": [{"type": "line", "x0": x[i], "x1": x[i], "yref": "paper", "y0": 0, "y1": 1,
                                  "line": {"color": "#d28e05", "dash": "dot"}} for i in used if i < len(x)]}}
    unused = [i - 1 for i in range(1, n + 1) if used and i > max(used)]
    text = f"{n} vision blocks; the projector reads hidden state {sorted(used)} (0 = embeddings)." + \
        (f" Blocks {unused[0]}-{unused[-1]} run but their output is never used." if unused else "")
    return {"text": text, "plots": [fig, image_figure()],
            "table": {"columns": ["state", "mean |residual|", "rewrite (1 − cos)", ""], "rows": rows}}


def _grid_fit(n: int, lm_grid) -> tuple[int, int] | None:
    """The (rows, cols) n per-patch vectors can be drawn on: the language model's grid, or the vision encoder's."""
    vg = (SESSION.vision_info() or {}).get("grid")
    for g in (lm_grid, vg):
        if g and n == g[0] * g[1]:
            return g
    return None


def _sh(v, grid):
    r, c = grid
    return [v[i * c:(i + 1) * c] for i in range(r)]


class ImgAttnIn(BaseModel):
    prompt: str = Field("<image>\nWhat is in this picture?", json_schema_extra={"multiline": True},
                        description="must contain <image> (the first image in it is read)")
    chat: bool = Field(True, description="wrap in the chat template, as the model is used")
    layer: int = Field(-1, description="decoder layer (-1 = the last)")
    heads: str = Field("mean", description="'mean' = average over all heads, or e.g. 0,3,5 = average over those heads")
    query: int = Field(-1, description="position of the token that attends (-1 = the last token of the formatted prompt); "
                                       "token numbers are the ones in the token lists")
    query_text: str = Field("", description="optional: use the last token whose text contains this instead of `query`",
                            json_schema_extra={"optional": True})
    use_stack: bool = True


@tool("image_attention", G, "Image attention",
      "How much a chosen text token attends to each image patch at one decoder layer, drawn over the picture.",
      ImgAttnIn, long=True)
def image_attention(inp: ImgAttnIn, ctx):
    _need_image()
    pos, grid = _image_positions(inp.prompt, inp.chat)
    n = SESSION.n_layers
    if not -n <= inp.layer < n:
        raise ValueError(f"layer {inp.layer} out of range 0..{n - 1}")
    layer = inp.layer % n
    enc = SESSION.encode(format_prompt(inp.prompt, inp.chat))
    ids = enc["input_ids"][0].tolist()
    T = len(ids)
    labels = SESSION.token_labels(ids)
    if inp.query_text.strip():
        hit = [i for i, t in enumerate(labels) if inp.query_text in t and i not in set(pos)]
        if not hit:
            raise ValueError(f"no token contains {inp.query_text!r}")
        q = hit[-1]
    else:
        q = inp.query % T if -T <= inp.query < T else None
        if q is None:
            raise ValueError(f"query {inp.query} out of range 0..{T - 1}")
    with torch.no_grad():
        with STACK.run(use_stack=inp.use_stack, prompt_len=T):
            out = SESSION.model(**enc, output_attentions=True)
    if not out.attentions or out.attentions[layer] is None:
        raise RuntimeError("model returned no attention weights (needs attn_implementation='eager')")
    A = out.attentions[layer][0].float().cpu()          # (H, T, T)
    H = A.shape[0]
    spec = inp.heads.strip().lower()
    heads = list(range(H)) if spec in ("", "mean", "all") else [int(x) for x in inp.heads.replace(" ", "").split(",") if x]
    bad = [h for h in heads if not 0 <= h < H]
    if bad:
        raise ValueError(f"heads {bad} out of range 0..{H - 1}")
    row = A[:, q]                                       # (H, T): what the query token attends to, per head
    to_img = row[:, pos]                                # (H, n_patches)
    mass = to_img.sum(-1)                               # per head: share of attention on the image
    z = to_img[heads].mean(0)
    pct = (100 * z).tolist()
    what = "all heads" if len(heads) == H else f"head(s) {','.join(map(str, heads))}"
    # a couple of sink patches can hold ~4% while the rest hold ~0.1%: clip the colour at the 99th percentile
    p99 = float(torch.quantile(torch.tensor(pct), .99)) if len(pct) > 20 else float(max(pct))
    hi = max(p99, 1e-6)
    title = _title(f"Attention from token {q} {_short(repr(labels[q]), 16)}",
                   f"layer {layer}, {_short(what, 18)}; % of its attention, colour clipped at p99")
    plots = []
    if grid:
        plots.append(_overlay(_sh(pct, grid), grid, title, zmin=0, zmax=hi,
                              hover=_sh([f"{v:.3f}% of its attention" for v in pct], grid), colorbar_title="%"))
    hx = [str(h) for h in range(H)]
    plots.append({"data": [{"type": "bar", "x": hx, "y": (100 * mass).tolist(), "name": "% on the image"}],
                  "layout": {"title": _title(f"Token {q}: attention on the image", f"share per head, layer {layer}"),
                             "xaxis": {"title": {"text": "head"}, "type": "category"}, "yaxis": {"title": {"text": "% of attention"}}}})
    top = z.topk(min(10, len(pos))).indices.tolist()
    rows = [[f"({k // grid[1]}, {k % grid[1]})" if grid else k, round(100 * float(z[k]), 2)] for k in top]
    mean_mass = float(mass[heads].mean())
    text = (f"Token {q} ({labels[q]!r}), layer {layer}, {what}: {100 * mean_mass:.1f}% of its attention goes to the "
            f"{len(pos)} image patches (they are {100 * len(pos) / T:.1f}% of the sequence; the rest goes to text tokens, and to the first token, which acts as a sink)." +
            (f" Busiest patch: {rows[0][0]} with {rows[0][1]}% of the token's attention." if rows else "") +
            (f" Colour is clipped at the 99th percentile ({p99:.3f}%) so a few sink patches do not wash out the rest; the table and hover show the true values." if grid else "") +
            ("" if grid else "\nThe image tokens are not one plain grid here, so they are listed instead of drawn over the image."))
    return {"text": text, "plots": plots, "table": {"columns": ["patch (row, col)" if grid else "image token", "% of attention"], "rows": rows},
            "data": {"grid": grid, "layer": layer, "query": q, "heads": heads, "mass_on_image": mass.tolist(), "attention": z.tolist(),
                     "patch_grid": _patch_grid(pct, grid, _plain(title), pos0=pos[0], vmin=0.0, vmax=hi)}}


class PatchActIn(BaseModel):
    prompt: str = Field("<image>\nWhat is in this picture?", json_schema_extra={"multiline": True},
                        description="must contain <image> (the first image in it is read)")
    chat: bool = Field(True, description="wrap in the chat template, as the model is used")
    site: Site = Field("vis_resid_post", description="decoder sites are read at the image tokens; vis_* sites on the vision "
                                                     "encoder's patches; proj_out = the projector's output")
    layer: int = Field(-1, description="layer of the site (-1 = the last); ignored for proj_out")
    unit: int = Field(-1, description="one coordinate (neuron / dimension) of the site to draw; -1 = the norm of the whole vector")
    use_stack: bool = True


@tool("patch_activations", G, "Patch activations",
      "Per image patch: the size (or one unit) of any site, drawn over the picture.", PatchActIn, long=True)
def patch_activations(inp: PatchActIn, ctx):
    _need_image()
    pos, grid = _image_positions(inp.prompt, inp.chat)
    nl = site_layers(inp.site)
    if inp.site not in SESSION.PROJ_SITES and not -nl <= inp.layer < nl:
        raise ValueError(f"layer {inp.layer} out of range 0..{nl - 1} for {inp.site}")
    layer = 0 if inp.site in SESSION.PROJ_SITES else inp.layer % nl
    key = (layer, inp.site)
    _, cap, _ = forward(inp.prompt, use_stack=inp.use_stack, chat=inp.chat, capture=[key])
    h = cap[key].float()
    note = ""
    if inp.site in SESSION.VIS_SITES or inp.site in SESSION.PROJ_SITES:
        n = h.shape[0]
        g = _grid_fit(n, grid)
        vi = SESSION.vision_info() or {}
        if g is None and vi.get("padded_to") == n and vi.get("grid"):     # Gemma 4: real patches first, then padding
            g = tuple(vi["grid"])
            h, note = h[:g[0] * g[1]], f" The {n - g[0] * g[1]} padding patches at the end are dropped."
        if g is None and (vg := (SESSION.vision_info() or {}).get("grid")) and n == vg[0] * vg[1] + 1:
            h, g, note = h[1:], vg, " The first vector (the CLS token) is dropped."
        if g is None and inp.site in SESSION.VIS_SITES:                   # Qwen-VL (own patch order), InternVL (finer grid than the image tokens): same patches in picture order
            from ..core.visacts import run_active
            got, vg = run_active([key], use_stack=inp.use_stack)
            x, side = got[key].float(), math.isqrt(len(got[key]))
            vg = vg or ((side, side) if side * side == len(x) else None)
            if vg and n - len(x) in (0, 1):                               # else: several tiles, listed as before
                h, g, note = x, tuple(vg), " The first vector (the CLS token) is dropped." if n > len(x) else ""
        grid_used = g
        where = "vision encoder" if inp.site in SESSION.VIS_SITES else "projector output"
    else:
        h, grid_used, where = h[pos], grid, "language model at the image tokens"
    d = h.shape[-1]
    if not -1 <= inp.unit < d:
        raise ValueError(f"unit {inp.unit} out of range 0..{d - 1} for {inp.site} (width {d})")
    if inp.unit < 0:
        v = h.norm(dim=-1)
        what = f"norm of {inp.site}" + ("" if inp.site in SESSION.PROJ_SITES else f" layer {layer}")
        hi = float(torch.quantile(v, .99)) if v.numel() > 20 else float(v.max())
        zkw = {"zmin": 0.0, "zmax": max(hi, 1e-6), "colorscale": "Viridis"}
    else:
        v = h[:, inp.unit]
        what = f"unit {inp.unit} of {inp.site}" + ("" if inp.site in SESSION.PROJ_SITES else f" layer {layer}")
        m = float(v.abs().max()) or 1e-6
        zkw = {"zmin": -m, "zmax": m, "colorscale": "RdBu"}
    vals = v.tolist()
    plots = []
    title = _title(f"{_short(what, 34)} per patch", where + ("; colour clipped at p99" if inp.unit < 0 else ""))
    if grid_used:
        plots.append(_overlay(_sh(vals, grid_used), grid_used, title,
                              hover=_sh([f"{x:.4g}" for x in vals], grid_used), **zkw))
    top = v.abs().topk(min(10, len(vals))).indices.tolist()
    rows = [[f"({k // grid_used[1]}, {k % grid_used[1]})" if grid_used else k, round(vals[k], 3)] for k in top]
    text = (f"{what}, {len(vals)} patches ({where}): mean {sum(vals) / len(vals):.3f}, max {max(vals):.3f}, "
            f"min {min(vals):.3f}.{note}" +
            ("" if inp.unit >= 0 else " Colour is clipped at the 99th percentile so a few huge patches do not wash out the rest.") +
            ("" if grid_used else "\nThe patches are not one plain grid here, so they are listed instead of drawn over the image."))
    return {"text": text, "plots": plots, "table": {"columns": ["patch (row, col)" if grid_used else "patch", "value"], "rows": rows},
            "data": {"grid": grid_used, "site": inp.site, "layer": layer, "unit": inp.unit, "values": vals,
                     "patch_grid": _patch_grid(vals, grid_used, _plain(title), diverging=inp.unit >= 0, pos0=pos[0],
                                               vmin=zkw["zmin"], vmax=zkw["zmax"])}}


class OcclusionIn(BaseModel):
    prompt: str = Field("<image>\nWhat is in this picture?", json_schema_extra={"multiline": True},
                        description="must contain <image> (the first image in it is scanned)")
    chat: bool = Field(True, description="wrap in the chat template, as the model is used")
    target: str = Field("", description="token string whose log-prob at the last position is measured (mind a leading space, "
                                        "e.g. ' Red'); blank = the model's own top-1 next token from the clean run")
    block: int = Field(3, description="side of the square block of patches ablated at a time (stride = block): 3 = 3x3 patches")
    mode: Literal["zero", "mean"] = Field("zero", description="zero = the blocks' image-token vectors become 0; "
                                                              "mean = they become the mean of all the image-token vectors")
    metric: Literal["logprob", "logit"] = Field("logprob", description="what to measure for the target: logprob = log-probability "
                                                                       "(saturates once P is near 1); logit = the raw logit (does not saturate)")
    use_stack: bool = True


@tool("occlusion_scan", G, "Occlusion scan",
      "Ablate the image patches block by block (at the projector output) and measure how much a target token's log-prob drops; "
      "drawn over the picture.", OcclusionIn, long=True)
def occlusion_scan(inp: OcclusionIn, ctx):
    _need_image()
    pos, grid = _image_positions(inp.prompt, inp.chat)
    if not grid:
        raise ValueError("the image tokens are not one plain grid here (anyres / several tiles), so blocks cannot be drawn: "
                         "occlusion_scan needs a single patch grid")
    r, c = grid
    if not 1 <= inp.block <= min(r, c):
        raise ValueError(f"block must be between 1 and {min(r, c)} (the patch grid is {r}x{c}), got {inp.block}")
    enc = SESSION.encode(format_prompt(inp.prompt, inp.chat))
    T = enc["input_ids"].shape[1]
    key = (0, "proj_out")
    last = (SESSION.n_layers - 1, "resid_post")             # the residual the final norm + lm_head read

    def lastlp(extra=None, capture=None):
        # the model runs in bf16, whose logits come in steps of 0.125: read the last position's residual and do the final
        # norm + lm_head in float32 instead (SESSION.logits_from_resid, on an fp32 copy of the norm and chunked fp32 lm_head)
        with torch.no_grad(), STACK.run(use_stack=inp.use_stack, extra=extra, capture=[last] + list(capture or []),
                                        prompt_len=T) as cap:
            SESSION.model(**enc)
            lg = _logits_fp32(cap[last][0][0, -1])
        return (lg if inp.metric == "logit" else torch.log_softmax(lg, -1)).cpu(), cap

    clean, cap = lastlp(capture=[key])
    proj = cap[key][0][0]                                   # (n_image_tokens, d): what the language model is fed
    if proj.shape[0] < r * c:
        raise RuntimeError(f"projector output has {proj.shape[0]} vectors but the grid has {r * c} patches")
    notes = []
    if inp.target:
        tid = SESSION.tok(inp.target, add_special_tokens=False)["input_ids"]
        if not tid:
            raise ValueError(f"target {inp.target!r} tokenises to nothing")
        if len(tid) > 1:
            notes.append(f"{inp.target!r} is {len(tid)} tokens; using the first, {SESSION.tok.decode([tid[0]])!r}")
        tid = tid[0]
    else:
        tid = int(clean.argmax())
    tname = _clean(SESSION.tok.decode([tid]))
    raw = SESSION.tok.decode([tid])
    if raw[:1].isspace() and not tname[:1].isspace():         # show the leading space the tokeniser kept (' lake' != 'lake')
        tname = "\u2423" + tname.lstrip()
    base = float(clean[tid])
    lp = clean.float() if inp.metric == "logprob" else clean.float().log_softmax(-1)
    top5 = ", ".join(f"{_clean(SESSION.tok.decode([i]))!r} {math.exp(float(lp[i])):.2f}" for i in lp.topk(5).indices.tolist())
    notes.append(f"Clean run top-5 next tokens: {top5}.")
    if inp.target and math.exp(float(lp[tid])) < 1e-3:
        notes.insert(0, f"WARNING: the model gives the target P = {math.exp(float(lp[tid])):.1e} here, so the deltas below are noise. "
                        + ("Chat is off: chat-tuned models (e.g. LLaVA) usually only answer inside their template, tick chat. " if not inp.chat else "")
                        + "Pick a target from the top-5 below, or leave target empty to use the top-1.")
    mean = proj[:r * c].mean(0) if inp.mode == "mean" else None
    b = inp.block
    blocks = [(i, j) for i in range(0, r, b) for j in range(0, c, b)]
    delta = [[0.0] * c for _ in range(r)]
    res = []
    for i, j in ctx.progress(blocks, desc="occlusion scan"):
        idx = [y * c + x for y in range(i, min(i + b, r)) for x in range(j, min(j + b, c))]
        iv = (Intervention("set_vec", 0, "proj_out", idx, {"vector": mean}) if mean is not None
              else Intervention("zero", 0, "proj_out", idx, {"dims": None}))
        d = base - float(lastlp([iv])[0][tid])              # clean - ablated: positive = this block mattered
        res.append((i // b, j // b, d))
        for y in range(i, min(i + b, r)):
            for x in range(j, min(j + b, c)):
                delta[y][x] = d
    m = max(max(abs(d) for _, _, d in res), 1e-6)
    hov = [[f"block ({y // b}, {x // b}): drop {delta[y][x]:+.4f}" for x in range(c)] for y in range(r)]
    mname = "logit" if inp.metric == "logit" else "log P"
    title = _title(f"Drop in {mname}({_short(tname, 12)!r})", f"{b}x{b} blocks ablated ({inp.mode}); red = mattered")
    plots = [_overlay(delta, grid, title, colorscale="RdBu", zmin=-m, zmax=m, hover=hov, colorbar_title="drop")]
    top = sorted(res, key=lambda t: -t[2])[:10]
    rows = [[br, bc, f"patches ({br * b}-{min(br * b + b, r) - 1}, {bc * b}-{min(bc * b + b, c) - 1})", round(d, 5)] for br, bc, d in top]
    warn = [n for n in notes if n.startswith("WARNING")]; notes = [n for n in notes if not n.startswith("WARNING")]
    text = ("".join(w + "\n" for w in warn)) + (f"Target {tname!r} ({'given' if inp.target else 'the clean run top-1'}): clean {mname} = {base:.5f}" + (f" (P = {math.exp(base):.4f})" if inp.metric == "logprob" else "") + ". "
            f"The final norm and lm_head are computed in float32 (the model's bf16 logits move in steps of 0.125, which would drown small deltas). "
            f"Ablated {len(blocks)} blocks of {b}x{b} of the {r}x{c} patch grid ({inp.mode}) at the projector output; "
            f"delta = clean - ablated {mname}, positive = the block mattered. Biggest: block ({top[0][0]}, {top[0][1]}) with {top[0][2]:+.4f}."
            + ("\n" + "\n".join(notes) if notes else ""))
    return {"text": text, "plots": plots,
            "table": {"columns": ["block row", "block col", "patches (rows, cols)", f"delta {mname}"], "rows": rows},
            "data": {"grid": grid, "block": b, "mode": inp.mode, "metric": inp.metric, "target": tname, "clean_logprob": base,
                     "delta": delta, "blocks": [{"row": br, "col": bc, "delta": d} for br, bc, d in res],
                     "patch_grid": _patch_grid([x for row in delta for x in row], grid, _plain(title), diverging=True, pos0=pos[0], vmin=-m, vmax=m)}}
