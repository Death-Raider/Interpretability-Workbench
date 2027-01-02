"""The Latent pad (docs/VAE.md): the next word at every spot of a flat slice through a VAE's latent, computed once, next to plain
steering of the same size of change.

  latent_map  : two axes, a grid of edits of one prompt, and the clouds of real tokens
  latent_pick : generate at one spot of a map, or put that edit on the Stack

Text layers of language models; image UNets and text-to-image transformers (docs/PLAN_JOIN.md), where every spot is a picture
and the background is how much it differs from the unedited one.
"""
from __future__ import annotations

import copy
import inspect
import time
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core import diffusion as DF
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core.gen import forward, generate
from ..core.hooks import STACK, Intervention
from ..core.registry import get_run, tool
from ..core.session import SESSION
from .sae_tools import LM, PICTURE
from .stack import parse_positions
from .steer import _pos_idx, contrast_sides
from .vae_steer import SAID, _point, _side, _side_means, _side_means_picture, _which, latent_size
from .vae_tools import GROUP, KINDS, NOTE, _load_vae, _other_model, _pictures, picture_kw, picture_positions

TOP = 5                  # next words kept per cell
CLOUD = 1200             # most dots of real tokens
BATCH_TOKENS = 2048      # cells x prompt length run together
PICTURE_GRID = 5         # cells a side on pictures, when the form's grid is not touched
PICTURE_STEPS = {"unet": 8, "dit": 6}
THUMB = 128
CACHED_CELLS = 8         # cells run together when the picture before the edit is read once
METHODS = (("latent", "VAE latent"), ("plain", "plain vector"))


class LatentMapIn(BaseModel):
    vae: int = Field(0, description="VAE artifact id (one that reads and writes the same point)", json_schema_extra={"choices": "artifacts:vae"})
    prompt: str = Field("I think the weather today is", description="the text whose next word is mapped (image models: the prompt of the picture)",
                        json_schema_extra={"picture_default": "a house by a lake"})
    source: Literal["contrast dataset", "two datasets", "two prompts"] = _side("source")
    contrast: str = _side("contrast")
    dataset_a: str = _side("dataset_a")
    dataset_b: str = _side("dataset_b")
    prompt_a: str = _side("prompt_a")
    prompt_b: str = _side("prompt_b")
    max_rows: int = _side("max_rows")
    y_contrast: str = Field("", description="y axis: a second contrast dataset (blank = the strongest variation of the latents at right "
                            "angles to x)", json_schema_extra={"optional": True, "choices": "datasets:contrast"})
    target: str = Field("", description="a word: every cell also gets its next-word log-probability (blank = none)",
                        json_schema_extra=LM)
    foil: str = Field("", description="a word to compare the target against (with a target)", json_schema_extra=LM)
    positions: str = Field("all", description="all | last | prompt | gen | 3,4,-1; with a picture also image | text (text = only the words)")
    grid: int = Field(11, ge=5, le=21, description="cells along each side (odd, so that the centre is a cell)",
                      json_schema_extra={"picture_default": PICTURE_GRID})
    range: float = Field(4.0, gt=0, le=20, description="x goes this many A - B differences to each side, y this many standard deviations")
    steps: int = Field(0, ge=0, description="denoising steps of every spot (0 = few: 8, transformers 6)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = 256 or smaller)", json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)
    seed: int = Field(0, ge=0, description="seed of every spot's picture", json_schema_extra=PICTURE)


def _axes(X: torch.Tensor, diff: torch.Tensor, second: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """(x step, y step) in the space of the token rows X. x is the A - B difference itself. y is one standard deviation of X along a
    unit direction at right angles to x: the second difference, or the direction in which X varies most."""
    u = (diff / diff.norm()).double()
    Xc = (X - X.mean(0)).double()
    if second is None:
        rest = Xc - (Xc @ u)[:, None] * u
        v = torch.linalg.eigh(rest.T @ rest)[1][:, -1]
    else:
        v = second.double()
    v = v - (v @ u) * u
    if second is not None and float(v.norm()) < 1e-3 * float(second.norm().clamp(min=1e-8)):
        raise ValueError("the y contrast points the same way as the x contrast: pick another, or leave it blank")
    v = v / v.norm().clamp(min=1e-12)
    if second is None and v[v.abs().argmax()] < 0:
        v = -v
    sd = float((Xc @ v).std())
    if not sd > 1e-6:
        raise ValueError("there is no second direction to map (the latent needs at least 2 numbers that vary)")
    return diff.float(), (v * sd).float()


def _cloud(X: torch.Tensor, here: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> list:
    """Where the tokens X lie on the pad: offsets from the prompt's last token, in x and y steps."""
    off = X[::max(1, -(-len(X) // CLOUD))] - here
    return [[round(a, 3), round(b, 3)] for a, b in zip((off @ dx / (dx @ dx)).tolist(), (off @ dy / (dy @ dy)).tolist())]


def _edited(h: torch.Tensor, vae, pos, ids: torch.Tensor) -> list[int]:
    """Prompt tokens an edit changes: never position 0, nor the very large ones the VAE leaves alone."""
    lim = vae.cfg.get("outlier_norm")
    if pos in ("image", "text"):
        if not SESSION.is_vlm:
            raise ValueError(f"positions {pos!r} needs a vision-language model")
        at = ((ids == SESSION.image_token_id) == (pos == "image")).nonzero()[:, 0].tolist()
    else:
        at = _pos_idx("last" if pos == "gen" else pos, len(h))
    idx = [i for i in at if i and (lim is None or float(h[i].norm()) <= lim)]
    if not idx:
        raise ValueError("these positions touch no token of the prompt besides the first: use a longer prompt")
    return idx


@torch.no_grad()
def _latent_delta(vae, h: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """(cells, tokens, d): what moving the latent of the tokens h by each offset changes, as the vae_steer edit does it."""
    z = vae.encode(h.to(vae.b_in.device))
    return (vae.decode(z[None] + offsets.to(z.device, z.dtype)[:, None]) - vae.decode(z)[None]).float().cpu()


@torch.no_grad()
def _read_once(ids: torch.Tensor, first: int, base: torch.Tensor):
    """The cache of the prompt before token `first`, so that a picture in front of the edit is read once and not for every cell.
    None: no picture there, or this model does not give its own next word back from such a cache."""
    if not SESSION.is_vlm or first < 2 or not bool((ids[0, :first] == SESSION.image_token_id).any()):
        return None
    try:
        with STACK.run(use_stack=False):
            out = SESSION.model(input_ids=ids[:, :first], use_cache=True)
            key = "cache" if hasattr(out, "cache") else "past_key_values"      # the name differs between transformers versions
            cache = {key: getattr(out, key)}
            lp = torch.log_softmax(SESSION.model(input_ids=ids[:, first:], use_cache=True, **copy.deepcopy(cache)).logits[0, -1].float(),
                                   -1).cpu()
        return cache if float((base.exp() * (base - lp)).sum()) < 0.01 else None
    except Exception:
        return None


@torch.no_grad()
def _next_logp(ids: torch.Tensor, key, idx: list[int], delta: torch.Tensor, ctx, desc: str, cache=None) -> torch.Tensor:
    """(cells, vocab) next-word log-probabilities, each cell being the prompt with its own delta added at the point.
    cache: what _read_once gave for the tokens before idx[0]."""
    if cache is not None:
        ids = ids[:, idx[0]:]
    T = ids.shape[1]
    keep = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(SESSION.model.forward).parameters else {}
    size = max(1, BATCH_TOKENS // T) if cache is None else CACHED_CELLS
    out = []
    for i in ctx.progress(range(0, len(delta), size), desc=desc):
        iv = Intervention("add", key[0], key[1], idx, {"vector": delta[i:i + size], "coef": 1.0})
        n, past = len(delta[i:i + size]), {"use_cache": False}
        if cache is not None:
            own = copy.deepcopy(cache)
            for c in own.values():
                c.batch_repeat_interleave(n)
            past = {"use_cache": True, **own}
        with STACK.run(use_stack=False, extra=[iv], prompt_len=T + (idx[0] if cache is not None else 0)):
            logits = SESSION.model(input_ids=ids.expand(n, T), **past, **keep).logits[:, -1]
        out.append(torch.log_softmax(logits.float(), -1).cpu())
    return torch.cat(out)


@tool("latent_map", GROUP, "Latent pad",
      "A square map of one prompt's next word while its VAE latent is moved: x from text set B to text set A, y another direction, "
      "every cell next to plain steering of the same size. On pictures every cell is a picture and shows how much it changed.",
      LatentMapIn, long=True, kinds=KINDS, video=False, text=True)
def latent_map(inp: LatentMapIn, ctx):
    vae = _load_vae(inp.vae)
    L, site = _point(vae, inp.vae)
    key = (L, site)
    n = PICTURE_GRID if _pictures() and "grid" not in inp.model_fields_set else inp.grid
    if n % 2 == 0:
        raise ValueError(f"grid must be odd so that the centre (no change) is a cell: use {n - 1} or {n + 1}")
    if _pictures():
        return _map_picture(inp, ctx, vae, key, n)
    pos = parse_positions(inp.positions)
    if not inp.prompt.strip():
        raise ValueError("give a prompt")
    if inp.foil.strip() and not inp.target.strip():
        raise ValueError("a foil needs a target word")
    ids_t = [SESSION.tok(" " + w.strip(), add_special_tokens=False)["input_ids"][0] for w in (inp.target, inp.foil) if w.strip()]

    # the two directions, from the same texts for the latent and for the raw activations
    A, B, _ = contrast_sides(inp)
    pool: list = []
    mu_a, raw_a, _ = _side_means(A, key, None, vae, ctx, "A", pool)
    mu_b, raw_b, _ = _side_means(B, key, None, vae, ctx, "B", pool)
    d, raw = mu_a - mu_b, raw_a - raw_b
    if float(d.norm()) < 1e-6 or float(raw.norm()) < 1e-6:
        raise ValueError("the two sides have the same mean (a collapsed VAE, or identical texts): there is no direction to map")
    d2 = raw2 = None
    if inp.y_contrast.strip():
        C, D, _ = contrast_sides(inp.model_copy(update={"source": "contrast dataset", "contrast": inp.y_contrast}))
        mu_c, raw_c, _ = _side_means(C, key, None, vae, ctx, "y: A", pool)
        mu_d, raw_d, _ = _side_means(D, key, None, vae, ctx, "y: B", pool)
        d2, raw2 = mu_c - mu_d, raw_c - raw_d
    H = torch.cat(pool)
    with torch.no_grad():
        Z = torch.cat([vae.encode(H[i:i + 4096]).float().cpu() for i in range(0, len(H), 4096)])
    dx, dy = _axes(Z, d, d2)
    px, py = _axes(H, raw, raw2)

    # the prompt as it is
    logits, cap, toks = forward(inp.prompt, use_stack=False, capture=[key])
    h = cap[key].float()
    enc = SESSION.encode(inp.prompt)
    idx = _edited(h, vae, pos, enc["input_ids"][0].cpu())
    base = torch.log_softmax(logits[-1], -1)
    cache = _read_once(enc["input_ids"], idx[0], base)
    with torch.no_grad():
        z_last = vae.encode(h[-1:])[0].float().cpu()

    xs = [round(-inp.range + 2 * inp.range * i / (n - 1), 4) for i in range(n)]
    spots = torch.tensor([[x, y] for y in xs for x in xs])          # row j = y, column i = x; the middle one is (0, 0)
    mid = len(spots) // 2
    delta = _latent_delta(vae, h[idx], spots[:, :1] * dx + spots[:, 1:] * dy)
    size = delta.norm(dim=-1).mean(-1)                              # per cell, what the plain vector is scaled to
    v = spots[:, :1] * px + spots[:, 1:] * py
    plain = (size[:, None] * v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8))[:, None].expand(-1, len(idx), -1)
    deltas = {"latent": delta, "plain": plain}

    words, index = [], {}

    def word(t: int) -> int:
        if t not in index:
            index[t] = len(words)
            words.append((t, SESSION.tok.decode([t])))
        return index[t]

    def score(lp):
        return float(lp[ids_t[0]] - (lp[ids_t[1]] if len(ids_t) > 1 else 0)) if ids_t else None

    def top(lp):
        p, t = lp.exp().topk(TOP)
        return [[word(int(i)), round(float(q), 5)] for q, i in zip(p, t)]

    rows = lambda flat: [flat[j * n:(j + 1) * n] for j in range(n)]
    methods = {}
    for name, label in METHODS:
        lp = _next_logp(enc["input_ids"], key, idx, deltas[name], ctx, label, cache)
        lp[mid] = base                                              # no change is the unedited model, not a batched copy of it
        kl = (base.exp() * (base - lp)).sum(-1).clamp(min=0)
        methods[name] = {"top": rows([top(r) for r in lp]), "kl": rows([round(float(k), 5) for k in kl]),
                         "score": rows([score(r) for r in lp]) if ids_t else None}
    with torch.no_grad():      # the plain edit seen in the latent: where it takes the last edited token
        here = h[idx[-1:]]
        moved = (vae.encode(here + plain[:, -1].to(h.dtype)) - vae.encode(here)).float().cpu()
    methods["plain"]["move"] = rows([[round(a, 3) for a in m] for m in moved.tolist()])
    base_top = top(base)
    base_p = [round(float(base[t].exp()), 5) for t, _ in words]

    example = lambda t: t if len(t) <= 60 else t[:57] + "..."
    names = (inp.contrast if inp.source == "contrast dataset" else f"{inp.dataset_a} - {inp.dataset_b}" if inp.source == "two datasets"
             else "prompt A - prompt B")
    data = {"kind": "latent_map", "vae": inp.vae, "layer": L, "site": site, "model": SESSION.source, "latent": len(dx),
            "prompt": inp.prompt, "positions": inp.positions, "grid": n, "range": inp.range, "values": xs, "last_word": toks[-1],
            "x_name": names, "x_ends": [example(B[0]), example(A[0])], "y_name": inp.y_contrast.strip() or "strongest variation",
            "target": inp.target.strip(), "foil": inp.foil.strip(), "words": [w for _, w in words], "base_p": base_p,
            "base": {"top": base_top, "score": score(base)}, "size": rows([round(float(s), 4) for s in size]),
            "h_norm": float(h[idx].norm(dim=-1).mean()), "methods": methods,
            "cloud": {"latent": _cloud(Z, z_last, dx, dy), "plain": _cloud(H, h[-1], px, py)},
            "axes": {"latent": {"x": dx.tolist(), "y": dy.tolist()}, "plain": {"x": px.tolist(), "y": py.tolist()}}}
    return {"text": _summary(data) + ("\n" + _other_model(vae) if _other_model(vae) else ""), "plots": _plots(data), "data": data}


def _picture_settings(inp) -> dict:
    return picture_kw(inp, steps=PICTURE_STEPS[SESSION.kind])


def _thumb(picture) -> str:
    from PIL import Image
    import numpy as np
    return DF.png_b64(np.asarray(Image.fromarray(picture).resize((THUMB, THUMB)) if len(picture) > THUMB else picture))


def _base_rows(prompt: str, key, kw: dict, vae) -> tuple[torch.Tensor, "np.ndarray"]:
    """(the point's rows of every place at four steps, the unedited picture)."""
    X, _, info = PA.collect([prompt], [key], **kw)
    return X[:, 0].float(), info["pictures"][0]


def _plain_iv(vae, h, pos, key, move: torch.Tensor, latent_move: torch.Tensor, label: str) -> Intervention:
    """The plain vector along `move`, as large as the latent edit of the same spot."""
    return Intervention("add", key[0], key[1], pos, {"vector": move / move.norm().clamp(min=1e-8),
                                                     "coef": latent_size(vae, h, latent_move)}, label)


def _map_picture(inp: LatentMapIn, ctx, vae, key, n: int) -> dict:
    import numpy as np
    L, site = key
    pos = picture_positions(inp.positions)
    kw = _picture_settings(inp)
    A, B, _ = contrast_sides(inp)
    pool: list = []
    side = lambda texts: _side_means_picture(texts, key, None, vae, kw, ctx, pool)
    (mu_a, raw_a, _), (mu_b, raw_b, _) = side(A), side(B)
    d, raw = mu_a - mu_b, raw_a - raw_b
    if float(d.norm()) < 1e-6 or float(raw.norm()) < 1e-6:
        raise ValueError("the two sides have the same mean (a collapsed VAE, or identical prompts): there is no direction to map")
    d2 = raw2 = None
    if inp.y_contrast.strip():
        C, D, _ = contrast_sides(inp.model_copy(update={"source": "contrast dataset", "contrast": inp.y_contrast}))
        (mu_c, raw_c, _), (mu_d, raw_d, _) = side(C), side(D)
        d2, raw2 = mu_c - mu_d, raw_c - raw_d
    H = torch.cat(pool)
    with torch.no_grad():
        Z = torch.cat([vae.encode(H[i:i + 4096]).float().cpu() for i in range(0, len(H), 4096)])
    dx, dy = _axes(Z, d, d2)
    px, py = _axes(H, raw, raw2)
    h, base = _base_rows(inp.prompt, key, kw, vae)

    xs = [round(-inp.range + 2 * inp.range * i / (n - 1), 4) for i in range(n)]
    spots = [(x, y) for y in xs for x in xs]
    mid, total = len(spots) // 2, 2 * len(spots) - 2
    shots = {name: [base] * len(spots) for name, _ in METHODS}
    sizes = [0.0] * len(spots)
    start, done = time.time(), 0
    for i in ctx.progress([i for i in range(len(spots)) if i != mid], desc="spots"):
        x, y = spots[i]
        move, plain_move = x * dx + y * dy, x * px + y * py
        plain = _plain_iv(vae, h, pos, key, plain_move, move, "plain")
        sizes[i] = plain.params["coef"]
        ivs = {"latent": Intervention("vae_steer", L, site, pos, {"tc": vae, "direction": move, "coef": 1.0}, "latent"),
               "plain": plain}
        for name, iv in ivs.items():
            shots[name][i] = PI.render(inp.prompt, use_stack=False, extra=[iv], **kw).picture
        done += 2
        if done == 2:
            ctx.log(f"{total} pictures at {(time.time() - start) / 2:.1f} s each: about {(time.time() - start) / 2 * total / 60:.1f} min")
    seconds = time.time() - start

    rows = lambda flat: [flat[j * n:(j + 1) * n] for j in range(n)]
    methods = {name: {"change": rows([round(PI.change(base, s), 5) for s in shots[name]]),
                      "pictures": rows([_thumb(s) for s in shots[name]])} for name, _ in METHODS}
    with torch.no_grad():
        here = vae.encode(h.to(vae.b_in.device)).float().cpu().mean(0)
    names = (inp.contrast if inp.source == "contrast dataset" else f"{inp.dataset_a} - {inp.dataset_b}" if inp.source == "two datasets"
             else "prompt A - prompt B")
    data = {"kind": "latent_map_picture", "vae": inp.vae, "layer": L, "site": site, "model": SESSION.source, "latent": len(dx),
            "prompt": inp.prompt, "positions": inp.positions, "grid": n, "range": inp.range, "values": xs, **kw,
            "x_name": names, "x_ends": [B[0][:60], A[0][:60]], "y_name": inp.y_contrast.strip() or "strongest variation",
            "base": {"picture": _thumb(base)}, "edit_size": rows([round(s, 4) for s in sizes]), "seconds": round(seconds, 1),
            "methods": methods, "cloud": {"latent": _cloud(Z, here, dx, dy), "plain": _cloud(H, h.mean(0), px, py)},
            "axes": {"latent": {"x": dx.tolist(), "y": dy.tolist()}, "plain": {"x": px.tolist(), "y": py.tolist()}}}
    plots = []
    gap = 4
    for name, label in METHODS:
        plots.append(P.heatmap(methods[name]["change"], x=xs, y=xs, title=f"{label}: change of the picture", xlabel=names,
                               ylabel=data["y_name"], colorscale="YlOrRd", height=420))
        h_, w_ = base.shape[:2]
        sheet = np.full((n * (h_ + gap) - gap, n * (w_ + gap) - gap, 3), 255, np.uint8)
        for i, s in enumerate(shots[name]):
            r, c = n - 1 - i // n, i % n                          # y grows upwards, as on the heatmap
            sheet[r * (h_ + gap):r * (h_ + gap) + h_, c * (w_ + gap):c * (w_ + gap) + w_] = s
        fig = PI.strip([sheet], [""], f"{label}: the picture at every spot")
        fig["layout"]["height"] = 520
        plots.append(fig)
    mean = lambda name: sum(map(sum, methods[name]["change"])) / (n * n)
    text = [f"Latent pad of {inp.prompt!r}: {L} {site} through VAE #{inp.vae} (latent {len(dx)}), {n} x {n} cells, {total + 1} "
            f"pictures in {seconds / 60:.1f} min ({kw['steps']} steps).",
            f"x: {names}, -{inp.range:g} to {inp.range:g} differences (right = side A). Centre = no change. At every cell the plain "
            "vector changes the activation by the same mean amount."]
    text += [f"{label}: mean change of the picture {mean(name):.4f} (RMS, pixels 0-1)." for name, label in METHODS]
    text.append("One prompt and one pair of directions, so this says nothing general. " + NOTE)
    return {"text": "\n".join(text + [t for t in (_other_model(vae),) if t]), "plots": plots, "data": data}


def _pick_picture(inp, ctx, d: dict, vae, key) -> dict:
    pos = picture_positions(d["positions"])
    kw = {k: d[k] for k in ("steps", "size", "guidance", "seed")}
    ax = d["axes"][inp.method]
    move = inp.x * torch.tensor(ax["x"]) + inp.y * torch.tensor(ax["y"])
    here, centre = f"x{inp.x:+g} y{inp.y:+g}", not float(move.norm())
    if inp.what == "add to Stack" and centre:
        raise ValueError("the centre is no change: there is nothing to add")
    if inp.method == "latent":
        iv = Intervention("vae_steer", *key, pos, {"tc": vae, "direction": move, "coef": 1.0},
                          f"VAE #{d['vae']} latent pad {here} @{key[0]} {key[1]}")
    else:
        h, _ = _base_rows(d["prompt"], key, kw, vae)
        ax_l = d["axes"]["latent"]
        off = inp.x * torch.tensor(ax_l["x"]) + inp.y * torch.tensor(ax_l["y"])
        iv = _plain_iv(vae, h, pos, key, move, off, f"plain vector, latent pad {here} @{key[0]} {key[1]}")
    data = {"run": inp.run, "x": inp.x, "y": inp.y, "method": inp.method, "what": inp.what}
    if inp.what == "add to Stack":
        added = ctx.stack.add(iv)
        data["added"] = added.id
        return {"text": f"Added to the Stack: #{added.id} {added.kind} ({added.label}).", "data": data}
    plain = PI.render(d["prompt"], use_stack=False, **kw)
    edited = plain if centre else PI.render(d["prompt"], use_stack=False, extra=[iv], **kw)
    data["change"] = PI.change(plain.picture, edited.picture)
    return {"text": f"{d['prompt']}\n  at {here} ({inp.method}): the picture changed by {data['change']:.4g} (RMS, pixels 0-1)",
            "plots": [PI.strip([plain, edited], ["unedited", here], f"seed {kw['seed']}")], "data": data}


def _summary(d: dict) -> str:
    n, c = d["grid"], d["grid"] // 2
    mean = lambda rows: sum(map(sum, rows)) / (n * n)
    first = d["words"][d["base"]["top"][0][0]]
    lines = [f"Latent pad of {d['prompt']!r}: L{d['layer']} {d['site']} through VAE #{d['vae']} (latent {d['latent']}), {n} x {n} cells.",
             f"x: {d['x_name']}, -{d['range']:g} to {d['range']:g} differences (right = side A). y: {d['y_name']}, in standard "
             "deviations. Centre = no change. At every cell the plain vector changes the activation by the same mean amount.",
             f"Unedited next word: {first!r}."]
    for name, label in METHODS:
        m = d["methods"][name]
        changed = sum(cell[0][0] != d["base"]["top"][0][0] for row in m["top"] for cell in row)
        lines.append(f"{label}: the next word changes in {changed} of {n * n} cells, mean damage {mean(m['kl']):.3f} nats.")
    if d["target"]:
        for sign, side in ((1, "toward A"), (-1, "toward B")):
            pts = {name: [(d["methods"][name]["kl"][c][i], sign * (d["methods"][name]["score"][c][i] - d["base"]["score"]))
                          for i in range(n) if sign * (i - c) > 0] for name, _ in METHODS}
            lines.append(f"Along x {side}, effect on {d['target']!r}: {SAID[_which(pts['latent'], pts['plain'])]}")
    lines.append("One prompt and one pair of directions, so this says nothing general. " + NOTE)
    return "\n".join(lines)


def _plots(d: dict) -> list:
    key, what = ("score", f"change in the score of {d['target']!r}") if d["target"] else ("kl", "damage (next-token KL)")
    out = []
    for name, label in METHODS:
        m = d["methods"][name]
        z = [[round(v - (d["base"]["score"] if d["target"] else 0), 4) for v in row] for row in m[key]]
        text = [[d["words"][cell[0][0]].strip() for cell in row] for row in m["top"]]
        out.append(P.heatmap(z, x=d["values"], y=d["values"], title=f"{label}: next word and {what}", xlabel=d["x_name"],
                             ylabel=d["y_name"], text=text, colorscale="RdBu" if d["target"] else "YlOrRd", height=520))
    return out


# =====================================================================================
# latent_pick
# =====================================================================================
class LatentPickIn(BaseModel):
    run: int = Field(0, description="run id of a latent_map")
    x: float = Field(0.0, description="spot on the pad: A - B differences")
    y: float = Field(0.0, description="spot on the pad: standard deviations")
    method: Literal["latent", "plain"] = "latent"
    what: Literal["generate", "add to Stack"] = "generate"
    max_new_tokens: int = Field(16, ge=1, le=256, json_schema_extra=LM)


@tool("latent_pick", GROUP, "Use a spot of the Latent pad",
      "Take one spot of a latent_map run: write a short continuation there next to the unedited one, or add that edit to the Stack.",
      LatentPickIn, kinds=KINDS, video=False, text=True)
def latent_pick(inp: LatentPickIn, ctx):
    try:
        run = get_run(inp.run)
    except KeyError:
        raise ValueError(f"there is no run #{inp.run}")
    d = (run.get("result") or {}).get("data") or {}
    kind = "latent_map_picture" if _pictures() else "latent_map"
    if run["tool"] != "latent_map" or d.get("kind") != kind:
        raise ValueError(f"run #{inp.run} is not a finished latent_map")
    vae = _load_vae(d["vae"])
    L, site = _point(vae, d["vae"])
    if (L, site, d["model"]) != (d["layer"], d["site"], SESSION.source) or int(vae.cfg["d_lat"]) != d["latent"]:
        raise ValueError(f"run #{inp.run} was made with another model or VAE: make the map again")
    if _pictures():
        return _pick_picture(inp, ctx, d, vae, (L, site))
    pos = parse_positions(d["positions"])
    ax = d["axes"][inp.method]
    move = inp.x * torch.tensor(ax["x"]) + inp.y * torch.tensor(ax["y"])
    here = f"x{inp.x:+g} y{inp.y:+g}"
    centre = not float(move.norm())
    if inp.what == "add to Stack" and centre:
        raise ValueError("the centre is no change: there is nothing to add")

    if inp.method == "latent":
        iv = Intervention("vae_steer", L, site, pos, {"tc": vae, "direction": move, "coef": 1.0},
                          f"VAE #{d['vae']} latent pad {here} @{L} {site}")
    else:                                    # scaled to the size of the latent edit at this spot, as the map's cells are
        _, cap, _ = forward(d["prompt"], use_stack=False, capture=[(L, site)])
        h = cap[(L, site)].float()
        ax_l = d["axes"]["latent"]
        off = inp.x * torch.tensor(ax_l["x"]) + inp.y * torch.tensor(ax_l["y"])
        size = float(_latent_delta(vae, h[_edited(h, vae, pos, SESSION.encode(d["prompt"])["input_ids"][0].cpu())], off[None]).norm(dim=-1).mean())
        iv = Intervention("add", L, site, pos, {"vector": move / move.norm().clamp(min=1e-8), "coef": size, "keep_sink": True},
                          f"plain vector, latent pad {here} @{L} {site}")

    data = {"run": inp.run, "x": inp.x, "y": inp.y, "method": inp.method, "what": inp.what}
    if inp.what == "add to Stack":
        added = ctx.stack.add(iv)
        data["added"] = added.id
        return {"text": f"Added to the Stack: #{added.id} {added.kind} ({added.label}).", "data": data}
    plain = generate(d["prompt"], inp.max_new_tokens, use_stack=False)
    data.update(unedited=plain, generation=plain if centre else generate(d["prompt"], inp.max_new_tokens, use_stack=False, extra=[iv]))
    return {"text": f"{d['prompt']}\n  at {here} ({inp.method}): {data['generation']!r}\n  unedited: {plain!r}", "data": data}
