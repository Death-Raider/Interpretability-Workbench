"""The circuit tools on image UNets and text-to-image transformers (docs/PLAN_JOIN.md, 2.0.3). The measure everywhere is the
change of the prediction (core/pictures.Measure); ablation means zero."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import torch
from pydantic import Field

from ..core import diffusion as D
from ..core import dit, text_unet
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core.conditions import condition, label as cond_label, parse as parse_condition
from ..core.hooks import STACK, Intervention
from ..core.picture_form import PICTURE, _PictureIn
from ..core.session import SESSION
from .stack import parse_layers, parse_steps

SHOWN = 3               # finished pictures of the strongest results, next to the plain one
NO_GRADIENT = ("Gradients are not available on a compressed transformer (its blocks are held compressed and streamed "
               "through the GPU): use {}, which answers the question by switching parts {}.")
NO_EDGES = ("Edges are left out on an image model: its layers write into no shared residual stream that gradients could "
            "follow a connection through, so only the strength of every part (what switching it off changes) is shown.")
KIND_NAMES = {"attn_out": "attention", "cross_out": "prompt attention", "ff_out": "MLP", "mlp_out": "MLP", "res_out": "resnet"}


class PicIn(_PictureIn):
    """How the picture is made and where the change is measured, on an image model."""
    region: str = Field("", description="part of the picture to measure in: rows,columns of the prediction's grid, e.g. "
                                        "0-7,8-15 (blank = all of it)", json_schema_extra=PICTURE)


# ----------------------------------------------------------------------------- helpers
def _prompt(text: str) -> str:
    return "" if SESSION.kind == "unet" and not SESSION.is_text else text


def _start(inp, prompt: str, ctx) -> tuple[PI.Shot, PI.Measure]:
    """The plain picture of a prompt and the measure on its run."""
    PI.require()
    ctx.log("making the picture ...")
    shot = PI.render(_prompt(prompt), seed=inp.seed, steps=inp.steps or None, size=inp.size or None,
                     guidance=None if inp.guidance < 0 else inp.guidance, use_stack=inp.use_stack)
    return shot, PI.Measure(shot.run, parse_steps(inp.record), inp.region, inp.use_stack)


def _again(inp, prompt: str, ivs: list, live=None) -> PI.Shot:
    return PI.render(_prompt(prompt), seed=inp.seed, steps=inp.steps or None, size=inp.size or None,
                     guidance=None if inp.guidance < 0 else inp.guidance, use_stack=inp.use_stack, extra=ivs, live=live)


def _names() -> list[str]:
    if SESSION.has_units:
        return [u["label"] for u in SESSION.unet_units()]
    return [f"L{l}" for l in range(SESSION.n_layers)]


def _has(layer: int, site: str) -> bool:
    try:
        SESSION.module_for(layer, site)
        return True
    except ValueError:
        return False


def _layers(spec: str, site: str) -> list[int]:
    """The chosen layers; with 'all', those that have the site."""
    ls = parse_layers(spec)
    if spec.strip().lower() in ("", "all"):
        ls = [l for l in ls if _has(l, site)]
    if not ls:
        raise ValueError(f"no layer has the site {site!r}")
    for l in ls:
        PA.check_point(l, site)
    return ls


def _places(h: torch.Tensor, layer: int, run) -> tuple[torch.Tensor, tuple]:
    """A captured activation -> (places, width) of the picture and its grid."""
    return PA._grid(h, layer, getattr(run, "grid", None))


def _other(run, prompt: str, use_stack: bool):
    """The same run (latents and steps) with another prompt."""
    encode = dit.encode if SESSION.kind == "dit" else text_unet.encode
    return replace(run, emb=encode([prompt], use_stack)[0][0])


def _where(grid: tuple, m: PI.Measure) -> torch.Tensor:
    return PI.region_mask(m.region, grid, m.grid)


def _positions(mask: torch.Tensor, run):
    """Intervention positions of the places in `mask` (on a transformer: numbers in the cond call's sequence)."""
    if bool(mask.all()):
        return "image" if SESSION.kind == "dit" else "all"
    first = len(run.emb) if SESSION.kind == "dit" else 0
    return [first + p for p in mask.nonzero().flatten().tolist()]


def _patch(layer: int, site: str, h: torch.Tensor, step: int, m: PI.Measure) -> Intervention:
    source, grid = _places(h, layer, m.run)
    return Intervention("patch", layer, site, _positions(_where(grid, m), m.run), {"source": source, "picture": True},
                        "patch", steps=[step])


def _heat(z, x, y, title: str, xlabel: str, ylabel: str) -> dict:
    fig = P.heatmap(z, x=x, y=y, title=title, xlabel=xlabel, ylabel=ylabel, height=max(320, 90 + 18 * len(y)))
    fig["data"][0]["colorscale"] = "RdBu"
    fig["data"][0]["zmid"] = 0
    fig["layout"]["xaxis"] = {**fig["layout"].get("xaxis", {}), "type": "category"}
    fig["layout"]["yaxis"] = {**fig["layout"].get("yaxis", {}), "type": "category", "autorange": "reversed"}
    return fig


# ----------------------------------------------------------------------------- patching
def _two_prompts(inp, ctx, site: str):
    """Picture and measure of prompt B (corrupt), what prompt A (clean) does on the same latents."""
    PI.require()
    if SESSION.kind == "unet" and not SESSION.is_text:
        raise ValueError("patching copies from one prompt into another, and the loaded image UNet takes no prompt")
    layers = _layers(inp.layers, site)
    shot, m = _start(inp, inp.corrupt, ctx)
    other = _other(m.run, inp.clean, inp.use_stack)
    pairs = [(l, site) for l in layers]
    caps, pred_a = {}, {}
    for s in m.steps:
        caps[s], pred_a[s] = m.at(s, pairs, run=other)
    den = {s: m.parts(m.base[s], pred_a[s])[0] for s in m.steps}       # |B - A|^2
    note = "" if sum(den.values()) > 1e-12 else " WARNING: both prompts give the same prediction: there is nothing to recover."
    return layers, shot, m, other, pairs, caps, pred_a, den, note


def _patched(inp, m: PI.Measure, other, layer: int, site: str) -> PI.Shot:
    """Picture B with A's activation at one layer at every step. A is run live on the latents the patched run has reached:
    those of the plain B run drift away from them. Only the call with the prompt is patched: the other one has B's negative
    prompt, which is A's too, so what it holds is already A's."""
    def live(s: int, x: torch.Tensor) -> list:
        if SESSION.kind == "dit":                       # (1, tokens, channels) -> (channels, h, w)
            x = x[0].T.reshape(-1, *m.grid)
        now = SimpleNamespace(**{**vars(other), "xs": {s: x.float().cpu()}})
        return [_patch(layer, site, m.at(s, [(layer, site)], run=now)[0][(layer, site)], s, m)]
    return _again(inp, inp.corrupt, [], live)


def _recovery(m: PI.Measure, l: int, site: str, s: int, h: torch.Tensor, pred_a: dict, den: float) -> tuple[float, float]:
    """(1 - |patched - A|^2 / |B - A|^2, change of the prediction) of one layer patched at one step."""
    pred = m.at(s, extra=[_patch(l, site, h, s, m)])[1]
    num, old = m.parts(pred, m.base[s])
    return (1 - m.parts(pred, pred_a[s])[0] / den if den > 1e-12 else 0.0), num / max(old, 1e-12)


def _total(values: list[float], den: dict) -> float:
    """Over all recorded steps: each weighted by how far apart A and B are at it."""
    return sum(v * d for v, d in zip(values, den.values())) / max(sum(den.values()), 1e-12)


def activation_patching(inp, ctx) -> dict:
    site = SESSION.canon_site(inp.site)
    layers, shot, m, other, pairs, caps, pred_a, den, note = _two_prompts(inp, ctx, site)
    names = _names()
    rec, moved = [], []
    for l in ctx.progress(layers, desc="activation patching"):
        got = [_recovery(m, l, site, s, caps[s][(l, site)], pred_a, den[s]) for s in m.steps]
        rec.append([r for r, _ in got])
        moved.append([c for _, c in got])
    total = [_total(r, den) for r in rec]
    inner = [i for i, l in enumerate(layers) if l != SESSION.n_layers - 1] or [0]
    best = layers[max(inner, key=lambda i: total[i])]
    ctx.log(f"making the picture with layer {names[best]} patched at every step ...")
    patched, shot_a = _patched(inp, m, other, best, site), _again(inp, inp.clean, [])
    to_a, b_to_a = PI.change(patched.picture, shot_a.picture), PI.change(shot.picture, shot_a.picture)
    y = [names[l] for l in layers]
    fig = _heat(rec, m.steps, y, f"Activation patching ({site}): share of the way from B to A", "step", "layer")
    bars = P.bars(y, total, title="Recovery per layer (all recorded steps)", xlabel="layer", ylabel="recovery")
    strip = PI.strip([shot_a, shot, patched], ["A (clean)", "B (corrupt)", f"B with {names[best]} of A"], f"seed {inp.seed}")
    top = sorted(zip(total, y), reverse=True)[:5]
    return {"text": f"Recovery = 1 - |patched - A|^2 / |B - A|^2 of the prediction, both prompts on B's latents; 0 = still B, "
                    f"1 = A. Top layers: " + ", ".join(f"{n} {v:.3f}" for v, n in top) + f". The picture has {names[best]} "
                    f"(the best layer before the last) patched at every step; it differs from A by {to_a:.3f} (RMS, 0-1), "
                    f"B by {b_to_a:.3f}.{note}",
            "plots": [strip, fig, bars],
            "data": {"layers": layers, "names": y, "steps": m.steps, "recovery": rec, "total": total, "change": moved,
                     "best": best, "site": site, "patched_to_a": to_a, "b_to_a": b_to_a}}


def _grad_step(m: PI.Measure, s: int, pairs: list, target: torch.Tensor, den: float) -> tuple[dict, dict]:
    """A UNet call with gradients: ({pair: activation}, {pair: gradient of the recovery towards `target`})."""
    acts, deltas = {}, {}

    def watch(p):
        def fn(h):
            acts[p] = h.detach().cpu()
            deltas[p] = torch.zeros_like(h, requires_grad=True)
            return h + deltas[p]
        return (*p, fn)
    run = m.run
    with SESSION.lock, torch.enable_grad(), STACK.run(use_stack=m.use_stack, step=s, capture=[watch(p) for p in pairs]):
        v = D.call(run, run.xs[s].to(SESSION.device, SESSION.dtype), run.timesteps[s])[0].float()
        mask = m.mask.to(v.device)
        y = 1 - ((v - target.to(v.device))[:, mask] ** 2).sum() / max(den, 1e-12)
        grads = torch.autograd.grad(y, [deltas[p] for p in pairs], allow_unused=True)
    return acts, {p: (torch.zeros_like(deltas[p]) if g is None else g).cpu() for p, g in zip(pairs, grads)}


def attribution_patching(inp, ctx) -> dict:
    PI.require()
    if SESSION.kind == "dit":
        raise ValueError(NO_GRADIENT.format("activation_patching", "in"))
    site = SESSION.canon_site(inp.site)
    layers, shot, m, other, pairs, caps, pred_a, den, note = _two_prompts(inp, ctx, site)
    names = _names()
    est = [[0.0] * len(m.steps) for _ in layers]
    for j, s in enumerate(ctx.progress(m.steps, desc="attribution")):
        acts, grads = _grad_step(m, s, pairs, pred_a[s], den[s])
        for i, p in enumerate(pairs):
            a, grid = _places(caps[s][p], p[0], m.run)
            diff = (a.float() - _places(acts[p], p[0], m.run)[0].float()) * _places(grads[p], p[0], m.run)[0].float()
            est[i][j] = float(diff[_where(grid, m)].sum()) if den[s] > 1e-12 else 0.0
    total = [_total(r, den) for r in est]
    y = [names[l] for l in layers]
    fig = _heat(est, m.steps, y, f"Attribution patching ({site}): estimated recovery", "step", "layer")
    bars = P.bars(y, total, title="Estimated recovery per layer", xlabel="layer", ylabel="estimated recovery")
    cells = sorted(((v, i, j) for i, r in enumerate(est) for j, v in enumerate(r)), key=lambda c: -abs(c[0]))
    verify = []
    for v, i, j in ctx.progress(cells[:inp.verify_top], desc="verify (true patching)"):
        s, l = m.steps[j], layers[i]
        true = _recovery(m, l, site, s, caps[s][(l, site)], pred_a, den[s])[0]
        verify.append({"layer": l, "step": s, "estimate": v, "actual": true})
    said = "; ".join(f"{names[r['layer']]} step {r['step']}: {r['estimate']:.3f} -> {r['actual']:.3f}" for r in verify)
    return {"text": "Estimated recovery = (activation from A - activation from B) x gradient of the recovery at B: a first-order "
                    "value, right for small effects and about twice the real recovery for a patch that goes nearly all the way."
                    + (f" Verified (estimate -> actual): {said}." if verify else "") + note,
            "table": P.table(["layer", "step", "estimate", "actual (true patch)"],
                             [[names[r["layer"]], r["step"], round(r["estimate"], 4), round(r["actual"], 4)] for r in verify]),
            "plots": [fig, bars],
            "data": {"layers": layers, "names": y, "steps": m.steps, "estimate": est, "total": total, "verify": verify,
                     "site": site}}


# ----------------------------------------------------------------------------- heads
def _heads(layer: int) -> int:
    return SESSION.layers[layer].meta["heads"] if SESSION.has_units else SESSION.n_heads


def _head_iv(layer: int, h: int) -> Intervention:
    return Intervention("ablate_heads", layer, "attn_heads", "all", {"heads": [h], "mode": "zero", "mean": None},
                        f"ablate L{layer}H{h} (zero)")


def _shots(inp, prompt: str, shot, jobs: list, ctx) -> dict:
    """The plain picture and one with each of the strongest parts switched off. jobs: [(label, change, interventions)]."""
    shots, labels, moved = [shot], ["plain"], []
    for name, value, ivs in ctx.progress(jobs, desc="pictures of the strongest"):
        got = _again(inp, prompt, ivs)
        moved.append(PI.change(shot.picture, got.picture))
        shots.append(got)
        labels.append(f"{name} off ({value:.3g})")
    return {"strip": PI.strip(shots, labels, f"seed {inp.seed}; in brackets the change of the prediction"), "moved": moved}


def head_ablation_scan(inp, ctx) -> dict:
    PI.require()
    if inp.mode != "zero":
        raise ValueError("on an image model ablation means zero: set mode to zero")
    layers = _layers(inp.layers, "attn_heads")
    shot, m = _start(inp, inp.prompt, ctx)
    names = _names()
    width = max(_heads(l) for l in layers)
    cur = {}
    for l, h in ctx.progress([(l, h) for l in layers for h in range(_heads(l))], desc="head ablation"):
        cur[(l, h)] = m([_head_iv(l, h)])
    delta = [[cur.get((l, h)) for h in range(width)] for l in layers]
    ranked = sorted(cur.items(), key=lambda kv: -kv[1])
    strip = _shots(inp, inp.prompt, shot, [(f"{names[l]} H{h}", v, [_head_iv(l, h)]) for (l, h), v in ranked[:SHOWN]], ctx)
    pushed = ""
    if inp.push_top > 0:
        for (l, h), _ in ranked[:inp.push_top]:
            ctx.stack.add(_head_iv(l, h))
        pushed = f" Pushed {min(inp.push_top, len(ranked))} head ablation(s) onto the stack."
    fig = _heat(delta, [f"H{h}" for h in range(width)], [names[l] for l in layers],
                "Change of the prediction when one head is zero", "head", "layer")
    top = "; ".join(f"{names[l]} H{h} {v:.4g}" for (l, h), v in ranked[:10])
    return {"text": f"Change of the prediction (0 = none) with one head switched off. Top heads: {top}.{pushed}",
            "table": P.table(["layer", "head", "change of the prediction"],
                             [[names[l], h, round(v, 6)] for (l, h), v in ranked[:10]]),
            "plots": [strip["strip"], fig],
            "data": {"layers": layers, "names": [names[l] for l in layers], "delta": delta, "mode": "zero",
                     "top": [{"layer": l, "head": h, "delta": v} for (l, h), v in ranked[:10]],
                     "picture_change": strip["moved"]}}


# ----------------------------------------------------------------------------- neurons
def _neuron_iv(layer: int, n: int, factor: float = 0.0) -> Intervention:
    return Intervention("scale", layer, "res_neurons", "all", {"factor": factor, "dims": [n]}, f"L{layer}:N{n} x{factor:g}")


def _kept(pred: dict, m: PI.Measure) -> float:
    """How much of the old prediction is in the new one: <new, old> / |old|^2, 1 = unchanged."""
    got = [(float((v * m.base[s])[:, m.mask].sum()), m.parts(v, m.base[s])[1]) for s, v in pred.items()]
    return sum(a for a, _ in got) / max(sum(b for _, b in got), 1e-12)


def neuron_attribution(inp, ctx) -> dict:
    PI.require()
    if SESSION.kind == "dit":
        raise ValueError(NO_GRADIENT.format("head_ablation_scan or circuit_graph", "off"))
    layers = _layers(inp.layers, "res_neurons")
    shot, m = _start(inp, inp.prompt, ctx)
    names = _names()
    pairs = [(l, "res_neurons") for l in layers]
    acts_sum, attr = {}, {}
    # the recovery towards 0, 1 - |v|^2 / |old|^2, has the gradient -2 old / |old|^2 at v = old: -1/2 of it is that of _kept
    for s in ctx.progress(m.steps, desc="gradients"):
        den = m.parts(m.base[s], m.base[s])[1]
        acts, grads = _grad_step(m, s, pairs, torch.zeros_like(m.base[s]), den)
        for p in pairs:
            a = _places(acts[p], p[0], m.run)[0].float()
            g = -0.5 * _places(grads[p], p[0], m.run)[0].float()
            attr[p[0]] = attr.get(p[0], 0) + (a * g).sum(0) / len(m.steps)
            acts_sum[p[0]] = acts_sum.get(p[0], 0) + a.mean(0) / len(m.steps)
    k = max(1, inp.top_k)
    cand = sorted(((float(attr[l][n]), l, n) for l in layers for n in attr[l].abs().topk(min(k, len(attr[l]))).indices.tolist()),
                  key=lambda c: -abs(c[0]))[:k]
    rows = [{"layer": l, "neuron": n, "act": float(acts_sum[l][n]), "attribution": v, "estimated_change": -v,
             "actual_change": None, "prediction_change": None} for v, l, n in cand]
    if inp.verify:
        for r in ctx.progress(rows, desc="verify (zero-ablate)"):
            pred = m.predict([_neuron_iv(r["layer"], r["neuron"])])
            r["actual_change"], r["prediction_change"] = _kept(pred, m) - 1, m.change(pred)
    labels = [f"{names[r['layer']]}:N{r['neuron']}" for r in rows]
    fig = P.bars(labels, [r["estimated_change"] for r in rows], title="Top neurons: change of the prediction's strength when "
                 "zeroed", xlabel="neuron", ylabel="change")
    fig["data"][0]["name"] = "estimated (-act x grad)"
    if inp.verify:
        fig["data"].append({"type": "bar", "name": "actual", "x": labels, "y": [r["actual_change"] for r in rows]})
        fig["layout"]["barmode"] = "group"
    ranked = sorted(rows, key=lambda r: -(r["prediction_change"] if inp.verify else abs(r["attribution"])))
    strip = _shots(inp, inp.prompt, shot, [(f"{names[r['layer']]}:N{r['neuron']}",
                                            r["prediction_change"] or 0.0, [_neuron_iv(r["layer"], r["neuron"])])
                                           for r in ranked[:SHOWN]], ctx)
    num = lambda v: None if v is None else round(v, 6)
    return {"text": "Neurons = the channels inside each resnet. attribution = activation x gradient of the prediction's strength "
                    "<new, old> / |old|^2 (1 = as it is); zeroing a neuron is estimated to change it by -attribution. The last "
                    "column is the change of the prediction (|new - old|^2 / |old|^2) with the neuron zero.",
            "table": P.table(["layer", "neuron", "mean act", "attribution", "est. change if zeroed", "actual change if zeroed",
                              "change of the prediction"],
                             [[names[r["layer"]], r["neuron"], num(r["act"]), num(r["attribution"]), num(r["estimated_change"]),
                               num(r["actual_change"]), num(r["prediction_change"])] for r in rows]),
            "plots": [strip["strip"], fig], "data": {"top": rows, "picture_change": strip["moved"]}}


# ----------------------------------------------------------------------------- circuit graph
def _nodes(min_layer: int) -> list[tuple[int, str]]:
    sites = ("attn_out", "cross_out", "ff_out", "res_out") if SESSION.has_units else ("attn_out", "mlp_out")
    return [(l, s) for l in range(min_layer, SESSION.n_layers) for s in sites if _has(l, s)]


def _off(layer: int, site: str) -> Intervention:
    return Intervention("zero", layer, site, "all", {}, f"L{layer} {site} off")


def _draw(nodes: list, strength: dict, title: str, names: list, color=None) -> dict:
    cols = list(dict.fromkeys(KIND_NAMES[s] for _, s in nodes))
    top = max([strength[n] for n in nodes] or [1]) or 1
    data = [{"type": "scatter", "mode": "markers", "x": [cols.index(KIND_NAMES[s]) for _, s in nodes],
             "y": [l for l, _ in nodes], "hoverinfo": "text", "showlegend": False,
             "text": [f"{names[l]} {KIND_NAMES[s]}: {strength[(l, s)]:.4g}" for l, s in nodes],
             "marker": {"size": [6 + 30 * math.sqrt(strength[n] / top) for n in nodes],
                        "color": [color[n] for n in nodes] if color else "rgba(31,119,180,0.75)"}}]
    lay = P._lay(title)
    lay.update(height=max(360, 90 + 26 * SESSION.n_layers),
               xaxis={"tickvals": list(range(len(cols))), "ticktext": cols, "range": [-.5, len(cols) - .5]},
               yaxis={"title": "layer (bottom = first)", "tickvals": list(range(SESSION.n_layers)), "ticktext": names})
    return {"data": data, "layout": lay}


def _conditions(text: str) -> list[str]:
    conds = [c.strip() for c in text.splitlines() if c.strip()] or ["base"]
    for c in conds:
        p = parse_condition(c)
        if p["loras"] or p["model"]:
            raise ValueError(f"condition {c!r}: on an image model use base, current or stack:<id>")
    return conds


def circuit_graph(inp, ctx) -> dict:
    from .circuit_graph import STRONGER, WEAKER
    PI.require()
    conds = _conditions(inp.conditions)
    nodes = _nodes(inp.min_layer)
    names = _names()
    strength, shots = {}, {}
    for c in conds:
        with condition(c):
            shot, m = _start(_Stacked(inp), inp.clean, ctx)
            strength[c] = {n: m([_off(*n)]) for n in ctx.progress(nodes, desc=f"switching off ({cond_label(c)})")}
            if c == conds[0]:
                ref = conds[0]
                top = sorted(nodes, key=lambda n: -strength[ref][n])[:SHOWN]
                shots = _shots(_Stacked(inp), inp.clean, shot, [(f"{names[l]} {KIND_NAMES[s]}", strength[ref][(l, s)], [_off(l, s)])
                                                                for l, s in top], ctx)
    ref = conds[0]
    circuit = sorted(nodes, key=lambda n: -strength[ref][n])[:inp.top_k]
    plots = [shots["strip"]] + [_draw(nodes, strength[c], f"{cond_label(c)}: change of the prediction with each part off", names)
                                for c in conds]
    lines = [f"clean prompt {inp.clean!r}. Node strength = change of the prediction with that part switched off; "
             f"the reference's circuit = its {len(circuit)} strongest parts. {NO_EDGES}"]
    rows, stats = [], {}
    base = sum(strength[ref][n] for n in circuit) or 1e-12
    for c in conds[1:]:
        color, counts = {}, {"stronger": 0, "weaker": 0, "same": 0}
        for n in nodes:
            a, b = strength[ref][n], strength[c][n]
            cls = "stronger" if b > STRONGER * a else "weaker" if b < WEAKER * a else "same"
            counts[cls] += 1
            color[n] = {"stronger": "rgba(44,160,44,0.85)", "weaker": "rgba(214,39,40,0.85)", "same": "rgba(31,119,180,0.45)"}[cls]
            if cls != "same":
                rows.append([cond_label(c), f"{names[n[0]]} {KIND_NAMES[n[1]]}", round(a, 6), round(b, 6), round(b - a, 6), cls])
        retention = sum(strength[c][n] for n in circuit) / base
        stats[c] = {"retention": retention, "counts": counts}
        plots.append(_draw(nodes, strength[c], f"{cond_label(c)} vs {ref}: green stronger, red weaker", names, color))
        lines.append(f"'{c}': the reference's circuit keeps {retention:.0%} of its strength; {counts['stronger']} parts "
                     f"stronger, {counts['weaker']} weaker, {counts['same']} about the same.")
    rows.sort(key=lambda r: -abs(r[4]))
    ranked = sorted(nodes, key=lambda n: -strength[ref][n])
    return {"text": "\n".join(lines), "plots": plots,
            "table": P.table(["layer and part"] + [cond_label(c) for c in conds],
                             [[f"{names[l]} {KIND_NAMES[s]}"] + [round(strength[c][(l, s)], 6) for c in conds]
                              for l, s in ranked[:40]]),
            "table2": P.table(["version", "part", "reference", "this version", "change", "class"], rows[:60]),
            "data": {"reference": ref, "stats": stats, "picture_change": shots["moved"],
                     "nodes": {c: [[l, s, strength[c][(l, s)]] for l, s in nodes] for c in conds}}}


class _Stacked:
    """The inputs of a tool that runs under condition(): its Stack is the version, so it is on."""

    def __init__(self, inp):
        self._inp, self.use_stack = inp, True

    def __getattr__(self, k):
        return getattr(self._inp, k)


# ----------------------------------------------------------------------------- diff across conditions
def circuit_diff(inp, ctx) -> dict:
    from . import circuit_diff as DF
    from . import circuits as C
    PI.require()
    a = inp.analysis
    if a == "logit_metric":
        raise ValueError("logit_metric compares word scores, which an image model has none of: pick another analysis")
    conds = _conditions(inp.conditions)
    kw = {k: getattr(inp, k) for k in PicIn.model_fields} | {"layers": inp.layers, "use_stack": True}
    res = []
    for c in conds:
        ctx.log(f"condition {cond_label(c)}")
        with condition(c):
            if a == "activation_patching":
                d = activation_patching(C.PatchIn(clean=inp.clean, corrupt=inp.corrupt, site=inp.site, **kw), ctx)["data"]
                cells = {f"{n} step {s}": d["recovery"][i][j] for i, n in enumerate(d["names"]) for j, s in enumerate(d["steps"])}
                grid, x, y = d["recovery"], d["steps"], d["names"]
            elif a == "head_ablation_scan":
                d = head_ablation_scan(C.HeadScanIn(prompt=inp.clean, mode=inp.mode, **kw), ctx)["data"]
                grid, x, y = d["delta"], [f"H{h}" for h in range(len(d["delta"][0]))], d["names"]
                cells = {f"{n} H{h}": v for n, row in zip(y, grid) for h, v in enumerate(row) if v is not None}
            else:
                d = neuron_attribution(C.NeuronIn(prompt=inp.clean, top_k=max(100, inp.top_n * 5), verify=False, **kw), ctx)["data"]
                names = _names()
                cells = {f"{names[r['layer']]}:N{r['neuron']}": r["attribution"] for r in d["top"]}
                grid = x = y = None
        res.append({"spec": cond_label(c), "cells": cells, "grid": grid})
    ref = res[0]
    if a == "neuron_attribution":
        keys = {}
        for r in res:
            for k, _ in sorted(r["cells"].items(), key=lambda kv: -abs(kv[1]))[:max(1, inp.top_n)]:
                keys[k] = True
        labels = sorted(keys, key=lambda k: -abs(ref["cells"].get(k, 0.0)))
    else:
        labels = list(ref["cells"])
    vec = {r["spec"]: [r["cells"].get(k, 0.0) for k in labels] for r in res}
    lines = [f"analysis = {a} on the change of the prediction; reference = {ref['spec']}. Verdict thresholds are heuristics: "
             f"'same circuit' if corr >= {DF.SAME_CORR} and top-{DF.TOP_OVERLAP} overlap >= {DF.SAME_OVERLAP}; 'partly "
             f"changed' if corr >= {DF.PARTLY_CORR}; else 'rewired'."]
    stats, rows = {}, []
    for r in res[1:]:
        s = DF._compare(vec[ref["spec"]], vec[r["spec"]], labels)
        diff = s.pop("diff")
        stats[r["spec"]] = s
        lines.append(f"[{r['spec']}] vs [{ref['spec']}]: corr = {DF._f(s['corr'])}, top-{s['overlap_of']} overlap = "
                     f"{s['overlap']}/{s['overlap_of']} -> {s['verdict'].upper()}. Most changed: "
                     + "; ".join(f"{c['cell']} {c['diff']:+.4g}" for c in s["top_changed"]))
        rows += [[r["spec"], labels[i], round(vec[ref["spec"]][i], 6), round(vec[r["spec"]][i], 6), round(diff[i], 6)]
                 for i in DF._topk_idx(diff, max(1, inp.top_n))]
    plots = []
    if a == "neuron_attribution":
        fig = P.bars(labels, vec[ref["spec"]], title="Neuron attribution per condition", xlabel="neuron", ylabel="attribution")
        fig["data"][0]["name"] = ref["spec"]
        fig["data"] += [{"type": "bar", "name": r["spec"], "x": labels, "y": vec[r["spec"]]} for r in res[1:]]
        fig["layout"]["barmode"] = "group"
        plots.append(fig)
    else:
        xl = "step" if a == "activation_patching" else "head"
        plots += [_heat(r["grid"], x, y, f"{a} [{r['spec']}]", xl, "layer") for r in res]
        for r in res[1:]:
            d = [[None if u is None else v - u for u, v in zip(p, q)] for p, q in zip(ref["grid"], r["grid"])]
            plots.append(_heat(d, x, y, f"Difference [{r['spec']}] - [{ref['spec']}]", xl, "layer"))
    return {"text": "\n".join(lines), "plots": plots,
            "table": P.table(["condition", "cell", "reference", "condition value", "change"], rows),
            "data": {"analysis": a, "conditions": [r["spec"] for r in res], "stats": stats, "cells": {r["spec"]: r["cells"] for r in res}}}
