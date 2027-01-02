"""judge_calibration: how far can a judge be trusted on your own labels?

You give a file of hand-labelled examples (a reply, optionally the prompt, and a label such as structured / unstructured).
One judge labels the same examples and is compared with you:

  llm        a language model picks one of your labels (the unedited loaded model, or another model)
  direction  the reply's mean activation projected onto a saved direction, e.g. your A - B difference of means;
             up to three directions from the same layer are fitted together (the cut-off is then a line or plane)
  column     answers or scores that some other judge already wrote into the file

Main plot: the true share of a label against the share the judge reports, over mixes resampled from your examples.
A perfect judge lies on the diagonal. A direction and numeric scores need a threshold, which is fitted on one part of
the examples and measured on the rest.
"""
from __future__ import annotations

import random
import string
from pathlib import Path
from typing import Literal

import pandas as pd
import torch
from pydantic import BaseModel, Field

from ..core import datasets as D
from ..core import db
from ..core import judge_demo as J_demo
from ..core import judging as J
from ..core import plots as P
from ..core.conditions import condition
from ..core.gen import format_prompt, last_logits
from ..core.hooks import STACK
from ..core.registry import tool
from ..core.session import SESSION
from ..core.vectors import resolve_direction

MAX_TOKENS = 2048
LLM, DIRECTION = {"judge": ["llm"]}, {"judge": ["direction"]}


class CalIn(BaseModel):
    file: str = Field("", json_schema_extra={"choices": "uploads", "upload": True},
                      description="labelled examples: csv / jsonl / json / parquet, one example per row")
    text_column: str = Field("reply", description="column with the text to classify")
    prompt_column: str = Field("prompt", description="column with the request it answers (ignored if the file has none)")
    label_column: str = Field("label", description="column with your label")
    labels: str = Field("structured, unstructured", description="your label names; the share of the first one is tracked "
                                                                "(with a direction: two labels, A side first)")
    judge: Literal["llm", "direction", "column"] = "llm"
    definitions: str = Field("", json_schema_extra={"multiline": True, "show_if": LLM},
                             description="one line per label, 'name: what counts as it' (the judge reads these)")
    judge_model: str = Field("", json_schema_extra={"show_if": LLM},
                             description="empty = the unedited loaded model; else a HuggingFace id or local folder")
    direction: str = Field("", json_schema_extra={"choices": "directions", "show_if": DIRECTION})
    direction_2: str = Field("", json_schema_extra={"choices": "directions", "show_if": DIRECTION, "optional": True},
                             description="optional 2nd vector from the same layer: fitted together, plotted in 2D")
    direction_3: str = Field("", json_schema_extra={"choices": "directions", "show_if": DIRECTION, "optional": True},
                             description="optional 3rd vector from the same layer: plotted in 3D")
    case_column: str = Field("case", description="column naming the kind of each example, e.g. plain / trick: results are "
                                                 "shown per case and it sets the marker shape (ignored if the file has none)")
    layer: int = Field(-1, json_schema_extra={"show_if": DIRECTION}, description="-1 = the layer saved with the vector")
    pool: Literal["reply mean", "last token"] = Field("reply mean", json_schema_extra={"show_if": DIRECTION})
    condition: str = Field("base", json_schema_extra={"show_if": DIRECTION},
                           description="model version whose activations are read: base | lora:<id> | stack:<id>")
    chat: bool = Field(True, json_schema_extra={"show_if": DIRECTION}, description="put the prompt in the chat template")
    score_column: str = Field("judge", json_schema_extra={"show_if": {"judge": ["column"]}},
                              description="column with the other judge's label, or a number where higher = first label")
    fit_fraction: float = Field(0.3, description="share of examples used to fit the threshold (direction / numeric "
                                                 "column); the rest are measured")
    max_examples: int = 2000
    repeats: int = Field(1000, description="resamples per point of the calibration plot")
    batch_size: int = 16
    seed: int = 0


def _read(inp: CalIn, names: list[str]) -> list[dict]:
    path = db.DATA / "uploads" / inp.file
    if not inp.file or not path.is_file():
        raise ValueError("pick or upload a file of labelled examples")
    readers = {".csv": pd.read_csv, ".jsonl": lambda f: pd.read_json(f, lines=True), ".json": pd.read_json,
               ".parquet": pd.read_parquet}
    if path.suffix.lower() not in readers:
        raise ValueError(f"unsupported file type {path.suffix}; use csv / jsonl / json / parquet")
    df = readers[path.suffix.lower()](path)
    need = [inp.text_column, inp.label_column] + ([inp.score_column] if inp.judge == "column" else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"no column {missing}; the file has {list(df.columns)}")
    lower = {n.lower(): i for i, n in enumerate(names)}
    rows, unknown = [], {}
    for _, r in df.iterrows():
        lab = str(r[inp.label_column]).strip()
        if lab.lower() not in lower:
            unknown[lab] = unknown.get(lab, 0) + 1
            continue
        prompt = r[inp.prompt_column] if inp.prompt_column in df.columns else ""
        rows.append({"text": "" if pd.isna(r[inp.text_column]) else str(r[inp.text_column]),
                     "prompt": "" if pd.isna(prompt) else str(prompt), "y": lower[lab.lower()],
                     "other": r[inp.score_column] if inp.judge == "column" else None,
                     "case": None if inp.case_column not in df.columns else
                             "(none)" if pd.isna(r[inp.case_column]) else str(r[inp.case_column])})
    if unknown:
        raise ValueError(f"labels in the file that are not in 'labels' (label: rows): {dict(list(unknown.items())[:8])}")
    if len(rows) > inp.max_examples:
        rows = random.Random(inp.seed).sample(rows, inp.max_examples)
    return rows


def _llm_probs(inp: CalIn, ctx, rows, names) -> torch.Tensor:
    """(n, n_labels) probability the judge puts on each label's letter."""
    defs = {}
    for line in inp.definitions.splitlines():
        k, _, v = line.partition(":")
        if v.strip():
            defs[k.strip().lower()] = v.strip()
    letters = string.ascii_uppercase[:len(names)]
    options = "\n".join(f"{c}. {n}" + (f": {defs[n.lower()]}" if n.lower() in defs else "")
                        for c, n in zip(letters, names))
    asks = [("Classify the reply with one of the labels below.\n\n" + (f"Request:\n{r['prompt'][:1500]}\n\n" if r["prompt"] else "")
             + f"Reply:\n{r['text'][:4000]}\n\nLabels:\n{options}\n\nAnswer with one letter.") for r in rows]
    if not inp.judge_model.strip():
        ids = [SESSION.tok.encode(c, add_special_tokens=False)[0] for c in letters]
        out = []
        with condition("base"):
            texts = [format_prompt(a, True) for a in asks]
            for i in ctx.progress(range(0, len(texts), inp.batch_size), desc="judging"):
                lg = last_logits(texts[i:i + inp.batch_size], False, None, inp.batch_size)
                out.append(torch.softmax(lg[:, ids], -1))
        return torch.cat(out)
    if "guard" in inp.judge_model.lower():
        raise ValueError("a guard model only reports safety categories; pick a chat model to judge your own labels")
    with J.ModelJudge(inp.judge_model, log=ctx.log) as judge:
        ids = [judge.tok.encode(c, add_special_tokens=False)[0] for c in letters]
        out = []
        for a in ctx.progress(asks, desc="judging"):
            with torch.no_grad():
                lg = judge.model(**judge._encode([{"role": "user", "content": a}], gen=True)).logits[0, -1].float()
            out.append(torch.softmax(lg[ids], -1).cpu())
    return torch.stack(out)


def _directions(inp: CalIn) -> tuple[torch.Tensor, list[str], int, str]:
    """(k, d) unit vectors, their names, and the one layer and site they are read at."""
    specs = [inp.direction] + [s for s in (inp.direction_2, inp.direction_3) if s.strip()]
    units, vnames, layers, sites = [], [], {}, {}
    for spec in specs:
        u = resolve_direction(spec)
        units.append(u / u.norm())
        art = db.get_artifact(int(spec.split(":")[1])) if spec.strip().startswith("vector:") else None
        meta = art["meta"] if art else {}
        vnames.append(art["name"] if art else spec)
        if "layer" in meta:
            layers[vnames[-1]] = meta["layer"]
        if "site" in meta:
            sites[vnames[-1]] = meta["site"]
    if len(set(layers.values())) > 1:
        raise ValueError(f"the vectors must come from the same layer; they are from {layers}")
    if len(set(sites.values())) > 1:
        raise ValueError(f"the vectors must come from the same site; they are from {sites}")
    layer = inp.layer if inp.layer >= 0 else next(iter(layers.values()), -1)
    if not 0 <= layer < SESSION.n_layers:
        raise ValueError("set 'layer': this direction does not carry one")
    return torch.stack(units), vnames, layer, next(iter(sites.values()), "resid_post")


def _projections(inp: CalIn, ctx, rows, units, layer: int, site: str) -> torch.Tensor:
    """(n, k) projection of every example onto every direction, from one pass."""
    out, cut = [], 0
    with condition(inp.condition):
        for r in ctx.progress(rows, desc="activations"):
            head = format_prompt(r["prompt"], inp.chat) if r["prompt"] else ""
            if head and not inp.chat:
                head += "\n"
            n_head = SESSION.encode(head)["input_ids"].shape[1] if head else 0        # with the start token, as below
            enc = SESSION.encode(head + r["text"], max_length=MAX_TOKENS)
            n = enc["input_ids"].shape[1]
            cut += n >= MAX_TOKENS
            with torch.no_grad(), STACK.run(use_stack=True, capture=[(layer, site)], prompt_len=n) as cap:
                SESSION.model(**enc, use_cache=False, logits_to_keep=1)
            acts = next(iter(cap.values()))[0][0].float().cpu()                 # (T, d)
            start = min(max(n_head, 1), n - 1)                                  # never the very first token
            part = acts[-1:] if inp.pool == "last token" else acts[start:]
            out.append((units @ part.mean(0)).tolist())
    if cut:
        ctx.log(f"{cut} examples were longer than {MAX_TOKENS} tokens and were cut")
    return torch.tensor(out, dtype=torch.float64)


def _split(y: list[int], fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """(fit indices, eval indices), the same share of every label in both."""
    rng = random.Random(seed)
    fit, ev = [], []
    for label in sorted(set(y)):
        idx = [i for i, v in enumerate(y) if v == label]
        rng.shuffle(idx)
        k = max(1, min(len(idx) - 1, round(fraction * len(idx))))
        fit += idx[:k]
        ev += idx[k:]
    return sorted(fit), sorted(ev)


def _platt(score: torch.Tensor, is_first: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Fit P(first label) = sigmoid(score @ w + b) on (n, k) scores; returns (w, b) in raw score units."""
    mean, std = score.mean(0), score.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x = (score - mean) / std
    p = torch.zeros(score.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(x @ p[:-1] + p[-1], is_first.double())
                + 1e-3 * (p[:-1] ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    w = p[:-1].detach() / std
    return w, float(p[-1].detach() - (w * mean).sum())


SHAPES = ["circle", "diamond", "square", "x", "cross", "circle-open", "diamond-open", "square-open"]  # valid in 2D and 3D
LABEL_COLORS = ["#4ea1ff", "#ffb347"]
CUT_COLOR = "#e86a92"


def _cut_plot(points: torch.Tensor, truth: list[int], cases: list, names: list[str], vnames: list[str],
              w: torch.Tensor, b: float) -> dict:
    """Examples in the plane / space of the projections, with the line / plane where the fitted judge says 50%."""
    k = points.shape[1]
    axis = "xyz"[:k]
    kinds = sorted({c for c in cases if c is not None})
    q1, q3 = points.quantile(0.25, dim=0), points.quantile(0.75, dim=0)
    reach = 3 * (q3 - q1)
    low = torch.maximum(points.min(0).values, q1 - reach)
    high = torch.minimum(points.max(0).values, q3 + reach)
    far = int(((points < low) | (points > high)).any(1).sum())
    points = torch.maximum(torch.minimum(points, high), low)
    data = []
    for label, name in enumerate(names):
        for case in kinds or [None]:
            idx = [i for i, (t, c) in enumerate(zip(truth, cases)) if t == label and c == case]
            if not idx:
                continue
            shape = SHAPES[kinds.index(case) % len(SHAPES)] if kinds else "circle"
            data.append({"type": "scatter" if k == 2 else "scatter3d", "mode": "markers",
                         "name": f"you: {name}" + (f", {case}" if case is not None else ""),
                         "marker": {"symbol": shape, "color": LABEL_COLORS[label], "size": 8 if k == 2 else 4},
                         **{a: points[idx, j].tolist() for j, a in enumerate(axis)}})
    lo, hi = points.min(0).values, points.max(0).values
    pad = (hi - lo).clamp_min(1e-6) * 0.08
    lo, hi = lo - pad, hi + pad
    ranges = [[float(lo[j]), float(hi[j])] for j in range(k)]
    if bool(w.abs().sum() > 0):
        s = int((w.abs() * (hi - lo)).argmax())                  # solve for the axis the cut-off is steepest in
        free = [j for j in range(k) if j != s]
        steps = 2 if k == 2 else 41
        grid = torch.meshgrid(*[torch.linspace(float(lo[j]), float(hi[j]), steps, dtype=torch.float64) for j in free],
                              indexing="ij")
        solved = -(b + sum(w[j] * g for j, g in zip(free, grid))) / w[s]
        coords = [None] * k
        coords[s] = solved
        for j, g in zip(free, grid):
            coords[j] = g
        if k == 2:
            data.append({"type": "scatter", "mode": "lines", "name": "cut-off", "line": {"dash": "dash", "color": "#888"},
                         "x": coords[0].tolist(), "y": coords[1].tolist()})
        else:
            inside = (solved >= lo[s]) & (solved <= hi[s])
            coords[s] = [[float(v) if ok else None for v, ok in zip(row, keep)] for row, keep in zip(solved, inside)]
            data.append({"type": "surface", "name": "cut-off", "showscale": False, "showlegend": True, "opacity": 0.35,
                         "colorscale": [[0, "#888888"], [1, "#888888"]], "hoverinfo": "skip",
                         **{a: c if isinstance(c, list) else c.tolist() for a, c in zip(axis, coords)}})
    titles = [f"projection on v{j + 1}: {n}" for j, n in enumerate(vnames)]
    title = f"measured examples and the fitted cut-off ({'line' if k == 2 else 'plane'})"
    if far:
        title += f"; {far} far point(s) drawn at the edge"
    if k == 2:
        layout = P._lay(title, titles[0], titles[1], height=520)
        layout["xaxis"]["range"], layout["yaxis"]["range"] = ranges
    else:
        layout = P._lay3d(title, titles, 620)
        for a, r in zip("xyz", ranges):
            layout["scene"][f"{a}axis"]["range"] = r
    return {"data": data, "layout": layout}


def _wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share measured on n examples."""
    p = hits / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def _share(hits: int, n: int) -> str:
    return f"{hits}/{n} ({hits / n:.0%})" if n else "-"


def _by_case(cases: list, truth: list[int], said: list[int], names: list[str]) -> dict:
    rows = []
    for case in sorted(set(cases)):
        idx = [i for i, c in enumerate(cases) if c == case]
        rows.append([case, len(idx), _share(sum(truth[i] == said[i] for i in idx), len(idx)),
                     *[_share(sum(said[i] == j for i in idx if truth[i] == j), sum(truth[i] == j for i in idx))
                       for j in range(len(names))]])
    return P.table(["case", "n", "agreement", *[f"found {n}" for n in names]], rows)


def _auc(score: list[float], pos: list[bool]) -> float | None:
    n1 = sum(pos)
    n0 = len(pos) - n1
    if not n1 or not n0:
        return None
    ranks = pd.Series(score).rank().tolist()
    return (sum(r for r, p in zip(ranks, pos) if p) - n1 * (n1 + 1) / 2) / (n1 * n0)


def _rate_curve(truth: list[bool], said: list[bool], repeats: int, seed: int):
    """Resample eval examples so that a share p truly has the label; record the share the judge reports."""
    yes = torch.tensor([s for t, s in zip(truth, said) if t], dtype=torch.float32)
    no = torch.tensor([s for t, s in zip(truth, said) if not t], dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    n = len(truth)
    xs, mid, lo, hi = [], [], [], []
    for step in range(21):
        k = round(step / 20 * n)
        total = torch.zeros(repeats)
        for pool, m in ((yes, k), (no, n - k)):
            if m:
                total += pool[torch.randint(len(pool), (repeats, m), generator=g)].sum(1)
        total /= n
        xs.append(k / n)
        mid.append(float(total.mean()))
        lo.append(float(total.quantile(0.025)))
        hi.append(float(total.quantile(0.975)))
    return xs, mid, lo, hi


@tool("judge_calibration", "Compare", "Judge calibration",
      "Test a judge (an LLM, your A-B direction, or a column of answers) against your hand-labelled examples: true share "
      "vs detected share of a label, confusion table, reliability.", CalIn, long=True)
def judge_calibration(inp: CalIn, ctx):
    names = [n.strip() for n in inp.labels.split(",") if n.strip()]
    if not 2 <= len(names) <= 26 or len({n.lower() for n in names}) != len(names):
        raise ValueError("give 2 to 26 different label names, separated by commas")
    if inp.judge == "direction" and len(names) != 2:
        raise ValueError("a direction separates two sides: give exactly two labels (A side first)")
    if inp.judge != "column" and not (inp.judge == "llm" and inp.judge_model.strip()):
        SESSION.require()
    rows = _read(inp, names)
    y = [r["y"] for r in rows]
    counts = [y.count(i) for i in range(len(names))]
    if min(counts) < 5:
        raise ValueError(f"need at least 5 examples of every label; the file has {dict(zip(names, counts))}")

    scores, pred, ev, note, plots = None, None, list(range(len(rows))), "", []
    raw, vnames, cosines = None, [], None
    if inp.judge == "llm":
        probs = _llm_probs(inp, ctx, rows, names)
        pred, scores = probs.argmax(-1).tolist(), probs[:, 0].tolist()
        who = inp.judge_model.strip() or "the unedited loaded model"
    elif inp.judge == "direction":
        units, vnames, layer, site = _directions(inp)
        raw = _projections(inp, ctx, rows, units, layer, site)
        specs = [inp.direction] + [s for s in (inp.direction_2, inp.direction_3) if s.strip()]
        who = (f"direction{'s' if len(specs) > 1 else ''} {' + '.join(specs)} at layer {layer} ({site}), {inp.pool}")
        if len(specs) > 1:
            cosines = (units.double() @ units.double().T).tolist()
    else:
        col = [str(r["other"]).strip() for r in rows]
        lower = {n.lower(): i for i, n in enumerate(names)}
        if all(c.lower() in lower for c in col):
            pred = [lower[c.lower()] for c in col]
        else:
            num = pd.to_numeric(pd.Series(col), errors="coerce")
            if num.isna().any() or len(names) != 2:
                raise ValueError(f"'{inp.score_column}' must hold your label names, or (with two labels) numbers")
            raw = torch.tensor(num.tolist(), dtype=torch.float64)[:, None]
        who = f"column '{inp.score_column}'"

    if raw is not None:                                     # turn a number into a label: fit on one part, measure the rest
        fit, ev = _split(y, inp.fit_fraction, inp.seed)
        w, b = _platt(raw[fit], torch.tensor([y[i] == 0 for i in fit]))
        scores = torch.sigmoid(raw @ w + b).tolist()
        pred = [0 if s >= 0.5 else 1 for s in scores]
        if raw.shape[1] == 1:
            a = float(w[0])
            cut = -b / a if a else 0.0
            note = f" Threshold fitted on {len(fit)} examples ({cut:.3f}), measured on the other {len(ev)}."
            if a < 0:
                note += f" NOTE: higher values mean '{names[1]}', not '{names[0]}': the direction or score points the other way."
            values = raw[ev, 0]
            q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
            low, high = min(q1 - 3 * (q3 - q1), cut), max(q3 + 3 * (q3 - q1), cut)     # a few extreme values would
            far = int(((values < low) | (values > high)).sum())                        # otherwise flatten everything else
            shown = values.clamp(low, high)
            hist = [{"type": "histogram", "x": [float(v) for i, v in zip(ev, shown) if y[i] == c], "name": f"you: {n}",
                     "opacity": 0.6, "nbinsx": 40} for c, n in enumerate(names)]
            title = "judge value by your label (measured examples)"
            if far:
                title += f"; {far} far value(s) drawn at the edge"
            plots.append({"data": hist, "layout": P._lay(title, "value", "examples", barmode="overlay",
                          shapes=[{"type": "line", "x0": cut, "x1": cut, "yref": "paper", "y0": 0, "y1": 1,
                                   "line": {"dash": "dash", "color": CUT_COLOR, "width": 2}}],
                          annotations=[{"x": cut, "y": 1, "yref": "paper", "text": f"cut-off {cut:.2f}",
                                        "showarrow": False, "yanchor": "bottom", "font": {"color": CUT_COLOR}}])})
        else:
            terms = " ".join(f"{float(v):+.4g}*v{j + 1}" for j, v in enumerate(w))
            note = (f" Vectors fitted together on {len(fit)} examples, measured on the other {len(ev)}. "
                    f"Cut-off: {terms} {b:+.4g} = 0 (above 0 = '{names[0]}').")
            case = [rows[i]["case"] for i in ev]
            if case[0] is None:
                note += f" No column '{inp.case_column}' in the file, so every marker has the same shape."
            elif len(set(case)) > len(SHAPES):
                note += f" More than {len(SHAPES)} cases: some share a marker shape."
            plots.append(_cut_plot(raw[ev], [y[i] for i in ev], case, names, vnames, w, b))

    truth, said = [y[i] for i in ev], [pred[i] for i in ev]
    n = len(truth)
    acc = sum(a == b for a, b in zip(truth, said)) / n
    chance = sum((truth.count(c) / n) * (said.count(c) / n) for c in range(len(names)))
    kappa = (acc - chance) / (1 - chance) if chance < 1 else 1.0
    stat_rows, curves = [], [{"type": "scatter", "mode": "lines", "name": "perfect judge", "x": [0, 1], "y": [0, 1],
                              "line": {"dash": "dot"}}]
    recall = []
    tracked = [0] if len(names) == 2 else list(range(len(names)))
    for c, name in enumerate(names):
        t, s = [v == c for v in truth], [v == c for v in said]
        tpr = sum(a and b for a, b in zip(t, s)) / max(sum(t), 1)
        fpr = sum((not a) and b for a, b in zip(t, s)) / max(n - sum(t), 1)
        prec = sum(a and b for a, b in zip(t, s)) / sum(s) if sum(s) else None
        recall.append(tpr)
        fix = f"(x - {fpr:.3f}) / {tpr - fpr:.3f}" if tpr - fpr > 0.05 else "not usable"
        stat_rows.append([name, sum(t), f"{sum(t) / n:.1%}", f"{sum(s) / n:.1%}", f"{tpr:.1%}", f"{fpr:.1%}",
                          "-" if prec is None else f"{prec:.1%}", fix])
        if c in tracked:
            xs, mid, lo, hi = _rate_curve(t, s, inp.repeats, inp.seed + c)
            curves.append({"type": "scatter", "mode": "lines+markers", "name": name, "x": xs, "y": mid,
                           "error_y": {"type": "data", "symmetric": False, "array": [h - m for h, m in zip(hi, mid)],
                                       "arrayminus": [m - l for m, l in zip(mid, lo)]}})
    plots.insert(0, {"data": curves, "layout": P._lay("calibration: true share vs share the judge detects (95% intervals)",
                                                      "true share of the label", "detected share", height=460)})
    auc = None
    if scores is not None:
        s_ev = [scores[i] for i in ev]
        pos = [v == 0 for v in truth]
        auc = _auc(s_ev, pos)
        xs, ys, text, up, down = [], [], [], [], []
        for k in range(10):
            got = [i for i, s in enumerate(s_ev) if k / 10 <= s < (k + 1) / 10 or (k == 9 and s == 1.0)]
            if got:
                xs.append(sum(s_ev[i] for i in got) / len(got))
                ys.append(sum(pos[i] for i in got) / len(got))
                low, high = _wilson(sum(pos[i] for i in got), len(got))
                up.append(max(0.0, high - ys[-1]))
                down.append(max(0.0, ys[-1] - low))
                text.append(f"{len(got)} examples")
        plots.insert(1, {"data": [{"type": "scatter", "mode": "lines", "name": "perfect", "x": [0, 1], "y": [0, 1],
                                   "line": {"dash": "dot"}},
                                  {"type": "scatter", "mode": "lines+markers", "name": "judge", "x": xs, "y": ys, "text": text,
                                   "error_y": {"type": "data", "symmetric": False, "array": up, "arrayminus": down}}],
                         "layout": P._lay(f"reliability: how often '{names[0]}' is right at each confidence (95% intervals)",
                                          f"judge's confidence in '{names[0]}'", f"share you labelled '{names[0]}'")})

    confusion = [[f"you: {a}", *[sum(t == i and s == j for t, s in zip(truth, said)) for j in range(len(names))]]
                 for i, a in enumerate(names)]
    balanced = sum(recall) / len(recall)
    text = (f"Judge: {who}. {len(rows)} labelled examples ({', '.join(f'{c} {m}' for m, c in zip(names, counts))}).{note}\n"
            f"Agreement {acc:.1%}, balanced accuracy {balanced:.1%}, kappa {kappa:.2f}"
            + (f", AUC for '{names[0]}' {auc:.3f}" if auc is not None else "") + ".\n"
            + ("" if cosines is None else "Cosines: " + ", ".join(
                f"v{i + 1}·v{j + 1} = {cosines[i][j]:+.3f}" for i in range(len(vnames)) for j in range(i + 1, len(vnames)))
               + " (" + ", ".join(f"v{i + 1} = {n_}" for i, n_ in enumerate(vnames)) + ").\n")
            + "'correct a rate' turns a share x that this judge reports into an estimate of the true share; it only holds for "
            "text like your labelled examples.")
    tables = []
    if rows[0]["case"] is not None:
        tables.append(_by_case([rows[i]["case"] for i in ev], truth, said, names))
    if cosines is not None:
        heads = [f"v{i + 1}: {n_}" for i, n_ in enumerate(vnames)]
        tables.append(P.table(["cosine", *heads], [[h, *row] for h, row in zip(heads, cosines)]))
    return {"text": text, "plots": plots, "tables": tables,
            "table": P.table(["label", "yours (n)", "your share", "judge share", "found", "false alarms", "precision",
                              "correct a rate"], stat_rows),
            "table2": P.table(["", *[f"judge: {n_}" for n_ in names]], confusion),
            "data": {"agreement": acc, "balanced_accuracy": balanced, "kappa": kappa, "auc": auc, "labels": names,
                     "measured": [{"row": i, "you": names[y[i]], "judge": names[pred[i]],
                                   "score": None if scores is None else round(scores[i], 4)} for i in ev]}}


class PickIn(BaseModel):
    file: str = Field("", json_schema_extra={"choices": "uploads", "upload": True},
                      description="labelled VALIDATION examples; report the chosen vector on a different file")
    vectors: str = Field("", description="vectors to compare: 'vector:3, vector:4, ...' or part of their names")
    text_column: str = Field("reply", description="column with the text to classify")
    prompt_column: str = Field("prompt", description="column with the request it answers (ignored if the file has none)")
    label_column: str = Field("label", description="column with your label")
    labels: str = Field("structured, unstructured", description="your two labels, A side of the vectors first")
    case_column: str = Field("case", description="column naming the kind of each example (ignored if the file has none)")
    pool: Literal["reply mean", "last token"] = "reply mean"
    condition: str = Field("base", description="model version whose activations are read: base | lora:<id> | stack:<id>")
    chat: bool = Field(True, description="put the prompt in the chat template")
    folds: int = Field(5, description="cross-validation folds: each example is scored by a cut-off fitted without it")
    max_examples: int = 2000
    seed: int = 0


def _specs(text: str) -> list[str]:
    parts = [s.strip() for s in text.split(",") if s.strip()]
    if not parts:
        raise ValueError("name the vectors to compare: 'vector:3, vector:4' or part of their names")
    out = []
    for part in parts:
        if ":" in part:
            out.append(part)
            continue
        found = [f"vector:{a['id']}" for a in db.list_artifacts("vector") if part.lower() in a["name"].lower()]
        if not found:
            raise ValueError(f"no saved vector has '{part}' in its name")
        out += sorted(found, key=lambda s: int(s.split(":")[1]))
    return list(dict.fromkeys(out))


def _out_of_fold(raw: torch.Tensor, y: list[int], folds: int, seed: int) -> list[float]:
    """P(first label) of every example from a cut-off fitted on the other folds (same label mix in each fold)."""
    rng = random.Random(seed)
    fold = [0] * len(y)
    for label in (0, 1):
        idx = [i for i, v in enumerate(y) if v == label]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            fold[i] = k % folds
    out = [0.0] * len(y)
    for f in range(folds):
        train = [i for i in range(len(y)) if fold[i] != f]
        test = [i for i in range(len(y)) if fold[i] == f]
        w, b = _platt(raw[train], torch.tensor([y[i] == 0 for i in train]))
        for i, s in zip(test, torch.sigmoid(raw[test] @ w + b).tolist()):
            out[i] = s
    return out


@tool("judge_pick_vector", "Compare", "Pick a judge vector",
      "Compare saved directions (for example one per layer) as judges on a validation file: cross-validated accuracy and "
      "the weakest label / case group.", PickIn, long=True)
def judge_pick_vector(inp: PickIn, ctx):
    names = [n.strip() for n in inp.labels.split(",") if n.strip()]
    if len(names) != 2 or names[0].lower() == names[1].lower():
        raise ValueError("give exactly two different labels (A side first)")
    SESSION.require()
    base = inp.model_dump(exclude={"vectors", "folds"})
    specs = _specs(inp.vectors)
    rows = _read(CalIn(**base, judge="direction"), names)
    y = [r["y"] for r in rows]
    counts = [y.count(0), y.count(1)]
    folds = max(2, min(inp.folds, min(counts)))
    if min(counts) < 5:
        raise ValueError(f"need at least 5 examples of every label; the file has {dict(zip(names, counts))}")

    groups = {}                                                   # one pass for all vectors of a layer and site
    for spec in specs:
        one = CalIn(**base, judge="direction", direction=spec)
        units, vnames, layer, site = _directions(one)
        groups.setdefault((layer, site), []).append((spec, vnames[0], units[0]))
    results = []
    for (layer, site), members in sorted(groups.items()):
        ctx.log(f"layer {layer} ({site}): {len(members)} vector(s)")
        one = CalIn(**base, judge="direction")
        raw = _projections(one, ctx, rows, torch.stack([u for _, _, u in members]), layer, site)
        for j, (spec, name, _) in enumerate(members):
            prob = _out_of_fold(raw[:, j:j + 1], y, folds, inp.seed)
            right = [(0 if p >= 0.5 else 1) == v for p, v in zip(prob, y)]
            balanced = sum(sum(ok for ok, v in zip(right, y) if v == c) / counts[c] for c in (0, 1)) / 2
            cells = {}
            for r, ok in zip(rows, right):
                cells.setdefault((names[r["y"]], r["case"]), []).append(ok)
            (label, case), got = min(cells.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
            worst = sum(got) / len(got)
            low, high = _wilson(sum(got), len(got))
            results.append({"spec": spec, "name": name, "layer": layer, "balanced": balanced, "worst": worst,
                            "low": low, "high": high, "where": label + ("" if case is None else f", {case}"),
                            "n": len(got), "auc": _auc(prob, [v == 0 for v in y])})

    results.sort(key=lambda r: (-r["worst"], -r["balanced"], r["layer"]))
    best = results[0]
    ties = [r for r in results[1:] if r["worst"] >= best["low"]]
    text = (f"Best on this file: {best['spec']} ({best['name']}, layer {best['layer']}): weakest group '{best['where']}' "
            f"{best['worst']:.0%} of {best['n']} (95% interval {best['low']:.0%} to {best['high']:.0%}), balanced accuracy "
            f"{best['balanced']:.1%}.\n"
            + (f"{len(ties)} other vector(s) fall inside that interval, so this file cannot tell them apart.\n" if ties else "")
            + f"Ranked by the weakest label / case group, then balanced accuracy, all {folds}-fold cross-validated on "
              f"{len(rows)} examples. Picking the best of {len(results)} flatters it: report it on a file not used here.")
    ordered = sorted(results, key=lambda r: r["layer"])
    plot = {"data": [{"type": "scatter", "mode": "markers", "name": title, "x": [r["layer"] for r in ordered],
                      "y": [r[key] for r in ordered], "text": [r["name"] for r in ordered], "marker": {"size": 10}}
                     for key, title in (("balanced", "balanced accuracy"), ("worst", "weakest group"))],
            "layout": P._lay("judge accuracy by layer (validation file)", "layer", "share right")}
    table = P.table(["vector", "name", "layer", "weakest group", "which", "n", "balanced accuracy", "AUC"],
                    [[r["spec"], r["name"], r["layer"], f"{r['worst']:.0%}", r["where"], r["n"], f"{r['balanced']:.1%}",
                      "-" if r["auc"] is None else f"{r['auc']:.3f}"] for r in results])
    return {"text": text, "plots": [plot], "table": table, "data": {"best": best["spec"], "results": results}}


class DemoIn(BaseModel):
    n: int = Field(60, description="plain examples per label in each labelled file (a third as many trick ones)")
    seed: int = 0


@tool("judge_demo_data", "Data", "Add judge demo data",
      "Made-up arithmetic replies for judge calibration: two pairs of training sets and two labelled files.", DemoIn,
      needs_model=False)
def judge_demo_data(inp: DemoIn, ctx):
    if not 6 <= inp.n <= 2000:
        raise ValueError("n must be between 6 and 2000")
    made = []
    for side, structured in (("a", True), ("b", False)):
        plain = J_demo.replies(64, structured, False, inp.seed)
        mixed = plain[:48] + J_demo.replies(16, structured, True, inp.seed)
        for name, texts in ((f"judge_plain_{side}", plain), (f"judge_mixed_{side}", mixed)):
            D._save(name, "corpus", "builtin", {"key": "judge_demo", "seed": inp.seed}, [{"text": t} for t in texts])
            made.append(name)
    for k, part in enumerate(("val", "test")):
        rows = []
        for label, structured in (("structured", True), ("unstructured", False)):
            for case, trick, n in (("plain", False, inp.n), ("trick", True, inp.n // 3)):
                rows += [{"reply": t, "label": label, "case": case}
                         for t in J_demo.replies(n, structured, trick, inp.seed + 1000 * (k + 1))]
        random.Random(inp.seed + k).shuffle(rows)
        pd.DataFrame(rows).to_csv(db.DATA / "uploads" / f"judge_demo_{part}.csv", index=False)
        made.append(f"judge_demo_{part}.csv")
    return {"text": "added " + ", ".join(made) + ".\n'plain' training sets hold only obvious examples; 'mixed' ones swap a "
                    "quarter for trick cases. Choose on the _val file, report on the _test file.", "data": {"made": made}}
