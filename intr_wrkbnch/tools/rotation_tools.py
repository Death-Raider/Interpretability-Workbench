"""fit_rotation: one rotation + one global scale per layer that maps one set of hidden states onto another.

across_models   model A's layer-l state -> model B's layer-l state (two versions of the SAME architecture, loaded one after
                the other with core/conditions.py, like the crosscoders)
adjacent_layers layer l -> layer l+1 inside model A
Held-out retrieval accuracy (match %), baselines (identity map, random rotation), distance from identity, the angle spectrum
of each R, the directions that rotate most (decoded through the unembedding) and an optional PATCH TEST: take A's state at the
subject token, map it, write it into B at that position for a prompt about a different subject, and see whether B now
answers with A's fact. Core maths + artifact reader: intr_wrkbnch/core/rotation.py. Artifact type "rotation" (folder)."""
from __future__ import annotations

import math
import re
import time
from typing import Literal

from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, Field

from ..core import datasets as DS
from ..core import db
from ..core import plots as P
from ..core import rotation as RT
from ..core import rotplanes as RP
from ..core.conditions import condition
from ..core.hooks import STACK, Intervention
from ..core import picture_acts as PA
from ..core.picture_form import KINDS, LM, PICTURE
from ..core.registry import tool
from ..core.session import SESSION
from . import rotation_pictures as RPI
from .stack import parse_layers

SEED_DATASET = "country_capitals"


def _ensure_seed():
    """The shipped country -> capital dataset (also the default input), created once."""
    try:
        DS.get(SEED_DATASET)
    except KeyError:
        DS.add_builtin(SEED_DATASET)


try:
    _ensure_seed()
except Exception:  # the DB must never stop the tool module from loading
    pass


class RotIn(BaseModel):
    mode: Literal["across_models", "adjacent_layers"] = Field(
        "across_models", description="across_models: A layer l -> B layer l.  adjacent_layers: layer l -> layer l+1 inside model A (model B unused)")
    model_a: str = Field("base", description="condition for the source states: base | current | stack:<id> | lora:<id> | model:<hf id> (joined with +)")
    model_b: str = Field("model:Qwen/Qwen3-0.6B-Base", description="condition for the target states (same architecture as the loaded model). Default = the pretrained checkpoint. Image models: default current (the Stack and LoRAs as set)",
                         json_schema_extra={"show_if": {"mode": ["across_models"]}, "picture_default": "current"})
    layers: str = Field("4,12,20", description="all | 4-20 | 4,8,12  (adjacent_layers: l maps to l+1). Image models: blank = 3 spread over the model",
                        json_schema_extra={"picture_default": ""})
    site: str = Field("resid_post", json_schema_extra={"choices": "sites"}, description="a site that is d_model wide (resid_post, resid_pre, attn_out, mlp_out, mlp_in)")
    positions: Literal["last", "subject", "all_tokens"] = Field(
        "all_tokens", description="which token positions are samples: the last token; the subject token span (needs a probe dataset whose category is the subject, or pasted 'prompt || answer || subject' lines); every token except position 0",
        json_schema_extra=LM)
    dataset: str = Field(SEED_DATASET, json_schema_extra={"choices": "datasets", **LM}, description="prompts: any dataset (probe input / corpus text / contrast a+b). Shipped: country_capitals")
    prompts: str = Field("", json_schema_extra={"multiline": True, "picture_default": RPI.PROMPTS},
                         description="optional pasted prompts, one per line, 'prompt || answer || subject' (answer and subject optional); overrides the dataset. Image models: one picture per line")
    max_texts: int = Field(70, description="use at most this many prompts of the dataset", json_schema_extra=LM)
    max_length: int = Field(64, description="truncate prompts to this many tokens", json_schema_extra=LM)
    max_rows: int = Field(6000, description="cap on the number of samples (token or place states)")
    heldout_frac: float = Field(0.25, description="fraction of PROMPTS held out for the scores (never tokens of a training prompt)")
    seed: int = 0
    centre: bool = Field(False, description="subtract each side's training mean first (default off: a pure rotation + one global scale)")
    patch_test: bool = Field(True, description="across_models only: write the mapped A state at the subject token into B and check B answers with A's fact", json_schema_extra={"show_if": {"mode": ["across_models"]}})
    patch_pairs: int = Field(24, description="number of held-out (slot prompt, source prompt) pairs in the patch test", json_schema_extra={"show_if": {"mode": ["across_models"]}, **LM})
    spheres: bool = Field(True, description="also compute the canonical (Schur) decomposition of every R: its top rotation planes with angles, and the held-out states projected onto each plane's 3D invariant subspace (planes.npz + spheres.json in the artifact; drawn as spheres in the scene)")
    name: str = ""
    steps: int = Field(0, ge=0, description="denoising steps of each picture (0 = the model's own)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = the model's own; image transformers: 256)",
                      json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)
    record: str = Field("", description="denoising steps to look at (blank = 4 spread over the run)", json_schema_extra=PICTURE)


# ------------------------------------------------------------------------------------------------ prompts and positions
def _load_prompts(inp: RotIn) -> list[dict]:
    out = []
    if inp.prompts.strip():
        for line in inp.prompts.splitlines():
            if not line.strip():
                continue
            p = [x for x in line.split("||")]
            out.append({"text": p[0].rstrip(), "answer": p[1].rstrip() if len(p) > 1 and p[1].strip() else None,
                        "subject": p[2].strip() if len(p) > 2 and p[2].strip() else None})
    else:
        for r in DS.rows(inp.dataset, inp.max_texts):
            if "input" in r:
                subj = r.get("category") if r.get("category") and r["category"] in r["input"] else None
                out.append({"text": r["input"], "answer": r.get("target") or None, "subject": subj})
            elif "text" in r:
                out.append({"text": r["text"], "answer": None, "subject": None})
            else:
                out += [{"text": r["a"], "answer": None, "subject": None}, {"text": r["b"], "answer": None, "subject": None}]
    out = out[:max(2, inp.max_texts)]
    if len(out) < 6:
        raise ValueError(f"only {len(out)} prompts: need at least 6 (use a bigger dataset or paste more lines)")
    return out


def _encode(text: str, max_length: int):
    enc = SESSION.tok(text, return_tensors="pt", truncation=True, max_length=max_length, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0].tolist()
    return enc.to(SESSION.device), offs


def _plan(prompts: list[dict], inp: RotIn):
    """Per prompt: encoding, sample positions, subject position. Returns (encs, fit_pos[pi], subj_pos[pi])."""
    encs, fit_pos, subj_pos = [], [], []
    n_subj = 0
    for p in prompts:
        enc, offs = _encode(p["text"], inp.max_length)
        T = enc["input_ids"].shape[1]
        sp = None
        if p["subject"]:
            a = p["text"].rfind(p["subject"])
            if a >= 0:
                b = a + len(p["subject"])
                span = [i for i, (s0, e0) in enumerate(offs) if s0 < b and e0 > a and e0 > s0]
                sp = span[-1] if span else None
                p["_span"] = span
        n_subj += sp is not None
        if inp.positions == "last":
            pos = [T - 1]
        elif inp.positions == "subject":
            pos = p.get("_span") or [T - 1]
        else:
            pos = list(range(1, T)) or [0]
        encs.append(enc), fit_pos.append(pos), subj_pos.append(sp)
    if inp.positions == "subject" and not n_subj:
        raise ValueError("positions=subject needs the subject span: use a probe dataset whose category is the subject word "
                         "(country_capitals) or paste lines as 'prompt || answer || subject'")
    return encs, fit_pos, subj_pos, n_subj


def _layout_rows(prompts, encs, fit_pos, subj_pos, inp):
    """rows = the samples: every (prompt, position) used for the fit, plus each prompt's subject token for the patch test.
    A state depends only on the tokens up to its position, so samples with the same token prefix ("The capital of" in every
    prompt) are ONE row: otherwise identical states would be counted many times and could never be told apart in retrieval.
    Returns rows [(prompt, position)], row_of, rows_of[prompt] = [(row, position)] (what to capture from that prompt),
    fit_rows[prompt], subj_row {prompt: row of its subject token}."""
    rows, row_of, rows_of, by_prefix = [], {}, [[] for _ in prompts], {}
    stride = max(1, math.ceil(sum(len(p) for p in fit_pos) / max(50, inp.max_rows)))        # cap the number of samples evenly
    for pi, pos in enumerate(fit_pos):
        pos = pos[::stride] if stride > 1 else pos
        fit_pos[pi] = pos
        ids = encs[pi]["input_ids"][0].tolist()
        for q in dict.fromkeys(pos + ([subj_pos[pi]] if subj_pos[pi] is not None else [])):
            key = tuple(ids[:q + 1])
            if key not in by_prefix:
                by_prefix[key] = len(rows)
                rows.append((pi, q))
                rows_of[pi].append((by_prefix[key], q))              # captured once, from the first prompt that has it
            row_of[(pi, q)] = by_prefix[key]
    fit_rows = [[row_of[(pi, q)] for q in pos if (pi, q) in row_of] for pi, pos in enumerate(fit_pos)]
    subj_row = {pi: row_of.get((pi, sp)) for pi, sp in enumerate(subj_pos) if sp is not None}
    return rows, row_of, rows_of, fit_rows, subj_row


def _split(prompts, fit_rows, inp):
    """Held-out prompts (by prompt, seeded), train rows, held-out rows (never a row the fit saw)."""
    import random
    order = list(range(len(prompts)))
    random.Random(inp.seed).shuffle(order)
    n_held = max(1, round(inp.heldout_frac * len(prompts))) if inp.heldout_frac > 0 else 0
    held_prompts = set(order[:n_held])
    tr = list(dict.fromkeys(r for pi in range(len(prompts)) if pi not in held_prompts for r in fit_rows[pi]))
    tr_set = set(tr)
    ho = list(dict.fromkeys(r for pi in held_prompts for r in fit_rows[pi] if r not in tr_set))
    if len(tr) < 8 or (inp.heldout_frac > 0 and len(ho) < 4):
        raise ValueError(f"too few distinct samples (train {len(tr)}, held-out {len(ho)}): add prompts or use positions=all_tokens")
    if not ho:
        ho = tr
    return held_prompts, tr, ho


@torch.no_grad()
def _capture(encs, rows_of: list[list[tuple[int, int]]], n_rows: int, keys, cond: str, ctx, desc: str) -> torch.Tensor:
    """(n_rows, len(keys), d) float16 states of one condition. rows_of[pi] = [(row index, position)]."""
    d = SESSION.d_model
    out = torch.zeros(n_rows, len(keys), d, dtype=torch.float16)
    with condition(cond):
        for pi in ctx.progress(range(len(encs)), desc=desc):
            if not rows_of[pi]:
                continue                                             # every sample of this prompt was captured from an earlier one
            with STACK.run(use_stack=True, capture=keys) as cap:
                SESSION.model(**encs[pi])
            for j, k in enumerate(keys):
                h = cap[k][0][0]
                for r, pos in rows_of[pi]:
                    out[r, j] = h[pos].half()
    return out


def _tok(i: int) -> str:
    return SESSION.tok.decode([int(i)]).replace("\n", "\\n")


def _first_id(answer: str | None):
    if not answer:
        return None
    ids = SESSION.tok(answer, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else None


@torch.no_grad()
def _patch_test(prompts, encs, subj_pos, held_prompts, XA, subj_row, layers, col, site, Rs, scales, mus, cond_b, inp, ctx, rng):
    """For each layer: % of (slot i, source k) pairs where B's top-1 becomes A's answer after the state swap."""
    cand = [i for i in held_prompts if subj_pos[i] is not None and _first_id(prompts[i]["answer"]) is not None]
    note = ""
    if len(cand) < 4:                                       # too few held-out facts: fall back to every prompt with a fact
        cand = [i for i in range(len(prompts)) if subj_pos[i] is not None and _first_id(prompts[i]["answer"]) is not None]
        note = "too few held-out prompts with a subject + answer: pairs drawn from all prompts (the fit saw some of them)"
    if len(cand) < 4:
        return None, "patch test skipped: needs prompts with a subject and an answer (probe dataset with category = subject, or 'prompt || answer || subject' lines)"
    pairs = [(i, k) for i in cand for k in cand if i != k and _first_id(prompts[i]["answer"]) != _first_id(prompts[k]["answer"])]
    rng.shuffle(pairs)
    pairs = pairs[:max(1, inp.patch_pairs)]
    res = {l: {"mapped": 0, "identity": 0, "p_mapped": 0.0, "p_identity": 0.0} for l in layers}
    p_before, own_before = 0.0, 0
    with condition(cond_b):
        for (i, k) in pairs:                                # unpatched B on the slot prompt
            with STACK.run(use_stack=True, prompt_len=encs[i]["input_ids"].shape[1]):
                lg = SESSION.model(**encs[i]).logits[0, -1].float()
            pr = torch.softmax(lg, -1)
            p_before += float(pr[_first_id(prompts[k]["answer"])])
            own_before += int(lg.argmax()) == _first_id(prompts[i]["answer"])
        for l in ctx.progress(layers, desc="patch test"):
            R, s = Rs[l].float(), scales[l]
            mx, my = (mus[l][0].float(), mus[l][1].float()) if l in mus else (torch.zeros_like(R[0]), torch.zeros_like(R[0]))
            for (i, k) in pairs:
                x = XA[subj_row[k], col[l]].float()[None]
                T = encs[i]["input_ids"].shape[1]
                ans = _first_id(prompts[k]["answer"])
                for name, vec in (("mapped", RT.apply_map(R, s, mx, my, x)[0]), ("identity", x[0])):
                    iv = Intervention("set_vec", l, site, [subj_pos[i]], {"vector": vec})
                    with STACK.run(use_stack=True, extra=[iv], prompt_len=T):
                        lg = SESSION.model(**encs[i]).logits[0, -1].float()
                    res[l][name] += int(lg.argmax()) == ans
                    res[l]["p_" + name] += float(torch.softmax(lg, -1)[ans])
    n = len(pairs)
    out = {"n_pairs": n, "p_before": p_before / n, "own_before_pct": 100 * own_before / n, "layers": {
        l: {"mapped_pct": 100 * r["mapped"] / n, "identity_pct": 100 * r["identity"] / n, "p_mapped": r["p_mapped"] / n, "p_identity": r["p_identity"] / n}
        for l, r in res.items()}, "example": [(prompts[i]["text"], prompts[k]["text"], prompts[k]["answer"]) for i, k in pairs[:3]]}
    return out, note


def _decode(vecs: np.ndarray, n: int = 5):
    """[(plus tokens, minus tokens)] for each row of vecs, through the loaded model's unembedding."""
    v = torch.from_numpy(np.asarray(vecs, np.float32)).to(SESSION.device, SESSION.dtype)
    with torch.no_grad():
        both = SESSION.logits_from_resid(torch.cat([v, -v])).float().topk(n, -1).indices.cpu().tolist()
    m = len(vecs)
    return [([_tok(t) for t in both[i]], [_tok(t) for t in both[m + i]]) for i in range(m)]


def _sample_label(encs, rows, r: int) -> str:
    pi, q = rows[r]
    ids = encs[pi]["input_ids"][0].tolist()[:q + 1]
    return SESSION.tok.decode(ids[-10:]).replace("\n", "\\n")


def _write_planes(folder, layers, Rs, scales, mus, states, labels, across, n_planes: int, ctx, decode: bool = True):
    """Canonical decomposition + 3D/4D projections of the held-out samples for each layer, written next to the artifact's files.
    states(l) -> (X, Y) float64 (n, d): A's states and B's states (A at l+1 for adjacent_layers) of the sample rows."""
    per = {}
    for l in ctx.progress(layers, desc="canonical decomposition"):
        R = RP.nearest_orthogonal(Rs[l].numpy() if hasattr(Rs[l], "numpy") else Rs[l])
        dec = RP.canonical(R)
        tp = RP.top_planes(dec, n_planes)
        X, Y = states(l)
        mu_a, mu_b = (mus[l] if l in mus else (None, None))
        Xm = scales[l] * ((X - mu_a) if mu_a is not None else X) @ R.T + (mu_b if mu_b is not None else 0)
        pts = RP.layer_points(tp, X, Xm, Y)
        k = len(tp["theta"])
        dv = _decode(np.concatenate([tp["U"], tp["V"], tp["W"]])) if decode else [([], [])] * (3 * k)    # pictures have no tokens
        tokens = [{"u": {"plus": dv[i][0], "minus": dv[i][1]}, "v": {"plus": dv[k + i][0], "minus": dv[k + i][1]},
                   "w": {"plus": dv[2 * k + i][0], "minus": dv[2 * k + i][1]}} for i in range(k)]
        per[l] = {"tp": tp, "points": pts, "tokens": tokens}
        ctx.log(f"L{l}: {dec['theta'].size} planes, top angles {[round(math.degrees(float(t)), 1) for t in tp['theta'][:4]]} deg, {tp['n_fixed']} fixed axes, eigenvector residual {dec['resid']:.1e}")
    RP.save_planes(Path(folder), per, {"samples": labels, "across": across, "k": n_planes})


class SphIn(BaseModel):
    rotation: int = Field(0, json_schema_extra={"choices": "artifacts:rotation"}, description="rotation artifact id")
    layers: str = Field("all", description="all | 4-20 | 4,8,12 (must be fitted layers)")
    n_samples: int = Field(24, description="held-out token samples drawn as dots")
    planes: int = Field(RP.PLANES_K, description="planes kept per layer, most rotated first")
    recompute: bool = Field(False, description="redo even if spheres.json exists")


@tool("rotation_spheres", "Compare", "Rotation planes and spheres",
      "Compute (and cache in the artifact folder) the canonical decomposition of a fitted rotation: top rotation planes with angles, "
      "decoded axes and the held-out states projected onto each plane's 3D invariant sphere. Needed for old rotations; new fits do it themselves.",
      SphIn, long=True, kinds=KINDS)
def rotation_spheres(inp, ctx):
    SESSION.require()
    ra = RT.RotationArtifact(inp.rotation)
    if (ra.folder / "spheres.json").exists() and not inp.recompute:
        return {"text": f"rotation #{inp.rotation} already has spheres.json (recompute=True to redo).", "data": {"cached": True}}
    cfg = ra.config
    if bool(cfg.get("picture")) != PA.is_picture_model():
        raise ValueError(f"rotation #{inp.rotation} was fitted on {cfg.get('model')}: load that model")
    if cfg.get("picture"):
        return RPI.rotation_spheres(inp, ra, ctx)
    rin = RotIn(**{k: cfg[k] for k in RotIn.model_fields if k in cfg})
    across = rin.mode == "across_models"
    fitted = ra.layers()
    layers = [l for l in parse_layers(inp.layers if inp.layers != "all" else ",".join(map(str, fitted))) if l in fitted]
    if not layers:
        raise ValueError(f"no requested layer is fitted (fitted: {fitted})")
    prompts = _load_prompts(rin)
    encs, fit_pos, subj_pos, _ = _plan(prompts, rin)
    rows, row_of, rows_of, fit_rows, subj_row = _layout_rows(prompts, encs, fit_pos, subj_pos, rin)
    _, tr, ho = _split(prompts, fit_rows, rin)
    n = max(4, min(inp.n_samples, len(ho)))
    sel = [ho[int(i * len(ho) / n)] for i in range(n)]
    selset = set(sel)
    rows_sel = [[(r, q) for (r, q) in rows_of[pi] if r in selset] for pi in range(len(prompts))]
    got = {r for rs in rows_sel for r, _ in rs}
    sel = [r for r in sel if r in got]
    need = sorted(set(layers) | (set(l + 1 for l in layers) if not across else set()))
    col = {l: j for j, l in enumerate(need)}
    keys = [(l, rin.site) for l in need]
    XA = _capture(encs, rows_sel, len(rows), keys, rin.model_a, ctx, f"capture A ({rin.model_a})").double().numpy()
    XB = _capture(encs, rows_sel, len(rows), keys, rin.model_b, ctx, f"capture B ({rin.model_b})").double().numpy() if across else None
    Rs = {l: ra.R(l) for l in layers}
    scales = {l: ra.scale(l) for l in layers}
    mus = {}
    if rin.centre:
        with np.load(ra.folder / "R.npz") as z:
            mus = {l: (z[f"mu_a_{l}"].astype(np.float64), z[f"mu_b_{l}"].astype(np.float64)) for l in layers}
    idx = np.array(sel)
    states = lambda l: (XA[idx, col[l]], (XB[idx, col[l]] if across else XA[idx, col[l + 1]]))      # noqa: E731
    _write_planes(ra.folder, layers, Rs, scales, mus, states, [_sample_label(encs, rows, r) for r in sel], across, inp.planes, ctx)
    return {"text": f"rotation #{inp.rotation}: planes + spheres computed for layers {layers} from {len(sel)} held-out samples (saved as planes.npz + spheres.json in the artifact folder).",
            "data": {"layers": layers, "n_samples": len(sel)}}


def _bars(title, x, series: dict, ylabel):
    lay = P._lay(title, "layer", ylabel)
    lay["barmode"] = "group"
    return {"data": [{"type": "bar", "name": n, "x": x, "y": y} for n, y in series.items()], "layout": lay}


@tool("fit_rotation", "Compare", "Fit rotation map",
      "Fit one rotation + one global scale per layer that maps model A's hidden states onto model B's (or layer l onto l+1); "
      "held-out match %, baselines, angle spectra and a patch test. Image models: rows are places of pictures; the patch "
      "test is the change of the prediction.", RotIn, long=True, kinds=KINDS)
def fit_rotation(inp: RotIn, ctx):
    import random
    SESSION.require()
    if PA.is_picture_model():
        return RPI.fit_rotation(inp, ctx)
    d, nL = SESSION.d_model, SESSION.n_layers
    if SESSION.site_dim(inp.site) != d:
        raise ValueError(f"site {inp.site} is {SESSION.site_dim(inp.site)} wide, not d_model={d}: a rotation needs a d_model-wide site")
    across = inp.mode == "across_models"
    layers = parse_layers(inp.layers)
    if not across:
        layers = [l for l in layers if l + 1 < nL]
    if not layers:
        raise ValueError("no usable layers")
    prompts = _load_prompts(inp)
    encs, fit_pos, subj_pos, n_subj = _plan(prompts, inp)

    # rows = the samples: every (prompt, position) used for the fit, plus each prompt's subject token for the patch test
    # A state depends only on the tokens up to its position, so samples with the same token prefix ("The capital of" in every
    # prompt) are ONE row: otherwise identical states would be counted many times and could never be told apart in retrieval.
    rows, row_of, rows_of, fit_rows, subj_row = _layout_rows(prompts, encs, fit_pos, subj_pos, inp)

    need = sorted(set(layers) | (set(l + 1 for l in layers) if not across else set()))
    col = {l: j for j, l in enumerate(need)}
    keys = [(l, inp.site) for l in need]
    gb = len(rows) * len(keys) * d * 2 * (2 if across else 1) / 2 ** 30
    ctx.log(f"{len(prompts)} prompts, {len(rows)} token samples x {len(keys)} layer sites x d={d}: about {gb:.2f} GB of float16 states on the CPU "
            f"({'both models' if across else 'one model'}); fits run in float32 on the CPU (one {d}x{d} SVD per layer)")
    if gb > 3.0:
        raise ValueError(f"would need about {gb:.1f} GB of CPU memory: lower max_rows / max_texts or pick fewer layers")

    rng = random.Random(inp.seed)
    held_prompts, tr, ho = _split(prompts, fit_rows, inp)
    ctx.log(f"fit rows {len(tr)} (from {len(prompts) - len(held_prompts)} prompts), held-out rows {len(ho)} (from {len(held_prompts)} prompts)"
            + (f"; {n_subj}/{len(prompts)} prompts have a subject token" if n_subj else ""))

    try:
        XA = _capture(encs, rows_of, len(rows), keys, inp.model_a, ctx, f"capture A ({inp.model_a})")
        XB = _capture(encs, rows_of, len(rows), keys, inp.model_b, ctx, f"capture B ({inp.model_b})") if across else None
    except ValueError as e:
        if "does not match the loaded model" in str(e):
            raise ValueError(f"fit_rotation needs two versions of the SAME architecture (same layers and width); {e}") from None
        raise
    tr_i, ho_i = torch.tensor(tr), torch.tensor(ho)

    Rs, scales, mus, per = {}, {}, {}, {}
    for l in ctx.progress(layers, desc="fit rotations"):
        X = XA[:, col[l]].float()
        Y = (XB[:, col[l]] if across else XA[:, col[l + 1]]).float()
        R, s, mx, my, info = RT.fit_procrustes(X[tr_i], Y[tr_i], inp.centre)
        m = RT.heldout_metrics(R, s, mx, my, X[ho_i], Y[ho_i], seed=inp.seed + l)
        m.update(RT.rotation_summary(R))
        m.update({"scale": s, **info})
        Rs[l], scales[l] = R, s
        if inp.centre:
            mus[l] = (mx, my)
        per[l] = m
    for a, b in zip(layers, layers[1:]):
        per[a]["diff_next"] = float((Rs[a] - Rs[b]).norm())
        per[b]["diff_prev"] = float((Rs[a] - Rs[b]).norm())

    for l in layers:                                        # decode the most-rotated directions (loaded model's unembedding)
        dirs = per[l].pop("top_dirs")
        vecs = torch.stack([x["vector"] for x in dirs] + [-x["vector"] for x in dirs]).to(SESSION.device, SESSION.dtype)
        with torch.no_grad():
            top = SESSION.logits_from_resid(vecs).float().topk(6, -1).indices.cpu().tolist()
        per[l]["dirs"] = [{"value": x["value"], "angle_deg": x["angle_deg"], "plus": [_tok(t) for t in top[j]],
                           "minus": [_tok(t) for t in top[len(dirs) + j]]} for j, x in enumerate(dirs)]

    patch, patch_note = None, ""
    if inp.patch_test and across:
        patch, patch_note = _patch_test(prompts, encs, subj_pos, held_prompts, XA, subj_row, layers, col, inp.site, Rs, scales, mus,
                                        inp.model_b, inp, ctx, random.Random(inp.seed + 1))
        if patch:
            for l in layers:
                per[l]["patch"] = patch["layers"][l]
    elif inp.patch_test:
        patch_note = "patch test applies to across_models only"
    if patch_note:
        ctx.log(patch_note)

    # ---- outputs
    pct = lambda f: [round(100 * f(per[l]), 2) for l in layers]          # noqa: E731
    name = inp.name.strip() or f"rotation_{'x' if across else 'adj'}_{layers[0]}-{layers[-1]}"
    folder = db.artifact_dir("rotation") / re.sub(r"[^\w.\-]", "_", f"{name}_{int(time.time())}")
    config = {**inp.model_dump(), "layers_fitted": layers, "d": d, "n_layers": nL, "n_prompts": len(prompts), "n_train_rows": len(tr),
              "n_heldout_rows": len(ho), "model": SESSION.source}
    RT.save_artifact(folder, Rs, scales, mus, {"layers": per, "patch": patch, "patch_note": patch_note}, config, nL)
    meta = {"mode": inp.mode, "model_a": inp.model_a, "model_b": inp.model_b if across else inp.model_a, "site": inp.site, "layers": layers, "d": d,
            "positions": inp.positions, "centre": inp.centre, "n_train": len(tr), "n_heldout": len(ho),
            "match": {str(l): round(100 * per[l]["map"]["match"], 2) for l in layers},
            "identity": {str(l): round(100 * per[l]["identity"]["match"], 2) for l in layers},
            "random": {str(l): round(100 * per[l]["random"]["match"], 2) for l in layers},
            "dist": {str(l): round(per[l]["dist_identity"], 4) for l in layers}}
    if patch:
        meta["patch"] = {str(l): round(patch["layers"][l]["mapped_pct"], 1) for l in layers}
    if inp.spheres:
        try:
            sel = [ho[int(i * len(ho) / min(24, len(ho)))] for i in range(min(24, len(ho)))]
            states = lambda l: ((XA[sel, col[l]].double().numpy()), ((XB if across else XA)[sel, col[l if across else l + 1]].double().numpy()))   # noqa: E731
            _write_planes(folder, layers, Rs, scales, {l: (a.double().numpy(), b.double().numpy()) for l, (a, b) in mus.items()}, states,
                          [_sample_label(encs, rows, r) for r in sel], across, RP.PLANES_K, ctx)
        except Exception as e:                                  # the fit itself is done: the spheres can be computed later with rotation_spheres
            ctx.log(f"planes/spheres skipped ({type(e).__name__}: {e}); run rotation_spheres on the artifact later")
    aid = db.add_artifact(name, "rotation", SESSION.source, meta, str(folder))

    x = layers
    plots = [P.lines({"A -> B rotation": pct(lambda m: m["map"]["match"]), "identity map": pct(lambda m: m["identity"]["match"]),
                      "random rotation": pct(lambda m: m["random"]["match"])}, x=x,
                     title=f"Held-out match % (nearest neighbour by cosine, chance {100 * per[layers[0]]['chance']:.1f}%)", xlabel="layer", ylabel="% matched"),
             P.lines({"A -> B rotation": [round(per[l]["map"]["cos"], 4) for l in layers], "identity map": [round(per[l]["identity"]["cos"], 4) for l in layers],
                      "random rotation": [round(per[l]["random"]["cos"], 4) for l in layers]}, x=x, title="Mean cosine to the true target (held-out)", xlabel="layer", ylabel="cosine"),
             P.lines({"||R - I||_F / sqrt(2d)": [round(per[l]["dist_identity"], 4) for l in layers]}
                     | ({"||R_l - R_(l+1)||_F": [(round(per[l]["diff_next"], 4) if "diff_next" in per[l] else None) for l in layers]} if len(layers) > 1 else {}),
                     x=x, title="How far each R is from identity (and from its neighbour)", xlabel="layer", ylabel="distance"),
             P.heatmap([per[l]["angle_hist"] for l in layers], x=[round((i + .5) * 180 / RT.ANGLE_BINS) for i in range(RT.ANGLE_BINS)], y=[f"L{l}" for l in layers],
                       title="Rotation angle spectrum of R (count of eigenvalues per angle bin)", xlabel="angle (degrees)", ylabel="layer", colorscale="Blues")]
    if patch:
        plots.append(_bars(f"Patch test: B answers with A's fact after the state swap (N={patch['n_pairs']} pairs; unpatched P(A's answer)={patch['p_before']:.3f})", x,
                           {"mapped (s R x)": [round(patch["layers"][l]["mapped_pct"], 1) for l in layers],
                            "identity (x as is)": [round(patch["layers"][l]["identity_pct"], 1) for l in layers]}, "% pairs flipped"))
    cols = ["layer", "match %", "identity %", "random %", "cos", "rel err", "R2", "||R-I||", "scale", "mean angle"] + (["patch %", "patch identity %"] if patch else [])
    table = P.table(cols, [[l, round(100 * per[l]["map"]["match"], 1), round(100 * per[l]["identity"]["match"], 1), round(100 * per[l]["random"]["match"], 1),
                            round(per[l]["map"]["cos"], 3), round(per[l]["map"]["rel_err"], 3), round(per[l]["map"]["r2"], 3), round(per[l]["dist_identity"], 3),
                            round(per[l]["scale"], 3), round(per[l]["mean_angle_deg"], 1)] +
                           ([round(patch["layers"][l]["mapped_pct"], 1), round(patch["layers"][l]["identity_pct"], 1)] if patch else []) for l in layers])
    best = max(layers, key=lambda l: per[l]["map"]["match"])
    text = (f"{inp.mode}: {len(layers)} layer(s) {layers[0]}..{layers[-1]} at {inp.site}; {len(tr)} train / {len(ho)} held-out distinct token samples from "
            f"{len(prompts)} prompts (d={d}). Held-out match %: rotation {sum(pct(lambda m: m['map']['match'])) / len(layers):.1f} avg "
            f"(best L{best} {100 * per[best]['map']['match']:.1f}), identity {sum(pct(lambda m: m['identity']['match'])) / len(layers):.1f}, "
            f"random {sum(pct(lambda m: m['random']['match'])) / len(layers):.1f}, chance {100 * per[layers[0]]['chance']:.1f}."
            + (f" Patch test: mapped {sum(patch['layers'][l]['mapped_pct'] for l in layers) / len(layers):.0f}% avg vs identity "
               f"{sum(patch['layers'][l]['identity_pct'] for l in layers) / len(layers):.0f}% over {patch['n_pairs']} pairs." if patch else "")
            + (f" {patch_note}." if patch_note else "") + f" Saved as rotation #{aid}: tick its eye in the library to draw the tiles in the scene.")
    data = {"layers": layers, "match": meta["match"], "identity": meta["identity"], "random": meta["random"], "dist": meta["dist"],
            "patch": meta.get("patch"), "patch_pairs": patch["n_pairs"] if patch else 0, "example": patch["example"] if patch else None,
            "n_train": len(tr), "n_heldout": len(ho), "chance": 100 * per[layers[0]]["chance"]}
    return {"text": text, "table": table, "plots": plots, "data": data, "artifacts": [aid]}
