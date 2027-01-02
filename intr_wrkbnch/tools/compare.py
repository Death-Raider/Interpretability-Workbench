"""Cross-model comparison through stored snapshots + 3D views.

Only one model is loaded at a time, so comparison works like this: run a dataset through model A and
`snapshot` it (per-text, per-layer pooled residuals + next-token behaviour), load model B, snapshot the
same dataset, then `compare_snapshots` (linear CKA, behaviour deltas) and `direction_transfer` (ridge map
between the two residual spaces) work purely on the stored files - no model needed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, Field
from safetensors.torch import load_file, save_file

from ..core import datasets as DS
from ..core import db
from ..core import plots as P
from ..core.gen import forward, padding_safe
from ..core.hooks import STACK
from ..core import picture_acts as PA
from ..core.picture_form import KINDS, LM, PICTURE, _PictureIn
from ..core.registry import tool
from ..core.session import SESSION
from ..core.vectors import load_vector, save_vector
from . import compare_pictures as CP
from . import view_pictures as VP
from .stack import parse_layers

FP16_MAX = 65000.0
TOPK = 50


# =====================================================================================
# shared: dataset -> items, batched capture, snapshot IO
# =====================================================================================
def _items(dataset: str, max_texts: int) -> tuple[str, list[dict]]:
    """-> (kind, [{text, category, target, side}]) limited to max_texts texts."""
    rows = DS.rows(dataset, max_texts)          # first: it builds a built-in that is not there yet
    kind = DS.get(dataset)["kind"]
    out = []
    for r in rows:
        if kind == "corpus":
            out.append({"text": r["text"], "category": "all", "target": "", "side": ""})
        elif kind == "probe":
            out.append({"text": r["input"], "category": r.get("category", "default"),
                        "target": r.get("target", ""), "side": ""})
        else:
            out.append({"text": r["a"], "category": "a", "target": "", "side": "a"})
            out.append({"text": r["b"], "category": "b", "target": "", "side": "b"})
    return kind, out[:max_texts]


@torch.no_grad()
def _collect(texts: list[str], layers: list[int], use_stack: bool, max_length: int, ctx,
             want_logits: bool = False, targets: list[str] | None = None, batch: int = 8, desc: str = "forward"):
    """Right-padded batches. Returns dict(mean, last: (N, len(layers), d) float32 cpu;
    and if want_logits: first_prob (N,), target_id (N,), top_ids (N,50), top_lp (N,50))."""
    tok, n_layers = SESSION.tok, SESSION.n_layers
    need = list(layers)
    if want_logits and n_layers - 1 not in need:
        need.append(n_layers - 1)
    keys = [(l, "resid_post") for l in need]
    N = len(texts)
    mean = torch.zeros(N, len(layers), SESSION.d_model)
    last = torch.zeros_like(mean)
    res = {"mean": mean, "last": last}
    if want_logits:
        res.update(first_prob=torch.full((N,), float("nan")), target_id=torch.full((N,), -1, dtype=torch.long),
                   top_ids=torch.zeros(N, TOPK, dtype=torch.long), top_lp=torch.zeros(N, TOPK))
    if not padding_safe(use_stack):
        batch = 1
    old_side = tok.padding_side
    tok.padding_side = "right"
    try:
        for s in ctx.progress(range(0, N, batch), total=math.ceil(N / batch), desc=desc):
            chunk = texts[s:s + batch]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = enc.to(SESSION.device)
            mask = enc["attention_mask"].cpu()
            lens = mask.sum(1)
            T = enc["input_ids"].shape[1]
            with STACK.run(use_stack=use_stack, capture=keys, prompt_len=T) as cap:
                try:
                    SESSION.model(**enc, logits_to_keep=1)
                except TypeError:
                    SESSION.model(**enc)
            b_idx = torch.arange(len(chunk))
            m = mask.unsqueeze(-1).float()
            for j, l in enumerate(layers):
                h = cap[(l, "resid_post")][0]                      # (B, T, d) float cpu
                mean[s:s + len(chunk), j] = (h * m).sum(1) / lens.unsqueeze(-1)
                last[s:s + len(chunk), j] = h[b_idx, lens - 1]
            if want_logits:
                hl = cap[(n_layers - 1, "resid_post")][0][b_idx, lens - 1]       # (B, d)
                with STACK.run(use_stack=use_stack, prompt_len=T):             # edits on the output layer too
                    lg = SESSION.logits_from_resid(hl.to(SESSION.device, SESSION.dtype)).float().cpu()
                lp = torch.log_softmax(lg, -1)
                tl, ti = lp.topk(TOPK, -1)
                res["top_ids"][s:s + len(chunk)] = ti
                res["top_lp"][s:s + len(chunk)] = tl
                for i, tgt in enumerate(targets[s:s + batch] if targets else []):
                    if tgt:
                        ids = tok(tgt, add_special_tokens=False)["input_ids"]
                        if ids:
                            res["target_id"][s + i] = ids[0]
                            res["first_prob"][s + i] = float(lp[i, ids[0]].exp())
            del cap
    finally:
        tok.padding_side = old_side
    return res


def _short(src: str | None) -> str:
    return (src or "model").replace("\\", "/").rstrip("/").split("/")[-1]


def _snap_paths(aid: int):
    a = db.get_artifact(aid)
    if a["type"] != "snapshot":
        raise ValueError(f"artifact {aid} is a {a['type']!r}, not a snapshot")
    p = Path(a["path"])
    return a, p, p.with_suffix(".json")


_SNAP_CACHE: dict[int, dict] = {}


def load_snap(aid: int) -> dict:
    """Snapshot -> dict(tensors..., meta..., texts, categories, targets, sides)."""
    if aid in _SNAP_CACHE:
        return _SNAP_CACHE[aid]
    a, p, jp = _snap_paths(aid)
    t = load_file(str(p))
    side = json.loads(jp.read_text(encoding="utf-8"))
    snap = {**side, **t, "id": aid, "name": a["name"]}
    if len(_SNAP_CACHE) > 6:
        _SNAP_CACHE.clear()
    _SNAP_CACHE[aid] = snap
    return snap


def _need_same_texts(A: dict, B: dict):
    ta, tb = A["texts"], B["texts"]
    if ta != tb:
        first = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        raise ValueError(f"snapshots are not on the same texts ({len(ta)} vs {len(tb)} texts, "
                         f"datasets {A['dataset']!r} vs {B['dataset']!r}; first difference at index {first})")


def _pool(snap: dict, pooling: str) -> torch.Tensor:
    if snap.get("picture"):
        raise ValueError(f"snapshot #{snap['id']} is of an image model: load that model for activation_pca_3d without a snapshot")
    return snap[pooling]          # (N, L, d) fp16


# =====================================================================================
# 1. snapshot
# =====================================================================================
class SnapIn(_PictureIn):
    dataset: str = Field("probe_words", json_schema_extra={"choices": "datasets", **LM})
    max_texts: int = Field(200, json_schema_extra=LM)
    max_length: int = Field(64, json_schema_extra=LM)
    prompts: str = Field("a photo of a cat\na photo of a dog\na red car on a road\na house in the snow\n"
                         "a bowl of fruit\na portrait of an old man\na mountain lake\na city street at night",
                         description="one prompt per line, one picture each (an UNet without a prompt: one picture per line)",
                         json_schema_extra={"multiline": True, **PICTURE})
    use_stack: bool = Field(False, description="apply the intervention stack while taking the snapshot")
    name: str = "snapshot"


@tool("snapshot", "Compare", "Snapshot model on a dataset",
      "Store per-text mean/last residuals at every layer (+ next-token behaviour for probe sets) so another "
      "model can be compared later. Image models: per prompt the mean over places of every layer at the recorded steps, "
      "plus the prediction.", SnapIn, long=True, kinds=KINDS)
def snapshot(inp: SnapIn, ctx):
    SESSION.require()
    if PA.is_picture_model():
        return CP.snapshot(inp, ctx)
    kind, items = _items(inp.dataset, inp.max_texts)
    texts = [i["text"] for i in items]
    L = SESSION.n_layers
    layers = list(range(L))
    probe = kind == "probe"
    r = _collect(texts, layers, inp.use_stack, inp.max_length, ctx, want_logits=probe,
                 targets=[i["target"] for i in items], desc="snapshot")
    clipped = int(max((r["mean"].abs() > FP16_MAX).sum(), (r["last"].abs() > FP16_MAX).sum()))
    tensors = {"mean": r["mean"].clamp(-FP16_MAX, FP16_MAX).half().contiguous(),
               "last": r["last"].clamp(-FP16_MAX, FP16_MAX).half().contiguous()}
    if probe:
        tensors.update(first_prob=r["first_prob"].contiguous(), target_id=r["target_id"].int().contiguous(),
                       top_ids=r["top_ids"].int().contiguous(), top_lp=r["top_lp"].contiguous())
    stack_desc = STACK.describe() if inp.use_stack else []
    side = {"model": SESSION.source, "tokenizer": getattr(SESSION.tok, "name_or_path", ""), "tok_hash": _tok_hash(),
            "d_model": SESSION.d_model,
            "n_layers": L, "dataset": inp.dataset, "kind": kind, "max_length": inp.max_length,
            "use_stack": inp.use_stack, "stack": stack_desc, "texts": texts,
            "categories": [i["category"] for i in items], "targets": [i["target"] for i in items],
            "sides": [i["side"] for i in items], "probe": probe}
    meta = {k: side[k] for k in ("tokenizer", "tok_hash", "d_model", "n_layers", "dataset", "kind", "use_stack", "probe",
                                 "max_length")}
    meta.update(n=len(texts), stack_n=len(stack_desc))
    aid = db.add_artifact(inp.name, "snapshot", SESSION.source, meta, "")
    path = db.artifact_dir("snapshot") / f"{aid}.safetensors"
    save_file(tensors, str(path))
    path.with_suffix(".json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    mb = path.stat().st_size / 1e6
    msg = (f"snapshot #{aid} '{inp.name}': {len(texts)} texts of {inp.dataset!r} ({kind}), {L} layers x d={SESSION.d_model}, "
           f"{mb:.1f} MB, model {SESSION.source}, stack {'on (%d)' % len(stack_desc) if inp.use_stack else 'off'}.")
    if clipped:
        msg += f" WARNING: {clipped} values exceeded fp16 range and were clamped."
    return {"text": msg, "data": {"meta": meta}, "artifacts": [aid]}


# =====================================================================================
# 2. compare_snapshots
# =====================================================================================
def _tok_hash() -> str:
    """Fingerprint of the vocabulary: two models with the same tokenizer files get the same hash,
    whatever their repo names (e.g. Qwen3-0.6B-Base and Qwen3-0.6B)."""
    import hashlib
    v = SESSION.tok.get_vocab()
    return hashlib.sha1(json.dumps(sorted(v.items()), ensure_ascii=False).encode()).hexdigest()[:16]


def _gram_stack(X: torch.Tensor, standardize: bool = False) -> torch.Tensor:
    """X (N, L, d) -> (L, N*N) of normalised centred Gram matrices (fp32).
    standardize: z-score each feature first, so a few huge 'massive activation' dims don't dominate."""
    out = []
    for l in range(X.shape[1]):
        x = X[:, l].float()
        x = x - x.mean(0, keepdim=True)
        if standardize:
            x = x / x.std(0, keepdim=True).clamp(min=1e-6)
        g = x @ x.T
        out.append((g / g.norm().clamp(min=1e-12)).flatten())
    return torch.stack(out)


def linear_cka(XA: torch.Tensor, XB: torch.Tensor, standardize: bool = False) -> torch.Tensor:
    """(N, LA, dA), (N, LB, dB) -> (LA, LB). CKA = ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F) = <Kx,Ky>/(|Kx||Ky|)."""
    return _gram_stack(XA, standardize) @ _gram_stack(XB, standardize).T


class CmpIn(BaseModel):
    snapshot_a: int = Field(..., json_schema_extra={"choices": "artifacts:snapshot"})
    snapshot_b: int = Field(..., json_schema_extra={"choices": "artifacts:snapshot"})
    pooling: Literal["mean", "last"] = Field("mean", json_schema_extra=LM)
    standardize: bool = Field(True, description="z-score each dimension before CKA; without it a few massive "
                                                "outlier dims make every layer pair look ~0.98 similar")
    step_a: str = Field("", description="image snapshots: one recorded denoising step of A (blank = all of them)",
                        json_schema_extra=PICTURE)
    step_b: str = Field("", description="image snapshots: one recorded denoising step of B (blank = all of them)",
                        json_schema_extra=PICTURE)


@tool("compare_snapshots", "Compare", "Compare two snapshots",
      "Linear CKA between all layer pairs of two snapshots (+ probe behaviour deltas when both are probe snapshots).",
      CmpIn, kinds=KINDS)
def compare_snapshots(inp: CmpIn, ctx):
    A, B = load_snap(inp.snapshot_a), load_snap(inp.snapshot_b)
    if A.get("picture") or B.get("picture"):
        return CP.compare_snapshots(inp, A, B)
    _need_same_texts(A, B)
    cka = linear_cka(_pool(A, inp.pooling), _pool(B, inp.pooling), inp.standardize)
    LA, LB = cka.shape
    la_lab, lb_lab = [f"A{l}" for l in range(LA)], [f"B{l}" for l in range(LB)]
    na = f"{_short(A['model'])}{' +stack' if A['use_stack'] else ''} (#{A['id']})"
    nb = f"{_short(B['model'])}{' +stack' if B['use_stack'] else ''} (#{B['id']})"
    plots = [P.heatmap(cka.tolist(), x=lb_lab, y=la_lab, zmin=0, zmax=1,
                       title=f"Linear CKA ({inp.pooling}-pooled): A={na}  vs  B={nb}", xlabel="layers of B",
                       ylabel="layers of A", height=max(420, 18 * LA + 120))]
    best_b = cka.argmax(1)
    best_v = cka.max(1).values
    series = {"max over B layers": best_v.tolist()}
    diag = None
    if LA == LB:
        diag = cka.diagonal()
        series["same-layer (diagonal)"] = diag.tolist()
    plots.append(P.lines(series, x=list(range(LA)), title="CKA per A layer", xlabel="A layer", ylabel="CKA"))
    top = cka.flatten().topk(min(5, cka.numel()))
    pairs = [(int(i) // LB, int(i) % LB, float(v)) for v, i in zip(top.values, top.indices)]
    text = [f"{na} vs {nb}; N={len(A['texts'])} texts, {inp.pooling} pooling.",
            "Best aligned pairs (A layer, B layer, CKA): " + ", ".join(f"({a},{b}) {v:.3f}" for a, b, v in pairs) + "."]
    if diag is not None:
        text.append(f"Same-layer CKA: min {float(diag.min()):.3f} (layer {int(diag.argmin())}), "
                    f"max {float(diag.max()):.3f} (layer {int(diag.argmax())}), mean {float(diag.mean()):.3f}.")
    text.append("Argmax B layer per A layer: " + ", ".join(f"A{a}->B{int(b)}" for a, b in enumerate(best_b.tolist())) + ".")
    rows = [[a, int(best_b[a]), round(float(best_v[a]), 4)] + ([round(float(diag[a]), 4)] if diag is not None else [])
            for a in range(LA)]
    cols = ["A layer", "best B layer", "CKA at best"] + (["CKA same layer"] if diag is not None else [])
    data = {"cka": cka.tolist(), "argmax_b": best_b.tolist()}
    out = {"plots": plots, "table": P.table(cols, rows), "data": data}

    # ---- behaviour (probe snapshots) ----
    if A["probe"] and B["probe"]:
        if A.get("tok_hash") and B.get("tok_hash"):
            same_tok = A["tok_hash"] == B["tok_hash"]
        else:
            same_tok = A["tokenizer"] == B["tokenizer"]
        if not same_tok:
            text.append(f"Behaviour comparison skipped: tokenizers differ ({A['tokenizer']} vs {B['tokenizer']}).")
        else:
            pa, pb = A["first_prob"], B["first_prob"]
            ok = ~(torch.isnan(pa) | torch.isnan(pb))
            kl = []
            for i in range(len(pa)):
                ia, ib = A["top_ids"][i].long().tolist(), B["top_ids"][i].long().tolist()
                sa, sb = dict(zip(ia, A["top_lp"][i].tolist())), dict(zip(ib, B["top_lp"][i].tolist()))
                shared = [t for t in ia if t in sb]
                if len(shared) < 2:
                    kl.append(float("nan"))
                    continue
                p = torch.tensor([sa[t] for t in shared]).softmax(0)       # renormalised on shared support
                q = torch.tensor([sb[t] for t in shared]).softmax(0)
                kl.append(float((p * (p.log() - q.log())).sum()))
            klt = torch.tensor(kl)
            delta = (pb - pa)
            cats = A["categories"]
            by = {}
            for i, c in enumerate(cats):
                by.setdefault(c, []).append(i)
            crow = []
            for c, idx in by.items():
                ix = torch.tensor(idx)
                okc = ok[ix]
                kc = klt[ix][~torch.isnan(klt[ix])]
                crow.append([c, len(idx), round(float(pa[ix][okc].mean()), 4) if okc.any() else None,
                             round(float(pb[ix][okc].mean()), 4) if okc.any() else None,
                             round(float(delta[ix][okc].abs().mean()), 4) if okc.any() else None,
                             round(float(kc.mean()), 4) if len(kc) else None])
            n_ok = int(ok.sum())
            mad = float(delta[ok].abs().mean()) if n_ok else float("nan")
            kmean = float(klt[~torch.isnan(klt)].mean()) if (~torch.isnan(klt)).any() else float("nan")
            text.append(f"Behaviour: mean |dP(target)| = {mad:.4f} over {n_ok} rows; mean KL(A||B) = {kmean:.4f} "
                        "(APPROXIMATE: both distributions renormalised over the intersection of their top-50 supports).")
            out["table2"] = P.table(["category", "n", "mean P_A", "mean P_B", "mean |dP|", "mean KL(A||B)"], crow)
            rows2 = [[A["texts"][i][:60], cats[i], A["targets"][i], round(float(pa[i]), 4), round(float(pb[i]), 4),
                      round(float(delta[i]), 4), None if math.isnan(kl[i]) else round(kl[i], 4)]
                     for i in range(min(len(pa), 300)) if ok[i]]
            out["table"] = P.table(["text", "category", "target", "P_A", "P_B", "B-A", "KL(A||B)"], rows2)
            out["plots"].append(P.lines({"P_A": [float(x) for x in pa], "P_B": [float(x) for x in pb]},
                                        title="First-token target probability per row", xlabel="row", ylabel="P(target)"))
            data.update(mean_abs_dprob=mad, mean_kl=kmean, categories=crow, rows_behaviour=rows2)
            text.append("Per-category (mean P_A, P_B, |dP|, KL): " +
                        "; ".join(f"{r[0]}: {r[2]}, {r[3]}, {r[4]}, {r[5]}" for r in crow) + ".")
            # keep the per-layer table accessible in data (the main table slot now shows behaviour rows)
            data["per_layer_table"] = {"columns": cols, "rows": rows}
    out["text"] = "\n".join(text)
    return out


# =====================================================================================
# 3. direction_transfer
# =====================================================================================
class XferIn(BaseModel):
    snapshot_a: int = Field(..., json_schema_extra={"choices": "artifacts:snapshot"})
    snapshot_b: int = Field(..., json_schema_extra={"choices": "artifacts:snapshot"})
    vector: int = Field(..., description="vector artifact in A's space", json_schema_extra={"choices": "artifacts:vector"})
    layer_a: int = Field(14, description="image snapshots: -1 = the layer the vector was made at",
                         json_schema_extra={"picture_default": -1})
    layer_b: int = Field(14, description="image snapshots: -1 = the same as layer_a", json_schema_extra={"picture_default": -1})
    pooling: Literal["mean", "last"] = Field("mean", json_schema_extra=LM)
    lam: float = Field(1e-2, description="ridge lambda, relative to the mean diagonal of the Gram matrix of A")
    name: str = ""


@tool("direction_transfer", "Compare", "Transfer a direction between models",
      "Fit a ridge linear map from model A's residuals to model B's (on two snapshots), map a vector into B's "
      "space and save it as a new vector.", XferIn, kinds=KINDS)
def direction_transfer(inp: XferIn, ctx):
    A, B = load_snap(inp.snapshot_a), load_snap(inp.snapshot_b)
    if A.get("picture") or B.get("picture"):
        return CP.direction_transfer(inp, A, B)
    _need_same_texts(A, B)
    for s, l, tag in ((A, inp.layer_a, "A"), (B, inp.layer_b, "B")):
        if not 0 <= l < s["n_layers"]:
            raise ValueError(f"layer_{tag.lower()} {l} out of range 0..{s['n_layers'] - 1}")
    v = load_vector(inp.vector).float()
    if v.numel() != A["d_model"]:
        raise ValueError(f"vector has {v.numel()} dims but snapshot A has d_model={A['d_model']}")
    X = _pool(A, inp.pooling)[:, inp.layer_a].double()
    Y = _pool(B, inp.pooling)[:, inp.layer_b].double()
    N = X.shape[0]
    if N < 8:
        raise ValueError(f"only {N} texts; need at least 8 to fit and hold out")
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(0))
    nte = max(2, int(0.2 * N))
    te, tr = perm[:nte], perm[nte:]
    mx, my = X[tr].mean(0), Y[tr].mean(0)
    Xc, Yc = X[tr] - mx, Y[tr] - my
    G = Xc @ Xc.T                                                   # dual (kernel) ridge: M = Xc^T (G + lam I)^-1 Yc
    lam_eff = inp.lam * float(G.diagonal().mean())
    M = Xc.T @ torch.linalg.solve(G + lam_eff * torch.eye(len(tr), dtype=G.dtype), Yc)    # (dA, dB)

    def r2(idx):
        pred = (X[idx] - mx) @ M + my
        return float(1 - ((Y[idx] - pred) ** 2).sum() / ((Y[idx] - Y[idx].mean(0)) ** 2).sum())
    r2_te, r2_tr = r2(te), r2(tr)
    mapped = (v.double() @ M).float()
    name = inp.name or f"{db.get_artifact(inp.vector)['name']}_to_{_short(B['model'])}"
    aid = save_vector(name, mapped, {"mapped_from": inp.vector, "snapshot_a": inp.snapshot_a, "snapshot_b": inp.snapshot_b,
                                     "layer_a": inp.layer_a, "layer_b": inp.layer_b, "pooling": inp.pooling,
                                     "target_model": B["model"], "source_model": A["model"], "r2_heldout": r2_te})
    text = [f"Ridge map A(L{inp.layer_a}, d={A['d_model']}) -> B(L{inp.layer_b}, d={B['d_model']}) on {len(tr)} train / "
            f"{len(te)} held-out texts ({inp.pooling}-pooled), lambda={inp.lam:g} x mean Gram diagonal.",
            f"R2 held-out = {r2_te:.4f}, train = {r2_tr:.4f}. (N={N} texts is far below d, so held-out R2 is the number to trust.)",
            f"Mapped vector saved as vector #{aid} '{name}' (d={B['d_model']}, norm {float(mapped.norm()):.4g}, "
            f"source norm {float(v.norm()):.4g})."]
    data = {"r2_heldout": r2_te, "r2_train": r2_tr, "vector_id": aid}
    if A["kind"] == "contrast" and B["kind"] == "contrast":
        def dom(S, l):
            P_ = _pool(S, inp.pooling)[:, l].float()
            sides = S["sides"]
            ia = torch.tensor([i for i, s in enumerate(sides) if s == "a"])
            ib = torch.tensor([i for i, s in enumerate(sides) if s == "b"])
            return P_[ia].mean(0) - P_[ib].mean(0)
        dB, dA = dom(B, inp.layer_b), dom(A, inp.layer_a)
        cos = torch.nn.functional.cosine_similarity
        c_map = float(cos(mapped, dB, dim=0))
        c_src = float(cos(v, dA, dim=0))
        text.append(f"Contrast dataset: cos(mapped vector, B's own mean(a)-mean(b) direction) = {c_map:.4f}; "
                    f"reference cos(source vector, A's own direction) = {c_src:.4f}.")
        data.update(cos_mapped_vs_B_dom=c_map, cos_source_vs_A_dom=c_src)
    else:
        text.append("Dataset is not a contrast set: no difference-of-means cosine check.")
    return {"text": "\n".join(text), "data": data, "artifacts": [aid]}


# =====================================================================================
# 4. activation_pca_3d
# =====================================================================================
def _pca3(x: torch.Tensor, standardize: bool = False):
    """x (n, d) -> (coords (n,3), explained variance ratio (3,)) via torch.pca_lowrank.
    standardize: z-score each dimension first, so a few 'massive activation' dims can't own PC1."""
    x = x.float()
    mu = x.mean(0, keepdim=True)
    xc = x - mu
    if standardize:
        xc = xc / xc.std(0, keepdim=True).clamp(min=1e-6)
    q = min(3, xc.shape[0], xc.shape[1])
    if q < 3:
        raise ValueError("need at least 3 points for a 3D PCA")
    with torch.random.fork_rng(devices=[xc.device] if xc.is_cuda else []):      # it starts from random numbers: same picture every time
        torch.manual_seed(0)
        U, S, V = torch.pca_lowrank(xc, q=min(6, xc.shape[0], xc.shape[1]), center=False, niter=4)
    coords = xc @ V[:, :3]
    total = (xc ** 2).sum().clamp(min=1e-12)
    return coords, (S[:3] ** 2 / total)


def _short_text(t: str) -> str:
    return t[:60].replace("\n", " ")


class Pca3In(_PictureIn):
    prompts: str = Field("a photo of a cat\na photo of a dog", description="one prompt per line, one picture each",
                         json_schema_extra={"multiline": True, **PICTURE})
    dataset: str = Field("probe_words", json_schema_extra={"choices": "datasets", **LM})
    snapshot: int = Field(0, description="0 = run the model now; otherwise read activations from this snapshot",
                          json_schema_extra={"optional": True, "choices": "artifacts:snapshot", **LM})
    layers: str = Field("4,14,24", description="up to 4 layers, e.g. 4,14,24 (image models: blank = the middle one)",
                        json_schema_extra={"picture_default": ""})
    pooling: Literal["mean", "last"] = Field("mean", json_schema_extra=LM)
    max_texts: int = Field(200, json_schema_extra=LM)
    max_length: int = Field(64, json_schema_extra=LM)
    record: str = Field("", description="the one denoising step to look at (blank = the middle of the run)",
                        json_schema_extra=PICTURE)
    use_stack: bool = False
    standardize: bool = Field(True, description="z-score each dimension before PCA (otherwise a few huge "
                                                "outlier dims dominate PC1)")


@tool("activation_pca_3d", "Inspect", "Activation PCA (3D)",
      "PCA to 3 dims of a dataset's pooled activations at chosen layers (fitted per layer), coloured by category/side. "
      "Image models: one point per place of the prompts' pictures, coloured as the picture is there.",
      Pca3In, long=True, kinds=KINDS)
def activation_pca_3d(inp: Pca3In, ctx):
    if PA.is_picture_model():
        return VP.activation_pca_3d(inp, ctx)
    if inp.snapshot:
        S = load_snap(inp.snapshot)
        texts, cats = S["texts"], S["categories"]
        layers = parse_layers(inp.layers)[:4]
        bad = [l for l in layers if l >= S["n_layers"]]
        if bad:
            raise ValueError(f"layers {bad} not in snapshot (n_layers={S['n_layers']})")
        acts = _pool(S, inp.pooling)[:, layers].float()
        src = f"snapshot #{inp.snapshot} ({_short(S['model'])})"
    else:
        SESSION.require()
        layers = parse_layers(inp.layers)[:4]
        _, items = _items(inp.dataset, inp.max_texts)
        texts, cats = [i["text"] for i in items], [i["category"] for i in items]
        acts = _collect(texts, layers, inp.use_stack, inp.max_length, ctx, desc="activations")[inp.pooling]
        src = f"{SESSION.source}{' +stack' if inp.use_stack and STACK.stack else ''}"
    plots, ev_all = [], {}
    for j, l in enumerate(layers):
        coords, ev = _pca3(acts[:, j], inp.standardize)
        groups = {}
        for c in dict.fromkeys(cats):
            idx = [i for i, cc in enumerate(cats) if cc == c]
            groups[c] = {"x": coords[idx, 0].tolist(), "y": coords[idx, 1].tolist(), "z": coords[idx, 2].tolist(),
                         "text": [_short_text(texts[i]) for i in idx]}
        plots.append(P.scatter3d(groups, title=f"{src} - layer {l} ({inp.pooling}) PCA, var {ev.sum() * 100:.1f}%",
                                 size=4))
        ev_all[l] = ev.tolist()
    return {"text": f"{len(texts)} texts, layers {layers}, {inp.pooling} pooling, {src}. Explained variance of PC1-3: "
                    + "; ".join(f"L{l}: " + "/".join(f"{x * 100:.1f}%" for x in e) for l, e in ev_all.items()),
            "plots": plots, "data": {"explained_variance": ev_all}}


# =====================================================================================
# 5. layer_trajectory_3d
# =====================================================================================
# categorical order validated for the dark UI surface #0b0f17 (dataviz validator: CVD + contrast pass); never cycled past 8
TRAJ_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]


@torch.no_grad()
def _lens_top(x: torch.Tensor, k: int = 3, use_stack: bool = False) -> list[list[str]]:
    """Logit lens of one path (L, d): the top-k next tokens the model would predict from each layer's residual."""
    with STACK.run(use_stack=use_stack):
        logits = SESSION.logits_from_resid(x.to(SESSION.device, SESSION.dtype)).float()
    return [[SESSION.tok.decode([int(t)]) for t in row] for row in logits.topk(k, -1).indices.cpu()]


class TrajIn(_PictureIn):
    prompts: str = Field("The capital of France is\nThe capital of Germany is\nI hate this so much",
                         description="one prompt per line",
                         json_schema_extra={"multiline": True, "picture_default": "a photo of a cat\na photo of a dog"})
    use_stack: bool = Field(False, description="apply the intervention stack")
    compare_stack: bool = Field(False, description="draw each prompt twice: stack off (solid) and on (dashed)")
    unit_norm: bool = Field(False, description="normalise every point to unit norm before PCA (removes norm growth)")
    along: str = Field("layers", description="layers = through the layers at one step | steps = through the denoising steps "
                                             "at one layer", json_schema_extra=PICTURE)
    place: str = Field("", description="the place to follow: row,col on the layer's grid (blank = the centre)",
                       json_schema_extra=PICTURE)
    layers: str = Field("all", description="along = layers: which ones, e.g. 'all' or 2,3,4", json_schema_extra=PICTURE)
    layer: int = Field(-1, description="along = steps: the layer to follow (-1 = the middle one)", json_schema_extra=PICTURE)
    record: str = Field("", description="along = layers: the one step (blank = the middle); along = steps: the steps "
                                        "(blank = all)", json_schema_extra=PICTURE)


@tool("layer_trajectory_3d", "Inspect", "Layer trajectories (3D)",
      "Last-token residual at every layer for each prompt; joint PCA; each prompt drawn as a 3D path through layers. Image "
      "models: one place of the picture through the layers or the denoising steps.",
      TrajIn, kinds=KINDS)
def layer_trajectory_3d(inp: TrajIn, ctx):
    SESSION.require()
    if PA.is_picture_model():
        return VP.layer_trajectory_3d(inp, ctx)
    prompts = [p for p in (x.strip() for x in inp.prompts.splitlines()) if p]
    if not prompts:
        raise ValueError("no prompts")
    L = SESSION.n_layers
    keys = [(l, "resid_post") for l in range(L)]
    modes = [False, True] if inp.compare_stack else [inp.use_stack]
    if inp.compare_stack and not any(i.enabled for i in STACK.stack):
        ctx.log("compare_stack is on but the stack is empty/disabled: both trajectories will coincide")
    paths = []                                       # (prompt idx, stack?, (L,d))
    for pi, p in enumerate(ctx.progress(prompts, desc="trajectories")):
        for us in modes:
            _, cap, _ = forward(p, use_stack=us, capture=keys)
            paths.append((pi, us, torch.stack([cap[k][-1] for k in keys])))
    allp = torch.cat([x for _, _, x in paths])
    if inp.unit_norm:
        allp = allp / allp.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    coords, ev = _pca3(allp)
    colors = TRAJ_COLORS
    groups = {}
    for k, (pi, us, _) in enumerate(paths):
        c = coords[k * L:(k + 1) * L]
        col = colors[pi % len(colors)]
        nm = prompts[pi][:30] + (" [stack]" if us else "")
        g = {"x": c[:, 0].tolist(), "y": c[:, 1].tolist(), "z": c[:, 2].tolist(),
             "text": [f"L{l}" for l in range(L)], "line": {"color": col, "width": 4, **({"dash": "dash"} if us else {})},
             "marker": {"size": 3, "color": col}}
        groups[nm] = g
    plot = P.scatter3d(groups, title=f"Last-token trajectories through {L} layers (joint PCA, var {ev.sum() * 100:.1f}%)",
                       mode="lines+markers")
    text = f"{len(prompts)} prompts x {len(modes)} condition(s); PC1-3 explain " + "/".join(f"{x * 100:.1f}%" for x in ev) + "."
    data = {"explained_variance": ev.tolist(), "layers": L, "prompts": prompts, "colors": colors,
            "paths": [{"prompt": pi, "stack": us, "pcs": coords[k * L:(k + 1) * L].tolist(), "lens": _lens_top(x, use_stack=us)}
                      for k, (pi, us, x) in enumerate(paths)]}      # for the 3D scene: one path per prompt (x condition)
    if inp.compare_stack:
        div = []
        for i in range(len(prompts)):
            a, b = paths[2 * i][2], paths[2 * i + 1][2]
            div.append((b - a).norm(dim=-1).tolist())
        data["divergence_per_layer"] = div
        text += " Stack-vs-off residual distance (last layer): " + ", ".join(f"{d[-1]:.3g}" for d in div) + "."
        return {"text": text, "plots": [plot, P.lines({prompts[i][:30]: div[i] for i in range(len(prompts))},
                                                      x=list(range(L)), title="||resid(stack) - resid(off)|| per layer",
                                                      xlabel="layer", ylabel="L2 distance")], "data": data}
    return {"text": text, "plots": [plot], "data": data}
