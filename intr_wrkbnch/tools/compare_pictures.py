"""Snapshots of image models, CKA between them and direction transfer (docs/PLAN_JOIN.md, 2.0.4). A snapshot holds, per
prompt, the mean over places of every layer at each recorded step, and the prediction there."""
from __future__ import annotations

import json

import torch
from safetensors.torch import save_file

from ..core import db
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core.hooks import STACK
from ..core.picture_form import unset
from ..core.session import SESSION
from ..core.vectors import load_vector, save_vector
from .circuit_pictures import _names, _places
from .stack import parse_steps
from .weights_pictures import _prompts, _shot

SITE = "resid_post"
FP16_MAX = 65000.0


def snapshot(inp, ctx):
    PA.require()
    prompts = _prompts(inp.prompts)
    layers = list(range(SESSION.n_layers))
    pairs = [PA.check_point(l, SITE) for l in layers]
    opt = {k: getattr(inp, k) for k in ("steps", "size", "guidance")}
    means, preds = [[] for _ in layers], []
    for i, prompt in enumerate(ctx.progress(prompts, desc="snapshot")):
        run = _shot(opt, prompt, inp.seed + i, inp.use_stack).run
        recorded = PA.record_steps(parse_steps(inp.record), len(run.timesteps))
        rows, pred = [[] for _ in layers], []
        for s in recorded:
            got = PI.at_step(run, s, pairs, inp.use_stack, out=True)
            v = got["noise"][0]
            if SESSION.kind == "dit":
                h, w = run.xs[0].shape[-2:]
                v = v[-h * w:].T.reshape(-1, h, w)
            pred.append(v)
            for l, p in zip(layers, pairs):
                rows[l].append(_places(got[p], l, run)[0].float().mean(0).cpu())
        for l in layers:
            means[l].append(torch.stack(rows[l]))
        preds.append(torch.stack(pred))
    tensors = {f"L{l}": torch.stack(means[l]).clamp(-FP16_MAX, FP16_MAX).half().contiguous() for l in layers}
    tensors["pred"] = torch.stack(preds).float().contiguous()
    stack = STACK.describe() if inp.use_stack else []
    meta = {"n_layers": len(layers), "dataset": "prompts", "kind": "pictures", "use_stack": inp.use_stack, "probe": False,
            "picture": True, "n": len(prompts), "stack_n": len(stack), "recorded": recorded}
    side = {**meta, "model": SESSION.source, "stack": stack, "texts": prompts, "names": _names(),
            "widths": [tensors[f"L{l}"].shape[-1] for l in layers], "seed": inp.seed, "timesteps": list(run.timesteps)}
    aid = db.add_artifact(inp.name, "snapshot", SESSION.source, meta, "")
    path = db.artifact_dir("snapshot") / f"{aid}.safetensors"
    save_file(tensors, str(path))
    path.with_suffix(".json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    return {"text": f"snapshot #{aid} '{inp.name}': {len(prompts)} pictures, {len(layers)} layers, steps {recorded}, "
                    f"{path.stat().st_size / 1e6:.1f} MB, model {SESSION.source}, stack "
                    f"{'on (%d)' % len(stack) if inp.use_stack else 'off'}.",
            "data": {"meta": meta}, "artifacts": [aid]}


def _need_pictures(A: dict, B: dict):
    if not (A.get("picture") and B.get("picture")):
        raise ValueError("one snapshot is of an image model and one of a language model: they cannot be compared")
    if A["texts"] != B["texts"]:
        raise ValueError("the snapshots are not on the same prompts")


def _at(snap: dict, text: str, name: str) -> list[int]:
    """Which recorded steps: blank = all of them."""
    if not text.strip():
        return list(range(len(snap["recorded"])))
    step = int(text)
    if step not in snap["recorded"]:
        raise ValueError(f"{name}: snapshot #{snap['id']} recorded the steps {snap['recorded']}, not {step}")
    return [snap["recorded"].index(step)]


def compare_snapshots(inp, A: dict, B: dict):
    from .compare import _gram_stack, _short
    _need_pictures(A, B)
    if len(A["texts"]) < 3:
        raise ValueError("CKA needs at least 3 prompts: take the snapshots with more")
    at_a, at_b = _at(A, inp.step_a, "step_a"), _at(B, inp.step_b, "step_b")

    def grams(S, at):                   # one row per prompt; the chosen steps side by side
        return torch.cat([_gram_stack(S[f"L{l}"][:, at].float().flatten(1)[:, None], inp.standardize)
                          for l in range(S["n_layers"])])
    cka = grams(A, at_a) @ grams(B, at_b).T
    la, lb = [f"A {n}" for n in A["names"]], [f"B {n}" for n in B["names"]]

    def label(S, step):
        return (f"{_short(S['model'])}{' +stack' if S['use_stack'] else ''}{f' step {step}' if step.strip() else ''} "
                f"(#{S['id']})")
    na, nb = label(A, inp.step_a), label(B, inp.step_b)
    best_v, best_b = cka.max(1)
    series = {"max over B layers": best_v.tolist()}
    diag = cka.diagonal() if A["names"] == B["names"] else None
    if diag is not None:
        series["same layer (diagonal)"] = diag.tolist()
    plots = [P.heatmap(cka.tolist(), x=lb, y=la, zmin=0, zmax=1, title=f"Linear CKA: A={na}  vs  B={nb}",
                       xlabel="layers of B", ylabel="layers of A", height=max(420, 18 * len(la) + 120)),
             P.lines(series, x=A["names"], title="CKA per A layer", xlabel="A layer", ylabel="CKA")]
    text = [f"{na} vs {nb}; {len(A['texts'])} prompts."]
    if diag is not None:
        text.append(f"Same-layer CKA: min {float(diag.min()):.3f}, max {float(diag.max()):.3f}, mean {float(diag.mean()):.3f}.")
    data = {"cka": cka.tolist(), "argmax_b": best_b.tolist()}
    old, new = A["pred"][:, at_a].float(), B["pred"][:, at_b].float()
    if old.shape == new.shape:
        moved = ((new - old) ** 2).flatten(1).sum(1) / (old ** 2).flatten(1).sum(1).clamp(min=1e-12)
        total = float(((new - old) ** 2).sum() / (old ** 2).sum().clamp(min=1e-12))
        plots.append(P.bars([f"{i + 1}. {t[:30]}" for i, t in enumerate(A["texts"])], moved.tolist(),
                            "change of the prediction per prompt (B against A)"))
        text.append(f"Change of the prediction: {total:.4g}.")
        data["change"] = total
    if A["seed"] != B["seed"]:
        text.append("The snapshots used different seeds: the pictures differ for that reason too.")
    cols = ["A layer", "best B layer", "CKA at best"] + (["CKA same layer"] if diag is not None else [])
    rows = [[A["names"][a], B["names"][int(best_b[a])], round(float(best_v[a]), 4)] +
            ([round(float(diag[a]), 4)] if diag is not None else []) for a in range(len(la))]
    return {"text": "\n".join(text), "plots": plots, "table": P.table(cols, rows), "data": data}


def direction_transfer(inp, A: dict, B: dict):
    from .compare import _short
    _need_pictures(A, B)
    if len(A["recorded"]) != len(B["recorded"]):
        raise ValueError("the snapshots recorded different numbers of steps: take them with the same record")
    meta = db.get_artifact(inp.vector)["meta"]
    la = unset(inp, "layer_a", -1)
    la = meta.get("layer", A["n_layers"] // 2) if la < 0 else la
    lb = unset(inp, "layer_b", -1)
    lb = la if lb < 0 else lb
    for S, l, tag in ((A, la, "a"), (B, lb, "b")):
        if not 0 <= l < S["n_layers"]:
            raise ValueError(f"layer_{tag} {l} out of range 0..{S['n_layers'] - 1}")
    v = load_vector(inp.vector).float()
    if v.numel() != A["widths"][la]:
        raise ValueError(f"vector has {v.numel()} dims but layer {la} of snapshot A has {A['widths'][la]}")
    X, Y = A[f"L{la}"].double().flatten(0, 1), B[f"L{lb}"].double().flatten(0, 1)       # rows: prompt x step
    n, k = len(A["texts"]), len(A["recorded"])
    if n < 3 or n * k < 8:
        raise ValueError(f"only {n} prompts x {k} steps: need at least 3 prompts and 8 rows")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    held = max(1, int(0.2 * n))
    rows = lambda ps: torch.cat([torch.arange(k) + int(p) * k for p in ps])            # noqa: E731
    te, tr = rows(perm[:held]), rows(perm[held:])                                      # whole prompts are held out
    mx, my = X[tr].mean(0), Y[tr].mean(0)
    Xc, Yc = X[tr] - mx, Y[tr] - my
    G = Xc @ Xc.T
    lam = max(inp.lam * float(G.diagonal().mean()), 1e-9)
    M = Xc.T @ torch.linalg.solve(G + lam * torch.eye(len(tr), dtype=G.dtype), Yc)

    def r2(idx):
        pred = (X[idx] - mx) @ M + my
        return float(1 - ((Y[idx] - pred) ** 2).sum() / ((Y[idx] - Y[idx].mean(0)) ** 2).sum().clamp(min=1e-12))
    r2_te, r2_tr = r2(te), r2(tr)
    mapped = (v.double() @ M).float()
    name = inp.name or f"{db.get_artifact(inp.vector)['name']}_to_{_short(B['model'])}"
    aid = save_vector(name, mapped, {"layer": lb, "site": SITE, "mapped_from": inp.vector, "snapshot_a": inp.snapshot_a,
                                     "snapshot_b": inp.snapshot_b, "layer_a": la, "layer_b": lb, "target_model": B["model"],
                                     "source_model": A["model"], "r2_heldout": r2_te})
    return {"text": f"Ridge map A({A['names'][la]}, d={A['widths'][la]}) -> B({B['names'][lb]}, d={B['widths'][lb]}) on "
                    f"{len(tr)} train / {len(te)} held-out rows (prompt x step).\nR2 held-out = {r2_te:.4f}, train = {r2_tr:.4f}."
                    f"\nMapped vector saved as vector #{aid} '{name}' (layer {lb} {SITE}, norm {float(mapped.norm()):.4g}, "
                    f"source norm {float(v.norm()):.4g}).",
            "data": {"r2_heldout": r2_te, "r2_train": r2_tr, "vector_id": aid}, "artifacts": [aid]}
