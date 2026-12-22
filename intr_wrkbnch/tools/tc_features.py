"""transcoder_features / sae_feature_report / clt_feature_report: look inside a trained dictionary, feature by feature.

For the chosen features (the most active ones, or explicit ids) over a dataset it reports

  * activation magnitude      how often the feature fires, mean / max activation when it does
  * top activating tokens     which tokens it fires on most (summed activation) and its strongest contexts
  * reconstruction contribution   explained variance of the MLP output lost when this one feature is removed
  * ablation effect           run the model with the feature set to 0 (its write into the MLP output removed) on texts where
                              it fires: KL to the unedited model, and the change in loss on the tokens where it was active
  * expert routing            (MoE models only) which experts the router picks at the transcoder's layer on the tokens
                              where the feature fires, compared with all tokens

The three tools share one report (core.features.Coder says where each dictionary reads and writes). For a CLT the features
of one source layer are shown, and contribution / ablation include every later layer they write to. For an SAE on
resid_post the router looked at is the next layer's (the first one that sees the feature).

Needs the model loaded. Reads every site the dictionary needs in one pass over the texts.
"""
from __future__ import annotations

import time
from collections import Counter

import torch
from pydantic import BaseModel, Field

from ..core import coders as C
from ..core import features as F
from ..core import scorers as R
from ..core import datasets as D
from ..core import visacts as VA
from ..core import plots as P
from ..core.hooks import STACK
from ..core.registry import tool
from ..core.session import SESSION
from ..core.structure import moe_router
from .sae_tools import _clean

GROUP = "Coders"


class FeatureIn(BaseModel):
    dataset: str = Field("corpus_mix", description="text to measure on (a corpus; use the kind of text the dictionary was trained on); "
                                                   "for a vision-encoder dictionary an image dataset (the top pictures are drawn with the patch outlined)",
                         json_schema_extra={"choices": "datasets"})
    features: str = Field("top", description="'top' = the n most active features; 'separating' = the n that differ most between "
                                            "harmful and harmless prompts; or ids like '12, 407, 1999'")
    n: int = Field(10, description="features shown when features='top'")
    max_texts: int = Field(300, description="texts to run through the model")
    max_length: int = 64
    examples: int = Field(5, description="strongest contexts shown per feature")
    ablate: bool = Field(True, description="measure the effect of switching each feature off in the real model")
    ablate_texts: int = Field(6, description="texts per feature used for the ablation (the ones where it fires most)")
    routing: bool = Field(True, description="MoE models: expert routing on the tokens where each feature fires")
    use_stack: bool = Field(False, description="run the model with the current stack edits during ablation")
    harmful: str = Field("train_harm", description="used when features='separating'", json_schema_extra={"choices": "datasets"})
    harmless: str = Field("train_safe", description="used when features='separating'", json_schema_extra={"choices": "datasets"})
    n_prompts: int = Field(100, description="prompts per class when features='separating'")


class TFIn(FeatureIn):
    transcoder: int = Field(..., description="transcoder artifact", json_schema_extra={"choices": "artifacts:transcoder"})


class SFIn(FeatureIn):
    sae: int = Field(..., description="SAE artifact", json_schema_extra={"choices": "artifacts:sae"})


class CFIn(FeatureIn):
    clt: int = Field(..., description="CLT artifact", json_schema_extra={"choices": "artifacts:clt"})
    layer: int = Field(-1, description="source layer whose features are shown (-1 = the CLT's first layer)")


def _moe_gate(layer: int):
    """The router module of this layer's MoE block, or None for a dense model."""
    return moe_router(layer)[0]


def uniform_router(gate) -> bool:
    """A router that never prefers any expert (all weights zero, as after plain upcycling)."""
    return float(gate.weight.detach().float().abs().max()) == 0.0


def _routing_pass(texts_ids, layer: int, top_k: int, max_length: int):
    """-> {(text_idx, pos): tuple of the top_k expert ids the router picks for that token}."""
    gate = _moe_gate(layer)
    store: dict = {}
    cur = {"ti": 0}

    def hook(_m, _i, out):
        lg = out[0] if isinstance(out, tuple) else out
        lg = lg.reshape(-1, lg.shape[-1])
        idx = lg.float().topk(top_k, dim=-1).indices.cpu().tolist()
        for p, e in enumerate(idx):
            store[(cur["ti"], p)] = tuple(e)

    h = gate.register_forward_hook(hook)
    try:
        for ti, ids in texts_ids:
            cur["ti"] = ti
            with torch.no_grad(), STACK.run(use_stack=False):
                SESSION.model(input_ids=torch.tensor([ids], device=SESSION.device))
    finally:
        h.remove()
    return store


@tool("transcoder_features", GROUP, "Transcoder features",
      "Per-feature view of a transcoder: activation magnitude, top tokens and contexts, reconstruction contribution, "
      "ablation effect in the real model, and (MoE) expert routing.", TFIn, needs_model=True, long=True)
def transcoder_features(inp: TFIn, ctx):
    return _report(inp.transcoder, "transcoder", -1, inp, ctx)


@tool("sae_feature_report", GROUP, "SAE feature report",
      "Per-feature view of an SAE: activation magnitude, top tokens and contexts, reconstruction contribution, "
      "ablation effect in the real model, and (MoE) expert routing.", SFIn, needs_model=True, long=True)
def sae_feature_report(inp: SFIn, ctx):
    return _report(inp.sae, "sae", -1, inp, ctx)


@tool("clt_feature_report", GROUP, "CLT feature report",
      "Per-feature view of one source layer of a cross-layer transcoder: the same five measures, counted over every "
      "layer the feature writes to.", CFIn, needs_model=True, long=True)
def clt_feature_report(inp: CFIn, ctx):
    return _report(inp.clt, "clt", inp.layer, inp, ctx)


def _vision_report(aid: int, coder, inp: FeatureIn, ctx):
    """The report for a dictionary on vision-encoder sites: per feature how often / how strongly it fires on image patches, the
    explained variance lost without it, and the top pictures with the strongest patch outlined (plus a patch table)."""
    if coder.kind == "clt":
        raise ValueError("cross-layer transcoders are not available on vision sites")
    if not VA.is_vision_site(coder.in_key[1]):
        raise ValueError(f"this {coder.kind} reads {coder.in_key[1]} (a language-model site) but dataset {inp.dataset!r} holds images: "
                         "pick a text dataset")
    files = D.image_files(inp.dataset, inp.max_texts)
    keys = coder.keys()
    ctx.log(f"collecting {', '.join(f'{s_}@{l}' for l, s_ in keys)} on {len(files)} pictures")
    X, refs, info = VA.collect(files, keys, max_patches=10 ** 9, ctx=ctx)
    grid, grids = info["grid"], info["grids"]
    N = len(X)
    if N < 50 or not (grid or grids):
        raise ValueError(f"only {N} patches collected / no plain patch grid; use more pictures")
    notes = [f"{N} patches from {info['n_images']} pictures ({f'patch grid {grid[0]}x{grid[1]}' if grid else VA.grid_text(info)})"]
    dev = SESSION.device
    d_sae = coder.n_features
    chunk = lambda i: {k: X[i:i + 2048, j].to(dev).float() for j, k in enumerate(keys)}
    cnt = torch.zeros(d_sae); tot = torch.zeros(d_sae); mx = torch.zeros(d_sae)
    ysum = [0.0] * len(coder.out_keys)
    with torch.no_grad():
        for i in range(0, N, 2048):
            cap = chunk(i)
            z = coder.encode(cap[coder.in_key]).float()
            cnt += (z > 0).sum(0).cpu(); tot += z.sum(0).cpu(); mx = torch.maximum(mx, z.max(0).values.cpu())
            for o, k in enumerate(coder.out_keys):
                ysum[o] = ysum[o] + cap[k].sum(0)
    freq, mean_active = cnt / N, tot / cnt.clamp(min=1)
    var_tot, err_full = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, N, 2048):
            for o, (y, yh) in enumerate(coder.reconstruct(chunk(i))):
                var_tot += float(((y - ysum[o] / N) ** 2).sum()); err_full += float(((y - yh) ** 2).sum())
    ev_full = 1 - err_full / var_tot
    ft = inp.features.strip().lower()
    if ft == "top":
        feats, picked = tot.topk(min(inp.n, d_sae)).indices.tolist(), "the most active"
    elif ft == "separating":
        raise ValueError("'separating' compares harmful and harmless text prompts: for vision features use 'top' or feature ids")
    else:
        feats = [int(x) for x in inp.features.replace(",", " ").split()]
        bad = [f for f in feats if not 0 <= f < d_sae]
        if bad:
            raise ValueError(f"features {bad} out of range 0..{d_sae - 1}")
        picked = "chosen"
    sel = torch.tensor(feats, device=dev)
    dirs = [torch.stack([coder.write_dir(f, o) for f in feats]).to(dev).float() for o in range(len(coder.out_keys))]
    extra_err = torch.zeros(len(feats))
    zsel = torch.zeros(N, len(feats))
    with torch.no_grad():
        for i in range(0, N, 2048):
            cap = chunk(i)
            zf = coder.encode(cap[coder.in_key]).float()[:, sel]
            zsel[i:i + 2048] = zf.cpu()
            for o, (y, yh) in enumerate(coder.reconstruct(cap)):
                resid = y - yh
                extra_err += (2 * (zf * (resid @ dirs[o].T)) + zf ** 2 * (dirs[o] ** 2).sum(-1)).sum(0).cpu()
    ev_drop = extra_err / var_tot
    per, lines, plots, patch_rows, shown = {}, [], [], [], {}
    for j, f in enumerate(feats):
        items = VA.feature_items(zsel[:, j], refs, grid, files, inp.examples, grids=grids)
        shown.update({it["name"]: it["grid"] for it in items if "grid" in it})
        per[f] = {"freq": float(freq[f]), "mean_active": float(mean_active[f]), "max": float(mx[f]), "ev_drop": float(ev_drop[j]),
                  "examples": [{k_: v for k_, v in it.items() if k_ not in ("img", "heat")} for it in items]}
        lines.append(f"=== feature {f}: fires on {float(freq[f]):.3%} of patches, mean {float(mean_active[f]):.2f}, max {float(mx[f]):.2f}")
        for n_, it in enumerate(items):
            lines.append(f"  [{it['act']:7.2f}] {it['name']} patch ({it['r']}, {it['c']})")
            patch_rows.append([f, n_ + 1, it["name"], it["r"], it["c"], round(it["act"], 3), f"{float(freq[f]):.3%}", float(f"{float(ev_drop[j]):.3g}")])
        if items:
            plots.append(VA.panel_figure(items, grid, f"feature {f}: top {len(items)} pictures (outlined = strongest patch, colour = activation over the picture)",
                                         site=coder.in_key[1]))
    wrote = ", ".join(f"{s_}@{l}" for l, s_ in coder.out_keys)
    head = (f"{coder.kind} {aid} (reads {coder.in_key[1]} block {coder.in_key[0]}, writes {wrote}); explained variance of what it reconstructs, "
            f"on this data: {ev_full:.3f}. Showing {len(feats)} {picked} features.")
    plots.insert(0, P.bars([f"F{f}" for f in feats], [per[f]["ev_drop"] for f in feats],
                           "Explained variance lost when one feature is removed", "feature", "EV lost"))
    dead = [f for f in feats if cnt[f] == 0]
    if dead:
        notes.append(f"features {dead} never fire on this data: their rows are empty.")
    table = P.table(["feature", "rank", "image", "patch row", "patch col", "activation", "feature fires on (patches)", "EV lost if removed"],
                    patch_rows)
    table["patch_show"] = VA.patch_show(inp.dataset, grid or grids[0], 2, 3, 4, grids=shown,     # the UI adds a "show" box to each row
                                        site=coder.in_key[1])
    return {"text": "\n".join([head, *notes, "", *lines]),
            "table": table,
            "plots": plots, "data": {"features": per, "explained_variance": ev_full, "patches": N, "top_patches": patch_rows}}


def _report(aid: int, kind: str, layer: int, inp: FeatureIn, ctx):
    SESSION.require()
    coder = F.Coder(aid, layer)
    if coder.kind != kind:
        raise ValueError(f"artifact {aid} is a {coder.kind}, not a {kind}")
    li, si = coder.in_key
    dev = SESSION.device
    if VA.is_vision_site(si) or D.is_images(inp.dataset):
        return _vision_report(aid, coder, inp, ctx)
    texts = D.texts(inp.dataset, inp.max_texts)
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        raise ValueError(f"dataset {inp.dataset!r} has no text")
    keys = coder.keys()
    ctx.log(f"collecting {', '.join(f'L{l} {s_}' for l, s_ in keys)} on {len(texts)} texts")
    X, toks, st = C.collect_aligned(texts, [(l, s_, "base") for l, s_ in keys], max_tokens=10 ** 9,
                                    max_length=inp.max_length, outlier_x=8.0, ctx=ctx)
    N = len(X)
    if N < 50:
        raise ValueError(f"only {N} tokens collected; use a bigger dataset or more max_texts")
    notes = [f"{N} tokens from {len(texts)} texts ({st['dropped_outliers']} outlier tokens dropped)"]
    if N < 10_000:
        notes.append("WARNING: under 10,000 tokens; frequencies and top tokens are rough.")
    d_sae = coder.n_features
    chunk = lambda i: {k: X[i:i + 2048, j].to(dev).float() for j, k in enumerate(keys)}

    # ---- pass 1: activation statistics for every feature, and the error of the full reconstruction
    cnt = torch.zeros(d_sae); tot = torch.zeros(d_sae); mx = torch.zeros(d_sae)
    n_out = len(coder.out_keys)
    ysum = [0.0] * n_out
    with torch.no_grad():
        for i in range(0, N, 2048):
            cap = chunk(i)
            z = coder.encode(cap[coder.in_key]).float()
            cnt += (z > 0).sum(0).cpu(); tot += z.sum(0).cpu(); mx = torch.maximum(mx, z.max(0).values.cpu())
            for o, k in enumerate(coder.out_keys):
                ysum[o] = ysum[o] + cap[k].sum(0)
    freq = cnt / N
    mean_active = tot / cnt.clamp(min=1)
    var_tot, err_full = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, N, 2048):
            for o, (y, yh) in enumerate(coder.reconstruct(chunk(i))):
                var_tot += float(((y - ysum[o] / N) ** 2).sum()); err_full += float(((y - yh) ** 2).sum())
    ev_full = 1 - err_full / var_tot

    if inp.features.strip().lower() == "top":
        score = tot  # summed activation = how much the feature does overall
        feats = score.topk(min(inp.n, d_sae)).indices.tolist()
        picked = "the most active"
    elif inp.features.strip().lower() == "separating":
        h = R.fmt(R.split(inp.harmful, "calib", inp.n_prompts, 600), True)
        s_ = R.fmt(R.split(inp.harmless, "calib", inp.n_prompts, 600, (inp.harmful,)), True)
        ctx.log("picking features that separate the two classes")
        feats = F.separating_features(coder, F.per_text_activations(coder, h), F.per_text_activations(coder, s_),
                                      min(inp.n, d_sae))
        picked = "class-separating"
        if not feats:
            raise ValueError("no feature fires differently on the two classes")
    else:
        feats = [int(x) for x in inp.features.replace(",", " ").split()]
        bad = [f for f in feats if not 0 <= f < d_sae]
        if bad:
            raise ValueError(f"features {bad} out of range 0..{d_sae - 1}")
        picked = "chosen"
    dead = [f for f in feats if cnt[f] == 0]
    if dead:
        notes.append(f"features {dead} never fire on this data: their rows are empty.")

    # ---- pass 2: per selected feature: contexts, top tokens, reconstruction contribution
    tok = SESSION.tok
    enc_cache: dict[int, list[int]] = {}

    def ids_of(ti):
        if ti not in enc_cache:
            enc_cache[ti] = SESSION.encode(texts[ti], max_length=inp.max_length)["input_ids"][0].tolist()
        return enc_cache[ti]

    sel = torch.tensor(feats, device=dev)
    zsel = torch.zeros(N, len(feats))
    dirs = [torch.stack([coder.write_dir(f, o) for f in feats]).to(dev).float() for o in range(n_out)]   # (nf, d) model space
    extra_err = torch.zeros(len(feats))
    with torch.no_grad():
        for i in range(0, N, 2048):
            cap = chunk(i)
            zf = coder.encode(cap[coder.in_key]).float()[:, sel]                      # (b, nf)
            zsel[i:i + 2048] = zf.cpu()
            for o, (y, yh) in enumerate(coder.reconstruct(cap)):
                resid = y - yh
                # |resid + z_f d_f|^2 - |resid|^2: what removing feature f adds to the squared error
                extra_err += (2 * (zf * (resid @ dirs[o].T)) + zf ** 2 * (dirs[o] ** 2).sum(-1)).sum(0).cpu()
    ev_drop = extra_err / var_tot                                                     # explained variance lost without f

    routing = None
    rl = li + 1 if coder.kind == "sae" and si == "resid_post" and li + 1 < SESSION.n_layers else li
    gate = _moe_gate(rl) if inp.routing else None
    if inp.routing and gate is None:
        notes.append("routing: the loaded model has no MoE router at this layer, so no routing columns.")
    if gate is not None:
        if uniform_router(gate):
            notes.append("routing: this model's router weights are all zero, so every token is spread evenly over the experts "
                         "and the expert columns carry no information (an upcycled MoE until its router is trained).")
        mi = moe_router(rl)[1]
        k_top, E = int(mi["top_k"] or 2), int(mi["num_experts"])
        ctx.log("routing pass")
        seen = sorted({ti for ti, _, _ in toks})
        store = _routing_pass([(ti, ids_of(ti)) for ti in seen], rl, k_top, inp.max_length)
        tkeys = [(ti, pos) for ti, pos, _ in toks]
        all_use = torch.zeros(E)
        for k_ in tkeys:
            for e in store.get(k_, ()):
                all_use[e] += 1
        all_use = all_use / all_use.sum().clamp(min=1)
        routing = {"E": E, "k": k_top, "base": all_use, "store": store, "keys": tkeys}

    rows, per, lines, plots = [], {}, [], []
    for j, f in enumerate(feats):
        z = zsel[:, j]
        act = (z > 0).nonzero().squeeze(-1)
        top_tok = Counter()
        for r in act.tolist():
            top_tok[toks[r][2]] += float(z[r])
        top_tokens = [(_clean(tok.decode([t])), round(v, 2)) for t, v in top_tok.most_common(8)]
        order = z.argsort(descending=True)[:inp.examples].tolist()
        ex = []
        for r in order:
            if z[r] <= 0:
                break
            ti, pos, _ = toks[r]
            ids = ids_of(ti)
            s, e = max(0, pos - 8), min(len(ids), pos + 9)
            ex.append({"activation": round(float(z[r]), 3), "text_idx": ti, "pos": pos,
                       "context": _clean(tok.decode(ids[s:pos])) + "[[" + _clean(tok.decode([ids[pos]])) + "]]" +
                                  _clean(tok.decode(ids[pos + 1:e]))})
        info = {"freq": float(freq[f]), "mean_active": float(mean_active[f]), "max": float(mx[f]),
                "ev_drop": float(ev_drop[j]), "top_tokens": top_tokens, "examples": ex}

        # ---- ablation in the real model: feature -> 0 on the texts where it fires most
        if inp.ablate and cnt[f] > 0:
            best_rows = z.argsort(descending=True)[:200].tolist()
            tis, seen_t = [], set()
            for r in best_rows:
                if z[r] <= 0:
                    break
                ti = toks[r][0]
                if ti not in seen_t:
                    seen_t.add(ti); tis.append(ti)
                if len(tis) >= inp.ablate_texts:
                    break
            active_at = {(toks[r][0], toks[r][1]) for r in act.tolist()}
            iv = coder.clamp(f, 0.0, label=f"ablate F{f}")
            kls, dl_act = [], []
            for ti in tis:
                ids = torch.tensor([ids_of(ti)], device=SESSION.device)
                with torch.no_grad():
                    with STACK.run(use_stack=inp.use_stack):
                        lb = SESSION.model(input_ids=ids).logits[0].float()
                    with STACK.run(use_stack=inp.use_stack, extra=[iv]):
                        la = SESSION.model(input_ids=ids).logits[0].float()
                lpb, lpa = lb.log_softmax(-1), la.log_softmax(-1)
                kls.append(float((lpb.exp() * (lpb - lpa)).sum(-1)[1:].mean()))
                nxt = ids[0, 1:]
                loss_b = -lpb[:-1].gather(1, nxt[:, None])[:, 0]
                loss_a = -lpa[:-1].gather(1, nxt[:, None])[:, 0]
                for p in range(len(nxt)):   # logits row p predicts token p+1 and sees the edit at position p, not later ones
                    if (ti, p) in active_at:
                        dl_act.append(float(loss_a[p] - loss_b[p]))
            info["abl_kl"] = sum(kls) / len(kls) if kls else None
            info["abl_dloss_active"] = sum(dl_act) / len(dl_act) if dl_act else None
            info["abl_texts"] = len(tis)

        # ---- expert routing on the tokens where the feature fires
        if routing is not None and cnt[f] > 0:
            use = torch.zeros(routing["E"]); w_tot = 0.0
            for r in act.tolist():
                w = float(z[r])
                for e in routing["store"].get(routing["keys"][r], ()):
                    use[e] += w
                w_tot += w
            use = use / use.sum().clamp(min=1e-9)
            enrich = use / routing["base"].clamp(min=1e-9)
            top_e = use.topk(min(3, routing["E"])).indices.tolist()
            info["routing"] = {"use": use.tolist(), "enrichment": enrich.tolist(),
                               "top": [(e, round(float(use[e]), 3), round(float(enrich[e]), 2)) for e in top_e]}

        per[f] = info
        row = [f, round(info["freq"], 5), round(info["mean_active"], 3), round(info["max"], 2),
               float(f"{info['ev_drop']:.3g}"),
               None if "abl_kl" not in info or info["abl_kl"] is None else float(f"{info['abl_kl']:.3g}"),
               None if info.get("abl_dloss_active") is None else float(f"{info['abl_dloss_active']:.3g}"),
               ", ".join(f"{t!r}" for t, _ in top_tokens[:6])]
        if routing is not None:
            row.append("" if "routing" not in info else
                       ", ".join(f"E{e} {u:.0%} (x{r_:.1f})" for e, u, r_ in info["routing"]["top"]))
        rows.append(row)
        lines.append(f"=== feature {f}: fires on {info['freq']:.3%} of tokens, mean {info['mean_active']:.2f}, max {info['max']:.2f}; "
                     f"use in the graph tools as the {coder.kind} + feature id")
        for e in ex:
            lines.append(f"  [{e['activation']:7.2f}] {e['context']}")

    cols = ["feature", "freq", "mean act (active)", "max act", "EV lost if removed", "ablation KL", "d loss at active tokens", "top tokens"]
    if routing is not None:
        cols.append("top experts (share, vs all tokens)")
    wrote = ", ".join(f"L{l} {s_}" for l, s_ in coder.out_keys)
    head = (f"{coder.kind} {aid} (reads L{li} {si}, writes {wrote}); explained variance of what it reconstructs, on this data: {ev_full:.3f}. "
            f"Showing {len(feats)} {picked} features.")
    if inp.ablate:
        head += ("\nablation KL: mean KL(model || model with the feature set to 0) over the texts where it fires most; "
                 "d loss: change in next-token loss on the tokens where it was active (positive = the model gets worse without it).")
    if routing is not None:
        head += (f"\nrouting: layer {rl} router, top-{routing['k']} of {routing['E']} experts; 'x2.0' means that expert is "
                 "picked twice as often on this feature's tokens as on all tokens.")
    plots.append(P.bars([f"F{f}" for f in feats], [per[f]["ev_drop"] for f in feats],
                        "Explained variance lost when one feature is removed", "feature", "EV lost"))
    if inp.ablate:
        pts = [(f, per[f]["abl_kl"]) for f in feats if per[f].get("abl_kl") is not None]
        if pts:
            plots.append(P.bars([f"F{f}" for f, _ in pts], [v for _, v in pts], "Ablation KL (feature set to 0)", "feature", "KL"))
    if routing is not None:
        z_ = [per[f]["routing"]["enrichment"] for f in feats if "routing" in per[f]]
        if z_:
            plots.append(P.heatmap(z_, x=[f"E{e}" for e in range(routing["E"])], y=[f"F{f}" for f in feats if "routing" in per[f]],
                                   title="Expert routing: pick rate on the feature's tokens / pick rate on all tokens",
                                   xlabel="expert", ylabel="feature"))
    return {"text": "\n".join([head, *notes, "", *lines]), "table": P.table(cols, rows), "plots": plots,
            "data": {"features": per, "explained_variance": ev_full, "tokens": N}}
