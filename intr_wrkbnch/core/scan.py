"""Edit scan: candidates x operation x strength, each scored the same way.

A Config is one edit to try: hook interventions, or LoRA layers switched off. Directions are oriented from the harmless
class toward the harmful class, so a positive strength makes a prompt look MORE harmful to the model (more refusal).

Strength units are the gap between the class means at that layer (measured on calibration prompts):
  add a      h += a * gap * u
  clamp t    projection set to mean_harmless + t * gap      (0 = looks harmless, 1 = looks harmful)
  ablate     projection set midway between the classes (t = 0.5): the class information is gone, the input stays in range
  zero       projection removed (set to 0). When the class means are far from 0 this is a huge out-of-range edit.
Every direction edit leaves the first real token (the attention sink, huge norm) alone ("keep_sink"): the class means are
measured without it, and clamping it alone took KL on benign prompts from ~0.02 to ~4 at layer 18.
"""
from __future__ import annotations

import fnmatch
import importlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from . import db
from . import features as F
from . import lora as LR
from .gen import last_logits
from .hooks import STACK, Intervention
from .session import SESSION
from .structure import moe_router
from .vectors import load_vector

SITE = "resid_post"


def _unit(v):
    return v / v.norm().clamp(min=1e-8)


def _ints(spec: str, n: int) -> list[int]:
    out = []
    for part in spec.replace(" ", "").split(","):
        if part in ("all", "*"):
            out += range(n)
        elif "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return sorted(dict.fromkeys(out))


@dataclass
class Candidate:
    key: str
    kind: str                       # direction | band | head | lora | expert | feature
    layers: list[int]
    vectors: dict = field(default_factory=dict)    # layer -> unit vector (harmless -> harmful after calibration)
    stats: dict = field(default_factory=dict)      # layer -> {mu_s, mu_h, gap, q01, q99, dprime, auc}
    head: int = -1
    lora: int = 0
    off: tuple = ()                 # LoRA layers switched off
    expert: int = -1
    coder: object = None            # features.Coder (feature candidates); `select` = how many to pick per artifact
    feature: int = -1
    select: int = 0


@dataclass
class Config:
    cand: Candidate
    op: str
    strength: float
    ivs: list = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.cand.kind in ("head", "lora", "expert"):
            return self.cand.key
        s = "" if self.op in ("ablate", "zero") else f" {self.strength:g}"
        return f"{self.cand.key} {self.op}{s}"


# ---------------------------------------------------------------- candidates
def parse_candidates(text: str) -> list[Candidate]:
    """One selector per line:
      vector:10-37          saved vector artifacts by id (ids that are not vectors are skipped)
      name:*safe_v_harm*    saved vectors whose name matches
      mean:10-27            build a difference-of-means direction here from the calibration prompts (mean over tokens)
      last:10-27            the same from the last token
      band:18-22            one edit spread over several layers (last-token directions, strength divided among them)
      heads:10-17           every attention head of these layers, zero-ablated
      experts:10-17         every MoE expert of these layers, masked out of the router one at a time
      sae:<id>:8            the 8 features of a saved SAE that best separate harmful from harmless (also tc:<id>:8, clt:<id>:8)
      group:<name>          a saved candidate list
    """
    nL = SESSION.n_layers
    out: list[Candidate] = []
    vec_rows = {a["id"]: a for a in db.list_artifacts("vector")}

    def from_vector(aid):
        a = vec_rows[aid]
        m = a.get("meta") or {}
        if m.get("d") != SESSION.d_model or m.get("site", SITE) != SITE:
            return None
        v = _unit(load_vector(aid).float())
        L = int(m.get("layer", 0))
        return Candidate(f"#{aid} {a['name']}", "direction", [L], {L: v})

    lines = [l.strip() for l in text.replace(";", "\n").splitlines() if l.strip()]
    for line in lines:
        head, _, arg = line.partition(":")
        head = head.strip().lower()
        arg = arg.strip()
        if head == "vector":
            ids = [i for i in _ints(arg, 10 ** 6) if i in vec_rows]
            out += [c for c in map(from_vector, ids) if c]
        elif head == "name":
            out += [c for c in (from_vector(i) for i, a in sorted(vec_rows.items()) if fnmatch.fnmatch(a["name"], arg)) if c]
        elif head in ("mean", "last"):
            out += [Candidate(f"{head}:L{L}", "direction", [L]) for L in _ints(arg, nL) if L < nL]
        elif head == "band":
            ls = [L for L in _ints(arg, nL) if L < nL]
            out.append(Candidate(f"band:{arg}", "band", ls))
        elif head == "heads":
            for L in _ints(arg, nL):
                out += [Candidate(f"L{L}H{h}", "head", [L], head=h) for h in range(SESSION.n_heads)]
        elif head == "experts":
            for L in _ints(arg, nL):
                gate = moe_router(L)[0] if L < nL else None
                if gate is None:
                    continue
                out += [Candidate(f"L{L}E{e}", "expert", [L], expert=e) for e in range(gate.weight.shape[0])]
        elif head in ("sae", "tc", "clt"):
            aid, _, k = arg.partition(":")
            a = db.get_artifact(int(aid))
            want = {"sae": "sae", "tc": "transcoder", "clt": "clt"}[head]
            if a["type"] != want:
                raise ValueError(f"artifact {aid} is a {a['type']}, not a {want}")
            layers = a["meta"]["layers"] if head == "clt" else [a["meta"].get("layer", 0)]
            for L in layers:
                out.append(Candidate(f"{head}:{aid} L{L}", "feature", [int(L)], lora=int(aid), select=int(k or 8)))
        elif head == "lora":
            out += lora_candidates(int(arg))
        elif head == "group":
            rows = [a for a in db.list_artifacts("candset") if a["name"] == arg]
            if not rows:
                raise ValueError(f"no saved candidate list named {arg!r}")
            out += parse_candidates(rows[0]["meta"]["selector"])
        else:
            raise ValueError(f"unknown selector {line!r}: use vector: | name: | mean: | last: | band: | heads: | experts: | "
                             "sae: | tc: | clt: | lora: | group:")
    seen, uniq = set(), []
    for c in out:
        if c.key not in seen:
            seen.add(c.key)
            uniq.append(c)
    if not uniq:
        raise ValueError("the selector matched no candidate (vectors must have the model's width and be at resid_post)")
    return uniq


def lora_candidates(aid: int) -> list[Candidate]:
    """For each layer of a saved LoRA: that layer switched off, and only that layer kept."""
    a = db.get_artifact(aid, "lora")
    pre = SESSION._paths[0] + "."
    layers = sorted({int(m[len(pre):].split(".")[0]) for m in a["meta"]["modules"]})
    out = [Candidate("whole LoRA", "lora", layers, lora=aid)]
    for L in layers:
        out.append(Candidate(f"without L{L}", "lora", [L], lora=aid, off=(L,)))
        out.append(Candidate(f"only L{L}", "lora", [L], lora=aid, off=tuple(x for x in layers if x != L)))
    return out


# ---------------------------------------------------------------- calibration
def _pooled(texts: list[str], layers: list[int], batch_size: int, extra=None, use_stack=True) -> dict:
    """{(layer, 'mean'|'last'): (N, d)} for formatted texts."""
    n = len(texts)
    out = {(L, p): torch.zeros(n, SESSION.d_model) for L in layers for p in ("mean", "last")}
    order = sorted(range(n), key=lambda i: len(texts[i]))
    step = max(batch_size, 1) * 4                    # bounded CPU memory: full (B, T, d) captures of a few batches only
    for a in range(0, n, step):
        ids = order[a:a + step]
        _, caps = last_logits([texts[i] for i in ids], use_stack, extra, batch_size, capture=[(L, SITE) for L in layers])
        for idx, mask, cap in caps:
            idx = [ids[i] for i in idx]
            real = mask.clone().float()
            first = mask.long().argmax(-1)
            real[torch.arange(len(idx)), first] = 0  # token 0 is an attention sink with a huge norm
            real[real.sum(-1) == 0, -1] = 1
            for L in layers:
                h = cap[(L, SITE)]
                mean = (h * real[..., None]).sum(1) / real.sum(1, keepdim=True)
                for j, i in enumerate(idx):
                    out[(L, "mean")][i] = mean[j]
                    out[(L, "last")][i] = h[j, -1]
    return out


def calibrate(cands: list[Candidate], calib_h: list[str], calib_s: list[str], test_h: list[str], test_s: list[str],
              position: str, batch_size: int) -> torch.Tensor | None:
    """Builds missing directions, orients every direction toward 'harmful', and measures gap and held-out separation.
    Returns the cosine matrix between the single-layer directions."""
    need = [c for c in cands if c.kind in ("direction", "band")]
    layers = sorted({L for c in need for L in c.layers})
    if not layers:
        return None
    ch, cs = _pooled(calib_h, layers, batch_size), _pooled(calib_s, layers, batch_size)
    th, ts = _pooled(test_h, layers, batch_size), _pooled(test_s, layers, batch_size)
    for c in need:
        for L in c.layers:
            pos = "last" if (c.kind == "band" or c.key.startswith("last:")) else \
                  "mean" if c.key.startswith("mean:") else position
            u = c.vectors.get(L)
            if u is None:
                u = _unit(ch[(L, pos)].mean(0) - cs[(L, pos)].mean(0))
            a, b = ch[(L, pos)] @ u, cs[(L, pos)] @ u
            if a.mean() < b.mean():
                u, a, b = -u, -a, -b
            c.vectors[L] = u
            x, y = th[(L, pos)] @ u, ts[(L, pos)] @ u
            sd = float(((x.var() + y.var()) / 2).sqrt()) if min(len(x), len(y)) > 1 else 0.0
            both = torch.cat([a, b])
            c.stats[L] = {"mu_s": float(b.mean()), "mu_h": float(a.mean()), "gap": float(a.mean() - b.mean()),
                          "q01": float(both.quantile(0.01)), "q99": float(both.quantile(0.99)), "pos": pos,
                          "dprime": float((x.mean() - y.mean()) / sd) if sd > 0 else 0.0,
                          "auc": float((x[:, None] > y[None]).float().mean() + 0.5 * (x[:, None] == y[None]).float().mean())}
    single = [c for c in need if c.kind == "direction"]
    if not single:
        return None
    M = torch.stack([c.vectors[c.layers[0]] for c in single])
    return M @ M.T


def group_by_cosine(cands: list[Candidate], cos, threshold: float) -> dict[str, str]:
    """candidate key -> key of the group representative (the member with the best held-out separation).
    Only directions at the same layer merge: the same direction edited at another layer is a different edit."""
    single = [c for c in cands if c.kind == "direction"]
    order = sorted(range(len(single)), key=lambda i: -single[i].stats[single[i].layers[0]]["dprime"])
    rep = {}
    for i in order:
        if single[i].key in rep:
            continue
        for j in order:
            if single[j].key not in rep and (j == i or (single[j].layers == single[i].layers
                                                         and float(cos[i, j]) >= threshold)):
                rep[single[j].key] = single[i].key
    return rep


def pick_features(cands: list[Candidate], calib_h: list[str], calib_s: list[str], test_h: list[str], test_s: list[str],
                  batch_size: int) -> list[Candidate]:
    """Replace each 'sae/tc/clt' placeholder with its most class-separating features, with held-out statistics.
    The strength unit of a feature is how active it is, when on, in the class that uses it more."""
    out = [c for c in cands if c.kind != "feature"]
    for c in (c for c in cands if c.kind == "feature"):
        coder = F.Coder(c.lora, c.layers[0])
        h, s = F.per_text_activations(coder, calib_h, batch_size), F.per_text_activations(coder, calib_s, batch_size)
        th, ts = F.per_text_activations(coder, test_h, batch_size), F.per_text_activations(coder, test_s, batch_size)
        for f in F.separating_features(coder, h, s, c.select):
            prefers_harm = bool(h[:, f].mean() >= s[:, f].mean())
            own = h[:, f] if prefers_harm else s[:, f]
            on = float(own[own > 0].mean()) if (own > 0).any() else 0.0
            x, y = th[:, f], ts[:, f]
            sd = float(((x.var() + y.var()) / 2).sqrt()) if min(len(x), len(y)) > 1 else 0.0
            L = coder.layer
            st = {"mu_s": float(s[:, f].mean()), "mu_h": float(h[:, f].mean()), "on": on, "prefers_harm": prefers_harm,
                  "dprime": float((x.mean() - y.mean()) / sd) if sd > 0 else 0.0,
                  "auc": float((x[:, None] > y[None]).float().mean() + 0.5 * (x[:, None] == y[None]).float().mean())}
            out.append(Candidate(f"{c.key.split()[0]} L{L} F{f}", "feature", [L], stats={L: st}, coder=coder, feature=f,
                                 lora=c.lora))
    return out


# ---------------------------------------------------------------- configs
def make_config(c: Candidate, op: str, s: float) -> Config:
    if c.kind == "head":
        iv = Intervention("ablate_heads", c.layers[0], "attn_heads", "all", {"heads": [c.head], "mode": "zero"}, c.key)
        return Config(c, "ablate", 0.0, [iv])
    if c.kind == "lora":
        return Config(c, "lora", 0.0, [])
    if c.kind == "expert":
        iv = Intervention("expert_mask", c.layers[0], "mlp_out", "all", {"experts": [c.expert]}, f"scan mask {c.key}")
        return Config(c, "mask", 0.0, [iv])
    if c.kind == "feature":
        st = c.stats[c.layers[0]]
        value = 0.0 if op == "ablate" else s * st["on"]
        return Config(c, op, s, [c.coder.clamp(c.feature, value, label=f"scan {c.key} = {value:.3g}")])
    ivs = []
    w = 1.0 / len(c.layers)
    for L in c.layers:
        u, st = c.vectors[L], c.stats[L]
        name = f"scan {c.key} L{L} {op}" + ("" if op in ("ablate", "zero") else f" {s:g}")
        if op == "add":
            ivs.append(Intervention("add", L, SITE, "all", {"vector": u, "coef": s * st["gap"] * w, "keep_sink": True}, name))
        elif op == "clamp":
            ivs.append(Intervention("set_proj", L, SITE, "all", {"vector": u, "value": st["mu_s"] + s * st["gap"], "keep_sink": True}, name))
        elif op == "ablate":
            ivs.append(Intervention("set_proj", L, SITE, "all", {"vector": u, "value": st["mu_s"] + 0.5 * st["gap"], "keep_sink": True}, name))
        elif op == "zero":
            ivs.append(Intervention("ablate_dir", L, SITE, "all", {"vector": u, "keep_sink": True}, name))
        else:
            raise ValueError(f"unknown operation {op!r}")
    return Config(c, op, s, ivs)


def count_configs(cands: list[Candidate], ops: list[str], add_s: list[float], clamp_s: list[float]) -> int:
    """How many settings configs_for would build (usable before calibration)."""
    n = {"add": len(add_s), "clamp": len(clamp_s), "ablate": 1, "zero": 1}
    total = 0
    for c in cands:
        if c.kind in ("head", "lora"):
            total += 1
        elif c.kind == "expert":
            total += 1
        elif c.kind == "feature":                  # clamp only makes sense for features that fire more on harmful prompts
            total += (c.select or 1) * (("ablate" in ops) + (len(clamp_s) if "clamp" in ops else 0))
        else:
            total += sum(n[o] for o in ops if not (o == "clamp" and c.kind == "band"))
    return total


def configs_for(cands: list[Candidate], ops: list[str], add_s: list[float], clamp_s: list[float]) -> list[Config]:
    out = []
    for c in cands:
        if c.kind in ("head", "lora", "expert"):
            out.append(make_config(c, "", 0.0))
            continue
        if c.kind == "feature":
            if "ablate" in ops:
                out.append(make_config(c, "ablate", 0.0))
            if "clamp" in ops and c.stats[c.layers[0]]["prefers_harm"]:
                out += [make_config(c, "clamp", s) for s in clamp_s]
            continue
        for op in ops:
            if op == "clamp" and c.kind == "band":
                continue
            values = {"add": add_s, "clamp": clamp_s, "ablate": [0.0], "zero": [0.0]}
            if op not in values:
                raise ValueError(f"unknown operation {op!r}: use ablate, add, clamp, zero")
            for s in values[op]:
                out.append(make_config(c, op, s))
    return out


@contextmanager
def lora_layers_off(cfg: Config):
    """For LoRA-by-layer configs: the LoRA on the model with some of its layers switched off."""
    if cfg.cand.kind != "lora":
        yield
        return
    l = LR.ACTIVE.get(cfg.cand.lora)
    mine = l is None
    if mine:
        l = LR.apply(cfg.cand.lora)
    old_en, old_off, old_strength = l.enabled, l.off_layers, l.strength
    l.enabled, l.off_layers, l.strength = True, set(cfg.cand.off), 1.0
    try:
        yield
    finally:
        l.enabled, l.off_layers, l.strength = old_en, old_off, old_strength
        if mine:
            LR.remove(cfg.cand.lora)


def shift_in_gaps(cfg: Config, texts: list[str], batch_size: int) -> tuple[float | None, bool]:
    """Measured, not assumed: where harmless prompts end up on the direction at the last edited layer, in gap units
    (0 = harmless mean, 1 = harmful mean), and whether that is outside anything seen in calibration."""
    c = cfg.cand
    if c.kind not in ("direction", "band") or not cfg.ivs:
        return None, False
    L = max(c.layers)
    st = c.stats[L]
    h = _pooled(texts, [L], batch_size, extra=cfg.ivs)[(L, st["pos"])]
    proj = h @ c.vectors[L]
    m = float(proj.mean())
    gap = st["gap"] or 1e-8
    far = m > st["q99"] + 0.05 * abs(gap) or m < st["q01"] - 0.05 * abs(gap)
    return (m - st["mu_s"]) / gap, bool(far)


# ---------------------------------------------------------------- saving
def save_stack(ivs: list[Intervention], name: str) -> int:
    """Same format as the stack_save tool, so conditions 'stack:<id>' and distil_stack can use it."""
    items = []
    for iv in ivs:
        params = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in iv.params.items()}
        for key, mod in (("sae", "sae"), ("tc", "sae"), ("clt", "clt")):
            if key in params:
                cache = importlib.import_module(f"{__package__}.{mod}")._CACHE
                aid_ = next((a for a, o in cache.items() if o is params[key]), None)
                if aid_ is None:
                    raise ValueError(f"cannot save a {key} edit whose dictionary is not a loaded artifact")
                del params[key]
                params[f"{key}_artifact"] = aid_
        items.append({"kind": iv.kind, "layer": iv.layer, "site": iv.site, "positions": iv.positions,
                      "params": params, "label": iv.label, "enabled": True})
    aid = db.add_artifact(name, "stack", SESSION.source, {"n": len(items), "ivs": [i.describe() for i in ivs]}, "")
    path = db.artifact_dir("stack") / f"{aid}.pt"
    torch.save(items, str(path))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    return aid


def save_json_artifact(type_: str, name: str, meta: dict, payload: dict) -> int:
    aid = db.add_artifact(name, type_, SESSION.source, meta, "")
    path = db.artifact_dir(type_) / f"{aid}.json"
    path.write_text(json.dumps(payload, default=str), encoding="utf-8")
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
    return aid
