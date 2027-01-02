"""Transcoders and crosscoders: data collection, model classes, training.

Aligned collection
  collect_aligned(texts, sources) runs the same texts once per condition and returns a tensor
  (N_tokens, S, d): token n of source s, for every source, at the SAME token. A source is
  (layer, site, condition) with condition from core.conditions (base | stack:<id> | lora:<id> | ...).
  Position 0 and massive-norm tokens (attention sinks, > outlier_x * median norm in ANY source)
  are dropped: on Qwen3 a handful of them otherwise dominate every reconstruction loss.

Transcoder (core.sae.Transcoder): sources [(L, mlp_in, c), (L, mlp_out, c)] -> read in, predict out.
Crosscoder: one shared sparse code read from and written to S sources:
  z      = topk( sum_s ((x_s * sc_s) - b_in_s) @ W_enc_s + b_enc )
  x_hat_s = (z @ W_dec_s + b_dec_s) / sc_s
  Each feature's decoder rows are normalised TOGETHER (sum over s of |W_dec[f, s]|^2 = 1), so the
  split of norm across sources is free to be learned: |W_dec[f, s]| says how much feature f lives in s.
  Two sources = model diffing (base vs edited): rel_norm = |d_B| / (|d_A| + |d_B|);
  ~0 = only in A, ~0.5 = shared, ~1 = only in B.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .conditions import condition, parse as parse_condition
from .hooks import STACK
from .sae import Transcoder
from .session import SESSION


# =====================================================================================
# aligned activations
# =====================================================================================
def parse_sources(text: str) -> list[tuple[int, str, str]]:
    """One source per line: '<layer> <site> [condition]', e.g. '14 resid_post base'."""
    out = []
    for line in text.strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 2:
            raise ValueError(f"source line {line!r}: need '<layer> <site> [condition]'")
        out.append((int(parts[0]), parts[1], parts[2] if len(parts) > 2 else "base"))
    return out


@torch.no_grad()
def collect_aligned(texts: list[str], sources: list[tuple[int, str, str]], max_tokens: int = 50_000,
                    max_length: int = 64, outlier_x: float = 8.0, ctx=None) -> tuple[torch.Tensor, list, dict]:
    """-> X (N, S, d) float16 on CPU, token ids list [(text_idx, pos, token_id)], stats."""
    SESSION.require()
    conds = list(dict.fromkeys(c for _, _, c in sources))
    per_cond: dict[str, list] = {c: [] for c in conds}
    toks: list = []
    n_tok = 0
    # tokenise once, then run every condition over all texts (a condition swap can be expensive, e.g. model:)
    encs = []
    for ti, t in enumerate(texts):
        enc = SESSION.encode(t, max_length=max_length)
        T = enc["input_ids"].shape[1]
        if T < 2:
            continue
        encs.append((ti, enc))
        ids = enc["input_ids"][0, 1:].tolist()
        toks += [(ti, p + 1, i) for p, i in enumerate(ids)]
        n_tok += T - 1
        if n_tok >= max_tokens:
            break
    for c in conds:
        keys = [(L, s) for L, s, cc in sources if cc == c]
        with condition(c):
            it = ctx.progress(encs, desc=f"collect {c}") if ctx else encs
            for _, enc in it:
                with STACK.run(use_stack=True, capture=keys) as cap:
                    SESSION.model(**enc)
                per_cond[c].append({k: cap[k][0][0, 1:].half() for k in keys})   # drop position 0
    cols = [torch.cat([d[(L, s)] for d in per_cond[c]], 0) for L, s, c in sources]
    X = torch.stack(cols, 1)[:max_tokens]                   # (N, S, d)
    toks = toks[:len(X)]
    norms = X.float().norm(dim=-1)                          # (N, S)
    med = norms.median(0).values
    keep = (norms <= outlier_x * med).all(1)
    X = X[keep]
    toks = [t for t, k in zip(toks, keep.tolist()) if k]
    return X, toks, {"n_tokens": int(len(X)), "dropped_outliers": int((~keep).sum()), "median_norms": med.tolist()}


def val_split(N: int, val_frac: float, ctx=None) -> int:
    """How many of N tokens to hold out (normally at least 256). Small runs go ahead with a smaller hold-out and a warning."""
    if N < 2:
        raise ValueError(f"only {N} token(s) collected: need at least 2 to train")
    n_val = min(max(256, int(N * val_frac)), max(1, N // 5))      # never take more than a fifth away from training
    if ctx and N < 10_000:
        ctx.log(f"WARNING: only {N} tokens collected ({N - n_val} to train, {n_val} held out). Training will run, but a dictionary "
                f"needs tens of thousands of tokens: expect overfitting and unreliable features / metrics. Use a larger dataset.")
    return n_val


def _scale(x: torch.Tensor) -> float:
    return float(x.shape[-1] ** 0.5 / x.float().norm(dim=-1).mean())


# =====================================================================================
# transcoder training
# =====================================================================================
def train_transcoder(x_in: torch.Tensor, y: torch.Tensor, n_feat: int, k: int, steps: int, lr: float = 1e-3,
                     batch: int = 1024, device: str = "cuda", ctx=None, val_frac: float = 0.05, skip: bool = False,
                     seed: int = 0):
    """TopK transcoder x_in -> y. Returns (Transcoder, history, metrics).
    skip=True adds a dense linear term x_in @ W_skip (init 0, trained jointly): the 'skip transcoder' (Paulo et al. 2025)."""
    d_in, d_out = x_in.shape[1], y.shape[1]
    s_in, s_out = _scale(x_in), _scale(y)
    N = len(x_in)
    g = torch.Generator().manual_seed(seed)                 # every random draw of the training comes from here
    perm = torch.randperm(N, generator=g)
    n_val = val_split(N, val_frac, ctx)
    vi, ti = perm[:n_val], perm[n_val:]
    X = (x_in.float() * s_in).to(device)
    Y = (y.float() * s_out).to(device)
    W_dec = torch.randn(n_feat, d_out, generator=g)
    W_dec /= W_dec.norm(dim=1, keepdim=True)
    W_enc = torch.randn(d_in, n_feat, generator=g) / d_in ** 0.5
    P = {"W_enc": W_enc.to(device).requires_grad_(), "b_enc": torch.zeros(n_feat, device=device, requires_grad=True),
         "W_dec": W_dec.to(device).requires_grad_(), "b_dec": Y[ti].mean(0).clone().requires_grad_(),
         "b_in": X[ti].mean(0).clone().requires_grad_()}
    if skip:
        P["W_skip"] = torch.zeros(d_in, d_out, device=device, requires_grad=True)
    opt = torch.optim.Adam(P.values(), lr=lr)
    fired = torch.zeros(n_feat, dtype=torch.bool, device=device)
    hist = {"fvu": [], "dead_frac": []}
    ti_dev = ti.to(device)

    def fwd(xb):
        pre = (xb - P["b_in"]) @ P["W_enc"] + P["b_enc"]
        v, idx = pre.topk(k, -1)
        z = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(v))
        out = z @ P["W_dec"] + P["b_dec"]
        return (out + xb @ P["W_skip"] if skip else out), z

    rng = range(steps)
    for s in (ctx.progress(rng, desc="train transcoder") if ctx else rng):
        b = ti_dev[torch.randint(len(ti_dev), (batch,), generator=g).to(device)]
        yh, z = fwd(X[b])
        loss = (yh - Y[b]).pow(2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():                               # keep decoder rows unit norm
            Wd, gd = P["W_dec"], P["W_dec"].grad
            gd -= (gd * Wd).sum(1, keepdim=True) * Wd
        opt.step()
        with torch.no_grad():
            P["W_dec"] /= P["W_dec"].norm(dim=1, keepdim=True).clamp(min=1e-8)
            fired |= (z > 0).any(0)
        if (s + 1) % max(1, steps // 20) == 0 or s == steps - 1:
            with torch.no_grad():
                yv, _ = fwd(X[vi.to(device)])
                Yv = Y[vi.to(device)]
                fvu = float((yv - Yv).pow(2).sum() / (Yv - Yv.mean(0)).pow(2).sum())
            hist["fvu"].append(fvu)
            hist["dead_frac"].append(float((~fired).float().mean()))
            if ctx:
                ctx.log(f"step {s + 1}: val FVU {fvu:.4f}  never-fired {hist['dead_frac'][-1]:.1%}")
            fired.zero_()
    cfg = {"activation": "topk", "k": k, "input_scale": s_in, "output_scale": s_out}
    tc = Transcoder(P["W_enc"].detach().cpu(), P["b_enc"].detach().cpu(), P["W_dec"].detach().cpu(),
                    P["b_dec"].detach().cpu(), cfg, P["b_in"].detach().cpu(),
                    W_skip=P["W_skip"].detach().cpu() if skip else None)
    met = {"val_fvu": hist["fvu"][-1], "val_explained_variance": 1 - hist["fvu"][-1],
           "never_fired_last_window": hist["dead_frac"][-1], "n_val": int(n_val)}
    if skip:                                                # how much does each part explain on its own?
        with torch.no_grad():
            xv, Yv = X[vi.to(device)], Y[vi.to(device)]
            den = (Yv - Yv.mean(0)).pow(2).sum()
            z = fwd(xv)[1]
            skip_only = xv @ P["W_skip"] + P["b_dec"]
            sparse_only = z @ P["W_dec"] + P["b_dec"]
            met["skip_only_explained_variance"] = float(1 - (skip_only - Yv).pow(2).sum() / den)
            met["sparse_only_explained_variance"] = float(1 - (sparse_only - Yv).pow(2).sum() / den)
    return tc, hist, met


# =====================================================================================
# crosscoder
# =====================================================================================
class Crosscoder(torch.nn.Module):
    def __init__(self, W_enc, b_in, b_enc, W_dec, b_dec, cfg: dict):
        super().__init__()
        self.W_enc = torch.nn.Parameter(W_enc.float())      # (S, d, n)
        self.b_in = torch.nn.Parameter(b_in.float())        # (S, d)
        self.b_enc = torch.nn.Parameter(b_enc.float())      # (n,)
        self.W_dec = torch.nn.Parameter(W_dec.float())      # (n, S, d)
        self.b_dec = torch.nn.Parameter(b_dec.float())      # (S, d)
        self.cfg = dict(cfg)
        self.cfg["n_sources"], self.cfg["d"], self.cfg["d_sae"] = W_enc.shape

    @property
    def scales(self) -> torch.Tensor:
        return torch.tensor(self.cfg["scales"], device=self.W_enc.device)

    def encode(self, x):                                    # x (B, S, d) model space
        xs = x.to(self.W_enc.device).float() * self.scales[:, None]
        pre = torch.einsum("bsd,sdn->bn", xs - self.b_in, self.W_enc) + self.b_enc
        v, idx = pre.topk(int(self.cfg["k"]), -1)
        return torch.zeros_like(pre).scatter_(-1, idx, torch.relu(v))

    def decode(self, z):                                    # -> (B, S, d) model space
        return (torch.einsum("bn,nsd->bsd", z, self.W_dec) + self.b_dec) / self.scales[:, None]

    def rel_norms(self) -> torch.Tensor:
        """(n, S) per-source decoder norms, each row summing to 1."""
        nrm = self.W_dec.detach().norm(dim=-1)
        return nrm / nrm.sum(1, keepdim=True).clamp(min=1e-12)

    def decoder_dir(self, f: int, s: int) -> torch.Tensor:
        return self.W_dec[f, s].detach() / self.cfg["scales"][s]

    def describe(self) -> dict:
        return {k: self.cfg.get(k) for k in ("name", "sources", "d_sae", "k")}

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
                  str(folder / "crosscoder.safetensors"))
        (folder / "cfg.json").write_text(json.dumps(self.cfg, indent=2))

    @classmethod
    def load(cls, folder, device="cpu") -> "Crosscoder":
        folder = Path(folder)
        t = load_file(str(folder / "crosscoder.safetensors"))
        cfg = json.loads((folder / "cfg.json").read_text())
        return cls(t["W_enc"], t["b_in"], t["b_enc"], t["W_dec"], t["b_dec"], cfg).to(device)


_CC_CACHE: dict[int, Crosscoder] = {}


def load_crosscoder(aid: int, device: str | None = None) -> Crosscoder:
    from . import db
    if aid not in _CC_CACHE:
        _CC_CACHE[aid] = Crosscoder.load(db.get_artifact(aid, "crosscoder")["path"])
    return _CC_CACHE[aid].to(device or SESSION.device).eval().requires_grad_(False)


def train_crosscoder(X: torch.Tensor, n_feat: int, k: int, steps: int, lr: float = 1e-3, batch: int = 1024,
                     device: str = "cuda", ctx=None, val_frac: float = 0.05, shared_bias: bool = False, seed: int = 0):
    """X (N, S, d). Returns (Crosscoder, history, metrics).

    shared_bias=True freezes b_in / b_dec at ONE model-space mean (source 0's) for every source. Otherwise the per-source
    biases absorb any constant shift between sources (e.g. a steering-vector 'add'), leaving no B-only features;
    with a shared bias the shift has to be carried by features."""
    N, S, d = X.shape
    scales = [_scale(X[:, s]) for s in range(S)]
    Xs = (X.float() * torch.tensor(scales)[None, :, None]).to(device)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    n_val = val_split(N, val_frac, ctx)
    vi, ti = perm[:n_val].to(device), perm[n_val:].to(device)
    W_dec = torch.randn(n_feat, S, d, generator=g)
    W_dec /= W_dec.flatten(1).norm(dim=1)[:, None, None]
    W_enc = W_dec.permute(1, 2, 0).clone() * 0.1 * (d ** 0.5)  # tied-ish init helps TopK start
    P = {"W_enc": W_enc.to(device).requires_grad_(), "b_in": Xs[ti].mean(0).clone().requires_grad_(),
         "b_enc": torch.zeros(n_feat, device=device, requires_grad=True), "W_dec": W_dec.to(device).requires_grad_(),
         "b_dec": Xs[ti].mean(0).clone().requires_grad_()}
    if shared_bias:
        b0 = (Xs[ti][:, 0].mean(0) / scales[0])
        b = (b0[None] * torch.tensor(scales, device=device)[:, None]).clone()
        P["b_in"], P["b_dec"] = b.clone(), b.clone()
    opt = torch.optim.Adam([v for v in P.values() if v.requires_grad], lr=lr)
    fired = torch.zeros(n_feat, dtype=torch.bool, device=device)
    hist = {"fvu_mean": [], "dead_frac": []}

    def fwd(xb):
        pre = torch.einsum("bsd,sdn->bn", xb - P["b_in"], P["W_enc"]) + P["b_enc"]
        v, idx = pre.topk(k, -1)
        z = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(v))
        return torch.einsum("bn,nsd->bsd", z, P["W_dec"]) + P["b_dec"], z

    def fvus(xb):
        xh, _ = fwd(xb)
        return ((xh - xb).pow(2).sum((0, 2)) / (xb - xb.mean(0)).pow(2).sum((0, 2))).tolist()

    rng = range(steps)
    for s in (ctx.progress(rng, desc="train crosscoder") if ctx else rng):
        b = ti[torch.randint(len(ti), (batch,), generator=g).to(device)]
        xb = Xs[b]
        xh, z = fwd(xb)
        loss = (xh - xb).pow(2).sum((1, 2)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            P["W_dec"] /= P["W_dec"].flatten(1).norm(dim=1).clamp(min=1e-8)[:, None, None]
            fired |= (z > 0).any(0)
        if (s + 1) % max(1, steps // 20) == 0 or s == steps - 1:
            with torch.no_grad():
                f = fvus(Xs[vi])
            hist["fvu_mean"].append(sum(f) / S)
            hist["dead_frac"].append(float((~fired).float().mean()))
            if ctx:
                ctx.log(f"step {s + 1}: val FVU per source {[round(v, 4) for v in f]}  "
                        f"never-fired {hist['dead_frac'][-1]:.1%}")
            fired.zero_()
    with torch.no_grad():
        f = fvus(Xs[vi])
    cfg = {"k": k, "scales": scales, "shared_bias": shared_bias}
    cc = Crosscoder(P["W_enc"].detach().cpu(), P["b_in"].detach().cpu(), P["b_enc"].detach().cpu(),
                    P["W_dec"].detach().cpu(), P["b_dec"].detach().cpu(), cfg)
    return cc, hist, {"val_explained_variance_per_source": [1 - v for v in f],
                      "never_fired_last_window": hist["dead_frac"][-1], "n_val": int(n_val)}


# =====================================================================================
# image models (docs/PLAN_JOIN.md): a "token" is one place of the picture at one denoising step
# =====================================================================================
SITE_ORDER_IN_UNIT = {"block_in": 0, "resid_pre": 0, "res_out": 1, "attn_out": 2, "mlp_in": 3, "ff_in": 3, "mlp_out": 4,
                      "ff_out": 4, "block_out": 5, "resid_post": 5}


def mlp_pair(layer: int) -> tuple[str, str]:
    """(input, output) of the layer's MLP; a UNet unit without one: its resnet, block_in -> res_out."""
    if SESSION.kind != "unet":
        return "mlp_in", "mlp_out"
    SESSION.module_for(layer, "block_in")
    sites = SESSION.layers[layer].meta["sites"]
    if "ff_out" in sites:
        return "ff_in", "ff_out"
    if "res_out" in sites:
        return "block_in", "res_out"
    raise ValueError(f"unit {layer} has neither an MLP nor a resnet: pick another unit")


def picture_prompts(dataset: str, n: int, n_held: int = 4) -> tuple[list[str], list[str]]:
    """Training prompts and held-out ones. A UNet without a prompt takes empty ones."""
    from . import datasets as D
    if SESSION.kind == "unet" and not SESSION.is_text:
        return [""] * n, [""] * n_held
    allt = [t for t in D.texts(dataset, n + n_held) if t and t.strip()]
    if len(allt) < 2:
        raise ValueError(f"dataset {dataset!r} has only {len(allt)} usable texts: every text is a prompt, give at least 2")
    if len(allt) < n + n_held:
        n_held = max(1, min(n_held, len(allt) // 5))
        n = len(allt) - n_held
    return allt[:n], allt[n:n + n_held]


def collect_pictures(prompts: list[str], sources: list, per_picture: int = 0, ctx=None, **kw):
    """PA.collect for sources [(layer, site, condition)], once per distinct condition (the same seeds and places).
    -> (columns, one (rows, d) per source; refs; info; [the pictures of each condition, in order of first use])."""
    from . import picture_acts as PA
    conds = list(dict.fromkeys(c for _, _, c in sources))
    for c in conds:
        p = parse_condition(c)
        if p["loras"] or p["model"]:
            raise ValueError(f"condition {c!r}: on an image model use base, current or stack:<id>")
    cols, pictures, first = [None] * len(sources), [], None
    for c in conds:
        at = [j for j, s in enumerate(sources) if s[2] == c]
        with condition(c):
            X, refs, info = PA.collect(prompts, [sources[j][:2] for j in at], per_picture=per_picture, use_stack=True,
                                       ctx=ctx, apart=True, **kw)
        if first and info["grid"] != first[1]["grid"]:
            a, b = first[2], sources[at[0]]
            raise ValueError(f"the sites differ in grid and cannot be joined: layer {a[0]} {a[1]} has "
                             f"{first[1]['grid'][0]}x{first[1]['grid'][1]}, layer {b[0]} {b[1]} has {info['grid'][0]}x{info['grid'][1]}")
        first = first or (refs, info, sources[at[0]])
        for j, x in zip(at, X):
            cols[j] = x
        pictures.append(info["pictures"])
    return cols, first[0], first[1], pictures


def same_width(cols: list, names: list[str]) -> int:
    if len({c.shape[1] for c in cols}) != 1:
        raise ValueError("these sites differ in width and cannot share one dictionary: "
                         + ", ".join(f"{n}: {c.shape[1]}" for n, c in zip(names, cols)))
    return cols[0].shape[1]


def sample_rows(n: int, most: int, seed: int) -> torch.Tensor:
    return torch.arange(n) if n <= most else torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:most].sort().values


def picture_damage(prompts: list[str], gen: dict, cond: str, edits: dict, use_stack: bool = True, seed: int | None = None) -> dict:
    """{name: how much the pictures of `prompts` change (RMS on 0-1) with that list of edits on top} under a condition."""
    from . import pictures as R
    kw = {k: gen.get(k) for k in ("steps", "size", "guidance")}
    seed = gen.get("seed", 0) if seed is None else seed
    out = {name: 0.0 for name in edits}
    with condition(cond):
        for i, prompt in enumerate(prompts):
            base = R.render(prompt, seed=seed + i, use_stack=use_stack, **kw).picture
            for name, extra in edits.items():
                shot = R.render(prompt, seed=seed + i, use_stack=use_stack, extra=extra, **kw)
                out[name] += R.change(base, shot.picture) / len(prompts)
    return out


@torch.no_grad()
def save_codes(folder: Path, encoders: dict, k: int, refs: torch.Tensor, info: dict, pictures: list):
    """What browsing a dictionary of an image model needs: its sparse code on every place, and the pictures.
    encoders = {prefix: (encode, X)}; pictures = [the pictures of each condition]."""
    from PIL import Image
    t = {"refs": refs.contiguous()}
    for prefix, (encode, X) in encoders.items():
        top = [encode(X[i:i + 2048].to(SESSION.device).float()).topk(k, -1) for i in range(0, len(X), 2048)]
        t[f"{prefix}idx"] = torch.cat([ix.cpu().int() for _, ix in top]).contiguous()
        t[f"{prefix}val"] = torch.cat([v.cpu().float() for v, _ in top]).contiguous()
    save_file(t, str(folder / "codes.safetensors"))
    (folder / "pictures").mkdir(exist_ok=True)
    for c, pics in enumerate(pictures):
        for i, img in enumerate(pics):
            Image.fromarray(img).save(folder / "pictures" / f"{c}_{i}.png")
    (folder / "pictures.json").write_text(json.dumps({"grid": list(info["grid"]), "prompts": info["prompts"]}))


class PictureData:
    """The stored codes and pictures of a dictionary trained on an image model."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.t = load_file(str(self.folder / "codes.safetensors"))
        self.meta = json.loads((self.folder / "pictures.json").read_text())

    def acts(self, cond: int = 0) -> dict:
        """The dict the picture viewer of the SAE tools takes."""
        r, n = self.t["refs"], len(self.meta["prompts"])
        return {"meta": self.meta, "text_idx": r[:, 0], "step": r[:, 1], "token_idx": r[:, 2], "folder": self.folder,
                "pictures": [f"pictures/{cond}_{i}.png" for i in range(n)], "prompts": self.meta["prompts"]}

    def z(self, f: int, prefix: str = "") -> torch.Tensor:
        return (self.t[f"{prefix}val"] * (self.t[f"{prefix}idx"] == f)).sum(1)

    def where(self, row: int) -> str:
        pic, step, place = self.t["refs"][row].tolist()
        r, c = divmod(place, self.meta["grid"][1])
        return f"picture {pic} step {step} place ({r}, {c}) {self.meta['prompts'][pic]}"
