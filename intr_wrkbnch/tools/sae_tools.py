"""SAE tools: collect activations -> train SAE -> load external SAE -> overview -> browse features -> search.

Ported from the SmolLM3 notebook (ActivationCollector, SparseAutoencoder/TopKSAE, SAETrainer incl. dead-feature
resampling, MaxActivatingExamples, SAEViz). Stored format is intr_wrkbnch.core.sae.SAE (cfg.json + sae_weights.safetensors).

Scale trick: acts are stored raw (model space, fp16). Training multiplies them by input_scale = sqrt(d)/mean_norm
and the SAE class re-applies that scale inside encode(), so every consumer feeds raw residual vectors.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Literal, get_args

import torch
from pydantic import BaseModel, Field, field_validator
from safetensors.torch import load_file, save_file
from torch import nn

from ..core import datasets as D
from ..core import db
from ..core import picture_acts as PA
from ..core import plots as P
from ..core.gen import forward
from ..core.hooks import STACK
from ..core.registry import tool
from ..core.sae import SAE, load_artifact
from ..core.session import SESSION, TEXT_SITES, UNET_SITES, parse_hf_ref
from .stack import parse_steps

Site = Literal["resid_post", "resid_pre", "attn_out", "mlp_out",
               # vision-language models: the same sites on the vision encoder's blocks (per image patch), and the projector's output
               "vis_resid_post", "vis_resid_pre", "vis_attn_out", "vis_mlp_in", "vis_mlp_out", "vis_mlp_neurons", "vis_attn_heads", "proj_out"]
SITES = ("resid_post", "resid_pre", "attn_out", "mlp_out")
SAE_GROUP = "SAE"
IMAGE_SITES = tuple(dict.fromkeys(SITES + UNET_SITES + TEXT_SITES + ("attn_heads", "mlp_neurons")))
KINDS = ("lm", "unet", "dit")
LM, PICTURE = {"on": "lm"}, {"on": "picture"}          # form fields of one side only


def _picture() -> bool:
    return SESSION.model is not None and SESSION.kind in ("unet", "dit", "image_vae")


def _known_site(v: str, more: tuple = ()) -> str:
    known = tuple(dict.fromkeys(more + get_args(Site) + IMAGE_SITES))
    if v not in known:
        raise ValueError(f"unknown site {v!r}: one of {', '.join(known)}")
    return v


class _PictureIn(BaseModel):
    """How the pictures are made, on an image model."""
    steps: int = Field(0, ge=0, description="denoising steps of each picture (0 = the model's own)", json_schema_extra=PICTURE)
    size: int = Field(0, ge=0, description="side of the pictures in pixels (0 = the model's own; image transformers: 256)",
                      json_schema_extra=PICTURE)
    guidance: float = Field(-1.0, description="how strongly the prompt steers (-1 = the model's own)", json_schema_extra=PICTURE)
    seed: int = Field(0, ge=0, description="seed of the first picture; picture i uses seed + i", json_schema_extra=PICTURE)
    record: str = Field("", description="denoising steps to look at, e.g. 5,10 or 4-8 (blank = 4 spread over the run)",
                        json_schema_extra=PICTURE)


def _collect_pictures(inp: _PictureIn, prompts, layer: int, site: str, use_stack: bool, per_picture: int = 0, ctx=None, **kw):
    kw = {"steps": inp.steps or None, "size": inp.size or None, "guidance": None if inp.guidance < 0 else inp.guidance,
          "seed": inp.seed, "record": parse_steps(inp.record), **kw}
    return PA.collect(prompts, [(layer, site)], per_picture=per_picture, use_stack=use_stack, ctx=ctx, **kw)


def _dev() -> str:
    return SESSION.device if SESSION.model is not None and SESSION.kind != "file" else ("cuda" if torch.cuda.is_available() else "cpu")


def _new_artifact_dir(type_: str, name: str, meta: dict, model: str | None):
    aid = db.add_artifact(name, type_, model, meta, "")
    folder = db.artifact_dir(type_) / str(aid)
    folder.mkdir(parents=True, exist_ok=True)
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(folder), aid))
    return aid, folder


# =====================================================================================
# 1. collect_activations
# =====================================================================================
class CollectIn(_PictureIn):
    dataset: str = Field("", description="corpus dataset (text sites) or image dataset (vision sites vis_* / proj_out); on an image "
                                         "model each text is a prompt", json_schema_extra={"choices": "datasets:corpus,images"})
    prompt: str = Field("", description="one prompt instead of a dataset", json_schema_extra=PICTURE)
    layer: int = Field(14, description="decoder layer, or the vision-encoder block for vis_* sites (ignored for proj_out); on an "
                                       "image model the unit or transformer block")
    site: str = Field("resid_post", description="vis_* sites collect the vision encoder's per-patch vectors, proj_out the projector's: "
                                                "needs an image dataset; only the vision tower runs, so it is fast",
                      json_schema_extra={"enum": list(get_args(Site)), "unet_enum": list(UNET_SITES + TEXT_SITES)})
    max_texts: int = Field(2000, description="texts (or images, for vision sites; on an image model, pictures to make: 50 unless set)",
                           json_schema_extra={"picture_default": 50})
    max_length: int = Field(64, json_schema_extra=LM)
    batch_size: int = Field(16, json_schema_extra=LM)
    skip_first_token: bool = Field(True, description="drop position 0 (attention-sink / BOS outliers)", json_schema_extra=LM)
    use_stack: bool = Field(False, description="collect with the current intervention stack applied")
    patches_per_image: int = Field(0, description="vision sites: random patches kept per image (0 = all, e.g. 729 for LLaVA-interleave)",
                                   json_schema_extra=LM)
    drop_outlier_patches: bool = Field(True, description="vision sites: drop massive-norm patches (> 8x the median norm), as position 0 is for text",
                                       json_schema_extra=LM)
    per_picture: int = Field(0, ge=0, description="random places kept per picture and step (0 = all)", json_schema_extra=PICTURE)
    name: str = ""

    @field_validator("site")
    @classmethod
    def _site(cls, v):
        return _known_site(v)


def _collect_picture(inp: CollectIn, ctx):
    """collect_activations on an image model: make a picture per prompt and keep every place at the recorded steps."""
    from PIL import Image
    PA.require()
    layer, site = PA.check_point(inp.layer, inp.site)
    most = inp.max_texts if "max_texts" in inp.model_fields_set else 50        # a picture takes seconds, a text milliseconds
    if SESSION.kind == "unet" and not SESSION.is_text:       # no prompts: max_texts pictures
        prompts, source = [""] * most, ""
    elif inp.prompt.strip():
        prompts, source = [inp.prompt], ""
    elif inp.dataset:
        prompts, source = [t for t in D.texts(inp.dataset, most) if t and t.strip()], inp.dataset
    else:
        raise ValueError("give a dataset of prompts, or one prompt")
    X, R, info = _collect_pictures(inp, prompts, layer, site, inp.use_stack, inp.per_picture, ctx)
    acts = X[:, 0].contiguous()
    mean_norm = float(acts.float().norm(dim=-1).mean())
    n = len(info["pictures"])
    meta = {"layer": layer, "site": site, "model": SESSION.source, "dataset": source, "modality": "picture",
            "n_rows": int(acts.shape[0]), "n_texts": n, "n_pictures": n, "d": int(acts.shape[1]), "mean_norm": mean_norm,
            "grid": info["grid"], "recorded": info["recorded"], "n_steps": len(info["timesteps"]), "seed": inp.seed,
            "use_stack": inp.use_stack, "per_picture": inp.per_picture}
    name = inp.name or f"acts_L{layer}_{site}_{source or 'pictures'}"
    aid, folder = _new_artifact_dir("acts", name, meta, SESSION.source)
    save_file({"acts": acts, "text_idx": R[:, 0].contiguous(), "step": R[:, 1].contiguous(), "token_idx": R[:, 2].contiguous(),
               "token_id": torch.zeros(len(R), dtype=torch.int32)}, str(folder / "acts.safetensors"))
    files = [f"{i}.png" for i in range(n)]
    for f, picture in zip(files, info["pictures"]):
        Image.fromarray(picture).save(folder / f)
    (folder / "texts.json").write_text(json.dumps({"ids": [], "pictures": files, "prompts": info["prompts"],
                                                   "seeds": info["seeds"], "grid": info["grid"]}))
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"text": f"acts artifact {aid}: {acts.shape[0]} places x {acts.shape[1]} from {n} pictures (layer {layer} {site}, "
                    f"grid {info['grid'][0]}x{info['grid'][1]}, steps {', '.join(map(str, info['recorded']))}, "
                    f"mean norm {mean_norm:.1f}, {acts.numel() * 2 / 1e6:.1f} MB)", "data": meta, "artifacts": [aid]}


def _collect_vision(inp: CollectIn, ctx):
    """collect_activations for vis_* / proj_out: the vision tower on every picture of an image dataset -> per-patch acts."""
    from ..core import visacts as VA
    layer = VA.check_layer(inp.site, inp.layer)
    files = D.image_files(inp.dataset, inp.max_texts)
    X, R, info = VA.collect(files, [(layer, inp.site)], per_image=inp.patches_per_image, batch=inp.batch_size,
                            outlier_x=8.0 if inp.drop_outlier_patches else float("inf"), ctx=ctx)
    acts = X[:, 0].contiguous()
    mean_norm = float(acts.float().norm(dim=-1).mean())
    meta = {"layer": layer, "site": inp.site, "model": SESSION.source, "dataset": inp.dataset, "modality": "vision",
            "n_rows": int(acts.shape[0]), "n_texts": info["n_images"], "n_images": info["n_images"], "d": int(acts.shape[1]),
            "mean_norm": mean_norm, "grid": info["grid"], "dropped_outlier_patches": info["dropped_outliers"],
            "patches_per_image": inp.patches_per_image}
    name = inp.name or f"acts_{inp.site}{'' if inp.site == 'proj_out' else f'_B{layer}'}_{inp.dataset}"
    aid, folder = _new_artifact_dir("acts", name, meta, SESSION.source)
    save_file({"acts": acts, "text_idx": R[:, 0].contiguous(), "token_idx": R[:, 1].contiguous(),
               "token_id": torch.zeros(len(R), dtype=torch.int32)}, str(folder / "acts.safetensors"))
    (folder / "texts.json").write_text(json.dumps({"ids": [], "images": [[n, str(p.relative_to(db.DATA / "datasets"))] for n, p in files[:info["n_images"]]],
                                                   "grid": info["grid"], **({"grids": info["grids"]} if info["grids"] else {})}))
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    where = "projector output" if inp.site == "proj_out" else f"vision block {layer} {inp.site}"
    return {"text": f"acts artifact {aid}: {acts.shape[0]} image patches x {acts.shape[1]} from {info['n_images']} images "
                    f"({where}, {VA.grid_text(info)}, mean norm {mean_norm:.1f}, {info['dropped_outliers']} outlier patches dropped, "
                    f"{acts.numel() * 2 / 1e6:.1f} MB)", "data": meta, "artifacts": [aid]}


@tool("collect_activations", SAE_GROUP, "Collect activations",
      "Run a corpus through the model and store per-token activations at (layer, site) as an 'acts' artifact. "
      "On image models: each text is a prompt, and the places of its picture are stored.",
      CollectIn, long=True, kinds=KINDS)
def collect_activations(inp: CollectIn, ctx):
    SESSION.require()
    if _picture():
        return _collect_picture(inp, ctx)
    if inp.site not in get_args(Site):
        raise ValueError(f"site {inp.site!r} is a site of an image UNet")
    if not inp.dataset:
        raise ValueError("give a dataset")
    img_site = inp.site in SESSION.VIS_SITES or inp.site in SESSION.PROJ_SITES
    if img_site or D.is_images(inp.dataset):
        if not img_site:
            raise ValueError(f"dataset {inp.dataset!r} holds images but site {inp.site!r} is a language-model site: pick a vision site "
                             f"(vis_resid_post, vis_mlp_out, proj_out ...) or a text dataset")
        return _collect_vision(inp, ctx)
    if not 0 <= inp.layer < SESSION.n_layers:
        raise ValueError(f"layer {inp.layer} out of range 0..{SESSION.n_layers - 1}")
    texts = [t for t in D.texts(inp.dataset, inp.max_texts) if t and t.strip()]
    if not texts:
        raise ValueError("dataset has no texts")
    tok = SESSION.tok
    old_side = tok.padding_side
    tok.padding_side = "right"
    chunks, ridx, tidx, tid = [], [], [], []
    ids_per_text: list[list[int]] = []
    n_batches = math.ceil(len(texts) / inp.batch_size)
    try:
        for b in ctx.progress(range(n_batches), total=n_batches, desc="collect"):
            batch = texts[b * inp.batch_size:(b + 1) * inp.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=inp.max_length).to(SESSION.device)
            with torch.no_grad(), STACK.run(use_stack=inp.use_stack, capture=[(inp.layer, inp.site)]) as cap:
                SESSION.model(**enc)
            out = cap[(inp.layer, inp.site)][-1]                     # (B, T, d) float cpu
            mask = enc["attention_mask"].bool().cpu()
            ids = enc["input_ids"].cpu()
            for j in range(len(batch)):
                t_i = b * inp.batch_size + j
                m = mask[j]
                ids_per_text.append(ids[j][m].tolist())
                pos = m.nonzero().squeeze(-1)
                if inp.skip_first_token:
                    pos = pos[pos != 0]
                if len(pos) == 0:
                    continue
                chunks.append(out[j, pos].clamp(-65000, 65000).half())
                ridx.append(torch.full((len(pos),), t_i, dtype=torch.int32))
                tidx.append(pos.to(torch.int32))
                tid.append(ids[j, pos].to(torch.int32))
    finally:
        tok.padding_side = old_side
    acts = torch.cat(chunks)
    mean_norm = float(acts.float().norm(dim=-1).mean())
    meta = {"layer": inp.layer, "site": inp.site, "model": SESSION.source, "dataset": inp.dataset,
            "n_rows": int(acts.shape[0]), "n_texts": len(texts), "d": int(acts.shape[1]), "mean_norm": mean_norm,
            "skip_first_token": inp.skip_first_token, "max_length": inp.max_length, "use_stack": inp.use_stack}
    name = inp.name or f"acts_L{inp.layer}_{inp.site}_{inp.dataset}"
    aid, folder = _new_artifact_dir("acts", name, meta, SESSION.source)
    save_file({"acts": acts.contiguous(), "text_idx": torch.cat(ridx), "token_idx": torch.cat(tidx),
               "token_id": torch.cat(tid)}, str(folder / "acts.safetensors"))
    (folder / "texts.json").write_text(json.dumps({"ids": ids_per_text}))
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"text": f"acts artifact {aid}: {acts.shape[0]} tokens x {acts.shape[1]} from {len(texts)} texts "
                    f"(layer {inp.layer} {inp.site}, mean norm {mean_norm:.1f}, {acts.numel() * 2 / 1e6:.1f} MB)",
            "data": meta, "artifacts": [aid]}


_ACTS_CACHE: dict[int, dict] = {}


def load_acts(aid: int) -> dict:
    """Cached: {'acts' (N,d) fp16, 'text_idx','token_idx','token_id' int tensors, 'ids' list[list[int]], 'meta'}."""
    if aid not in _ACTS_CACHE:
        a = db.get_artifact(aid)
        if a["type"] != "acts":
            raise ValueError(f"artifact {aid} is type {a['type']!r}, not 'acts'")
        folder = Path(a["path"])
        t = load_file(str(folder / "acts.safetensors"))
        tj = json.loads((folder / "texts.json").read_text())
        t["ids"] = tj["ids"]
        t["images"], t["grid"] = tj.get("images"), tj.get("grid")           # vision acts: [[name, path under data/datasets]], (rows, cols)
        t["grids"] = tj.get("grids")                      # Gemma 4 / Qwen-VL: (rows, cols) per picture; grid is None if they differ
        t["meta"] = a["meta"]
        t["pictures"], t["prompts"], t["folder"] = tj.get("pictures"), tj.get("prompts"), folder      # image models: + t["step"]
        while len(_ACTS_CACHE) >= 2:
            _ACTS_CACHE.pop(next(iter(_ACTS_CACHE)))
        _ACTS_CACHE[aid] = t
    return _ACTS_CACHE[aid]


# =====================================================================================
# 2. train_sae  (SparseAutoencoder / TopKSAE / SAETrainer from the notebook)
# =====================================================================================
class _Net(nn.Module):
    """Notebook SAE: encoder Linear(d,n), decoder Linear(n,d,bias=False), b_pre; relu(+L1) or topk."""

    def __init__(self, d: int, n: int, activation: str, k: int, seed: int = 0):
        super().__init__()
        self.activation, self.k = activation, k
        # nn.Linear's usual uniform init, but from our own generator: the server's global RNG is not touched
        self.encoder = nn.utils.skip_init(nn.Linear, d, n)
        self.decoder = nn.utils.skip_init(nn.Linear, n, d, bias=False)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p, fan_in in ((self.encoder.weight, d), (self.encoder.bias, d), (self.decoder.weight, n)):
                p.uniform_(-fan_in ** -0.5, fan_in ** -0.5, generator=g)
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.normalize_decoder()

    def forward(self, x):
        pre = self.encoder(x - self.b_pre)
        if self.activation == "topk":
            vals, idx = pre.topk(self.k, dim=-1)
            z = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(vals))
        else:
            z = torch.relu(pre)
        return self.decoder(z) + self.b_pre, z

    def loss(self, x, x_hat, z, l1):
        recon = (x_hat - x).pow(2).sum(-1).mean()
        if self.activation == "topk":
            return recon, recon
        return recon + l1 * z.abs().sum(-1).mean(), recon

    @torch.no_grad()
    def normalize_decoder(self):
        W = self.decoder.weight                       # (d, n)
        W /= W.norm(dim=0, keepdim=True).clamp(min=1e-8)

    @torch.no_grad()
    def remove_parallel_grad(self):
        W, g = self.decoder.weight, self.decoder.weight.grad
        if g is not None:
            g -= (g * W).sum(dim=0, keepdim=True) * W


class _Trainer:
    def __init__(self, net, acts, lr, batch, l1, device, val_frac=0.05, seed=0):
        self.net, self.device, self.batch, self.l1 = net.to(device), device, batch, l1
        self.g = torch.Generator().manual_seed(seed + 1)       # split, batch order, resampling
        perm = torch.randperm(len(acts), generator=self.g)
        n_val = max(1, int(len(acts) * val_frac))
        # keep the data on the GPU when it is small enough, else stream batches from CPU
        self.on_dev = acts.numel() * 4 < 1.2e9 and device != "cpu"
        mv = (lambda t: t.to(device)) if self.on_dev else (lambda t: t)
        self.val = mv(acts[perm[:n_val]])
        self.trn = mv(acts[perm[n_val:]])
        with torch.no_grad():                         # centre the pre-bias on the data
            net.b_pre.data = self.trn.float().mean(0).to(device)
            net.normalize_decoder()
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.fired = torch.zeros(net.decoder.weight.shape[1], dtype=torch.bool, device=device)

    def _b(self, t):
        return t if self.on_dev else t.to(self.device, non_blocking=True)

    def epoch(self):
        net = self.net
        rec_sum = l0_sum = n = 0.0
        order = torch.randperm(len(self.trn), generator=self.g).to(self.trn.device)
        for idx in order.split(self.batch):
            x = self._b(self.trn[idx])
            x_hat, z = net(x)
            loss, recon = net.loss(x, x_hat, z, self.l1)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            net.remove_parallel_grad()
            self.opt.step()
            net.normalize_decoder()
            nz = z > 0
            self.fired |= nz.any(0)
            rec_sum += recon.item() * len(x)
            l0_sum += nz.float().sum().item()
            n += len(x)
        return rec_sum / n, l0_sum / n

    @torch.no_grad()
    def resample(self, max_frac=0.05, noise=0.1):
        net = self.net
        dead = (~self.fired).nonzero().squeeze(-1)
        if not len(dead):
            return 0
        n_feat, d = net.decoder.weight.shape[1], net.decoder.weight.shape[0]
        cap = int(n_feat * max_frac)
        sel = torch.randperm(len(self.trn), generator=self.g)[:8192].to(self.trn.device)
        pool = self._b(self.trn[sel])
        dead = dead[torch.randperm(len(dead), generator=self.g)[:min(cap, len(pool))].to(dead.device)]
        if not len(dead):
            return 0
        x_hat, _ = net(pool)
        w = (pool - x_hat).norm(dim=-1).pow(2)
        pick = pool[torch.multinomial(w.cpu(), len(dead), replacement=False, generator=self.g).to(pool.device)]
        dirs = pick - net.b_pre
        dirs = dirs + noise * torch.randn(dirs.shape, generator=self.g).to(dirs) * dirs.norm(dim=-1, keepdim=True) / (d ** 0.5)
        dirs /= dirs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        net.decoder.weight[:, dead] = dirs.T
        net.encoder.weight[dead] = dirs * 0.2
        net.encoder.bias[dead] = 0.
        for p in (net.decoder.weight, net.encoder.weight, net.encoder.bias):
            st = self.opt.state.get(p)
            if not st:
                continue
            if p is net.decoder.weight:
                st["exp_avg"][:, dead] = 0
                st["exp_avg_sq"][:, dead] = 0
            else:
                st["exp_avg"][dead] = 0
                st["exp_avg_sq"][dead] = 0
        return len(dead)

    @torch.no_grad()
    def val_metrics(self):
        x = self._b(self.val)
        x_hat, z = self.net(x)
        fvu = ((x - x_hat).var(0).sum() / x.var(0).sum()).item()
        return fvu, (z > 0).float().sum(-1).mean().item()


class TrainIn(BaseModel):
    acts: int = Field(..., description="acts artifact", json_schema_extra={"choices": "artifacts:acts"})
    activation: Literal["relu", "topk"] = "topk"
    expansion: int = Field(8, description="dictionary size = d_model * expansion")
    k: int = Field(32, description="topk: active features per token")
    l1: float = Field(1e-3, description="relu: L1 coefficient (on input-scaled activations)")
    epochs: int = 20
    lr: float = 1e-3
    batch: int = 256
    device: Literal["auto", "cuda", "cpu"] = "auto"
    resample_dead: bool = True
    resample_every: int = Field(5, description="epochs between dead-feature resamples (first window skipped)")
    seed: int = Field(0, description="same seed and data = same result")
    name: str = ""


@tool("train_sae", SAE_GROUP, "Train SAE",
      "Train a relu(L1) or TopK sparse autoencoder on a stored acts artifact (does not need the model).",
      TrainIn, long=True, needs_model=False)
def train_sae(inp: TrainIn, ctx):
    t0 = time.time()
    A = load_acts(inp.acts)
    meta = A["meta"]
    raw = A["acts"].float()
    d = raw.shape[1]
    n_feat = d * inp.expansion
    scale = (d ** 0.5) / float(raw.norm(dim=-1).mean())
    x = raw * scale
    device = inp.device if inp.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    ctx.log(f"{len(x)} tokens, d={d}, dict={n_feat}, input_scale={scale:.5f}, device={device}")
    net = _Net(d, n_feat, inp.activation, inp.k, inp.seed)
    tr = _Trainer(net, x, inp.lr, inp.batch, inp.l1, device, seed=inp.seed)
    hist = {"recon": [], "L0": [], "val_EV": [], "alive_pct": []}
    n_resampled = 0
    for e in ctx.progress(range(inp.epochs), total=inp.epochs, desc="train SAE"):
        recon, l0 = tr.epoch()
        fvu, v_l0 = tr.val_metrics()
        alive = tr.fired.float().mean().item()
        hist["recon"].append(recon); hist["L0"].append(l0)
        hist["val_EV"].append(1 - fvu); hist["alive_pct"].append(100 * alive)
        ctx.log(f"ep {e:3d} recon {recon:9.3f} L0 {l0:6.1f} valEV {1 - fvu:.4f} alive {alive:.1%}")
        if inp.resample_dead and inp.resample_every and (e + 1) % inp.resample_every == 0:
            if e + 1 >= inp.resample_every + 3 and e + 1 < inp.epochs:
                r = tr.resample()
                n_resampled += r
                ctx.log(f"    resampled {r} dead features")
            tr.fired.zero_()
    # ---- final metrics over all data ----
    net.eval()
    with torch.no_grad():
        fvu, v_l0 = tr.val_metrics()
        cnt = torch.zeros(n_feat, device=device)
        total = 0
        for i in range(0, len(x), 4096):
            xb = x[i:i + 4096].to(device)
            _, z = net(xb)
            cnt += (z > 0).float().sum(0)
            total += len(xb)
    dens = (cnt / total).cpu()
    dead = float((dens == 0).float().mean())
    dense = int((dens > 1e-2).sum())
    cfg = {"layer": meta["layer"], "site": meta["site"], "model": meta["model"], "activation": inp.activation,
           "k": inp.k if inp.activation == "topk" else None, "input_scale": scale, "d_in": d, "d_sae": n_feat,
           "dataset": meta.get("dataset"), "acts_artifact": inp.acts, "l1": inp.l1 if inp.activation == "relu" else None,
           "expansion": inp.expansion, "epochs": inp.epochs, "n_tokens": int(len(x)), "seed": inp.seed}
    if meta.get("modality") == "vision":
        cfg.update(modality="vision", grid=meta.get("grid"))
    sae = SAE.from_notebook_state({k: v.detach().cpu() for k, v in net.state_dict().items()}, cfg)
    name = inp.name or (f"sae_{meta['site']}_B{meta['layer']}_{inp.activation}{n_feat}" if meta.get("modality") == "vision" and meta["site"] != "proj_out"
                        else f"sae_L{meta['layer']}_{meta['site']}_{inp.activation}{n_feat}")
    sae.cfg["name"] = name
    smeta = dict(cfg, name=name, val_explained_variance=1 - fvu, val_L0=v_l0, dead_frac=dead, dense_count=dense,
                 train_seconds=time.time() - t0)
    aid, folder = _new_artifact_dir("sae", name, smeta, meta["model"])
    sae.save(folder)
    ep = list(range(1, inp.epochs + 1))
    l0_plot = P.lines({"L0 (train)": hist["L0"]}, ep, "L0 per epoch" + (f" (top-k: exactly k = {inp.k} by construction)" if inp.activation == "topk" else ""), "epoch")
    if inp.activation == "topk":      # L0 is k every epoch: a zoomed axis only shows float noise (31.9995..32)
        l0_plot["layout"]["yaxis"] = {**l0_plot["layout"].get("yaxis", {}), "range": [0, inp.k * 1.1]}
    plots = [P.lines({"train recon (sum sq / token)": hist["recon"]}, ep, "Reconstruction loss", "epoch"),
             l0_plot,
             P.lines({"val explained variance": hist["val_EV"], "alive features (frac)": [a / 100 for a in hist["alive_pct"]]},
                     ep, "Val explained variance / alive features", "epoch")]
    unit = "image patches" if meta.get("modality") == "vision" else "tokens"
    text = (f"SAE artifact {aid} '{name}' on {len(x)} {unit}: val explained variance {1 - fvu:.4f}, val L0 {v_l0:.1f}, "
            f"dead {dead:.1%} ({int(dead * n_feat)}/{n_feat}), dense(>1e-2) {dense}, resampled {n_resampled}, "
            f"{time.time() - t0:.0f}s.\nUse features with direction 'sae:{aid}:<feature>'.")
    return {"text": text, "plots": plots, "data": smeta | {"history": hist}, "artifacts": [aid]}


# =====================================================================================
# 3. load_sae
# =====================================================================================
class LoadSAEIn(BaseModel):
    source: str = Field("", description="HF repo id or huggingface.co link (blank if using an upload)")
    subfolder: str = Field("", description="path of the SAE folder inside the HF repo")
    file: str = Field("", description="uploaded .pt/.pth state dict, .safetensors, or .zip of a SAELens-style folder",
                      json_schema_extra={"choices": "uploads"})
    layer: int = Field(-1, description="-1 = read from the SAE config if present")
    site: str = Field("auto", json_schema_extra={"enum": ["auto", *SITES], "unet_enum": ["auto", *UNET_SITES, *TEXT_SITES]})
    activation: Literal["auto", "relu", "topk", "jumprelu"] = "auto"
    k: int = Field(0, description="topk: k (0 = from config)")
    input_scale: float = Field(0.0, description="0 = from config or 1.0. Notebook state dicts: the sqrt(d)/mean_norm scale used in training")
    name: str = ""

    @field_validator("site")
    @classmethod
    def _site(cls, v):
        return _known_site(v, ("auto",))


def _find_sae_dir(root: Path) -> Path:
    for p in [root, *sorted(root.rglob("*"))]:
        if p.is_dir() and ((p / "cfg.json").exists() or (p / "ae.pt").exists() or list(p.glob("*.safetensors"))
                           or list(p.glob("*.npz"))):
            return p
    raise FileNotFoundError(f"no SAE weights found under {root}")


@tool("load_sae", SAE_GROUP, "Load SAE",
      "Import an SAE from a HF repo (+subfolder) or an uploaded .pt/.safetensors/.zip; validates d_in against the model.",
      LoadSAEIn, kinds=KINDS)
def load_sae(inp: LoadSAEIn, ctx):
    SESSION.require()
    picture = _picture()
    if picture:
        PA.require()
    tmp = None
    try:
        if inp.file:
            up = db.DATA / "uploads" / inp.file
            if not up.exists():
                raise FileNotFoundError(f"upload {inp.file!r} not found")
            suf = up.suffix.lower()
            if suf in (".pt", ".pth"):
                sd = torch.load(up, map_location="cpu", weights_only=True)
                if "state_dict" in sd:
                    sd = sd["state_dict"]
                sae = SAE.from_state(sd, {})
            elif suf == ".safetensors":
                sae = SAE.from_state(load_file(str(up)), {})
            elif suf == ".zip":
                tmp = Path(tempfile.mkdtemp(prefix="wb_sae_"))
                with zipfile.ZipFile(up) as z:
                    z.extractall(tmp)
                sae = SAE.load(_find_sae_dir(tmp))
            else:
                raise ValueError("upload must be .pt/.pth, .safetensors or .zip")
            origin = f"upload:{inp.file}"
        elif inp.source.strip():
            from huggingface_hub import snapshot_download
            repo = parse_hf_ref(inp.source)
            sub = inp.subfolder.strip().strip("/")
            pats = [f"{sub}/*"] if sub else ["*.json", "*.safetensors", "*.pt", "*.npz"]
            ctx.log(f"downloading {repo} {sub or '(root)'} ...")
            local = Path(snapshot_download(repo, allow_patterns=pats))
            sae = SAE.load(_find_sae_dir(local / sub if sub else local))
            origin = f"hf:{repo}/{sub}"
        else:
            raise ValueError("give an HF repo (source) or an uploaded file")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    cfg = sae.cfg
    # layer / site: explicit input wins, then config, then SAELens hook_name
    m = re.search(r"blocks\.(\d+)\.(?:hook_)?(resid_post|resid_pre|mlp_out|attn_out)", str(cfg.get("hook_name", "")))
    if not m and inp.source.strip():          # sparsify folders are named layers.<i> (residual stream output)
        m = re.search(r"(?:^|/)layers\.(\d+)()$", inp.subfolder.strip().strip("/"))
        if m and inp.site == "auto":
            cfg.setdefault("site", "resid_post")
    layer = inp.layer if inp.layer >= 0 else cfg.get("layer", int(m.group(1)) if m else None)
    site = inp.site if inp.site != "auto" else cfg.get("site", m.group(2) if m else None)
    if layer is None or site not in (IMAGE_SITES if picture else SITES):
        raise ValueError("could not determine layer/site from the SAE config; set 'layer' and 'site'")
    if picture:
        layer, site = PA.check_point(layer, site)
    if not 0 <= int(layer) < SESSION.n_layers:
        raise ValueError(f"layer {layer} out of range for this model (0..{SESSION.n_layers - 1})")
    if inp.activation != "auto":
        cfg["activation"] = inp.activation
    if inp.k:
        cfg["k"] = inp.k
    if cfg["activation"] == "topk" and not cfg.get("k"):
        raise ValueError("topk SAE needs k (set the 'k' input)")
    if cfg["activation"] == "jumprelu" and sae.threshold is None:
        raise ValueError("jumprelu SAE has no threshold tensor")
    if inp.input_scale > 0:
        cfg["input_scale"] = inp.input_scale
    d_in = sae.W_enc.shape[0]
    if picture:
        width = SESSION.site_dim(site, int(layer))
        if d_in != width:
            raise ValueError(f"SAE d_in={d_in} but layer {layer} {site} of the loaded model has {width}")
    elif d_in != SESSION.d_model:
        raise ValueError(f"SAE d_in={d_in} but the loaded model has d_model={SESSION.d_model}")
    norm = cfg.get("normalize_activations")
    cfg.update(layer=int(layer), site=site, model=SESSION.source, origin=origin)
    name = inp.name or f"{origin.split('/')[-1] or origin}_L{layer}_{site}"
    cfg["name"] = name
    aid, folder = _new_artifact_dir("sae", name, dict(cfg), SESSION.source)
    sae.save(folder)
    warn = ""
    if norm not in (None, "none"):
        warn = f"\nWARNING: config has normalize_activations={norm!r}; set input_scale if activations were normalised."
    check = _validate_sae(sae.to(SESSION.device), int(layer), site)
    cfg["validation"] = check
    db.q("UPDATE artifacts SET meta=? WHERE id=?", (json.dumps(cfg, default=str), aid))
    return {"text": f"SAE artifact {aid} '{name}': d_in {d_in}, d_sae {sae.W_enc.shape[1]}, "
                    f"{cfg['activation']}, layer {layer} {site} (from {origin}).{warn}\n{check['summary']}",
            "data": cfg, "artifacts": [aid]}


VALIDATION_TEXTS = ["The capital of France is Paris, and the capital of Japan is Tokyo.",
                    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
                    "Tom had 12 apples and gave away 5. How many are left? He has 7 apples.",
                    "I love this movie! The acting was wonderful and the story moved me.",
                    "Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen."]
VALIDATION_PROMPTS = ["a photo of a cat sitting on a chair", "a red house beside a blue lake"]


@torch.no_grad()
def _validate_sae(sae: SAE, layer: int, site: str) -> dict:
    """Run a few texts and check the SAE on live activations: explained variance, L0, and
    'massive activation' outlier tokens (attention sinks) that SAEs are often trained without."""
    if _picture():
        prompts = VALIDATION_PROMPTS if SESSION.kind == "dit" or SESSION.is_text else ["", ""]
        X = PA.collect(prompts, [(layer, site)], steps=8 if SESSION.kind == "dit" else None, per_picture=256)[0][:, 0].float()
    else:
        X = []
        for t in VALIDATION_TEXTS:
            _, cap, _ = forward(t, use_stack=False, capture=[(layer, site)])
            X.append(cap[(layer, site)])
        X = torch.cat(X)
    X = X.to(sae.W_enc.device)
    xh, z = sae(X)
    norms = X.norm(dim=-1)
    out_mask = norms > 10 * norms.median()
    def ev(m):
        A, B = X[m], xh[m]
        return float(1 - ((A - B) ** 2).sum() / ((A - A.mean(0)) ** 2).sum().clamp(min=1e-9)) if m.sum() > 1 else None
    res = {"tokens": int(len(X)), "ev_all": ev(torch.ones_like(out_mask)), "ev_normal_tokens": ev(~out_mask),
           "l0_median": float((z > 0).float().sum(-1).median()), "outlier_tokens": int(out_mask.sum()),
           "outlier_l0": [int(v) for v in (z[out_mask] > 0).sum(-1).tolist()][:5]}
    s = (f"Validation on {res['tokens']} live tokens: EV {res['ev_all']:.3f} (all), "
         f"{res['ev_normal_tokens']:.3f} (excluding {res['outlier_tokens']} massive-norm tokens), median L0 {res['l0_median']:.0f}.")
    if res["ev_normal_tokens"] is not None and res["ev_normal_tokens"] < 0.5:
        s += " ** LOW: wrong layer/site, input_scale, or format? **"
    if res["outlier_tokens"] and (res["ev_all"] or 0) < (res["ev_normal_tokens"] or 0) - 0.2:
        s += (f" ** Outlier tokens break this SAE (L0 {res['outlier_l0']}): it was likely trained without "
              "attention-sink tokens; avoid editing at position 0 / skip_first_token in analyses. **")
    res["summary"] = s
    return res


# =====================================================================================
# shared: sparse feature index over (sae, acts)   (MaxActivatingExamples / ZViz core)
# =====================================================================================
_INDEX: dict[tuple[int, int], dict] = {}


def get_index(sae_id: int, acts_id: int, ctx=None, batch: int = 4096) -> dict:
    key = (sae_id, acts_id)
    if key in _INDEX:
        return _INDEX[key]
    sae = load_artifact(sae_id, _dev())
    A = load_acts(acts_id)
    acts = A["acts"]
    N, d = acts.shape
    if d != sae.cfg["d_in"]:
        raise ValueError(f"acts d={d} != SAE d_in={sae.cfg['d_in']}")
    n_feat = sae.cfg["d_sae"]
    dev = sae.W_enc.device
    rows, cols, vals = [], [], []
    sse = 0.0
    s1 = torch.zeros(d, dtype=torch.float64)
    s2 = torch.zeros(d, dtype=torch.float64)
    l0 = 0
    it = range(0, N, batch)
    if ctx is not None:
        it = ctx.progress(it, total=math.ceil(N / batch), desc="index features")
    with torch.no_grad():
        for i in it:
            x = acts[i:i + batch].float().to(dev)
            z = sae.encode(x)
            xh = sae.decode(z)
            sse += (x - xh).pow(2).sum().item()
            xd = x.double().cpu()
            s1 += xd.sum(0)
            s2 += (xd ** 2).sum(0)
            r, c = z.nonzero(as_tuple=True)
            rows.append((r + i).int().cpu()); cols.append(c.int().cpu()); vals.append(z[r, c].float().cpu())
            l0 += len(r)
    col = torch.cat(cols); order = col.long().argsort()
    col = col[order]
    idx = {"col": col, "row": torch.cat(rows)[order], "val": torch.cat(vals)[order]}
    idx["bounds"] = torch.searchsorted(col.long(), torch.arange(n_feat + 1))
    var_total = float((s2 - s1 ** 2 / N).sum())
    idx.update(N=N, n_feat=n_feat, sse=sse, mse=sse / (N * d), fvu=sse / var_total if var_total > 0 else float("nan"),
               l0=l0 / N)
    idx["density"] = (idx["bounds"][1:] - idx["bounds"][:-1]).float() / N
    while len(_INDEX) >= 2:
        _INDEX.pop(next(iter(_INDEX)))
    _INDEX[key] = idx
    return idx


def _check_match(sae, acts_meta, notes: list[str]):
    if (sae.cfg.get("layer"), sae.cfg.get("site")) != (acts_meta.get("layer"), acts_meta.get("site")):
        notes.append(f"WARNING: SAE is layer {sae.cfg.get('layer')} {sae.cfg.get('site')} but acts are "
                     f"layer {acts_meta.get('layer')} {acts_meta.get('site')}")


# =====================================================================================
# 4. sae_overview  (SAEViz)
# =====================================================================================
class OverviewIn(BaseModel):
    sae: int = Field(..., json_schema_extra={"choices": "artifacts:sae"})
    acts: int = Field(..., json_schema_extra={"choices": "artifacts:acts"})
    cos_sample: int = Field(4000, description="features sampled for cosine / duplicate stats")
    dup_threshold: float = 0.9


@tool("sae_overview", SAE_GROUP, "SAE overview",
      "Firing density, dead/dense counts, decoder norms & cosine duplicates, reconstruction quality.",
      OverviewIn, long=True, needs_model=False)
def sae_overview(inp: OverviewIn, ctx):
    import numpy as np
    sae = load_artifact(inp.sae, _dev())
    A = load_acts(inp.acts)
    notes: list[str] = []
    _check_match(sae, A["meta"], notes)
    ix = get_index(inp.sae, inp.acts, ctx)
    d, N, n_feat = ix["density"], ix["N"], ix["n_feat"]
    dead = int((d == 0).sum()); dense = int((d > 1e-2).sum())
    band = int(((d > 1e-5) & (d <= 1e-2)).sum())
    W = sae.W_dec.detach().float().cpu()
    norms = W.norm(dim=1)
    g = torch.Generator().manual_seed(0)
    sel = torch.randperm(n_feat, generator=g)[:min(inp.cos_sample, n_feat)]
    V = torch.nn.functional.normalize(W[sel], dim=1)
    C = V @ V.T
    C.fill_diagonal_(0)
    off = C.abs()
    i, j = (C > inp.dup_threshold).nonzero(as_tuple=True)
    m = i < j
    pairs = sorted([(sel[a].item(), sel[b].item(), C[a, b].item()) for a, b in zip(i[m].tolist(), j[m].tolist())],
                   key=lambda t: -t[2])
    live = d[d > 0]
    plots = [P.hist(np.log10(live.numpy()).tolist(), f"log10 firing density ({dead} dead not shown)", "log10 rate"),
             P.hist(norms.tolist(), f"decoder row norms (mean {norms.mean():.4f})", "norm", nbins=60)]
    dense_ids = (d > 1e-2).nonzero().squeeze(-1)
    dense_ids = dense_ids[d[dense_ids].argsort(descending=True)][:15].tolist()
    text = "\n".join(notes + [
        f"SAE {inp.sae} ({sae.cfg.get('name')}) on acts {inp.acts}: {N} tokens, {n_feat} features, "
        f"{sae.cfg.get('activation')} layer {sae.cfg.get('layer')} {sae.cfg.get('site')}",
        f"reconstruction: MSE/elem {ix['mse']:.5g}, explained variance {1 - ix['fvu']:.4f}, mean L0 {ix['l0']:.1f}",
        f"dead {dead} ({dead / n_feat:.1%}) | dense >1e-2: {dense} | interpretable band (1e-5,1e-2]: {band}",
        f"decoder norms min/mean/max {norms.min():.4f}/{norms.mean():.4f}/{norms.max():.4f}",
        f"decoder cosine (sample {len(sel)}): mean|cos| {off.mean():.4f}, max {C.max():.3f}, "
        f"frac>0.5 {(C > 0.5).float().mean():.5f}, near-duplicate pairs (cos>{inp.dup_threshold}): {len(pairs)}"])
    tables = P.table(["kind", "feature(s)", "value"],
                     [["dense", f, f"density {d[f].item():.3f}"] for f in dense_ids] +
                     [["near-dup", f"{a} ~ {b}", f"cos {c:.3f}"] for a, b, c in pairs[:20]])
    return {"text": text, "plots": plots, "table": tables,
            "data": {"N": N, "n_feat": n_feat, "dead": dead, "dense": dense, "band": band, "mse": ix["mse"],
                     "explained_variance": 1 - ix["fvu"], "l0": ix["l0"], "dup_pairs": len(pairs),
                     "mean_abs_cos": float(off.mean()), "max_cos": float(C.max())}}


# =====================================================================================
# 5. feature_browser  (MaxActivatingExamples + decoder logit lens)
# =====================================================================================
class BrowseIn(BaseModel):
    sae: int = Field(..., json_schema_extra={"choices": "artifacts:sae"})
    acts: int = Field(..., json_schema_extra={"choices": "artifacts:acts"})
    feature: str = Field("", description="feature index, or several comma-separated; blank = 3 random interpretable-band features")
    k: int = Field(10, description="examples per feature")
    ctx: int = Field(8, description="context tokens on each side", json_schema_extra=LM)
    dedupe: bool = Field(True, description="one example per text (or picture)")
    n_logit_tokens: int = Field(12, json_schema_extra=LM)


def _clean(s: str) -> str:
    return s.replace("\n", "\\n").replace("\r", "")


def _examples(ix, A, tok, f, k, ctx_n, dedupe):
    lo, hi = ix["bounds"][f].item(), ix["bounds"][f + 1].item()
    if lo == hi:
        return []
    v, r = ix["val"][lo:hi], ix["row"][lo:hi].long()
    out, seen = [], set()
    for j in v.argsort(descending=True).tolist():
        if len(out) >= k:
            break
        row = r[j].item()
        ti = int(A["text_idx"][row]); pos = int(A["token_idx"][row])
        if dedupe and ti in seen:
            continue
        seen.add(ti)
        t = A["ids"][ti]
        s, e = max(0, pos - ctx_n), min(len(t), pos + ctx_n + 1)
        out.append({"activation": v[j].item(), "text_idx": ti, "pos": pos,
                    "context": _clean(tok.decode(t[s:pos])) + "[[" + _clean(tok.decode([t[pos]])) + "]]" +
                               _clean(tok.decode(t[pos + 1:e]))})
    return out


def _chosen(inp: BrowseIn, ix: dict) -> list[int]:
    """The features of a picture viewer: those asked for, or 3 random ones (from the interpretable band where there is one)."""
    d = ix["density"]
    if inp.feature.strip():
        feats = [int(x) for x in re.split(r"[,\s]+", inp.feature.strip()) if x]
    else:
        band = ((d > 1e-5) & (d <= 1e-2)).nonzero().squeeze(-1)
        if not len(band):
            band = (d > 0).nonzero().squeeze(-1)
        g = torch.Generator().manual_seed(int(time.time()) % 1000)
        feats = band[torch.randperm(len(band), generator=g)[:3]].tolist()
    bad = [f for f in feats if not 0 <= f < ix["n_feat"]]
    if bad:
        raise ValueError(f"features {bad} out of range 0..{ix['n_feat'] - 1}")
    return feats


def _picture_subtitle(grid) -> str:
    return f"grid {grid[0]}\u00d7{grid[1]} over the whole picture"


def picture_feature(A: dict, zf: torch.Tensor, f: int, k: int = 5, dedupe: bool = True, scale: str = "") -> tuple[list, list]:
    """One feature of a dictionary on an image model -> (plots: the pictures where it is strongest with its map over each, the
    steps it fires at, its activations; examples). zf (rows,): its activation on every row of A."""
    from ..core import visacts as VA
    grid = tuple(A["meta"]["grid"])
    pic, step, place = A["text_idx"].long(), A["step"].long(), A["token_idx"].long()
    span = int(step.max()) + 1
    group = pic * span + step                                       # one map = one picture at one step
    files = [(f"#{i} step {s}", A["folder"] / A["pictures"][i]) for i in range(len(A["pictures"])) for s in range(span)]
    r = (zf > 0).nonzero().squeeze(-1)
    vals = zf[r]
    use = torch.ones(len(zf), dtype=torch.bool)
    if dedupe:                                                      # per picture, only its strongest step
        best: dict = {}
        for a, g in zip(vals.tolist(), group[r].tolist()):
            if a > best.get(g // span, (0, None))[0]:
                best[g // span] = a, g
        use = torch.isin(group, torch.tensor([g for _, g in best.values()], dtype=torch.long))
    # with dedupe a picture is one item, else every (picture, step) is
    key, names = (pic, files[::span]) if dedupe else (group, files)
    items = VA.feature_items(zf[use], torch.stack([key[use], place[use]], 1), grid, names, k)
    examples, plots = [], []
    for it in items:
        i = it["image_idx"] if dedupe else it["image_idx"] // span
        s = int(step[use & (key == it["image_idx"])][0])
        it["name"] = f"#{i} step {s}"
        examples.append({"activation": it["act"], "picture": i, "step": s, "r": it["r"], "c": it["c"], "prompt": A["prompts"][i]})
    if items:
        plots.append(VA.panel_figure(items, grid, f"feature {f}: strongest {len(items)} pictures (outlined = strongest place, "
                                     "colour = activation)", sub=_picture_subtitle(grid)))
    if len(r):
        plots.append(P.hist(step[r].tolist(), f"feature {f}: denoising steps it fires at (places)", "step", nbins=span))
        plots.append(P.hist(vals.tolist(), f"feature {f}: activation histogram (nonzero{scale})", "activation", nbins=40))
    return plots, examples


def _picture_browser(inp: BrowseIn, A: dict, ix: dict, notes: list[str]):
    """feature_browser for an image model's SAE: the pictures where a feature is strongest, with its map at that step over
    each, the steps it fires at, and a table."""
    d = ix["density"]
    lines, rows, plots, per = list(notes), [], [], {}
    for f in _chosen(inp, ix):
        lo, hi = ix["bounds"][f].item(), ix["bounds"][f + 1].item()
        vals, r = ix["val"][lo:hi], ix["row"][lo:hi].long()
        lines.append(f"=== feature {f} | density {d[f]:.2e} ({hi - lo} places) | max act {vals.max().item() if hi > lo else 0:.2f} "
                     f"| use in steering: sae:{inp.sae}:{f}")
        zf = torch.zeros(ix["N"])
        zf[r] = vals
        got, examples = picture_feature(A, zf, f, inp.k, inp.dedupe, ", SAE input scale")
        for n_, e in enumerate(examples):
            lines.append(f"  [{e['activation']:7.2f}] picture {e['picture']} step {e['step']} place ({e['r']}, {e['c']}) {e['prompt']}")
            rows.append([f, n_ + 1, round(e["activation"], 3), e["picture"], e["step"], e["r"], e["c"], e["prompt"]])
        plots += got
        per[f] = {"density": float(d[f]), "examples": examples}
    return {"text": "\n".join(lines), "table": P.table(["feature", "rank", "activation", "picture", "step", "row", "col", "prompt"], rows),
            "plots": plots, "data": per}


def _vision_browser(inp: BrowseIn, sae, A: dict, ix: dict, notes: list[str]):
    """feature_browser for a vision SAE: the top pictures with the strongest patch outlined, plus a (picture, patch, activation) table."""
    from ..core import visacts as VA
    d = ix["density"]
    feats = _chosen(inp, ix)
    grid = tuple(A["grid"]) if A.get("grid") else None
    files = [(n, db.DATA / "datasets" / p) for n, p in (A.get("images") or [])]
    grids = A.get("grids")
    if not (grid or grids) or not files:
        raise ValueError("these activations have no patch grid / image list (collected before vision support?): collect them again")
    lines, rows, plots, per, shown = list(notes), [], [], {}, {}
    for f in feats:
        lo, hi = ix["bounds"][f].item(), ix["bounds"][f + 1].item()
        vals, r = ix["val"][lo:hi], ix["row"][lo:hi].long()
        lines.append(f"=== feature {f} | density {d[f]:.2e} ({hi - lo} patches) | max act {vals.max().item() if hi > lo else 0:.2f} "
                     f"| use in steering: sae:{inp.sae}:{f}")
        zf = torch.zeros(ix["N"])
        zf[r] = vals
        refs = torch.stack([A["text_idx"].long(), A["token_idx"].long()], 1)
        items = VA.feature_items(zf, refs, grid, files, inp.k if inp.k <= 10 else 10, grids=grids)
        shown.update({it["name"]: it["grid"] for it in items if "grid" in it})
        for n_, it in enumerate(items):
            lines.append(f"  [{it['act']:7.2f}] {it['name']} patch ({it['r']}, {it['c']})")
            rows.append([f, n_ + 1, round(it["act"], 3), it["name"], it["r"], it["c"]])
        if items:
            plots.append(VA.panel_figure(items, grid, f"feature {f}: top {len(items)} images (outlined = strongest patch, colour = activation over the picture)",
                                         site=A["meta"]["site"]))
        if hi > lo:
            plots.append(P.hist(vals.tolist(), f"feature {f}: activation histogram (nonzero, SAE input scale)", "activation", nbins=40))
        per[f] = {"density": float(d[f]), "examples": [{k_: v for k_, v in it.items() if k_ not in ("img", "heat")} for it in items]}
    table = P.table(["feature", "rank", "activation", "image", "patch row", "patch col"], rows)
    if A["meta"].get("dataset"):          # lets the UI add a "show" box to each row that pops the picture up with the patch outlined
        table["patch_show"] = VA.patch_show(A["meta"]["dataset"], grid or grids[0], 3, 4, 5, grids=shown, site=A["meta"]["site"])
    return {"text": "\n".join(lines), "table": table, "plots": plots, "data": per}


@tool("feature_browser", SAE_GROUP, "Feature browser",
      "Top activating examples (token in [[ ]]), activation histogram and logit-lens tokens for SAE features. "
      "On image models: the strongest pictures, with the feature as a map over them.",
      BrowseIn, long=True, kinds=KINDS)
def feature_browser(inp: BrowseIn, ctx):
    SESSION.require()
    sae = load_artifact(inp.sae, _dev())
    A = load_acts(inp.acts)
    notes: list[str] = []
    _check_match(sae, A["meta"], notes)
    ix = get_index(inp.sae, inp.acts, ctx)
    d = ix["density"]
    if A["meta"].get("modality") == "vision":
        return _vision_browser(inp, sae, A, ix, notes)
    if A["meta"].get("modality") == "picture":
        return _picture_browser(inp, A, ix, notes)
    if _picture():
        raise ValueError(f"artifact {inp.acts} holds a language model's activations: collect them on this image model")
    if inp.feature.strip():
        feats = [int(x) for x in re.split(r"[,\s]+", inp.feature.strip()) if x]
    else:
        band = ((d > 1e-5) & (d <= 1e-2)).nonzero().squeeze(-1)
        g = torch.Generator().manual_seed(int(time.time()) % 1000)
        feats = band[torch.randperm(len(band), generator=g)[:3]].tolist()
    bad = [f for f in feats if not 0 <= f < ix["n_feat"]]
    if bad:
        raise ValueError(f"features {bad} out of range 0..{ix['n_feat'] - 1}")
    tok = SESSION.tok
    W_U = SESSION.unembed.weight
    lines, rows, plots, per = list(notes), [], [], {}
    for f in feats:
        ex = _examples(ix, A, tok, f, inp.k, inp.ctx, inp.dedupe)
        lo, hi = ix["bounds"][f].item(), ix["bounds"][f + 1].item()
        vals = ix["val"][lo:hi]
        dec = sae.decoder_dir(f, model_space=True).to(W_U.device, W_U.dtype)
        with torch.no_grad():
            lg = (W_U @ dec).float().cpu()
        top = lg.topk(inp.n_logit_tokens); bot = (-lg).topk(inp.n_logit_tokens)
        up = [_clean(tok.decode([i])) for i in top.indices.tolist()]
        dn = [_clean(tok.decode([i])) for i in bot.indices.tolist()]
        lines.append(f"=== feature {f} | density {d[f]:.2e} ({hi - lo} tokens) | max act "
                     f"{vals.max().item() if hi > lo else 0:.2f} | use in steering: sae:{inp.sae}:{f}")
        for n_, e in enumerate(ex):
            lines.append(f"  [{e['activation']:7.2f}] {e['context']}")
            rows.append([f, n_ + 1, round(e["activation"], 3), e["context"], e["text_idx"]])
        lines.append("  promotes: " + " | ".join(up))
        lines.append("  suppresses: " + " | ".join(dn))
        if hi > lo:
            plots.append(P.hist(vals.tolist(), f"feature {f}: activation histogram (nonzero, SAE input scale)", "activation", nbins=40))
        per[f] = {"density": float(d[f]), "examples": ex, "promotes": up, "suppresses": dn}
    return {"text": "\n".join(lines), "table": P.table(["feature", "rank", "activation", "context", "text_idx"], rows),
            "plots": plots, "data": per}


# =====================================================================================
# 6. feature_search
# =====================================================================================
class SearchIn(_PictureIn):
    sae: int = Field(..., json_schema_extra={"choices": "artifacts:sae"})
    prompt: str = Field("Tom had 12 apples and gave away 5.", json_schema_extra={"multiline": True, "picture_default": "a red apple on a wooden table"})
    use_stack: bool = False
    top_per_token: int = Field(5, json_schema_extra=LM)
    top_total: int = Field(20, description="features shown in the heatmap / summed table")
    skip_first_token: bool = Field(True, description="exclude position 0 from sums and heatmap", json_schema_extra=LM)
    place: str = Field("", description="one place of the picture as row,col on the SAE's grid (blank = the whole picture)",
                       json_schema_extra=PICTURE)


def _picture_search(inp: SearchIn, sae, ctx):
    """feature_search on an image model: the strongest features of one prompt's picture, with their maps over it."""
    from PIL import Image

    from ..core import visacts as VA
    L, S = int(sae.cfg["layer"]), sae.cfg["site"]
    PA.check_sae(sae, L, S, f"SAE {inp.sae}")
    prompt = inp.prompt if SESSION.kind == "dit" or SESSION.is_text else ""
    X, R, info = _collect_pictures(inp, [prompt], L, S, inp.use_stack, ctx=ctx)
    with torch.no_grad():
        z = sae.encode(X[:, 0].float().to(sae.W_enc.device)).cpu()          # (steps * places, n_feat)
    h, w = info["grid"]
    steps = info["recorded"]
    maps = z.reshape(len(steps), h * w, -1)
    at = None
    if inp.place.strip():
        m = re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*", inp.place)
        if not m or not (int(m[1]) < h and int(m[2]) < w):
            raise ValueError(f"place must be row,col inside the {h}x{w} grid, got {inp.place!r}")
        at = int(m[1]), int(m[2])
    part = maps if at is None else maps[:, at[0] * w + at[1]:][:, :1]
    tot, by_step = part.sum((0, 1)), part.sum(1)                            # (n_feat,), (steps, n_feat)
    top = tot.topk(min(inp.top_total, int((tot > 0).sum()) or 1)).indices.tolist()
    picture = Image.fromarray(info["pictures"][0])
    items = []
    for f in top[:10]:
        k = int(by_step[:, f].argmax())
        m = maps[k, :, f]
        r, c = at or divmod(int(m.argmax()), w)
        items.append({"img": picture, "name": f"f{f} step {steps[k]}", "r": r, "c": c, "act": float(m[r * w + c]),
                      "heat": m.reshape(h, w).tolist()})
    where = "the whole picture" if at is None else f"place ({at[0]}, {at[1]})"
    plots = [VA.panel_figure(items, (h, w), f"SAE {inp.sae}: strongest features of {where} (layer {L} {S}, each at its strongest step)",
                             sub=_picture_subtitle((h, w))),
             P.heatmap(by_step[:, top].T.tolist(), [f"step {s}" for s in steps], [f"f{f}" for f in top],
                       f"SAE {inp.sae} features x steps (summed over places)", "step", "feature", colorscale="Magma",
                       height=max(300, 22 * len(top) + 120))]
    table = P.table(["feature", "summed act", "places active", "steer spec"],
                    [[f, round(tot[f].item(), 2), int((part[:, :, f] > 0).sum()), f"sae:{inp.sae}:{f}"] for f in top])
    text = (f"{h}x{w} places, steps {', '.join(map(str, steps))}, mean L0 {(z > 0).float().sum(-1).mean():.1f}. Top features of "
            f"{where} by summed activation: " + ", ".join(f"f{f} ({tot[f]:.1f})" for f in top[:8]))
    return {"text": text, "plots": plots, "table": table,
            "data": {"top_features": top, "summed": {str(f): float(tot[f]) for f in top}, "grid": [h, w], "steps": steps}}


@tool("feature_search", SAE_GROUP, "Feature search",
      "Run a prompt, encode its activations with an SAE: tokens x features heatmap and top features. "
      "On image models: each feature as a map over the picture.", SearchIn,
      kinds=KINDS)
def feature_search(inp: SearchIn, ctx):
    sae = load_artifact(inp.sae, _dev())
    if _picture():
        return _picture_search(inp, sae, ctx)
    L, S = int(sae.cfg["layer"]), sae.cfg["site"]
    _, cap, toks = forward(inp.prompt, use_stack=inp.use_stack, capture=[(L, S)])
    h = cap[(L, S)]                                   # (T, d)
    with torch.no_grad():
        z = sae.encode(h.to(sae.W_enc.device)).cpu()   # (T, n_feat)
    start = 1 if inp.skip_first_token and len(toks) > 1 else 0
    tot = z[start:].sum(0)
    top = tot.topk(min(inp.top_total, int((tot > 0).sum()) or 1)).indices.tolist()
    labels = [f"{i}:{_clean(t)}" for i, t in enumerate(toks)]
    hm = P.heatmap(z[start:, top].T.tolist(), labels[start:], [f"f{f}" for f in top],
                   f"SAE {inp.sae} features x tokens (layer {L} {S})", "token", "feature", colorscale="Magma",
                   height=max(300, 22 * len(top) + 120))
    rows = []
    for i, t in enumerate(toks):
        v, ix_ = z[i].topk(inp.top_per_token)
        rows.append([i, _clean(t), ", ".join(f"f{f}:{a:.1f}" for f, a in zip(ix_.tolist(), v.tolist()) if a > 0)])
    sums = P.table(["feature", "summed act", "tokens active", "steer spec"],
                   [[f, round(tot[f].item(), 2), int((z[start:, f] > 0).sum()), f"sae:{inp.sae}:{f}"] for f in top])
    text = (f"{len(toks)} tokens, mean L0 {(z > 0).float().sum(-1).mean():.1f}. Top features by summed activation: " +
            ", ".join(f"f{f} ({tot[f]:.1f})" for f in top[:8]))
    return {"text": text, "plots": [hm], "table": P.table(["pos", "token", "top features"], rows),
            "data": {"top_features": top, "summed": {str(f): float(tot[f]) for f in top}, "tokens": toks,
                     "summed_table": sums}}
