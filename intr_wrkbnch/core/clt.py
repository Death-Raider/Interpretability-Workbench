"""Cross-layer transcoder (CLT; Ameisen et al. 2025, "Circuit tracing").

Layers L0..L1 (inclusive, R of them). A feature of source layer l reads that layer's MLP input and writes to the MLP
OUTPUT of every layer l' >= l inside the range:
  z_l      = topk_k( ((x_l * s_in[l]) - b_in[l]) @ W_enc[l] + b_enc[l] )          x_l = MLP input at layer l
  y_hat_l' = ( sum_{l <= l'} z_l @ W_dec[l][:, l' - l] + b_dec[l'] ) / s_out[l']    y_l' = MLP output at layer l'
W_dec[l] has shape (n, R - l_idx, d): decoder rows of one feature for every target layer. They are normalised TOGETHER
(sum over targets of |W_dec[l][f, t]|^2 = 1), so the norm split says which layers feature f writes to
(`write_share`). Artifact "clt": clt.safetensors + cfg.json (+ feat_stats.safetensors / texts.json for browsing).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .coders import val_split
from .session import SESSION


class CLT(torch.nn.Module):
    def __init__(self, W_enc, b_enc, b_in, W_dec, b_dec, cfg: dict):
        super().__init__()
        P = torch.nn.ParameterList
        self.W_enc = P([torch.nn.Parameter(w.float()) for w in W_enc])      # R x (d, n)
        self.b_enc = P([torch.nn.Parameter(b.float()) for b in b_enc])      # R x (n,)
        self.b_in = P([torch.nn.Parameter(b.float()) for b in b_in])        # R x (d,)
        self.W_dec = P([torch.nn.Parameter(w.float()) for w in W_dec])      # R x (n, R - i, d)
        self.b_dec = torch.nn.Parameter(b_dec.float())                      # (R, d)
        self.cfg = dict(cfg)
        self.cfg["layers"] = [int(l) for l in cfg["layers"]]
        self.cfg["d"], self.cfg["d_sae"] = W_enc[0].shape

    @property
    def layers(self) -> list[int]:
        return self.cfg["layers"]

    def sites(self, layer: int) -> tuple[str, str]:
        """(input site, output site) of a layer: the MLP's, unless the CLT of an image UNet names others."""
        return tuple(self.cfg.get("sites", {}).get(str(layer), ("mlp_in", "mlp_out")))

    def _i(self, layer: int) -> int:
        try:
            return self.layers.index(int(layer))
        except ValueError:
            raise ValueError(f"layer {layer} is not in this CLT (layers {self.layers[0]}-{self.layers[-1]})")

    def encode(self, layer: int, x):                        # x (..., d) model space -> z (..., n), TopK
        i = self._i(layer)
        xs = x.to(self.b_dec.device).float() * self.cfg["input_scales"][i]
        pre = (xs - self.b_in[i]) @ self.W_enc[i] + self.b_enc[i]
        v, idx = pre.topk(int(self.cfg["k"]), -1)
        return torch.zeros_like(pre).scatter_(-1, idx, torch.relu(v))

    def decode_to(self, target: int, zs: dict):
        """MLP output at `target` (model space) from {source layer: z}; sources after the target are ignored."""
        t = self._i(target)
        out = self.b_dec[t].expand(*next(iter(zs.values())).shape[:-1], -1)
        for l, z in zs.items():
            i = self._i(l)
            if i <= t:
                out = out + z.to(self.b_dec.device) @ self.W_dec[i][:, t - i]
        return out / self.cfg["output_scales"][t]

    def decoder_dir(self, source: int, f: int, target: int | None = None, model_space: bool = True):
        """Decoder row of feature f of `source` that writes to MLP output `target` (default: its own layer)."""
        i = self._i(source)
        t = i if target is None else self._i(target)
        d = self.W_dec[i][f, t - i].detach()
        return d / self.cfg["output_scales"][t] if model_space else d

    def write_share(self, source: int) -> torch.Tensor:
        """(n, R - i) per-target decoder norm share of every feature of `source` (rows sum to 1)."""
        nrm = self.W_dec[self._i(source)].detach().norm(dim=-1)
        return nrm / nrm.sum(1, keepdim=True).clamp(min=1e-12)

    def describe(self) -> dict:
        return {"kind": "clt", "layers": f"{self.layers[0]}-{self.layers[-1]}", "d_sae": self.cfg["d_sae"], "k": self.cfg["k"]}

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(folder / "clt.safetensors"))
        (folder / "cfg.json").write_text(json.dumps(self.cfg, indent=2))

    @classmethod
    def load(cls, folder, device="cpu") -> "CLT":
        folder = Path(folder)
        t = load_file(str(folder / "clt.safetensors"))
        cfg = json.loads((folder / "cfg.json").read_text())
        R = len(cfg["layers"])
        g = lambda name: [t[f"{name}.{i}"] for i in range(R)]
        return cls(g("W_enc"), g("b_enc"), g("b_in"), g("W_dec"), t["b_dec"], cfg).to(device)


_CACHE: dict[int, CLT] = {}


def load_clt(aid: int, device: str | None = None) -> CLT:
    from . import db
    if aid not in _CACHE:
        a = db.get_artifact(aid)
        if a["type"] != "clt":
            raise ValueError(f"artifact {aid} is type {a['type']!r}, not 'clt'")
        _CACHE[aid] = CLT.load(a["path"])
    return _CACHE[aid].to(device or SESSION.device).eval().requires_grad_(False)


def clt_sizes(R: int, d: int, n: int, batch: int) -> dict:
    """Parameter count and rough training footprint (bytes) of a CLT over R layers: weights + grads + Adam (16 B/param)
    plus a batch's activations (pre/z per layer, reconstruction per target, scaled inputs/targets)."""
    n_dec = R * (R + 1) // 2
    params = R * d * n + R * n + R * d + n_dec * n * d + R * d
    act = 4 * batch * (4 * R * n + 4 * R * d + R * d * 2)
    return {"params": params, "param_bytes": 16 * params, "act_bytes": act, "n_dec": n_dec}


def clt_step_flops(R: int, d: int, n: int, batch: int) -> float:
    """fwd + bwd ~ 3x the forward matmuls: encoders R*d*n and decoders n_dec*n*d per token."""
    return 6.0 * batch * (R * d * n + (R * (R + 1) // 2) * n * d)


def train_clt(Xin: torch.Tensor, Yout: torch.Tensor, n_feat: int, k: int, steps: int, lr: float = 1e-3,
              batch: int = 1024, device: str = "cuda", ctx=None, val_frac: float = 0.05, layers: list[int] | None = None,
              seed: int = 0):
    """Xin (N, R, d), Yout (N, R, d_out): MLP inputs / outputs of R consecutive layers (CPU fp16, streamed to the GPU per batch).
    Returns (CLT, history, metrics)."""
    N, R, d = Xin.shape
    d_out = Yout.shape[2]
    scale = lambda x: float(x.shape[-1] ** 0.5 / x[:2048].float().norm(dim=-1).mean())
    s_in = [scale(Xin[:, i]) for i in range(R)]
    s_out = [scale(Yout[:, i]) for i in range(R)]
    sin_t = torch.tensor(s_in, device=device)[None, :, None]
    sout_t = torch.tensor(s_out, device=device)[None, :, None]
    g = torch.Generator().manual_seed(seed)                 # every random draw of the training comes from here
    perm = torch.randperm(N, generator=g)
    n_val = val_split(N, val_frac, ctx)
    vi, ti = perm[:n_val], perm[n_val:]
    W_dec = []
    for i in range(R):
        w = torch.randn(n_feat, R - i, d_out, generator=g)
        W_dec.append(w / w.flatten(1).norm(dim=1)[:, None, None])
    sample = ti[:4096]
    mk = lambda t: t.to(device).requires_grad_()
    P = {"W_enc": [mk(torch.randn(d, n_feat, generator=g) / d ** 0.5) for _ in range(R)],
         "b_enc": [mk(torch.zeros(n_feat)) for _ in range(R)],
         "b_in": [mk(Xin[sample, i].float().mean(0) * s_in[i]) for i in range(R)],
         "W_dec": [mk(w) for w in W_dec],
         "b_dec": mk(Yout[sample].float().mean(0) * torch.tensor(s_out)[:, None])}
    flat = [p for v in P.values() for p in (v if isinstance(v, list) else [v])]
    opt = torch.optim.Adam(flat, lr=lr)
    fired = torch.zeros(R, n_feat, dtype=torch.bool, device=device)
    hist = {"fvu_mean": [], "dead_frac": []}

    def fwd(xb):                                            # xb (B, R, d) scaled -> (B, R, d), zs
        out = P["b_dec"].expand(xb.shape[0], -1, -1).clone()
        zs = []
        for i in range(R):
            pre = (xb[:, i] - P["b_in"][i]) @ P["W_enc"][i] + P["b_enc"][i]
            v, idx = pre.topk(k, -1)
            z = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(v))
            zs.append(z)
            out[:, i:] = out[:, i:] + (z @ P["W_dec"][i].view(n_feat, -1)).view(-1, R - i, d_out)
        return out, zs

    def batch_of(idx):
        return (Xin[idx].to(device).float() * sin_t, Yout[idx].to(device).float() * sout_t)

    @torch.no_grad()
    def val_fvu():
        num, den, tot = torch.zeros(R, device=device), torch.zeros(R, device=device), torch.zeros(R, d_out, device=device)
        for j in range(0, len(vi), 1024):                   # two passes: mean, then squared errors
            tot += batch_of(vi[j:j + 1024])[1].sum(0)
        mu = tot / len(vi)
        for j in range(0, len(vi), 1024):
            xb, yb = batch_of(vi[j:j + 1024])
            yh, _ = fwd(xb)
            num += (yh - yb).pow(2).sum((0, 2))
            den += (yb - mu).pow(2).sum((0, 2))
        return (num / den).tolist()

    rng = range(steps)
    for s in (ctx.progress(rng, desc="train CLT") if ctx else rng):
        xb, yb = batch_of(ti[torch.randint(len(ti), (batch,), generator=g)])
        yh, zs = fwd(xb)
        loss = (yh - yb).pow(2).sum((1, 2)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():                               # keep each feature's concatenated decoder at unit norm
            for Wd in P["W_dec"]:
                gd = Wd.grad
                gd -= (gd * Wd).sum((1, 2), keepdim=True) * Wd
        opt.step()
        with torch.no_grad():
            for Wd in P["W_dec"]:
                Wd /= Wd.flatten(1).norm(dim=1).clamp(min=1e-8)[:, None, None]
            for i, z in enumerate(zs):
                fired[i] |= (z > 0).any(0)
        if (s + 1) % max(1, steps // 20) == 0 or s == steps - 1:
            f = val_fvu()
            hist["fvu_mean"].append(sum(f) / R)
            hist["dead_frac"].append(float((~fired).float().mean()))
            if ctx:
                ctx.log(f"step {s + 1}: val FVU per layer {[round(v, 3) for v in f]}  never-fired {hist['dead_frac'][-1]:.1%}")
            fired.zero_()
    f = val_fvu()
    cfg = {"k": k, "layers": layers or list(range(R)), "input_scales": s_in, "output_scales": s_out}
    c = lambda v: [p.detach().cpu() for p in v]
    clt = CLT(c(P["W_enc"]), c(P["b_enc"]), c(P["b_in"]), c(P["W_dec"]), P["b_dec"].detach().cpu(), cfg)
    return clt, hist, {"val_fvu_per_layer": f, "val_fvu_mean": sum(f) / R, "val_explained_variance_per_layer": [1 - v for v in f],
                       "never_fired_last_window": hist["dead_frac"][-1], "n_val": int(n_val)}


class LayerView:
    """One source layer of a CLT as a dictionary of MLP-input features, so tools written for an SAE (graph helpers) accept it."""

    def __init__(self, clt: CLT, layer: int):
        self.clt, self.layer = clt, int(layer)
        self.W_enc = clt.W_enc[clt._i(layer)]
        self.cfg = {"layer": self.layer, "site": "mlp_in", "name": f"CLT L{self.layer}"}

    def encode(self, x):
        return self.clt.encode(self.layer, x)

    def decoder_dir(self, f: int, model_space: bool = True):
        return self.clt.decoder_dir(self.layer, f, None, model_space)
