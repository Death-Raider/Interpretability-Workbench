"""A small variational autoencoder on the activations of one point of the model (docs/PLAN_1.3.md, docs/VAE.md).

  mu, logvar = encoder(x * s_in - b_in)          y_hat = (decoder(z) + b_out) / s_out

Same point: y is x. In -> out: x is read at one point, y at a later one (like a transcoder). The replacement uses z = mu.
linear_baseline() is the PCA (same point) or the best rank-d_lat linear map (in -> out) as the same kind of object, so that
every measurement treats both alike. Files: cfg.json + vae_weights.safetensors.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import torch
from safetensors.torch import load as load_bytes, load_file, save_file

from .coders import _scale, val_split

OUTLIER_X = 8.0           # as collect_aligned: tokens above this many times the median norm are attention sinks
ACTIVE_VAR = 0.01         # a latent unit is in use when Var(mu_i) over validation is above this
# measured results (the rest of cfg.json are facts about the VAE); they travel with a download
METRICS = ("val_explained_variance", "kl_nats", "active_units", "n_val", "heldout_explained_variance", "pca_explained_variance",
           "zero_explained_variance", "kl_replace", "kl_pca", "kl_zero", "rel_err_replace", "rel_err_pca", "rel_err_zero",
           "left_alone", "collapsed", "verdict", "n_heldout", "change_replace", "change_pca", "change_zero",
           "noise_err_replace", "noise_err_pca", "noise_err_zero")


class VAE(torch.nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.cfg["kind"] = "vae"
        self.cfg.setdefault("hidden", 0)
        self.cfg.setdefault("input_scale", 1.0)
        self.cfg.setdefault("output_scale", 1.0)
        d_in, d_out, n, h = (int(self.cfg[k]) for k in ("d_in", "d_out", "d_lat", "hidden"))
        L, seq, act = torch.nn.Linear, torch.nn.Sequential, torch.nn.GELU
        self.enc = seq(L(d_in, h), act()) if h else torch.nn.Identity()
        self.mu = L(h or d_in, n)
        self.logvar = L(h or d_in, n)
        self.dec = seq(L(n, h), act(), L(h, d_out)) if h else L(n, d_out)
        self.register_buffer("b_in", torch.zeros(d_in))
        self.register_buffer("b_out", torch.zeros(d_out))

    def encode_dist(self, x):
        h = self.enc(x.to(self.b_in.device).float() * self.cfg["input_scale"] - self.b_in)
        return self.mu(h), self.logvar(h).clamp(-30, 20)

    def encode(self, x):
        return self.encode_dist(x)[0]

    def decode(self, z, x=None):
        """x is accepted (and ignored) so that callers can treat this like a transcoder."""
        return (self.dec(z) + self.b_out) / self.cfg["output_scale"]

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    def describe(self) -> dict:
        keys = ("name", "kind", "layer", "in_site", "out_layer", "out_site", "d_lat", "hidden", "baseline")
        return {k: self.cfg.get(k) for k in keys}

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(folder / "vae_weights.safetensors"))
        (folder / "cfg.json").write_text(json.dumps(self.cfg, indent=2))

    @classmethod
    def load(cls, folder, device="cpu") -> "VAE":
        folder = Path(folder)
        v = cls(json.loads((folder / "cfg.json").read_text()))
        v.load_state_dict(load_file(str(folder / "vae_weights.safetensors")))
        return v.to(device)


FILES = ("cfg.json", "vae_weights.safetensors")
LIMITS = (1 << 20, 2 << 30)          # most bytes read of cfg.json and of the weights


def _saved_bytes(p: Path) -> list[bytes]:
    """cfg.json and the weights from a folder or zip, in its root or one folder down. A zip is read in memory: only these two
    members, nothing is unpacked and no name inside it is used as a path."""
    if p.is_dir():
        have = {f.relative_to(p).as_posix(): f.stat().st_size for pat in ("*", "*/*") for f in p.glob(pat) if f.is_file()}
        read = lambda n: (p / n).read_bytes()
    elif p.is_file() and zipfile.is_zipfile(p):
        z = zipfile.ZipFile(p)
        have = {i.filename: i.file_size for i in z.infolist()}
        read = z.read
    else:
        raise ValueError("it is not a folder or a zip file")
    try:
        dirs = sorted({n[:-len(FILES[0])] for n in have if n.split("/")[-1] == FILES[0] and n.count("/") <= 1}, key=len)
        pre = next((d for d in dirs if d + FILES[1] in have), None)
        if pre is None:
            gone = FILES[1] if dirs else FILES[0]
            raise ValueError(f"{gone} is missing")
        if any(have[pre + f] > most for f, most in zip(FILES, LIMITS)):
            raise ValueError("its files are too large")
        return [read(pre + f) for f in FILES]
    finally:
        if not p.is_dir():
            z.close()


def read_saved(path) -> VAE:
    """A VAE from a folder or a zip holding cfg.json and vae_weights.safetensors (the download of a vae artifact); anything else
    is refused in one sentence. Facts about the point (layer, sites, model) may be missing."""
    p = Path(path)
    try:
        raw = _saved_bytes(p)
        cfg, t = json.loads(raw[0]), load_bytes(raw[1])
        if not isinstance(cfg, dict) or cfg.get("kind") != "vae":
            raise ValueError(f"cfg.json does not say kind 'vae'")
        for k in ("d_in", "d_out", "d_lat", "hidden"):
            if type(cfg.get(k)) is not int or cfg[k] < (0 if k == "hidden" else 1):
                raise ValueError(f"cfg.json has no usable {k}")
        for k in ("input_scale", "output_scale"):
            if not float(cfg.get(k, 1.0)) > 0:
                raise ValueError(f"cfg.json has no usable {k}")
        with torch.device("meta"):                      # the sizes cfg states, without allocating any of them
            want = {k: tuple(v.shape) for k, v in VAE(cfg).state_dict().items()}
        if {k: tuple(v.shape) for k, v in t.items()} != want:
            raise ValueError("the weights do not have the names and sizes that cfg.json states")
        v = VAE(cfg)
        v.load_state_dict(t)
    except Exception as e:
        raise ValueError(f"{p.name!r} is not a saved VAE: {' '.join(str(e).split())[:200]}.") from None
    return v.eval().requires_grad_(False)


def zero_map(d_in: int, d_out: int) -> VAE:
    """A 'VAE' that always answers zero: the zeroed point, measured through the same path as the others."""
    v = VAE({"d_in": d_in, "d_out": d_out, "d_lat": 1, "outlier_norm": None})
    for p in v.parameters():
        torch.nn.init.zeros_(p)
    return v


def _split(N: int, g: torch.Generator, val_frac: float, ctx=None):
    """(training rows, validation rows): the first draw of the seeded generator, so a baseline gets the same rows."""
    perm = torch.randperm(N, generator=g)
    n_val = val_split(N, val_frac, ctx)
    return perm[n_val:], perm[:n_val]


def train_vae(x_in: torch.Tensor, y: torch.Tensor, d_lat: int, hidden: int = 512, beta: float = 0.3, warmup: float = 0.3,
              free_bits: float = 0.1, steps: int = 3000, lr: float = 1e-3, batch: int = 512, device: str = "cpu", ctx=None,
              seed: int = 0, val_frac: float = 0.05):
    """Returns (VAE on cpu, history, metrics). Loss = squared error in scaled space (summed over dimensions) + beta(t) * KL;
    free_bits: nats per latent dimension (on the batch mean) that cost nothing."""
    same = y is x_in
    N = len(x_in)
    g = torch.Generator().manual_seed(seed)                 # every random draw of the training comes from here
    ti, vi = _split(N, g, val_frac, ctx)
    s_in = _scale(x_in)
    s_out = s_in if same else _scale(y)
    X = x_in.to(device).float() * s_in
    Y = X if same else y.to(device).float() * s_out
    vae = VAE({"d_in": x_in.shape[1], "d_out": y.shape[1], "d_lat": int(d_lat), "hidden": int(hidden), "input_scale": s_in,
               "output_scale": s_out, "beta": beta, "free_bits": free_bits,
               "outlier_norm": OUTLIER_X * float(x_in.float().norm(dim=-1).median())})
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if p.dim() == 2 and not name.startswith("logvar"):
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) / p.shape[1] ** 0.5)
            else:
                p.zero_()
        vae.logvar.bias.fill_(-3.0)                         # start nearly deterministic: reconstruction is learnt first
    vae.to(device)
    tid = ti.to(device)
    vae.b_in.copy_(X[tid].mean(0))
    vae.b_out.copy_(Y[tid].mean(0))
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    Xv, Yv = X[vi.to(device)], Y[vi.to(device)]
    den = (Yv - Yv.mean(0)).pow(2).sum().clamp(min=1e-12)
    hist = {"step": [], "val_explained_variance": [], "kl_nats": [], "active_units": []}

    def dist(xs):                                           # xs is already scaled
        h = vae.enc(xs - vae.b_in)
        return vae.mu(h), vae.logvar(h).clamp(-30, 20)

    def kl_dims(mu, logvar):
        return (0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar)).mean(0)

    rng = range(steps)
    for s in (ctx.progress(rng, desc=f"train VAE ({d_lat})") if ctx else rng):
        b = tid[torch.randint(len(tid), (batch,), generator=g).to(device)]
        mu, logvar = dist(X[b])
        z = mu + (0.5 * logvar).exp() * torch.randn(mu.shape, generator=g).to(device)
        rec = (vae.dec(z) + vae.b_out - Y[b]).pow(2).sum(-1).mean()
        bt = beta * min(1.0, (s + 1) / max(1.0, warmup * steps))
        loss = rec + bt * kl_dims(mu, logvar).clamp(min=free_bits).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (s + 1) % max(1, steps // 20) == 0 or s == steps - 1:
            with torch.no_grad():
                mu, logvar = dist(Xv)
                hist["step"].append(s + 1)
                hist["val_explained_variance"].append(float(1 - (vae.dec(mu) + vae.b_out - Yv).pow(2).sum() / den))
                hist["kl_nats"].append(float(kl_dims(mu, logvar).sum()))
                hist["active_units"].append(int((mu.var(0, unbiased=False) > ACTIVE_VAR).sum()))
            if ctx:
                ctx.log(f"step {s + 1}: val explained variance {hist['val_explained_variance'][-1]:.4f}  "
                        f"KL {hist['kl_nats'][-1]:.2f} nats  active units {hist['active_units'][-1]}/{d_lat}")
    met = {k: hist[k][-1] for k in ("val_explained_variance", "kl_nats", "active_units")} if hist["step"] else {}
    met["n_val"] = int(len(vi))
    return vae.cpu().eval().requires_grad_(False), hist, met


@torch.no_grad()
def linear_baseline(x_in: torch.Tensor, y: torch.Tensor, d_lat: int, seed: int = 0, device: str = "cpu", val_frac: float = 0.05) -> VAE:
    """PCA of size d_lat (y is x_in) or reduced-rank regression x_in -> y, fitted on the rows train_vae trains on."""
    same = y is x_in or (x_in.shape == y.shape and torch.equal(x_in, y))
    ti, _ = _split(len(x_in), torch.Generator().manual_seed(seed), val_frac)
    d_in, d_out = x_in.shape[1], y.shape[1]
    s_in = _scale(x_in)
    s_out = s_in if same else _scale(y)
    chunks = ti.split(4096)

    def rows(t, i, s):
        return t[i].to(device).double() * s

    mx = sum(rows(x_in, i, s_in).sum(0) for i in chunks) / len(ti)
    my = mx if same else sum(rows(y, i, s_out).sum(0) for i in chunks) / len(ti)
    Sxx, Sxy = 0, 0
    for i in chunks:
        xc = rows(x_in, i, s_in) - mx
        Sxx = Sxx + xc.T @ xc
        if not same:
            Sxy = Sxy + xc.T @ (rows(y, i, s_out) - my)
    l, U = torch.linalg.eigh(Sxx.cpu())                     # ascending
    n = int(d_lat)
    W_enc, W_dec = torch.zeros(d_in, n, dtype=torch.float64), torch.zeros(n, d_out, dtype=torch.float64)
    if same:
        V = U.flip(1)[:, :n]
        r = V.shape[1]
        W_enc[:, :r], W_dec[:r] = V, V.T
    else:
        keep = l > l[-1] * 1e-9
        T = U[:, keep] / l[keep].sqrt()                     # whitens x
        P, S, Qt = torch.linalg.svd(T.T @ Sxy.cpu(), full_matrices=False)
        r = min(n, len(S))
        W_enc[:, :r], W_dec[:r] = T @ (P[:, :r] * S[:r]), Qt[:r]
    v = VAE({"d_in": d_in, "d_out": d_out, "d_lat": n, "hidden": 0, "input_scale": s_in, "output_scale": s_out,
             "baseline": "pca", "outlier_norm": OUTLIER_X * float(x_in.float().norm(dim=-1).median())})
    v.mu.weight.copy_(W_enc.T)
    v.mu.bias.zero_()
    v.logvar.weight.zero_()
    v.logvar.bias.fill_(-30.0)
    v.dec.weight.copy_(W_dec.T)
    v.dec.bias.zero_()
    v.b_in.copy_(mx)
    v.b_out.copy_(my)
    return v.eval().requires_grad_(False)
