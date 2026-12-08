"""Rotation maps between hidden states: the maths behind fit_rotation and the artifact reader used by the UI.

One orthogonal matrix R and one global scale s per layer, fitted by orthogonal Procrustes:  y ~ s * R x  (column vectors;
the code keeps states as rows, so  Yhat = s * X @ R.T).  R = U V^T where  Y^T X = U S V^T,  s = tr(S) / ||X||_F^2.
When there are fewer samples than dimensions (n < d) the SVD only fixes R on the span of the data; the rest of R is
completed with the orthogonal map CLOSEST TO THE IDENTITY (polar factor of the leftover block), not an arbitrary
completion, so that directions the data never visited are left alone instead of scrambled.

Artifact type "rotation" = a folder: R.npz (R_<layer> float16 (d, d), s float32 (n_layers,), mu_a_<l>/mu_b_<l> if centred),
metrics.json (per layer), config.json.  The `view` helpers below turn one R into small pooled matrices for the 3D tiles and
the inspector heatmaps (never the full d x d matrix over HTTP unless block = 1).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from . import db

ANGLE_BINS = 36                      # histogram of rotation angles over [0, 180] degrees


# ------------------------------------------------------------------------------------------------ the fit
def fit_procrustes(X: torch.Tensor, Y: torch.Tensor, centre: bool = False):
    """X, Y: (n, d) float32 (A states, B states of the same inputs). Returns R (d, d), s, mx (d,), my (d,), info."""
    n, d = X.shape
    mx = X.mean(0) if centre else torch.zeros(d)
    my = Y.mean(0) if centre else torch.zeros(d)
    Xc, Yc = X - mx, Y - my
    M = Yc.T @ Xc                                             # sum_i y_i x_i^T
    U, S, Vh = torch.linalg.svd(M)
    tol = float(S[0]) * 1e-6 if float(S[0]) > 0 else 0.0
    r = int((S > tol).sum())
    Q, P = U[:, :r], Vh[:r].T                                 # data subspaces: R maps span(P) onto span(Q)
    R = Q @ P.T
    if r < d:                                                 # complete on the complements, as close to identity as possible
        I = torch.eye(d)
        W = (I - Q @ Q.T) @ (I - P @ P.T)
        A, _, Bh = torch.linalg.svd(W)
        R = R + A[:, :d - r] @ Bh[:d - r]
    s = float(S.sum() / (Xc ** 2).sum().clamp(min=1e-12))
    ortho = float((R.T @ R - torch.eye(d)).abs().max())
    return R, s, mx, my, {"rank": r, "n": n, "ortho_err": ortho}


def apply_map(R: torch.Tensor, s: float, mx: torch.Tensor, my: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    return s * (X - mx) @ R.T + my


def random_rotation(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Q, Rr = torch.linalg.qr(torch.randn(d, d, generator=g))
    return Q * torch.sign(torch.diagonal(Rr))


def _norm_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _scores(Yhat: torch.Tensor, Y: torch.Tensor) -> dict:
    """Retrieval accuracy (cosine nearest neighbour among the held-out targets), mean cosine, relative error, R^2."""
    a, b = _norm_rows(Yhat), _norm_rows(Y)
    sim = a @ b.T
    match = float((sim.argmax(1) == torch.arange(len(Y))).float().mean())
    cos = float((a * b).sum(-1).mean())
    rel = float(((Yhat - Y).norm(dim=-1) / Y.norm(dim=-1).clamp(min=1e-8)).mean())
    ss = float(((Y - Y.mean(0)) ** 2).sum())
    r2 = 1.0 - float(((Yhat - Y) ** 2).sum()) / max(ss, 1e-12)
    return {"match": match, "cos": cos, "rel_err": rel, "r2": r2}


def heldout_metrics(R, s, mx, my, Xh: torch.Tensor, Yh: torch.Tensor, seed: int = 0, cap: int = 1500) -> dict:
    """Held-out scores of the fitted map and the two baselines (identity map, a random rotation with the same scale)."""
    if len(Xh) > cap:
        idx = torch.randperm(len(Xh), generator=torch.Generator().manual_seed(seed))[:cap]
        Xh, Yh = Xh[idx], Yh[idx]
    d = Xh.shape[1]
    out = {"n_heldout": int(len(Xh)), "chance": 1.0 / max(1, len(Xh))}
    out["map"] = _scores(apply_map(R, s, mx, my, Xh), Yh)
    out["identity"] = _scores(Xh, Yh)
    Qr = random_rotation(d, seed + 17)
    out["random"] = _scores(apply_map(Qr, s, mx, my, Xh), Yh)
    return out


def rotation_summary(R: torch.Tensor) -> dict:
    """Distance from identity, angle histogram of R's eigenvalues, and the directions that rotate most."""
    d = R.shape[0]
    dist = float((R - torch.eye(d)).norm() / math.sqrt(2 * d))
    ang = torch.linalg.eigvals(R).angle().abs() * (180 / math.pi)
    hist = torch.histc(ang, bins=ANGLE_BINS, min=0, max=180).tolist()
    sym = (R + R.T) / 2 - torch.eye(d)                        # eigenvalues cos(theta) - 1: the most negative = rotated most
    ev, vec = torch.linalg.eigh(sym)
    top = [{"value": float(ev[i]), "angle_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, 1 + float(ev[i])))))),
            "vector": vec[:, i]} for i in range(min(6, d))]
    return {"dist_identity": dist, "angle_hist": hist, "top_dirs": top,
            "mean_angle_deg": float(ang.mean())}


# ------------------------------------------------------------------------------------------------ artifact IO
def save_artifact(folder: Path, Rs: dict, scales: dict, mus: dict, metrics: dict, config: dict, n_layers: int):
    folder.mkdir(parents=True, exist_ok=True)
    arrs = {f"R_{l}": R.numpy().astype(np.float16) for l, R in Rs.items()}
    s = np.zeros(n_layers, dtype=np.float32)
    for l, v in scales.items():
        s[l] = v
    arrs["s"] = s
    for l, (ma, mb) in mus.items():
        arrs[f"mu_a_{l}"], arrs[f"mu_b_{l}"] = ma.numpy().astype(np.float16), mb.numpy().astype(np.float16)
    np.savez(folder / "R.npz", **arrs)
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")


class RotationArtifact:
    """Read side: R per layer, metrics, pooled views."""

    def __init__(self, aid: int):
        a = db.get_artifact(aid)
        if a["type"] != "rotation":
            raise ValueError(f"artifact {aid} is a {a['type']}, not a rotation")
        self.id, self.folder, self.meta = aid, Path(a["path"]), a["meta"]
        self.metrics = json.loads((self.folder / "metrics.json").read_text(encoding="utf-8"))
        self.config = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        self._npz = self.folder / "R.npz"            # opened per call (a held-open file blocks deleting the artifact on Windows)

    def layers(self) -> list[int]:
        with np.load(self._npz) as z:
            return sorted(int(k[2:]) for k in z.files if k.startswith("R_"))

    def R(self, layer: int) -> torch.Tensor:
        with np.load(self._npz) as z:
            key = f"R_{layer}"
            if key not in z.files:
                raise ValueError(f"layer {layer} was not fitted in this rotation (fitted: {sorted(int(k[2:]) for k in z.files if k.startswith('R_'))})")
            return torch.from_numpy(z[key].astype(np.float32))

    def scale(self, layer: int) -> float:
        with np.load(self._npz) as z:
            return float(z["s"][layer])


_THUMB: dict[int, dict] = {}


def pool(M: torch.Tensor, block: int) -> torch.Tensor:
    """Mean over block x block cells (adaptive, so d need not be divisible)."""
    d = M.shape[0]
    n = max(1, min(d, math.ceil(d / max(1, block))))
    if n == d:
        return M
    return torch.nn.functional.adaptive_avg_pool2d(M[None, None], n)[0, 0]


def thumbs(aid: int, size: int = 48) -> dict:
    """{layer: {"rmi": size x size pooled |R-I|, "r": size x size pooled |R|}} for the 3D tiles (cached per artifact)."""
    key = (aid, size)
    if key not in _THUMB:
        ra = RotationArtifact(aid)
        out = {}
        for l in ra.layers():
            R = ra.R(l)
            I = torch.eye(R.shape[0])
            out[l] = {"rmi": pool((R - I).abs(), math.ceil(R.shape[0] / size)).tolist(), "r": pool(R.abs(), math.ceil(R.shape[0] / size)).tolist()}
        _THUMB[key] = out
    return _THUMB[key]


def forget(aid: int):
    for k in [k for k in _THUMB if k[0] == aid]:
        _THUMB.pop(k)


def view(aid: int, layer: int, kind: str = "rmi", block: int = 8) -> dict:
    """Pooled heatmap of one layer's R: kind 'r' (signed R), 'rmi' (signed R - I), 'abs' (|R - I|)."""
    R = RotationArtifact(aid).R(layer)
    I = torch.eye(R.shape[0])
    M = {"r": R, "rmi": R - I, "abs": (R - I).abs()}.get(kind)
    if M is None:
        raise ValueError("kind must be r, rmi or abs")
    Z = pool(M, block)
    return {"layer": layer, "kind": kind, "block": block, "n": int(Z.shape[0]), "d": int(R.shape[0]), "z": Z.tolist()}


def compare(aid: int, a: int, b: int, block: int = 8) -> dict:
    """R_a^T R_b (identity where the two layers' maps agree) pooled, plus its distance from identity."""
    ra = RotationArtifact(aid)
    Ra, Rb = ra.R(a), ra.R(b)
    P = Ra.T @ Rb
    d = P.shape[0]
    Z = pool(P, block)
    return {"a": a, "b": b, "block": block, "n": int(Z.shape[0]), "d": d, "z": Z.tolist(),
            "dist_identity": float((P - torch.eye(d)).norm() / math.sqrt(2 * d))}
