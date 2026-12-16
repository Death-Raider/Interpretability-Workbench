"""Canonical (real Schur-like) form of the fitted rotations: the 2D invariant planes of R with their angles, the fixed axes, and
the 3D / 4D invariant subspaces the UI draws as spheres.

An orthogonal R is block diagonal in some orthonormal basis: planes (u_k, v_k) on which R rotates by theta_k
(R u = cos u + sin v, R v = -sin u + cos v), and axes it fixes (+1) or flips (-1).  We get that basis without scipy: R is normal,
so R and the Hermitian matrix  H = (R + R^T)/2 + i c (R - R^T)/2  share eigenvectors; eigh(H) gives an orthonormal complex basis,
and a complex eigenvector v (eigenvalue e^{i theta}, theta > 0) gives the plane (sqrt2 Re v, -sqrt2 Im v).

A 3D invariant subspace = plane k plus one fixed axis w_k: R acts on it as a true 3D rotation about w_k by theta_k.  Held-out
states are projected onto it (A's state, s R A, and B's real state), each normalised to the unit sphere.
Artifact files (added next to the originals, never replacing them): planes.npz (U_l, V_l, W_l float16 (K, d), theta_l) and
spheres.json (angles, decoded tokens, projected points)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PLANES_K = 8                 # planes stored per layer
FILES = ("planes.npz", "spheres.json")
_C = 0.6180339887498949      # irrational weight that separates theta from -theta in H


def nearest_orthogonal(R: np.ndarray) -> np.ndarray:
    """Polar factor: the orthogonal matrix closest to R (the stored float16 R is only orthogonal to ~1e-3)."""
    U, _, Vh = np.linalg.svd(np.asarray(R, np.float64))
    return U @ Vh


def _orth_rows(M: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(M.T)
    return Q.T


def canonical(R, tol: float = 1e-7) -> dict:
    """R (d, d) orthogonal. Returns {theta (n,) in (0, pi] sorted descending, U, V (n, d) plane bases, fixed (nf, d), flipped (nm, d),
    resid (max ||R x - lambda x|| over the eigenvectors used)}.  2n + nf + nm = d."""
    R = np.asarray(R, np.float64)
    d = R.shape[0]
    Cs, Ks = (R + R.T) / 2, (R - R.T) / 2
    w, V = np.linalg.eigh(Cs + 1j * _C * Ks)
    RV = R @ V
    lam = np.einsum("ij,ij->j", V.conj(), RV)
    resid = float(np.abs(RV - V * lam).max())
    im = lam.imag
    cx = np.where(im > tol)[0]
    cx = cx[np.argsort(-np.angle(lam[cx]))]
    a, b = V[:, cx].real, V[:, cx].imag
    U = a.T.copy()
    Vv = -b.T.copy()
    for k in range(len(cx)):                      # exact orthonormal pair per plane (a, b are orthogonal with equal norm up to rounding)
        u = U[k] / np.linalg.norm(U[k])
        v = Vv[k] - (Vv[k] @ u) * u
        U[k], Vv[k] = u, v / np.linalg.norm(v)
    real = np.where(np.abs(im) <= tol)[0]

    def basis(idx):
        if len(idx) == 0:
            return np.zeros((0, d))
        M = np.hstack([V[:, idx].real, V[:, idx].imag])
        Uq, S, _ = np.linalg.svd(M, full_matrices=False)
        return Uq[:, S > 0.5].T

    fixed = basis(real[lam[real].real > 0])
    flipped = basis(real[lam[real].real <= 0])
    return {"theta": np.angle(lam[cx]), "U": U, "V": Vv, "fixed": fixed, "flipped": flipped, "resid": resid}


def reconstruct(dec: dict) -> np.ndarray:
    """R from its planes and axes: sum_k cos(t)(uu^T + vv^T) + sin(t)(v u^T - u v^T)  +  F F^T  -  G G^T."""
    U, V, th = dec["U"], dec["V"], dec["theta"]
    d = U.shape[1] if len(U) else dec["fixed"].shape[1]
    R = np.zeros((d, d))
    for u, v, t in zip(U, V, th):
        R += math.cos(t) * (np.outer(u, u) + np.outer(v, v)) + math.sin(t) * (np.outer(v, u) - np.outer(u, v))
    F, G = dec["fixed"], dec["flipped"]
    return R + F.T @ F - G.T @ G


def top_planes(dec: dict, k: int = PLANES_K) -> dict:
    """The k most rotated planes, each with a fixed axis w (distinct where there are enough).  w_exact False = no fixed axis exists
    (the smallest-angle plane's first vector stands in: R rotates it only by a small angle)."""
    n = len(dec["theta"])
    k = min(k, n)
    F = dec["fixed"]
    d = dec["U"].shape[1]
    W, exact = np.zeros((k, d)), []
    for i in range(k):
        if len(F):
            W[i], ok = F[i % len(F)], True
        else:
            W[i], ok = dec["U"][-1], False
        exact.append(ok)
    return {"theta": dec["theta"][:k], "U": dec["U"][:k], "V": dec["V"][:k], "W": W, "w_exact": exact,
            "n_planes": n, "n_fixed": int(len(F)), "n_flipped": int(len(dec["flipped"]))}


def _unit(x: np.ndarray):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12), n[..., 0]


def project(basis: np.ndarray, X: np.ndarray, Xm: np.ndarray, Y: np.ndarray):
    """basis (m, d) orthonormal rows. Returns unit-sphere coordinates (n, 3 or 4) of A, mapped A and B, and the mean fraction of
    A's / B's norm that lies in the subspace."""
    cA, nA = _unit(X @ basis.T)
    cM, _ = _unit(Xm @ basis.T)
    cB, nB = _unit(Y @ basis.T)
    return cA, cM, cB, float(np.mean(nA / np.maximum(np.linalg.norm(X, axis=1), 1e-12))), float(np.mean(nB / np.maximum(np.linalg.norm(Y, axis=1), 1e-12)))


def layer_points(tp: dict, X: np.ndarray, Xm: np.ndarray, Y: np.ndarray) -> dict:
    """3D points per plane and 4D points per neighbouring plane pair for one layer (all float64 inputs, n samples)."""
    pts, cover, p4 = [], [], []
    for k in range(len(tp["theta"])):
        E = np.stack([tp["U"][k], tp["V"][k], tp["W"][k]])
        cA, cM, cB, fa, fb = project(E, X, Xm, Y)
        pts.append(np.round(np.concatenate([cA, cM, cB], 1), 3).tolist())
        cover.append([round(fa, 4), round(fb, 4)])
    for k in range(len(tp["theta"]) - 1):
        E = np.stack([tp["U"][k], tp["V"][k], tp["U"][k + 1], tp["V"][k + 1]])
        cA, cM, cB, _, _ = project(E, X, Xm, Y)
        p4.append(np.round(np.concatenate([cA, cM, cB], 1), 3).tolist())
    return {"pts": pts, "cover": cover, "p4": p4}


def save_planes(folder: Path, per_layer: dict, meta: dict):
    """per_layer: {layer: {"tp": top_planes dict, "points": layer_points dict, "tokens": [...]}}; writes planes.npz + spheres.json."""
    arrs = {}
    layers = {}
    for l, e in per_layer.items():
        tp = e["tp"]
        arrs[f"U_{l}"], arrs[f"V_{l}"], arrs[f"W_{l}"] = (tp[x].astype(np.float16) for x in ("U", "V", "W"))
        arrs[f"theta_{l}"] = tp["theta"].astype(np.float32)
        layers[str(l)] = {"theta": [round(float(t), 5) for t in tp["theta"]], "deg": [round(math.degrees(float(t)), 2) for t in tp["theta"]],
                          "w_exact": tp["w_exact"], "n_planes": tp["n_planes"], "n_fixed": tp["n_fixed"], "n_flipped": tp["n_flipped"],
                          "tokens": e.get("tokens"), **e["points"]}
    np.savez(folder / "planes.npz", **arrs)
    (folder / "spheres.json").write_text(json.dumps({"version": 1, **meta, "layers": layers}), encoding="utf-8")


def load_spheres(folder: Path):
    p = Path(folder) / "spheres.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
