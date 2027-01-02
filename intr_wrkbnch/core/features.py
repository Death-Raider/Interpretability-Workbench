"""One interface over the three kinds of dictionary feature (SAE, transcoder, CLT), for feature reports and scans.

A Coder knows where it reads and writes, how to get activations, what one feature writes into the output, and which
stack edit sets a feature to a value. Everything is in model space.
"""
from __future__ import annotations

import torch

from .gen import last_logits
from .hooks import Intervention, tc_sites
from .session import SESSION


class Coder:
    """kind = 'sae' | 'transcoder' | 'clt'. For a CLT, `layer` is the source layer of the features."""

    def __init__(self, aid: int, layer: int | None = None):
        from . import db
        a = db.get_artifact(aid)
        self.aid, self.kind, self.name = aid, a["type"], a["name"]
        if self.kind == "clt":
            from .clt import load_clt
            self.m = load_clt(aid)
            L = self.m.layers[0] if layer is None or layer < 0 else int(layer)
            self.m._i(L)
            self.layer = L
            self.in_key = (L, self.m.sites(L)[0])
            targets = [t for t in self.m.layers if t >= L]
            self.sources = [l for l in self.m.layers if l <= targets[-1]]
            self.out_keys = [(t, self.m.sites(t)[1]) for t in targets]
        elif self.kind in ("sae", "transcoder"):
            from .sae import load_artifact
            self.m = load_artifact(aid)
            if self.kind == "transcoder" or self.m.cfg.get("kind") == "transcoder":
                self.kind = "transcoder"
                li, si, lo, so = tc_sites(self.m)
                self.in_key, self.out_keys, self.layer = (li, si), [(lo, so)], li
            else:
                c = self.m.cfg
                site = c.get("site") or "resid_post"
                self.layer = int(c.get("layer", 0))
                self.in_key = (self.layer, site)
                self.out_keys = [self.in_key]
        else:
            raise ValueError(f"artifact {aid} is a {self.kind}: expected an SAE, a transcoder or a CLT")

    @property
    def n_features(self) -> int:
        return int(self.m.cfg["d_sae"])

    def keys(self) -> list[tuple[int, str]]:
        """Every (layer, site) that must be captured."""
        extra = [(l, self.m.sites(l)[0]) for l in self.sources] if self.kind == "clt" else []
        return list(dict.fromkeys([self.in_key, *extra, *self.out_keys]))

    def encode(self, x):
        x = x.to(SESSION.device).float()
        return self.m.encode(self.layer, x) if self.kind == "clt" else self.m.encode(x)

    def reconstruct(self, cap: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """cap {key: (N, d)} -> [(true output, reconstruction)] for every output key."""
        dev = SESSION.device
        if self.kind == "clt":
            zs = {l: self.m.encode(l, cap[(l, self.m.sites(l)[0])].to(dev).float()) for l in self.sources}
            return [(cap[k].to(dev).float(), self.m.decode_to(k[0], zs)) for k in self.out_keys]
        x = cap[self.in_key].to(dev).float()
        z = self.m.encode(x)
        y = cap[self.out_keys[0]].to(dev).float()
        return [(y, self.m.decode(z, x) if self.kind == "transcoder" else self.m.decode(z))]

    def write_dir(self, f: int, out_index: int = 0) -> torch.Tensor:
        if self.kind == "clt":
            return self.m.decoder_dir(self.layer, f, self.out_keys[out_index][0])
        return self.m.decoder_dir(f)

    def clamp(self, f: int, value: float, keep_sink: bool = True, label: str = "") -> Intervention:
        p = {"feature": int(f), "value": float(value), "keep_sink": keep_sink}
        label = label or f"{self.kind} #{self.aid} F{f} = {value:g}"
        if self.kind == "clt":
            return Intervention("clt_clamp", self.layer, self.out_keys[0][1], "all", {**p, "clt": self.m, "source_layer": self.layer}, label)
        if self.kind == "transcoder":
            return Intervention("tc_clamp", self.out_keys[0][0], self.out_keys[0][1], "all", {**p, "tc": self.m}, label)
        return Intervention("sae_clamp", self.layer, self.in_key[1], "all", {**p, "sae": self.m}, label)


@torch.no_grad()
def per_text_activations(coder: Coder, texts: list[str], batch_size: int = 16) -> torch.Tensor:
    """(N texts, n_features): each feature's mean activation over a text's tokens, first token left out."""
    n = len(texts)
    out = torch.zeros(n, coder.n_features)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    step = max(batch_size, 1) * 4
    for a in range(0, n, step):
        ids = order[a:a + step]
        _, caps = last_logits([texts[i] for i in ids], True, None, batch_size, capture=[coder.in_key])
        for idx, mask, cap in caps:
            h = cap[coder.in_key]
            for j, i in enumerate(idx):
                real = mask[j].nonzero().squeeze(-1)[1:]
                if not len(real):
                    real = mask[j].nonzero().squeeze(-1)
                out[ids[i]] = coder.encode(h[j, real]).float().mean(0).cpu()
    return out


def separating_features(coder: Coder, harmful: torch.Tensor, harmless: torch.Tensor, k: int) -> list[int]:
    """The k features whose per-text mean activation differs most between the classes (difference / pooled spread)."""
    sd = ((harmful.var(0) + harmless.var(0)) / 2).sqrt()
    score = (harmful.mean(0) - harmless.mean(0)) / (sd + 1e-6)
    live = ((harmful > 0).float().mean(0) + (harmless > 0).float().mean(0)) > 0.1      # fires in a real share of texts
    score = torch.where(live, score, torch.zeros_like(score))
    return [int(f) for f in score.abs().topk(min(k, len(score))).indices if score[f] != 0]
