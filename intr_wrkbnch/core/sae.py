"""One SAE class for every source: trained here, uploaded, or from HF.

Stored layout (SAELens-compatible): a folder with
  cfg.json               {"d_in", "d_sae", "activation": relu|topk|jumprelu, "k", "input_scale",
                          "layer", "site", "model", ...}
  sae_weights.safetensors  W_enc (d_in, d_sae), b_enc (d_sae), W_dec (d_sae, d_in), b_dec (d_in)
                           [+ threshold (d_sae) for jumprelu]

Maths (x in model space):
  z     = act(((x * s) - b_dec) @ W_enc + b_enc)
  x_hat = (z @ W_dec + b_dec) / s          s = input_scale (1.0 if absent)
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


class SAE(torch.nn.Module):
    def __init__(self, W_enc, b_enc, W_dec, b_dec, cfg: dict, threshold=None):
        super().__init__()
        self.W_enc = torch.nn.Parameter(W_enc.float())
        self.b_enc = torch.nn.Parameter(b_enc.float())
        self.W_dec = torch.nn.Parameter(W_dec.float())
        self.b_dec = torch.nn.Parameter(b_dec.float())
        self.register_buffer("threshold", threshold.float() if threshold is not None else None)
        self.cfg = dict(cfg)
        self.cfg.setdefault("activation", "relu")
        self.cfg.setdefault("input_scale", 1.0)
        self.cfg["d_in"], self.cfg["d_sae"] = W_enc.shape

    # ---------- maths ----------
    @property
    def scale(self) -> float:
        return float(self.cfg.get("input_scale", 1.0))

    def encode_pre(self, x):
        return (x.float() * self.scale - self.b_dec) @ self.W_enc + self.b_enc

    def encode(self, x):
        pre = self.encode_pre(x.to(self.W_enc.device))
        a = self.cfg["activation"]
        if a == "topk":
            vals, idx = pre.topk(int(self.cfg["k"]), dim=-1)
            return torch.zeros_like(pre).scatter_(-1, idx, torch.relu(vals))
        if a == "jumprelu":
            return pre * (pre > self.threshold)
        return torch.relu(pre)

    def decode(self, z):
        return (z @ self.W_dec + self.b_dec) / self.scale

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    def decoder_dir(self, f: int, model_space: bool = True) -> torch.Tensor:
        """Decoder row for feature f. model_space=True divides by input_scale, so adding
        value * dir to the residual changes the feature's contribution by `value`."""
        d = self.W_dec[f].detach()
        return d / self.scale if model_space else d

    def describe(self) -> dict:
        return {k: self.cfg.get(k) for k in ("name", "layer", "site", "d_sae", "activation", "k")}

    # ---------- io ----------
    def save(self, folder: str | Path):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        t = {"W_enc": self.W_enc.detach().cpu().contiguous(), "b_enc": self.b_enc.detach().cpu(),
             "W_dec": self.W_dec.detach().cpu().contiguous(), "b_dec": self.b_dec.detach().cpu()}
        if self.threshold is not None:
            t["threshold"] = self.threshold.cpu()
        save_file(t, str(folder / "sae_weights.safetensors"))
        (folder / "cfg.json").write_text(json.dumps(self.cfg, indent=2))

    @classmethod
    def load(cls, folder: str | Path, device: str = "cpu") -> "SAE":
        """Loads this layout, SAELens folders, or a notebook state_dict (.pt) with
        encoder.weight / encoder.bias / decoder.weight / b_pre."""
        p = Path(folder)
        if p.is_file() and p.suffix in (".pt", ".pth"):
            return cls.from_state(torch.load(p, map_location="cpu", weights_only=True), {}).to(device)
        if (p / "ae.pt").exists():                       # dictionary_learning (Marks et al.) layout
            cfg = json.loads((p / "config.json").read_text()) if (p / "config.json").exists() else {}
            return cls.from_state(torch.load(p / "ae.pt", map_location="cpu", weights_only=True), cfg).to(device)
        cfg = json.loads((p / "cfg.json").read_text()) if (p / "cfg.json").exists() else {}
        wfile = next((f for f in [p / "sae_weights.safetensors", p / "params.safetensors"] if f.exists()), None)
        if wfile is None:
            wfile = next(p.glob("*.safetensors"), None)
        if wfile is None:
            npz = next(p.glob("*.npz"), None)
            if npz is None:
                raise FileNotFoundError(f"no SAE weights in {p}")
            import numpy as np
            t = {k: torch.from_numpy(v) for k, v in np.load(npz).items()}
        else:
            t = load_file(str(wfile))
        t = {k.lower() if k.lower() == "threshold" else k: v for k, v in t.items()}
        if cfg.get("kind") == "transcoder":
            return Transcoder(t["W_enc"], t["b_enc"], t["W_dec"], t["b_dec"], cfg, t["b_in"],
                              t.get("threshold"), t.get("W_skip")).to(device)
        if "encoder.weight" in t:
            return cls.from_state(t, cfg).to(device)
        if "threshold" in t and "activation" not in cfg:
            cfg["activation"] = "jumprelu"
        if cfg.get("activation_fn_str") == "topk" or cfg.get("architecture") == "topk":
            cfg["activation"] = "topk"
            cfg.setdefault("k", (cfg.get("activation_fn_kwargs") or {}).get("k"))
        if cfg.get("architecture") == "jumprelu":
            cfg["activation"] = "jumprelu"
        return cls(t["W_enc"], t["b_enc"], t["W_dec"], t["b_dec"], cfg, t.get("threshold")).to(device)

    @classmethod
    def from_state(cls, sd: dict, cfg: dict) -> "SAE":
        """Any known state-dict layout -> SAE:
          SAELens / ours        W_enc (d,n) b_enc W_dec (n,d) b_dec [threshold]
          SmolLM3 notebook      encoder.weight (n,d) encoder.bias decoder.weight (d,n) b_pre
          dictionary_learning   encoder.weight encoder.bias decoder.weight (d,n) b_dec [threshold scalar, k]
          EleutherAI sparsify   encoder.weight encoder.bias W_dec (n,d) b_dec    (cfg: activation topk, k)
        """
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        cfg = dict(cfg or {})
        tr = cfg.get("trainer") if isinstance(cfg.get("trainer"), dict) else None
        if tr:                                            # dictionary_learning config.json
            sub = str(tr.get("submodule_name", ""))
            site = next((s for s in ("resid_post", "resid_pre", "mlp_out", "attn_out") if s in sub), "resid_post")
            cfg = {"layer": tr.get("layer"), "site": site, "k": tr.get("k"), "dict_class": tr.get("dict_class"),
                   "lm_name": tr.get("lm_name")}
        if "W_enc" in sd:
            return cls(sd["W_enc"], sd["b_enc"], sd["W_dec"], sd["b_dec"], cfg,
                       sd.get("threshold", sd.get("log_threshold")))
        if "encoder.weight" not in sd:
            raise ValueError(f"unrecognised SAE tensors: {list(sd)[:8]}")
        W_enc, b_enc = sd["encoder.weight"].T, sd["encoder.bias"]
        n = W_enc.shape[1]
        if "W_dec" in sd:                                 # sparsify
            cfg.setdefault("activation", cfg.get("activation", "topk"))
            return cls(W_enc, b_enc, sd["W_dec"], sd["b_dec"], cfg)
        W_dec = sd["decoder.weight"].T
        if "b_pre" in sd:                                 # notebook
            return cls(W_enc, b_enc, W_dec, sd["b_pre"], cfg)
        thr = sd.get("threshold")                         # dictionary_learning
        if "k" in sd and not cfg.get("k"):
            cfg["k"] = int(sd["k"])
        if thr is not None and float(thr.float().max()) >= 0:
            cfg["activation"] = "jumprelu"                # BatchTopK inference = relu then global threshold
            thr = thr.float().flatten().expand(n).clone() if thr.numel() == 1 else thr
        else:
            thr = None
            cfg.setdefault("activation", "topk" if cfg.get("k") else "relu")
        return cls(W_enc, b_enc, W_dec, sd["b_dec"], cfg, thr)

    @classmethod
    def from_notebook_state(cls, sd: dict, cfg: dict) -> "SAE":
        """SmolLM3 notebook SAE / TopKSAE: encoder Linear(d,n), decoder Linear(n,d,bias=False), b_pre."""
        return cls(sd["encoder.weight"].T, sd["encoder.bias"], sd["decoder.weight"].T, sd["b_pre"], cfg)


class Transcoder(SAE):
    """Sparse transcoder: reads one site (usually mlp_in), writes another (usually mlp_out), possibly at a later layer.

      z     = act(((x_in * s_in) - b_in) @ W_enc + b_enc)
      y_hat = (z @ W_dec + b_dec [+ (x_in * s_in) @ W_skip]) / s_out      (W_skip = optional dense skip term)
    cfg: kind="transcoder", layer (input layer), in_site, out_layer (default = layer), out_site, input_scale (s_in),
    output_scale (s_out). cfg["site"] = in_site, so tools that encode activations of one site keep working.
    """

    def __init__(self, W_enc, b_enc, W_dec, b_dec, cfg: dict, b_in, threshold=None, W_skip=None):
        super().__init__(W_enc, b_enc, W_dec, b_dec, cfg, threshold)
        self.b_in = torch.nn.Parameter(b_in.float())
        self.W_skip = None if W_skip is None else torch.nn.Parameter(W_skip.float())      # (d_in, d_out)
        self.cfg["kind"] = "transcoder"
        self.cfg.setdefault("in_site", self.cfg.get("site", "mlp_in"))
        self.cfg.setdefault("out_site", "mlp_out")
        self.cfg["site"] = self.cfg["in_site"]
        if self.cfg.get("out_layer") is None:
            self.cfg["out_layer"] = self.cfg.get("layer")
        self.cfg["skip"] = W_skip is not None
        self.cfg.setdefault("output_scale", 1.0)
        self.cfg["d_out"] = W_dec.shape[1]

    @property
    def out_scale(self) -> float:
        return float(self.cfg.get("output_scale", 1.0))

    def encode_pre(self, x):
        return (x.float() * self.scale - self.b_in) @ self.W_enc + self.b_enc

    def skip_term(self, x):
        """(x_in * s_in) @ W_skip in the scaled output space (0 without a skip term)."""
        return 0.0 if self.W_skip is None else (x.to(self.W_skip.device).float() * self.scale) @ self.W_skip

    def decode(self, z, x=None):
        """x = the transcoder input; only needed when the transcoder has a skip term."""
        if self.W_skip is not None and x is None:
            raise ValueError("this transcoder has a skip term: decode needs the input x as well")
        return (z @ self.W_dec + self.b_dec + self.skip_term(x)) / self.out_scale

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z, x), z

    def decoder_dir(self, f: int, model_space: bool = True) -> torch.Tensor:
        d = self.W_dec[f].detach()
        return d / self.out_scale if model_space else d

    def describe(self) -> dict:
        keys = ("name", "kind", "layer", "in_site", "out_layer", "out_site", "skip", "d_sae", "activation", "k")
        return {k: self.cfg.get(k) for k in keys}

    def save(self, folder: str | Path):
        super().save(folder)
        folder = Path(folder)
        t = load_file(str(folder / "sae_weights.safetensors"))
        t["b_in"] = self.b_in.detach().cpu()
        if self.W_skip is not None:
            t["W_skip"] = self.W_skip.detach().cpu().contiguous()
        save_file(t, str(folder / "sae_weights.safetensors"))


_CACHE: dict[int, SAE] = {}


def load_artifact(aid: int, device: str | None = None, types: tuple = ("sae", "transcoder")) -> SAE:
    """Load (and cache) an SAE / transcoder artifact by id; types may also name "vae" (core.vae.VAE)."""
    from . import db
    from .session import SESSION
    o = _CACHE.get(aid)
    vae = o is not None and o.cfg.get("kind") == "vae"
    if o is None or (vae and "vae" not in types) or (not vae and types == ("vae",)):     # wrong type: refused by name
        a = db.get_artifact(aid, *types)
        if a["type"] == "vae":
            from .vae import VAE
            _CACHE[aid] = VAE.load(a["path"])
        else:
            _CACHE[aid] = SAE.load(a["path"])
        _CACHE[aid].cfg.setdefault("name", a["name"])
    return _CACHE[aid].to(device or SESSION.device).eval().requires_grad_(False)
