"""ModelSession: one loaded HF causal LM, shared by every tool.

Load from an HF repo id, an HF URL, or a local folder (an uploaded zip is
extracted to a folder first). Gives architecture-agnostic access to the
decoder layers, the final norm and the unembedding so tools never hard-code
`model.model.layers`.
"""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # Xet stalls on this network


from .hfcache import resolve_local


def parse_hf_ref(src: str) -> str:
    """'https://huggingface.co/Qwen/Qwen3-0.6B/tree/main' -> 'Qwen/Qwen3-0.6B'."""
    src = src.strip()
    m = re.match(r"https?://(?:www\.)?huggingface\.co/(?:datasets/)?([^/]+/[^/?#]+)", src)
    return m.group(1) if m else src


# (layers path, final-norm path, embed path) for common families
_ARCH_PATHS = [
    ("model.layers", "model.norm", "model.embed_tokens"),            # llama/qwen/mistral/gemma/smollm
    ("transformer.h", "transformer.ln_f", "transformer.wte"),        # gpt2
    ("gpt_neox.layers", "gpt_neox.final_layer_norm", "gpt_neox.embed_in"),  # pythia
    ("model.decoder.layers", "model.decoder.final_layer_norm", "model.decoder.embed_tokens"),  # opt
]


SUPPORTED_HINT = ("Supported: text causal LMs (Llama, Qwen, Mistral, Gemma, SmolLM, GPT-2, Pythia, OPT and "
                  "similar) whose decoder layers are a list at a known path (see README). Not supported: diffusion, "
                  "image/audio models, plain MLPs, encoder-only models and models that need trust_remote_code.")


def _get(obj, path):
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


@dataclass
class ModelSession:
    model: torch.nn.Module | None = None
    tok: object | None = None
    source: str | None = None
    device: str = "cpu"
    dtype: torch.dtype = torch.bfloat16
    lock: threading.RLock = field(default_factory=threading.RLock)
    _paths: tuple | None = None

    # ---------- loading ----------
    def load(self, source: str, device: str | None = None, dtype: str = "bfloat16"):
        shown = ref = parse_hf_ref(source)
        ref, shown = resolve_local(ref)       # a complete copy in the HF cache is loaded from disk, never re-downloaded
        device = device or os.environ.get("WB_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        with self.lock:
            # Build the new model first and swap only on success, so a failed load keeps the current one.
            try:
                tok = AutoTokenizer.from_pretrained(ref, clean_up_tokenization_spaces=False)
            except Exception as e:
                raise ValueError(
                    f"Could not load a text tokenizer for {ref!r} ({type(e).__name__}). "
                    f"This workbench needs a causal language model with a tokenizer. {SUPPORTED_HINT}") from e
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            dt = getattr(torch, dtype)
            try:
                # eager attention so attention weights can be returned
                model = AutoModelForCausalLM.from_pretrained(
                    ref, dtype=dt, attn_implementation="eager").to(device).eval()
            except Exception as e:
                raise ValueError(
                    f"{ref!r} could not be loaded as a causal language model ({type(e).__name__}: {str(e)[:200]}). "
                    f"{SUPPORTED_HINT}") from e
            paths = None
            for cand in _ARCH_PATHS:
                try:
                    _get(model, cand[0])
                    paths = cand
                    break
                except AttributeError:
                    continue
            if paths is None:
                found = ", ".join(n for n, _ in list(model.named_children())[:6])
                raise ValueError(
                    f"Unsupported architecture: {type(model).__name__} has no decoder-layer list at any known path "
                    f"({', '.join(p[0] for p in _ARCH_PATHS)}); its top-level modules are: {found}. {SUPPORTED_HINT}")
            self.unload()
            self.tok, self.dtype, self.model, self._paths = tok, dt, model, paths
            self.device, self.source = device, shown
            from .conditions import invalidate_original_copy
            invalidate_original_copy()
            self._track_activity()
            try:                            # trace now, under the lock, so the UI never has to wait for a running job
                from .structure import structure
                structure()
            except Exception as e:          # only the 3D view needs it: the endpoint retries and reports the error
                print(f"structure trace failed: {type(e).__name__}: {e}")
        return self.info()

    # ---------- live activity (which layer is computing right now; drives the scene's layer glow) ----------
    ACT = {"layer": None, "t": 0.0, "forwards": 0}

    def _track_activity(self):
        """Tiny pre-hooks: remember the layer about to run and count forward passes (layer 0 = a new pass)."""
        import time
        act = ModelSession.ACT

        def mk(i):
            def pre(mod, args):
                act["layer"], act["t"] = i, time.time()
                if i == 0:
                    act["forwards"] += 1
            return pre
        for i, L in enumerate(self.layers):
            L.register_forward_pre_hook(mk(i))

    def activity(self) -> dict:
        import time
        a = ModelSession.ACT
        return {"layer": a["layer"], "age": round(time.time() - a["t"], 3) if a["t"] else None,
                "forwards": a["forwards"], "n_layers": self.n_layers if self.model is not None else 0}

    def unload(self):
        self.model = None
        self.tok = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def require(self):
        if self.model is None:
            raise RuntimeError("No model loaded. Run 'load_model' first.")

    # ---------- structure ----------
    @property
    def layers(self):
        self.require()
        return _get(self.model, self._paths[0])

    @property
    def final_norm(self):
        return _get(self.model, self._paths[1])

    @property
    def embed(self):
        return _get(self.model, self._paths[2])

    @property
    def unembed(self):
        return self.model.get_output_embeddings()

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def d_model(self) -> int:
        return self.model.config.hidden_size

    def info(self) -> dict:
        if self.model is None:
            return {"loaded": False}
        c = self.model.config
        return {
            "loaded": True,
            "source": self.source,
            "class": type(self.model).__name__,
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "n_heads": getattr(c, "num_attention_heads", None),
            "n_kv_heads": getattr(c, "num_key_value_heads", None),
            "vocab": getattr(c, "vocab_size", None),
            "params_M": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1),
        }

    # ---------- helpers ----------
    def encode(self, texts: str | list[str], max_length: int | None = None):
        single = isinstance(texts, str)
        enc = self.tok([texts] if single else texts, return_tensors="pt", padding=True,
                       truncation=max_length is not None, max_length=max_length)
        return enc.to(self.device)

    def tokens(self, text: str) -> list[str]:
        ids = self.tok(text)["input_ids"]
        return [self.tok.decode([i]) for i in ids]

    def logits_from_resid(self, h: torch.Tensor) -> torch.Tensor:
        """Logit lens: final norm + unembedding applied to a residual vector."""
        out = self.unembed(self.final_norm(h))
        sc = getattr(self.model.config, "logits_scaling", None)      # Granite divides its logits by a constant
        return out / sc if sc else out

    def module_for(self, layer: int, site: str) -> torch.nn.Module:
        """resid_post/resid_pre -> decoder layer; attn_out -> attention block; mlp_out -> MLP block."""
        L = self.layers[layer]

        def first(obj, names):
            return next((getattr(obj, n) for n in names if hasattr(obj, n)), None)

        found = None
        if site in ("resid_post", "resid_pre"):
            return L
        if site == "attn_out":
            found = first(L, ("self_attn", "attn", "attention"))
        elif site in ("mlp_out", "mlp_in"):     # mlp_in = the MLP's input (after the pre-MLP norm), a pre-hook
            found = first(L, ("mlp", "feed_forward", "block_sparse_moe", "moe"))
        elif site == "attn_heads":     # input of the attention output projection: (.., n_heads*head_dim)
            found = first(self.module_for(layer, "attn_out"), ("o_proj", "c_proj", "dense", "out_proj"))
        elif site == "mlp_neurons":    # input of the MLP down projection: (.., d_mlp)
            found = first(self.module_for(layer, "mlp_out"), ("down_proj", "c_proj", "dense_4h_to_h", "fc2", "w2"))
        if found is None:
            raise ValueError(f"Unknown site {site!r} for {type(L).__name__}")
        return found

    @property
    def n_heads(self) -> int:
        return self.model.config.num_attention_heads

    @property
    def head_dim(self) -> int:
        c = self.model.config
        return getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads

    def site_dim(self, site: str) -> int:
        if site == "attn_heads":
            return self.n_heads * self.head_dim
        if site == "mlp_neurons":
            return self.module_for(0, "mlp_neurons").in_features
        return self.d_model


SESSION = ModelSession()
