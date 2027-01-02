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
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # Xet stalls on this network


from .hfcache import read_json, resolve_local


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
    ("model.language_model.layers", "model.language_model.norm", "model.language_model.embed_tokens"),  # llava/gemma4 VLMs
]


SUPPORTED_HINT = ("Supported: text causal LMs (Llama, Qwen, Mistral, Gemma, SmolLM, GPT-2, Pythia, OPT and "
                  "similar) whose decoder layers are a list at a known path (see README), and LLaVA-style "
                  "vision-language models (InternVL, Qwen-VL, Gemma 4 too; see docs/VISION.md). Not supported: diffusion, audio models, "
                  "plain MLPs, encoder-only models and models that need trust_remote_code.")


# sites of a UNet unit; the language-model names work as aliases
UNET_SITES = ("block_in", "block_out", "res_out", "res_neurons", "attn_out", "attn_heads", "skip_in")
TEXT_SITES = ("cross_out", "ff_out")          # and these, on a text-guided UNet's units with attention
UNET_ALIASES = {"resid_pre": "block_in", "resid_post": "block_out", "mlp_out": "res_out", "mlp_neurons": "res_neurons"}

# diffusers model classes that are not supported yet -> the release that is planned to bring them
_PLANNED = {"VQModel": "1.3", "Transformer2DModel": "1.4",
            "DiTTransformer2DModel": "1.4", "SD3Transformer2DModel": "1.4", "FluxTransformer2DModel": "1.4",
            "PixArtTransformer2DModel": "1.4"}


def find_unet(ref: str) -> tuple[str, dict] | None:
    """(subfolder, config) when `ref` is a diffusers UNet2DModel, or a pipeline with a text-guided UNet2DConditionModel; None
    when it is not a diffusers model at all."""
    sub, cfg = "", read_json(ref, "config.json")
    if cfg is None:
        if read_json(ref, "model_index.json") is None:
            return None
        sub, cfg = "unet", read_json(ref, "unet/config.json")
        if cfg is None:
            raise ValueError(f"{ref!r} is a diffusers pipeline without a UNet. Supported: unconditional pixel UNets "
                             "(UNet2DModel), e.g. google/ddpm-cifar10-32. DiT and text encoders are planned for 1.4.")
    cls = cfg.get("_class_name")
    if cls is None:
        return None
    if cls == "UNet2DConditionModel":
        if not sub:
            raise ValueError(f"{ref!r} is a UNet2DConditionModel alone: load the whole pipeline folder (with model_index.json, "
                             "text_encoder, tokenizer, vae and scheduler)")
    elif cls != "UNet2DModel":
        when = f"it is planned for {_PLANNED[cls]}" if cls in _PLANNED else "it is not planned yet"
        raise ValueError(f"{ref!r} is a diffusers {cls}, which is not supported: {when}. Supported: unconditional pixel "
                         "UNets (UNet2DModel), e.g. google/ddpm-cifar10-32.")
    return sub, cfg


def _get(obj, path):
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


MODEL_FILES = (".safetensors", ".gguf")


def _model_file(source: str) -> Path | None:
    """The path when `source` is an existing .safetensors / .gguf file (opened view-only)."""
    p = source.strip().strip('"')
    return Path(p).expanduser().resolve() if p.lower().endswith(MODEL_FILES) and Path(p).expanduser().is_file() else None


def _keep_all_positions(model):
    """Gemma 4: when only the last logits are wanted (always so in generate), transformers gives the later layers, which share
    keys and values, only the last token. Hooks and position edits count tokens from the start of the prompt: keep them all."""
    for m in model.modules():
        if hasattr(m, "_maybe_slice_kv_shared_inputs"):
            m._maybe_slice_kv_shared_inputs = lambda h, per_layer, pos, mask, *a, **k: (h, per_layer, pos, mask)


@dataclass
class ModelSession:
    model: torch.nn.Module | None = None
    tok: object | None = None
    source: str | None = None
    device: str = "cpu"
    dtype: torch.dtype = torch.bfloat16
    lock: threading.RLock = field(default_factory=threading.RLock)
    _paths: tuple | None = None
    _pixels: object | None = None
    _ph_cache: object | None = None     # (processor, image placeholder text)
    processor: object | None = None     # vision-language models: the AutoProcessor (tok is its tokenizer)
    image: object | None = None         # the active PIL image; each <image> in a prompt becomes its tokens
    image_name: str | None = None
    image_version: int = 0              # bumped by every set_image (incl. clearing): clients key image caches on it
    _units: list | None = None          # image UNets and VAEs: the units the workbench calls layers (core/diffusion.py)
    _pipe: object | None = None         # text-guided UNets: tokenizer, text encoder and VAE (core/text_unet.Pipe)
    _skips: list | None = None
    scheduler_config: dict | None = None
    part: str | None = None             # model files: the part shown
    _file: dict | None = None           # model files: header summary (kind "file", model is a core.modelfile.ModelFile)
    _dit: dict | None = None            # text-to-image transformers (core/dit.py): parts, blocks on the GPU, grid

    # ---------- loading ----------
    def load(self, source: str, device: str | None = None, dtype: str = "bfloat16", run: bool = False):
        """run: load a single image VAE or text-to-image model file so that it can run; otherwise a model file is opened view-only."""
        path = _model_file(source)
        if path is not None:
            if not run:
                return self._load_file(path)
            from . import dit, image_vae
            device = device or os.environ.get("WB_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
            with self.lock:
                if dit.is_dit_file(path):
                    return self._load_dit(path, device, dtype)
                return self._load_image_vae(str(path), lambda: image_vae.load_file(path, dtype), device)
        shown = ref = parse_hf_ref(source)
        ref, shown = resolve_local(ref)       # a complete copy in the HF cache is loaded from disk, never re-downloaded
        device = device or os.environ.get("WB_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        with self.lock:
            # Build the new model first and swap only on success, so a failed load keeps the current one.
            from . import image_vae
            vae = image_vae.find(ref)
            if vae is not None:
                return self._load_image_vae(shown, lambda: image_vae.load_folder(ref, *vae, dtype), device)
            unet = find_unet(ref)          # before any tokenizer work
            if unet is not None:
                return self._load_unet(ref, shown, unet, device, dtype)
            try:
                vlm = getattr(AutoConfig.from_pretrained(ref), "vision_config", None) is not None
            except Exception:
                vlm = False
            processor = None
            try:
                if vlm:
                    from transformers import AutoProcessor
                    processor = AutoProcessor.from_pretrained(ref)
                    tok = processor.tokenizer
                else:
                    tok = AutoTokenizer.from_pretrained(ref, clean_up_tokenization_spaces=False)
            except Exception as e:
                tv = " Qwen-VL / InternVL / Gemma-3+ processors need `pip install torchvision` (video processor)." \
                    if vlm and "torchvision" in f"{e} {type(e).__name__}".lower() else ""
                raise ValueError(
                    f"Could not load a text tokenizer for {ref!r} ({type(e).__name__}).{tv} "
                    f"This workbench needs a causal language model with a tokenizer. {SUPPORTED_HINT}") from e
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            dt = getattr(torch, dtype)
            had, model = self.model is not None, None
            try:
                # eager attention so attention weights can be returned
                cls = AutoModelForCausalLM
                if vlm:
                    from transformers import AutoModelForImageTextToText as cls
                model = cls.from_pretrained(ref, dtype=dt, attn_implementation="eager")
                self._make_room(model, device)
                model = model.to(device).eval()
                _keep_all_positions(model)
            except Exception as e:
                model = None                # a half-moved model must not keep GPU memory
                gone = " The previous model was already unloaded to make room: load a model again." if had and self.model is None else ""
                raise ValueError(
                    f"{ref!r} could not be loaded as a causal language model ({type(e).__name__}: {str(e)[:200]}). "
                    f"{SUPPORTED_HINT}{gone}") from e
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
            self.processor = processor
            self.image = self.image_name = None
            self.image_version += 1
            self._pixels = None
            if processor is not None:
                model.register_forward_pre_hook(self._supply_pixels, with_kwargs=True)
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

    def _make_room(self, model, device):
        if str(device).startswith("cuda") and self.model is not None and self._file is None:
            # Keeping the old model until the new one works needs room for both. On a small GPU there is
            # none (a CUDA out-of-memory can leave the GPU unusable until restart), so free the old one first.
            need = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
            free, _ = torch.cuda.mem_get_info()
            if need * 1.15 > free:
                print(f"load: {need / 2**30:.1f} GiB needed, {free / 2**30:.1f} GiB free: unloading the current model first")
                self.unload()

    def _load_unet(self, ref: str, shown: str, found: tuple, device: str, dtype: str):
        try:
            from diffusers import UNet2DConditionModel, UNet2DModel
        except ImportError as e:
            raise ValueError(f"{shown!r} is an image UNet: pip install interpretability-workbench[diffusion]") from e
        from .diffusion import build_units
        sub, cfg = found
        dt = torch.float16 if dtype == "float16" else torch.float32       # bfloat16 is the text default, not a request
        cls, pipe = UNet2DModel, None
        if cfg["_class_name"] == "UNet2DConditionModel":
            from . import text_unet
            text_unet.check_config(cfg)
            cls = UNet2DConditionModel
            if dtype != "float32" and str(device).startswith("cuda"):     # a float32 SD UNet does not fit 4 GB
                dt = torch.float16
        had, model = self.model is not None, None
        try:
            if cls is UNet2DConditionModel:
                pipe = text_unet.load(ref, dt)
            model = cls.from_pretrained(ref, torch_dtype=dt, low_cpu_mem_usage=False,
                                                **({"subfolder": sub} if sub else {}))
            self._make_room(model, device)
            model = model.to(device).eval()
            units, skips = build_units(model)
        except Exception as e:
            model = None
            gone = " The previous model was already unloaded to make room: load a model again." if had and self.model is None else ""
            raise ValueError(f"{shown!r} could not be loaded as an image UNet ({type(e).__name__}: {str(e)[:300]}).{gone}") from e
        sched = read_json(ref, "scheduler_config.json") or read_json(ref, "scheduler/scheduler_config.json") or {}
        self.unload()
        self.model, self.dtype, self.device, self.source = model, dt, device, shown
        self._units, self._skips, self.scheduler_config, self._paths = units, skips, sched, None
        self._pipe = pipe
        self.image_version += 1
        self._track_activity()
        try:
            from .structure import structure
            structure()
        except Exception as e:
            print(f"structure trace failed: {type(e).__name__}: {e}")
        return self.info()

    def _load_image_vae(self, shown: str, make, device: str):
        """make() builds the model on the CPU (from a folder or from one file)."""
        had, model = self.model is not None, None
        try:
            from .image_vae import build_units
            model = make()
            self._make_room(model, device)
            model = model.to(device).eval()
            units = build_units(model)
        except Exception as e:
            model = None
            gone = " The previous model was already unloaded to make room: load a model again." if had and self.model is None else ""
            hint = " pip install interpretability-workbench[diffusion]" if isinstance(e, ImportError) else ""
            raise ValueError(f"{shown!r} could not be loaded as an image VAE ({type(e).__name__}: {str(e)[:400]}).{hint}{gone}") from e
        self.unload()
        self.model, self.dtype, self.device, self.source = model, next(model.parameters()).dtype, device, shown
        self._units, self._skips, self.scheduler_config, self._paths = units, [], None, None
        self.image_version += 1
        self._track_activity()
        try:
            from .structure import structure
            structure()
        except Exception as e:
            print(f"structure trace failed: {type(e).__name__}: {e}")
        return self.info()

    def _load_dit(self, path: Path, device: str, dtype: str):
        """A text-to-image or text-to-video model file (Qwen-Image 2.1, MOSS-Image, LTX 2.5, MiniMax H3); its text encoder,
        VAE and (H3) LoRA are found beside it (core/dit.py)."""
        name = "a text-to-image model"
        try:
            from . import dit
            from .modelfile import ModelFile
            family = dit.family_of(ModelFile(str(path)))
            name = family.name
            parts = dit.find_parts(path)
            if parts["missing"]:
                raise ValueError("; ".join(parts["missing"]))
            dt = getattr(torch, dtype)
            model = dit.build(path, device, dt, parts)      # on the CPU, so a failure keeps the current model
        except Exception as e:
            hint = " pip install interpretability-workbench[diffusion]" if isinstance(e, ImportError) else ""
            raise ValueError(f"{path.name!r} could not be loaded as {name} ({type(e).__name__}: {str(e)[:400]}).{hint}") from e
        self.unload()
        self.model, self.dtype, self.device, self.source = model.to(device), dt, device, str(path)
        self._paths = (family.blocks, family.norm, family.embed)
        grid = family.grid(256, family.frames) if family.video else (16, 16)
        self._dit = {"family": family, "parts": parts, "blocks_on_gpu": 0, "grid": grid}
        self.image_version += 1
        self._track_activity()
        dit._place()
        dit._hold()
        try:
            from .structure import structure
            structure()
        except Exception as e:
            print(f"structure trace failed: {type(e).__name__}: {e}")
        return self.info()

    # ---------- model files, view only (docs/MODEL_FILES.md) ----------
    def _load_file(self, path: Path) -> dict:
        from .modelfile import ModelFile
        with self.lock:
            mf = None
            try:
                mf = ModelFile(str(path))
                parts, formats = mf.parts(), mf.formats()
                head = {"file_kind": mf.file_kind, "arch": mf.arch, "size_gb": round(mf.size / 1e9, 2), "formats": formats,
                        "parts": parts, "params_M": round(mf.numel() / 1e6, 1), "d_model": None,
                        "dtype": max(formats, key=formats.get) if formats else None}
                if parts and mf.file_kind != "lora":       # the width: what the first attention weight takes in
                    names = [n for g in mf.blocks(parts[0]["id"])[0]["groups"] if g["name"] == "attn" for n in g["tensors"]]
                    head["d_model"] = next((int(mf.shape(n)[1]) for n in names if len(mf.shape(n)) == 2), None)
            except Exception as e:
                if mf is not None:
                    mf.close()
                raise ValueError(f"{path.name} could not be opened as a model file ({type(e).__name__}: {str(e)[:300]})") from e
            self.unload()
            self.model, self._file, self.source, self.device, self._paths = mf, head, str(path), "disk", None
            self.part = parts[0]["id"] if parts else None
            self.image_version += 1          # also what tells two opened files apart in caches
            self._clear_activity()
            from .conditions import invalidate_original_copy
            invalidate_original_copy()
        return self.info()

    def set_part(self, part: str) -> dict:
        with self.lock:
            if self._file is None:
                raise ValueError("parts belong to model files: open a .safetensors or .gguf file first")
            ids = [p["id"] for p in self._file["parts"]]
            if part not in ids:
                raise ValueError(f"no part {part!r}: this file has {', '.join(ids) or 'no repeated blocks'}")
            self.part = part
            self._clear_activity()
        return self.info()

    def view_only(self, what: str | None = None) -> RuntimeError:
        """The error for anything that would need to run an open model file."""
        name = Path(str(self.source)).name
        return RuntimeError(f"{what} needs a model that can run; {name} is open for viewing only" if what
                            else f"view only: {name} can be looked at but not run")

    def _clear_activity(self):
        act = ModelSession.ACT
        for k in ("step", "n_steps", "vis", "proj", "phase", "vforwards"):
            act.pop(k, None)
        act.update(layer=None, t=0.0)

    # ---------- image UNets and VAEs ----------
    @property
    def kind(self) -> str:
        """"lm" (also when nothing is loaded) | "vlm" | "unet" | "image_vae" | "dit" | "file" (view only)."""
        if self.model is None:
            return "lm"
        if self._file is not None:
            return "file"
        if self._dit is not None:
            return "dit"
        if self._units is not None:
            return "image_vae" if self._units[0].meta["stage"] == "enc" else "unet"
        return "vlm" if self.is_vlm else "lm"

    @property
    def dit_name(self) -> str:
        """What a loaded kind "dit" model is, for messages."""
        return f"text-to-{'video' if self._dit and self._dit['family'].video else 'image'} transformer"

    @property
    def is_text(self) -> bool:
        """The loaded model is a text-guided image UNet (kind "unet")."""
        return self._pipe is not None

    @property
    def has_units(self) -> bool:
        """The layers are units (image UNet or image VAE)."""
        return self._units is not None

    def unet_units(self) -> list[dict]:
        self.require()
        return [dict(u.meta) for u in self._units or []]

    def canon_site(self, site: str) -> str:
        return UNET_ALIASES.get(site, site) if self.has_units else site

    def head_dim_at(self, layer: int) -> int:
        if not self.has_units:
            return self.head_dim
        return self.site_dim("attn_heads", layer) // self.layers[layer].meta["heads"]

    def unit_of(self, module_path: str) -> int:
        """The unit a module path belongs to; 0 for modules outside every unit (conv_in, time embedding, ...)."""
        return next((i for i, u in enumerate(self._units or []) for p in u.paths.values()
                     if module_path == p or module_path.startswith(p + ".")), 0)

    def _unet_module(self, layer: int, site: str) -> torch.nn.Module:
        u = self.layers[layer]
        site = self.canon_site(site)
        if ("ff_out" if site == "ff_in" else site) not in u.meta["sites"]:      # ff_in: what the unit's MLP reads
            raise ValueError(f"unit {layer} ({u.meta['label']}) has no site {site!r}: it has {', '.join(u.meta['sites'])}")
        if site in ("block_in", "skip_in"):
            return u.first
        if site == "block_out":
            return u.last
        if site in ("res_out", "res_neurons"):
            return u.resnet.conv2
        if site == "cross_out":
            return u.block.attn2.to_out[0]
        if site in ("ff_in", "ff_out"):
            return u.block.ff
        return u.attn_proj

    # ---------- live activity (which layer is computing right now; drives the scene's layer glow) ----------
    ACT = {"layer": None, "t": 0.0, "forwards": 0}

    def _track_activity(self):
        """Tiny pre-hooks: remember the layer about to run and count forward passes (layer 0 = a new pass)."""
        import time
        act = ModelSession.ACT

        def mk(i):
            def pre(mod, args):
                act["layer"], act["t"] = i, time.time()
                if "phase" in act:
                    act["phase"], act["proj"], act["vis"] = "lm", False, None
                if i == 0 and not units:
                    act["forwards"] += 1
            return pre
        units = self.has_units
        for i, L in enumerate(self.layers):
            (L.first if units else L).register_forward_pre_hook(mk(i))
        if units:                                            # one pass is one call of the whole model, not "unit 0 ran"
            def count(mod, args):
                act["forwards"] += 1
            # an image VAE is never called as a whole: its passes are the encoder's and the decoder's
            for m in (self.model.encoder, self.model.decoder) if self.kind == "image_vae" else (self.model,):
                m.register_forward_pre_hook(count)
        for k in ("step", "n_steps"):
            act.pop(k, None)
        for k in ("vis", "proj", "phase", "vforwards"):      # keys of an earlier vision-language model must not leak into a text model
            act.pop(k, None)
        if self.is_vlm:                                      # image pass: vision blocks in order, then the projector, then the decoder layers
            try:
                def mkv(k):
                    def pre(mod, args):
                        act.update(layer=None, vis=k, proj=False, phase="vis", t=time.time())
                        if k == 0:
                            act["vforwards"] = act.get("vforwards", 0) + 1
                    return pre

                def prep(mod, args):
                    act.update(layer=None, vis=None, proj=True, phase="proj", t=time.time())
                for k, L in enumerate(self.vision_layers):
                    L.register_forward_pre_hook(mkv(k))
                self.projector.register_forward_pre_hook(prep)
                act.update(vis=None, proj=False, phase="lm", vforwards=0)
            except Exception as e:                           # the image-pass glow is cosmetic: never fail a model load for it
                print(f"vision activity hooks skipped: {type(e).__name__}: {e}")

    def activity(self) -> dict:
        import time
        a = ModelSession.ACT
        out = {"layer": a["layer"], "age": round(time.time() - a["t"], 3) if a["t"] else None,
               "forwards": a["forwards"], "n_layers": self.n_layers if self.model is not None else 0}
        if "phase" in a:                     # vision-language models only: where the image pass is (vision block / projector / decoder)
            out.update(vis=a.get("vis"), proj=bool(a.get("proj")), phase=a["phase"], vforwards=a.get("vforwards", 0))
        if "step" in a:                      # image UNets, while sampling
            out.update(step=a["step"], n_steps=a.get("n_steps"))
        return out

    def unload(self):
        if self._file is not None:
            from . import structure
            self.model.close()               # releases the file: Windows locks mapped files
            self._file = self.part = None
            structure._CACHE.clear()
        if self._dit is not None:
            from . import dit, structure
            self._dit = self._paths = None
            dit.reset()
            structure._CACHE.clear()
        self.model = None
        self.tok = None
        self.processor = None
        if self.image is not None:
            self.image_version += 1
        self.image = self.image_name = self._pixels = self._ph_cache = None
        if self._units is not None:
            from . import diffusion, image_vae, lora, structure
            lora.drop_images()
            self._units = self._skips = self.scheduler_config = self._pipe = None
            diffusion.reset()
            image_vae.reset()
            structure._CACHE.clear()
        from .conditions import invalidate_original_copy
        invalidate_original_copy()
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def require(self):
        if self.model is None:
            raise RuntimeError("No model loaded. Run 'load_model' first.")
        if self._file is not None:
            raise self.view_only()

    # ---------- structure ----------
    @property
    def layers(self):
        self.require()
        return self._units if self._units is not None else _get(self.model, self._paths[0])

    def _need_text(self, what: str):
        """A clear error where a language model's tokenizer or output layer is needed."""
        if self._dit is not None:
            raise ValueError(f"{what} belongs to language models: the loaded model is a {self.dit_name}")

    @property
    def final_norm(self):
        self._need_text("the final norm of the logit lens")
        return _get(self.model, self._paths[1]) or torch.nn.Identity()     # OPT-350m has no final norm

    @property
    def embed(self):
        self._need_text("a token embedding")
        return _get(self.model, self._paths[2])

    @property
    def unembed(self):
        self._need_text("an unembedding")
        return self.model.get_output_embeddings()

    @property
    def n_layers(self) -> int:
        if self._file is not None:
            return next((p["n"] for p in self._file["parts"] if p["id"] == self.part), 0)
        return len(self.layers)

    @property
    def cfg(self):
        """The language model's config: the text config of a vision-language model, else the model config."""
        c = self.model.config
        return getattr(c, "text_config", None) or c

    @property
    def is_vlm(self) -> bool:
        return self.processor is not None

    @property
    def d_model(self) -> int:
        if self._file is not None:
            return self._file["d_model"]
        if self._dit is not None:
            f = self._dit["family"]
            return f.d_model(self.model) if hasattr(f, "d_model") else self.n_heads * self.head_dim
        if self.kind == "image_vae":
            return max(u.meta["ch_out"] for u in self._units)
        return max(self.model.config.block_out_channels) if self._units is not None else self.cfg.hidden_size

    def _text_info(self) -> dict:
        """What a front end needs besides for a text-guided UNet: the flag and the defaults of Text to image."""
        if self._pipe is None:
            return {}
        from . import diffusion, text_unet
        return {"text": True, "size": diffusion.native_size(), "steps": text_unet.STEPS, "guidance": text_unet.GUIDANCE}

    def info(self) -> dict:
        if self.model is None:
            return {"loaded": False}
        if self._file is not None:
            f = self._file
            return {**f, "loaded": True, "source": self.source, "kind": "file", "view_only": True,
                    "class": f["arch"] or f["file_kind"], "device": "disk", "n_layers": self.n_layers, "part": self.part,
                    "n_heads": None, "n_kv_heads": None, "vocab": None}
        if self._dit is not None:
            from .stream import numel
            parts = self._dit["parts"]
            f = self._dit["family"]
            video = {"video": True, "frames": f.frames, "fps": f.fps, "frame_counts": list(f.frame_counts), "cross": f.cross,
                     "latent_of": [f.latent_of(t) for t in range(max(f.frame_counts))]} if f.video else {}
            return {**video, "loaded": True, "source": self.source, "class": type(self.model).__name__, "device": self.device,
                    "dtype": str(self.dtype).replace("torch.", ""), "n_layers": self.n_layers, "d_model": self.d_model,
                    "n_heads": self.n_heads, "n_kv_heads": None, "vocab": None, "params_M": round(numel(self.model) / 1e6, 1),
                    "kind": "dit", "text_encoder": Path(parts["text_encoder"]).name, "vae": Path(parts["vae"]).name,
                    "blocks_on_gpu": self._dit["blocks_on_gpu"], "steps": self._dit["family"].steps,
                    **{k: self._dit[k] for k in ("blocks_in_ram", "blocks_from_file") if k in self._dit},
                    **({"lora": Path(parts["lora"]).name} if parts.get("lora") else {}),
                    "guidance": self._dit["family"].guidance}
        if self.kind == "image_vae":
            from .image_vae import latent_shape
            return {"loaded": True, "source": self.source, "class": type(self.model).__name__, "device": self.device,
                    "dtype": str(self.dtype).replace("torch.", ""), "n_layers": self.n_layers, "d_model": self.d_model,
                    "n_heads": None, "n_kv_heads": None, "vocab": None,
                    "params_M": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1), "kind": "image_vae",
                    "in_channels": self.model.config.in_channels, "latent_channels": latent_shape()["c"]}
        if self._units is not None:
            m = self.model.config
            return {"loaded": True, "source": self.source, "class": type(self.model).__name__, "device": self.device,
                    "dtype": str(self.dtype).replace("torch.", ""), "n_layers": self.n_layers,
                    "d_model": max(m.block_out_channels), "n_heads": None, "n_kv_heads": None, "vocab": None,
                    "params_M": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1), "kind": "unet",
                    "sample_size": m.sample_size, "in_channels": m.in_channels,
                    "scheduler": (self.scheduler_config or {}).get("_class_name", "DDPMScheduler"),
                    **self._text_info()}
        c = self.cfg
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
            **({"vlm": True, "image_token": self.image_token, "image": self.image_name, "image_version": self.image_version, "vision": self.vision_info()}
               if self.is_vlm else {}),
        }

    # ---------- helpers ----------
    def encode(self, texts: str | list[str], max_length: int | None = None):
        self._need_text("a tokenizer")
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        texts = [self.expand_placeholder(t) for t in texts]
        if self.is_vlm and any(self.image_token in t for t in texts):
            if self.image is None:
                raise ValueError(f"The prompt contains {self.image_token} but no image is set: run 'set_image' first.")
            imgs = [[self.image] * t.count(self.image_token) for t in texts]
            enc = self.processor(text=texts, images=[i for i in imgs if i] or None, return_tensors="pt",
                                 padding=True)
            if "pixel_values" in enc:
                enc["pixel_values"] = enc["pixel_values"].to(self.dtype)
            return enc.to(self.device)
        enc = self.tok(texts, return_tensors="pt", padding=True,
                       truncation=max_length is not None, max_length=max_length)
        return enc.to(self.device)

    def tokens(self, text: str) -> list[str]:
        return self.token_labels(self.encode(text)["input_ids"][0].tolist())

    # ---------- vision-language models ----------
    @property
    def image_token(self) -> str | None:
        return getattr(self.processor, "image_token", None) if self.processor is not None else None

    @property
    def image_placeholder(self) -> str | None:
        """The exact text this model's processor wants for ONE image in a prompt (it expands it to the per-patch
        tokens): LLaVA '<image>', InternVL '<IMG_CONTEXT>', Qwen-VL '<|vision_start|><|image_pad|><|vision_end|>',
        Gemma '<|image|>'. '<image>' in a prompt is a universal alias for it (see expand_placeholder)."""
        proc = self.processor
        if proc is None or not self.image_token:
            return None
        if self._ph_cache is None or self._ph_cache[0] is not proc:
            self._ph_cache = (proc, self._derive_placeholder(proc))
        return self._ph_cache[1]

    @staticmethod
    def _derive_placeholder(proc) -> str:
        """Render the chat template with and without an image: what differs is the model's own image chunk."""
        tok = proc.image_token
        try:
            def render(content):
                return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False)
            a = render([{"type": "text", "text": "XQX"}])
            b = render([{"type": "image"}, {"type": "text", "text": "XQX"}])
            lcp = 0
            while lcp < min(len(a), len(b)) and a[lcp] == b[lcp]:
                lcp += 1
            lcs = 0
            while lcs < min(len(a), len(b)) - lcp and a[len(a) - 1 - lcs] == b[len(b) - 1 - lcs]:
                lcs += 1
            chunk = b[lcp:len(b) - lcs].strip()
            if tok in chunk and chunk.count(tok) == 1:
                return chunk
        except Exception:
            pass
        return tok

    def expand_placeholder(self, text: str) -> str:
        """On a VLM, the universal '<image>' becomes this model's own image placeholder (no-op when they are the same;
        a prompt already written in the model's native form has no '<image>' and is left alone)."""
        if "<image>" not in text or not self.is_vlm:
            return text
        ph = self.image_placeholder
        return text if not ph or ph == "<image>" else text.replace("<image>", ph)

    @property
    def image_token_id(self) -> int | None:
        c = self.model.config if self.model is not None else None
        tid = getattr(c, "image_token_id", None) or getattr(c, "image_token_index", None)
        return tid if tid is not None else getattr(self.processor, "image_token_id", None)

    def image_grid(self) -> tuple[int, int] | None:
        """(rows, cols) of image patches the language model sees, when it is a plain grid."""
        if self.image is None or self.processor is None:
            return None
        enc = self._image_enc()
        g4 = self._gemma4_grids(enc)
        if g4:                                     # Gemma 4: padded variable-size patch grid, pooled k x k per soft token
            return g4[1]
        thw = enc[0].get("image_grid_thw") if enc else None
        if thw is not None and len(thw):           # Qwen-VL: dynamic grid; the merger folds merge_size x merge_size patches
            ms = getattr(self.vision_cfg, "spatial_merge_size", None) or getattr(self.processor.image_processor, "merge_size", 1)
            return (int(thw[0][1]) // ms, int(thw[0][2]) // ms)
        ps = getattr(self.processor, "patch_size", None)
        size = getattr(getattr(self.processor, "image_processor", None), "crop_size", None) or \
            getattr(getattr(self.processor, "image_processor", None), "size", None)
        if not ps or not size:                      # InternVL / Gemma: a square block of soft tokens per image (tile)
            n = getattr(self.processor, "image_seq_length", None) or (enc[1] if enc else None)
            r = int(n ** 0.5) if n else 0
            return (r, r) if r and r * r == n else None
        h = size.get("height") or size.get("shortest_edge") if isinstance(size, dict) else getattr(size, "height", None)
        w = size.get("width") or size.get("shortest_edge") if isinstance(size, dict) else getattr(size, "width", None)
        return (h // ps, w // ps) if h and w else None

    def _gemma4_grids(self, enc=None):
        """Gemma 4 (dynamic resolution): ((patch rows, patch cols), (soft-token rows, cols)) for the active image, or None.
        The processor resizes to H_p x W_p patches (multiples of the pooling kernel k), pads the patch list to max_patches
        with position -1 and returns image_position_ids (x = column, y = row); the vision pooler averages k x k patches
        into one soft token, row-major with W_p // k columns, and drops the padding -- so the LM image tokens are an
        (H_p // k) x (W_p // k) row-major grid and the first H_p * W_p vision-encoder patches are the real ones."""
        enc = enc if enc is not None else self._image_enc()
        pos = enc[0].get("image_position_ids") if enc else None
        if pos is None or not torch.is_tensor(pos) or pos.dim() != 3 or pos.shape[0] < 1:
            return None
        p = pos[0]
        real = (p != -1).all(-1)
        if not bool(real.any()):
            return None
        k = getattr(self.vision_cfg, "pooling_kernel_size", None) or \
            getattr(getattr(self.processor, "image_processor", None), "pooling_kernel_size", None)
        if not k:
            return None
        wp, hp = int(p[real, 0].max()) + 1, int(p[real, 1].max()) + 1
        n_real = int(real.sum())
        if wp * hp != n_real or not bool(real[:n_real].all()) or hp % k or wp % k or (hp // k) * (wp // k) != enc[1]:
            return None
        return (hp, wp), (hp // k, wp // k)

    def _image_enc(self):
        """(extra processor outputs for the active image: pixel_values, image_grid_thw, ...; image tokens per image)."""
        if self._pixels is None and self.image is not None and self.processor is not None:
            try:
                enc = self.processor(text=[self.image_placeholder or self.image_token], images=[self.image], return_tensors="pt")
                tid = self.image_token_id
                extra = {k: v for k, v in enc.items() if torch.is_tensor(v) and k not in
                         ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids")}
                self._pixels = (extra, int((enc["input_ids"] == tid).sum()), [k for k in ("token_type_ids", "mm_token_type_ids") if k in enc])
            except Exception:
                return None
        return self._pixels

    def _supply_pixels(self, mod, args, kwargs):
        """Pre-hook on a VLM: a forward pass given image tokens but no pixel_values (tools that build input_ids
        themselves) gets the active image's pixels, once per image in the batch."""
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or not torch.is_tensor(ids) or any(
                kwargs.get(k) is not None for k in ("pixel_values", "inputs_embeds", "mm_encoder_outputs", "image_features")):
            return None
        tid = self.image_token_id
        n_tok = int((ids == tid).sum()) if tid is not None else 0
        if not n_tok:
            return None
        if self.image is None:
            raise ValueError(f"The input has image tokens but no image is set: run 'set_image' first.")
        enc = self._image_enc()
        if enc is None:
            return None
        extra, per, type_keys = enc
        if not per or n_tok % per:
            return None                     # a partial image (e.g. a cached generation step): leave it to the model
        for k, v in extra.items():          # pixel_values, plus image_grid_thw (Qwen-VL) / image_position_ids (Gemma 4) ...
            v = v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)
            kwargs[k] = v.repeat(n_tok // per, *([1] * (v.dim() - 1)))
        for k in type_keys:                 # Gemma 3 token_type_ids / Qwen3-VL mm_token_type_ids: 1 on image tokens, else 0
            if kwargs.get(k) is None:
                kwargs[k] = (ids == tid).to(ids.dtype)
        return args, kwargs

    def real_name(self, name: str) -> str:
        """'model.layers.N...' (how the 3D views name layer weights) -> the loaded model's real path, e.g. LLaVA's
        'model.language_model.layers.N...' or GPT-2's 'transformer.h.N...'. Other names are returned unchanged.
        On a UNet 'model.layers.N.resnet.conv1.weight' is unit N's module."""
        if self._units is not None and name.startswith("model.layers."):
            n, _, rest = name[len("model.layers."):].partition(".")
            child, _, tail = rest.partition(".")
            if n.isdigit() and int(n) < len(self._units) and child in self._units[int(n)].paths:
                return ".".join(x for x in (self._units[int(n)].paths[child], tail) if x)
            return name
        if self._paths and name.startswith("model.layers.") and self._paths[0] != "model.layers":
            return self._paths[0] + name[len("model.layers"):]
        return name

    def ids(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Token ids of one text, with each <image> expanded to the active image's tokens (VLMs)."""
        self._need_text("a tokenizer")
        text = self.expand_placeholder(text)
        if self.is_vlm and self.image_token and self.image_token in text:
            return self.encode(text)["input_ids"][0].tolist()
        return self.tok(text, add_special_tokens=add_special_tokens)["input_ids"]

    def set_image(self, img, name: str | None = None):
        """img: a PIL image, a file path or raw bytes; None clears it."""
        self._pixels = None
        self.image_version += 1
        if img is None:
            self.image = self.image_name = None
            return
        from PIL import Image
        import io
        if isinstance(img, (bytes, bytearray)):
            img = Image.open(io.BytesIO(img))
        elif not hasattr(img, "convert"):
            name = name or os.path.basename(str(img))
            img = Image.open(img)
        self.image, self.image_name = img.convert("RGB"), name or "image"

    def token_labels(self, ids: list[int]) -> list[str]:
        """Token strings; image tokens become <img r,c> (patch row, col) or <img i>."""
        tid = self.image_token_id if self.is_vlm else None
        if tid is None or tid not in ids:
            return [self.tok.decode([i]) for i in ids]
        grid = self.image_grid()
        out, k = [], 0
        n_img = ids.count(tid)
        for i in ids:
            if i == tid:
                g = grid if grid and n_img % (grid[0] * grid[1]) == 0 else None
                if g:
                    j = k % (g[0] * g[1])
                    out.append(f"<img {j // g[1]},{j % g[1]}>")
                else:
                    out.append(f"<img {k}>")
                k += 1
            else:
                out.append(self.tok.decode([i]))
        return out

    def logits_from_resid(self, h: torch.Tensor) -> torch.Tensor:
        """Logit lens: final norm + unembedding applied to a residual vector."""
        self._need_text("the logit lens")
        h = self.final_norm(h)
        proj = getattr(getattr(self.model.model, "decoder", None), "project_out", None) if hasattr(self.model, "model") else None
        out = self.unembed(h if proj is None else proj(h))              # OPT-350m projects down before the unembedding
        sc = getattr(self.cfg, "logits_scaling", None)      # Granite divides its logits by a constant
        out = out / sc if sc else out
        cap = getattr(self.cfg, "final_logit_softcapping", None)    # Gemma 2/3/4: logits = cap * tanh(logits / cap)
        return cap * torch.tanh(out / cap) if cap else out

    # ---------- vision encoder + projector (vision-language models) ----------
    VIS_SITES = ("vis_resid_pre", "vis_resid_post", "vis_attn_out", "vis_mlp_in", "vis_mlp_out", "vis_mlp_neurons", "vis_attn_heads")
    PROJ_SITES = ("proj_out",)

    @property
    def vision_tower(self):
        inner = getattr(self.model, "model", self.model)
        return next((getattr(o, n) for o in (inner, self.model) for n in ("vision_tower", "vision_model", "visual")
                     if hasattr(o, n)), None)

    @property
    def vision_layers(self):
        """The vision encoder's block list (the first ModuleList in the tower: CLIP/SigLIP encoder.layers, ...)."""
        vt = self.vision_tower
        if vt is None:
            raise ValueError("this model has no vision encoder")
        for _, m in vt.named_modules():
            if isinstance(m, torch.nn.ModuleList) and len(m) > 1:
                return m
        raise ValueError(f"no block list found in the vision encoder ({type(vt).__name__})")

    @property
    def projector(self):
        inner = getattr(self.model, "model", self.model)
        m = next((getattr(inner, n) for n in ("multi_modal_projector", "mm_projector", "connector", "merger", "embed_vision")
                  if hasattr(inner, n)), None) or getattr(self.vision_tower, "merger", None)   # Qwen-VL: merger is in the tower
        if m is None:
            raise ValueError("this model has no vision-to-language projector")
        return m

    @property
    def vision_cfg(self):
        return getattr(self.model.config, "vision_config", None)

    def vision_heads(self) -> tuple[int | None, int | None]:
        """(heads, width of one head) of a vision block's attention; None where it cannot be told."""
        c = self.vision_cfg
        nh = getattr(c, "num_attention_heads", None) or getattr(c, "num_heads", None)
        try:
            n = self.site_dim("vis_attn_heads")
        except (ValueError, AttributeError):
            n = None
        return nh, (n // nh if nh and n and n % nh == 0 else None)

    def vision_info(self) -> dict | None:
        """Vision encoder summary for info() / the UI; None for text models."""
        if not self.is_vlm:
            return None
        try:
            c, vl = self.vision_cfg, self.vision_layers
            fl = getattr(self.model.config, "vision_feature_layer", -1)
            used = [(f if f >= 0 else len(vl) + 1 + f) for f in (fl if isinstance(fl, (list, tuple)) else [fl])]
            info = {"n_layers": len(vl), "d": getattr(c, "embed_dim", None) or getattr(c, "hidden_size", None), "type": type(self.vision_tower).__name__,
                    "patch_size": getattr(c, "patch_size", None), "image_size": getattr(c, "image_size", None),
                    "feature_layers": used,    # hidden_states index read by the projector (0 = embeddings, k = after block k-1)
                    "select": getattr(self.model.config, "vision_feature_select_strategy", None),
                    "projector": type(self.projector).__name__, "grid": self.image_grid()}
            g4 = self._gemma4_grids() if self.image is not None and self.processor is not None else None
            if g4:       # Gemma 4: the encoder works on a finer (padded) patch grid than the LM's soft tokens
                info.update(grid=g4[0], lm_grid=g4[1], padded_to=int(self._image_enc()[0]["image_position_ids"].shape[1]))
            return info
        except ValueError as e:
            return {"error": str(e)}

    def module_for(self, layer: int, site: str) -> torch.nn.Module:
        """resid_post/resid_pre -> decoder layer; attn_out -> attention block; mlp_out -> MLP block.
        vis_* -> the same sites on vision-encoder block `layer`; proj_out -> the projector (layer is ignored).
        Image UNets have their own sites (UNET_SITES, see docs/PLAN_1.2.md)."""
        if self._units is not None:
            return self._unet_module(layer, site)
        if site in self.PROJ_SITES:
            return self.projector
        obj_is_vision = site in self.VIS_SITES
        if obj_is_vision:
            L = self.vision_layers[layer]
            site = site[4:]
        else:
            L = self.layers[layer]

        def first(obj, names):
            return next((getattr(obj, n) for n in names if hasattr(obj, n)), None)

        found = None
        if site in ("resid_post", "resid_pre"):
            return L
        if self._dit is not None and not obj_is_vision:
            own = self._dit["family"].module(L, site)
            if own is not None:
                return own
        # Gemma 2/3/4 (its vision blocks too), OLMo 2: a norm follows attention and the MLP, and ITS output is what gets
        # added to the residual
        post = first(L, ("post_feedforward_layernorm", "post_mlp_layernorm"))
        if site == "attn_out":
            found = post and first(L, ("post_attention_layernorm", "post_self_attn_layernorm"))
            found = found or first(L, ("self_attn", "attn", "attention"))
        elif site in ("mlp_out", "mlp_in"):     # mlp_in = the MLP's input (after the pre-MLP norm), a pre-hook
            found = (site == "mlp_out" and post) or first(L, ("mlp", "img_mlp", "feed_forward", "block_sparse_moe", "moe",
                                                             "fc2" if site == "mlp_out" else "fc1"))   # OPT: no MLP module
        elif site == "attn_heads":     # input of the attention output projection: (.., n_heads*head_dim)
            att = first(L, ("self_attn", "attn", "attention"))
            vis = obj_is_vision                                                        # vision: InternVL's projection_layer, Qwen-VL's attn.proj
            found = att is not None and first(att, ("o_proj", "c_proj", "dense", "out_proj") + (("projection_layer", "proj") if vis else ()))
            if vis and not found:
                raise ValueError(f"this vision block ({type(L).__name__}) has no attention output projection (out_proj / projection_layer / proj / o_proj): "
                                 "its attention head outputs cannot be read or edited")
        elif site == "mlp_neurons":    # input of the MLP down projection: (.., d_mlp)
            mlp = first(L, ("mlp", "feed_forward", "block_sparse_moe", "moe"))
            found = getattr(L, "fc2", None) if mlp is None else first(mlp, ("down_proj", "c_proj", "dense_4h_to_h", "fc2", "w2", "linear_fc2"))
            if not found and hasattr(mlp, "experts"):
                raise ValueError("this layer is a mixture-of-experts block: it has no single MLP down projection, so MLP "
                                 "neurons cannot be read or edited")
        if not found:
            raise ValueError(f"Unknown site {site!r} for {type(L).__name__}")
        return found

    @property
    def n_heads(self) -> int:
        if self._dit is not None:
            return self._dit["family"].heads(self.model)[0]
        return self.cfg.num_attention_heads

    @property
    def head_dim(self) -> int:
        if self._dit is not None:
            return self._dit["family"].heads(self.model)[1]
        c = self.cfg
        try:
            hd = getattr(c, "head_dim", None)
        except Exception:                               # Gemma 4: head_dim varies per layer, so the global read raises
            hd = c.__dict__.get("head_dim")
        return hd or c.hidden_size // c.num_attention_heads

    def site_dim(self, site: str, layer: int | None = None) -> int:
        """Width of a site. Only a UNet needs `layer`: its units differ."""
        if self._units is not None:
            if layer is None:
                raise ValueError("on an image UNet or VAE the width of a site depends on the unit: pass layer")
            m, site = self.module_for(layer, site), self.canon_site(site)
            meta = self.layers[layer].meta
            if site in ("block_in", "block_out", "skip_in"):
                return meta[{"block_in": "ch_in", "block_out": "ch_out", "skip_in": "skip_ch"}[site]]
            if site == "res_out":
                return m.out_channels
            if site == "res_neurons":
                return m.in_channels
            if site in ("ff_in", "ff_out"):
                return m.net[-1].out_features
            if site in ("attn_out", "cross_out"):               # a Linear, or a 1x1 convolution
                return getattr(m, "out_features", None) or m.out_channels
            return getattr(m, "in_features", None) or m.in_channels
        if site in ("vis_mlp_neurons", "vis_attn_heads"):
            m = self.module_for(0, site)
            return getattr(m, "in_features", None) or m.linear.in_features             # Gemma 4 wraps each linear layer
        if site in self.VIS_SITES:
            return \
                (getattr(self.vision_cfg, "embed_dim", None) or self.vision_cfg.hidden_size)   # Qwen2-VL: hidden_size = LM dim
        if site == "attn_heads":
            return self.n_heads * self.head_dim
        if site == "mlp_neurons":
            m = self.module_for(0, "mlp_neurons")
            return getattr(m, "in_features", None) or m.weight.shape[0]     # GPT-2's Conv1D stores (in, out)
        return self.d_model


SESSION = ModelSession()
