"""Hook-based LoRA: low-rank adapters attached to Linear modules with forward hooks.

Nothing in the model is replaced, so module paths, the intervention stack and every
other tool keep working, and detaching restores the model exactly.

    y = W x  +  (alpha / r) * B(A(x))         A: (r, in)  B: (out, r), B starts at 0

A LoRA artifact (type "lora") is a safetensors file {"<module path>.A", "<module path>.B"} + meta.
`ACTIVE` holds adapters currently applied to the live model (so every tool sees them). Each one has `enabled` (off =
exactly the base model) and `strength` (multiplies the whole weight change; 1 = as trained).

`import_peft` turns a Hugging Face PEFT LoRA folder into such an artifact. One scale exists per artifact, so each
module's own alpha / rank is folded into its B.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import db
from .hfcache import _hub_cache
from .session import SESSION, parse_hf_ref

TARGETS = {"q": ("q_proj", "c_attn", "query_key_value"), "k": ("k_proj",), "v": ("v_proj",),
           "o": ("o_proj", "c_proj", "dense", "out_proj"), "gate": ("gate_proj", "w1"),
           "up": ("up_proj", "c_fc", "dense_h_to_4h", "fc1", "w3"), "down": ("down_proj", "dense_4h_to_h", "fc2", "w2")}


def target_modules(layers: list[int], kinds: list[str]) -> dict[str, torch.nn.Linear]:
    """'model.layers.3.self_attn.q_proj' -> Linear, for the chosen layers and kinds."""
    out = {}
    pre = SESSION._paths[0]
    for L in layers:
        for name, m in SESSION.layers[L].named_modules():
            if isinstance(m, torch.nn.Linear) and any(name.split(".")[-1] in TARGETS[k] for k in kinds):
                out[f"{pre}.{L}.{name}"] = m
    return out


class LoRA:
    def __init__(self, modules: dict[str, torch.nn.Linear], r: int = 8, alpha: float = 16.0,
                 A: dict | None = None, B: dict | None = None, device=None, seed: int = 0):
        self.r, self.alpha, self.scale = r, alpha, alpha / r
        self.modules = modules
        self.A, self.B = {}, {}
        dev = device or SESSION.device
        g = torch.Generator().manual_seed(seed)
        for k, m in modules.items():
            a = A[k] if A else torch.randn(r, m.in_features, generator=g) / math.sqrt(m.in_features)
            b = B[k] if B else torch.zeros(m.out_features, r)
            self.A[k] = a.float().to(dev).requires_grad_(A is None)
            self.B[k] = b.float().to(dev).requires_grad_(B is None)
        self.enabled = True
        self.strength = 1.0                        # multiplies the delta of the live adapter; not saved in the artifact
        self.off_layers: set[int] = set()          # decoder layers whose adapters are skipped (LoRA-by-layer scans)
        self._handles = []

    def parameters(self):
        return list(self.A.values()) + list(self.B.values())

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _hook(self, k):
        layer = int(k[len(SESSION._paths[0]) + 1:].split(".")[0])

        def hook(mod, inp, out):
            if not self.enabled or layer in self.off_layers:
                return None
            x = inp[0]
            d = (x.float() @ self.A[k].T) @ self.B[k].T * (self.scale * self.strength)
            return out + d.to(out.dtype)
        return hook

    def attach(self):
        self.detach()
        self._handles = [m.register_forward_hook(self._hook(k)) for k, m in self.modules.items()]
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def delta_w(self) -> dict[str, torch.Tensor]:
        """Merged weight change per module: scale * B @ A  (out, in)."""
        return {k: (self.B[k] @ self.A[k]).detach().float().cpu() * self.scale for k in self.modules}

    # ---------- io ----------
    def save(self, name: str, meta: dict) -> int:
        meta = dict(meta, r=self.r, alpha=self.alpha, modules=list(self.modules), n_params=self.n_params())
        aid = db.add_artifact(name, "lora", SESSION.source, meta, "")
        path = db.artifact_dir("lora") / f"{aid}.safetensors"
        t = {f"{k}.A": self.A[k].detach().cpu().contiguous() for k in self.modules}
        t |= {f"{k}.B": self.B[k].detach().cpu().contiguous() for k in self.modules}
        save_file(t, str(path))
        db.q("UPDATE artifacts SET path=? WHERE id=?", (str(path), aid))
        return aid

    @classmethod
    def load(cls, aid: int) -> "LoRA":
        a = db.get_artifact(aid, "lora")
        if a["meta"].get("image"):
            raise ValueError(f"LoRA #{aid} ({a['name']}) is an image-model LoRA: it works with a text-guided UNet only")
        t = load_file(a["path"])
        named = dict(SESSION.model.named_modules())
        mods = {k: named[k] for k in a["meta"]["modules"]}
        return cls(mods, a["meta"]["r"], a["meta"]["alpha"],
                   {k: t[f"{k}.A"] for k in mods}, {k: t[f"{k}.B"] for k in mods})


ACTIVE: dict[int, LoRA] = {}     # artifact id -> attached adapter on the live model (an image model's: image_lora.Handle)


on_change = None      # called after an adapter is applied or removed (core/persist.py)


def _open(aid: int):
    """A saved LoRA attached to the live model."""
    a = db.get_artifact(aid, "lora")
    if SESSION.kind != "unet":
        return LoRA.load(aid).attach()
    if not a["meta"].get("image") or not SESSION.is_text:
        raise ValueError(f"LoRA #{aid} ({a['name']}) was made for {a['model']}: it does not fit the loaded image UNet")
    from . import image_lora
    return image_lora.load(a)


def apply(aid: int):
    if aid not in ACTIVE:
        ACTIVE[aid] = _open(aid)
        if on_change:
            on_change()
    return ACTIVE[aid]


def remove(aid: int | None = None):
    for k in ([aid] if aid is not None else list(ACTIVE)):
        if k in ACTIVE:
            ACTIVE.pop(k).detach()
            if on_change:
                on_change()


def drop_images():
    """The image model is going away and its LoRAs' hooks with it (the saved session is not touched)."""
    for k in [k for k, v in ACTIVE.items() if getattr(v, "image", False)]:
        ACTIVE.pop(k).detach()


def set_state(aid: int, enabled: bool | None = None, strength: float | None = None) -> LoRA:
    """Switch an attached adapter on / off or change its strength (live)."""
    lora = ACTIVE.get(aid)
    if lora is None:
        raise ValueError(f"LoRA #{aid} is not attached: run lora_apply with action 'apply' first")
    if strength is not None and not math.isfinite(strength):
        raise ValueError(f"strength must be a finite number, got {strength}")
    new = (lora.enabled if enabled is None else bool(enabled), lora.strength if strength is None else float(strength))
    if new != (lora.enabled, lora.strength):
        lora.enabled, lora.strength = new
        if on_change:
            on_change()
    return lora


def state_key() -> tuple:
    """What the live model's output depends on, for caches."""
    return tuple((k, v.enabled, v.strength) for k, v in ACTIVE.items())


def effective_key() -> tuple:
    """The LoRAs that change the output right now (off and strength 0 are the base model)."""
    return tuple((k, v.strength) for k, v in ACTIVE.items() if v.enabled and v.strength)


def state() -> list[dict]:
    names = {a["id"]: a["name"] for a in db.list_artifacts("lora")} if ACTIVE else {}
    return [{"id": k, "name": names.get(k, "(deleted)"), "enabled": v.enabled, "strength": v.strength} for k, v in ACTIVE.items()]


def wdir_from_lora(lora: LoRA) -> dict[int, dict[str, torch.Tensor]]:
    """Merged LoRA delta as a per-layer weight direction (keys relative to the layer, like weights.py)."""
    pre = SESSION._paths[0] + "."
    out: dict[int, dict] = {}
    for k, d in lora.delta_w().items():
        L, rel = k[len(pre):].split(".", 1)
        out.setdefault(int(L), {})[rel + ".weight"] = d
    return out


# =====================================================================================
# Importing a Hugging Face PEFT LoRA
PEFT_FILES = ("adapter_config.json", "adapter_model.safetensors")
_PREFIX_PARTS = {"model", "language_model", "transformer", "gpt_neox", "decoder"}   # what may stand before "layers.N"
_PICKLE = ("adapter_model.bin is a pickle file, and pickles are not loaded. Save the adapter again as safetensors "
           "(PEFT: model.save_pretrained(folder, safe_serialization=True)).")


def _sub_list(subfolder: str) -> list[str] | None:
    """"a, b" -> ["a", "b"]; "" -> [""] (the root); "all" -> None."""
    s = (subfolder or "").strip()
    if s.lower() == "all":
        return None
    out = [p.strip().strip("/\\") for p in s.split(",") if p.strip().strip("/\\")]
    return list(dict.fromkeys(out)) or [""]


def _choose(subs: list[str] | None, have_root: bool, folders: list[str], where: str) -> list[str]:
    """Which subfolders to import, given what the source holds."""
    listing = ", ".join(folders) or "none"
    if subs is None:
        chosen = folders or ([""] if have_root else [])
        if not chosen:
            raise ValueError(f"no adapter_config.json in {where} or its subfolders")
        return chosen
    if subs == [""]:
        if have_root:
            return subs
        if folders:
            raise ValueError(f"{where} has no adapter_config.json at its root. Set subfolder to one of: {listing} "
                             "(a comma list, or 'all')")
        raise ValueError(f"no adapter_config.json in {where}: not a PEFT adapter")
    missing = [s for s in subs if s not in folders]
    if missing:
        raise ValueError(f"no adapter_config.json in subfolder(s) {', '.join(missing)} of {where}; it has: {listing}")
    return subs


def _snapshots(repo: str) -> list[Path]:
    """Cached snapshot folders of a repo, the one `main` points to first."""
    want = "models--" + repo.replace("/", "--")
    hub = _hub_cache()
    d = next((x for x in hub.iterdir() if x.is_dir() and x.name.lower() == want.lower()), None) if hub.is_dir() else None
    if d is None or not (d / "snapshots").is_dir():
        return []
    ref = d / "refs" / "main"
    pref = ref.read_text().strip() if ref.exists() else ""
    return sorted((s for s in (d / "snapshots").iterdir() if s.is_dir()),
                  key=lambda s: (s.name == pref, s.stat().st_mtime), reverse=True)


def _cached(repo: str, sub: str) -> Path | None:
    if os.environ.get("WB_UPDATE_MODELS") == "1":
        return None
    return next((s / sub for s in _snapshots(repo) if all((s / sub / n).is_file() for n in PEFT_FILES)), None)


def _download(repo: str, sub: str) -> Path:
    """The two adapter files of one subfolder, nothing else from the repo."""
    from huggingface_hub import hf_hub_download
    cfg = Path(hf_hub_download(repo, PEFT_FILES[0], subfolder=sub or None))
    rev = None                                   # take the weights from the same commit as the config
    parts = cfg.parts
    if "snapshots" in parts:
        rev = parts[len(parts) - 1 - parts[::-1].index("snapshots") + 1]
    hf_hub_download(repo, PEFT_FILES[1], subfolder=sub or None, revision=rev)
    return cfg.parent


def resolve_peft(source: str, subfolder: str = "") -> tuple[list[tuple[Path, str]], list[str]]:
    """(local folder, label) per adapter asked for, plus warnings. `source` is a folder or a Hugging Face repo id;
    a repo is read from the cache when the files are there, else only the adapter files are downloaded."""
    source = (source or "").strip().strip('"')
    if not source:
        raise ValueError("give a source: a folder with a PEFT adapter, or a Hugging Face repo id")
    subs = _sub_list(subfolder)
    root = Path(source).expanduser()
    if root.is_dir():
        root = root.resolve()
        have = lambda d: (d / PEFT_FILES[0]).is_file()
        folders = sorted(d.name for d in root.iterdir() if d.is_dir() and have(d))
        if subs:                                  # nested paths given by name
            folders += [s for s in subs if s and s not in folders and have(root / s)]
        chosen = _choose(subs, have(root), folders, str(root))
        return [(root / s if s else root, f"{root} / {s}" if s else str(root)) for s in chosen], []
    repo = parse_hf_ref(source).strip("/")
    if not re.fullmatch(r"[\w.\-]+(/[\w.\-]+)?", repo):
        raise ValueError(f"{source!r} is not a folder here and not a Hugging Face repo id")
    warns: list[str] = []
    wanted = subs
    if not (wanted and all(_cached(repo, s) for s in wanted)):
        try:
            from huggingface_hub import HfApi
            files = set(HfApi().list_repo_files(repo))
        except Exception as e:
            files = {p.relative_to(s).as_posix() for s in _snapshots(repo) for p in s.rglob("*") if p.is_file()}
            if not files:
                raise ValueError(f"{source!r} is not a folder here, and the Hugging Face repo could not be read "
                                 f"({type(e).__name__}: {str(e)[:200]})") from e
            if wanted is None:
                warns.append(f"{repo} could not be listed online: 'all' means the subfolders already downloaded.")
        dirs = lambda name: {f.rsplit("/", 1)[0] if "/" in f else "" for f in files if f.rsplit("/", 1)[-1] == name}
        with_cfg = dirs(PEFT_FILES[0])
        folders = sorted(d for d in with_cfg if d and ("/" not in d or (wanted and d in wanted)))
        wanted = _choose(wanted, "" in with_cfg, folders, repo)
        for s in wanted:
            if s not in dirs(PEFT_FILES[1]) and s in dirs("adapter_model.bin"):
                raise ValueError(f"{repo} {s}: {_PICKLE}")
    out = []
    for s in wanted:
        try:
            out.append((_cached(repo, s) or _download(repo, s), f"{repo} / {s}" if s else repo))
        except Exception as e:
            raise ValueError(f"could not get the adapter files of {repo} {s or '(root)'} "
                             f"({type(e).__name__}: {str(e)[:200]})") from e
    return out, warns


def _refuse(cfg: dict):
    """Adapter kinds whose output these hooks cannot reproduce."""
    kind = str(cfg.get("peft_type") or "")
    if kind.upper() != "LORA":
        raise ValueError(f"peft_type is {kind or 'missing'}: only LORA adapters can be imported")
    if cfg.get("bias", "none") not in ("none", None):
        raise ValueError(f"the adapter has bias={cfg['bias']!r}: only bias='none' is supported")
    for key, why in (("use_dora", "DoRA rescales the weight itself"), ("lora_bias", "it adds bias terms"),
                     ("modules_to_save", "it replaces whole modules besides the LoRA"),
                     ("fan_in_fan_out", "it is made for Conv1D weights (GPT-2 style)"),
                     ("trainable_token_indices", "it also changes embedding rows"),
                     ("target_parameters", "it changes bare parameters, not Linear modules"),
                     ("alora_invocation_tokens", "aLoRA switches on only after certain tokens"),
                     ("use_qalora", "QALoRA"), ("use_bdlora", "block-diagonal LoRA"), ("arrow_config", "Arrow"),
                     ("layer_replication", "it repeats layers")):
        if cfg.get(key):
            raise ValueError(f"the adapter uses {key} ({why}): not supported")


def _pattern(patterns: dict, name: str, default):
    """PEFT's rank_pattern / alpha_pattern matching: a key matches the whole module name or a dotted tail of it."""
    return next((v for k, v in patterns.items() if re.match(rf"(.*\.)?({k})$", name)), default)


def _place(name: str, named: dict) -> str:
    """The loaded model's decoder-layer module for an adapter's module name."""
    pre = SESSION._paths[0]
    m = re.match(rf"^(?:(.*?)\.)?{re.escape(pre.split('.')[-1])}\.(\d+)\.(.+)$", name)
    if m and all(p in _PREFIX_PARTS for p in (m[1] or "").split(".") if p):
        full = f"{pre}.{int(m[2])}.{m[3]}"
        if full in named:
            return full
    elif name in named:
        raise ValueError(f"the adapter changes {name!r}, which lies outside the decoder layers ({pre}.N): "
                         "only decoder-layer modules are supported")
    raise KeyError(name)


def _read_peft(folder: Path) -> dict:
    """Check one adapter against the loaded model. Everything or nothing: any problem raises."""
    SESSION.require()
    cfile, wfile = folder / PEFT_FILES[0], folder / PEFT_FILES[1]
    if not cfile.is_file():
        raise ValueError(f"no adapter_config.json in {folder}: not a PEFT adapter")
    cfg = json.loads(cfile.read_text(encoding="utf-8"))
    _refuse(cfg)
    if not wfile.is_file():
        raise ValueError(_PICKLE if (folder / "adapter_model.bin").is_file() else f"no adapter_model.safetensors in {folder}")
    base = str(cfg.get("base_model_name_or_path") or "an unnamed model")
    made = f"it was made for `{base}` while `{SESSION.source}` is loaded"
    pairs: dict[str, dict] = {}
    for key, t in load_file(str(wfile)).items():
        if "lora_embedding" in key:
            raise ValueError(f"the adapter has embedding LoRA weights ({key}): not supported")
        m = re.fullmatch(r"(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.default)?\.weight", key)
        if not m or m[2] in pairs.get(m[1], {}):
            raise ValueError(f"unexpected tensor {key!r} in the adapter: it is not a plain LoRA, so nothing is imported")
        pairs.setdefault(m[1], {})[m[2]] = t
    if not pairs:
        raise ValueError("the adapter holds no LoRA weights")
    named = dict(SESSION.model.named_modules())
    A, B, mods, ranks, missing = {}, {}, {}, [], []
    for name, p in pairs.items():
        try:
            full = _place(name, named)
        except KeyError:
            missing.append(name)
            continue
        mod = named[full]
        if set(p) != {"A", "B"}:
            raise ValueError(f"{name}: lora_{'B' if 'A' in p else 'A'} is missing")
        if not isinstance(mod, torch.nn.Linear):
            raise ValueError(f"{name} is a {type(mod).__name__}, not a Linear layer: not supported")
        a, b = p["A"], p["B"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != mod.in_features or b.shape[0] != mod.out_features:
            raise ValueError(f"shapes do not fit at {name}: the adapter is {tuple(b.shape)} @ {tuple(a.shape)}, the layer "
                             f"is {mod.out_features} x {mod.in_features}; {made}")
        r = int(_pattern(cfg.get("rank_pattern") or {}, name, cfg.get("r")))
        if a.shape[0] != r or b.shape[1] != r:
            raise ValueError(f"{name}: adapter_config.json says rank {r} but the weights have rank {a.shape[0]}")
        alpha = float(_pattern(cfg.get("alpha_pattern") or {}, name, cfg.get("lora_alpha")))
        if full in mods:
            raise ValueError(f"two adapter modules map to {full}")
        mods[full], A[full] = mod, a.float()
        B[full] = b.float() * (alpha / (math.sqrt(r) if cfg.get("use_rslora") else r))
        ranks.append(r)
    if missing:
        raise ValueError(f"{len(missing)} of {len(pairs)} adapter modules are not in the loaded model, e.g. {missing[:3]}; {made}")
    h = hashlib.sha256()
    for f in (cfile, wfile):
        with open(f, "rb") as fh:
            while chunk := fh.read(1 << 22):
                h.update(chunk)
    pre = len(SESSION._paths[0]) + 1
    leaf = {n: k for k, names in TARGETS.items() for n in names}
    warning = ""
    short = lambda s: s.replace("\\", "/").rstrip("/").split("/")[-1].lower()
    local = Path(base).is_absolute() or Path(str(SESSION.source)).is_dir()
    if base.lower() != str(SESSION.source).lower() and not (local and short(base) == short(str(SESSION.source))):
        warning = f"The shapes fit, but {made}: its effect may differ from the one it was trained for."
    meta = {"mode": "imported", "layers": sorted({int(k[pre:].split(".")[0]) for k in mods}),
            "kinds": sorted({leaf.get(k.split(".")[-1], k.split(".")[-1]) for k in mods}), "rank": max(ranks),
            "lora_alpha": cfg.get("lora_alpha"), "use_rslora": bool(cfg.get("use_rslora")),
            "base_model": cfg.get("base_model_name_or_path"), "sha256": h.hexdigest(), "warning": warning}
    return {"mods": mods, "A": A, "B": B, "meta": meta}


def _find_import(meta: dict) -> int | None:
    for a in db.list_artifacts("lora"):
        m = a["meta"]
        if a["model"] == SESSION.source and m.get("mode") == "imported" and m.get("sha256") == meta["sha256"] \
                and m.get("source") == meta["source"] and Path(a["path"]).is_file():
            return a["id"]
    return None


def import_many(items: list[tuple[Path, str]], name: str | None = None) -> list[tuple[int, bool]]:
    """Import several adapter folders: all are checked before the first is saved. -> [(artifact id, reused)]."""
    read = []
    for folder, label in items:
        try:
            d = _read_peft(Path(folder))
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from None
        d["meta"]["source"] = label
        read.append((d, label))
    out = []
    for d, label in read:
        aid = _find_import(d["meta"])
        if aid is not None:
            out.append((aid, True))
            continue
        short = re.split(r" / |[/\\]", label)[-1]
        title = short if not name else name if len(read) == 1 else f"{name} {short}"
        r = d["meta"]["rank"]                       # alpha = r: every module's own scale is already inside its B
        lora = LoRA(d["mods"], r, r, d["A"], d["B"], device="cpu")
        out.append((lora.save(title, d["meta"]), False))
    return out


def import_peft(folder, name: str | None = None) -> int:
    """Save a PEFT LoRA folder as a workbench LoRA artifact for the loaded model and return its id (the same id when it
    was imported before). A note about a different base model is in the artifact's meta["warning"]."""
    root = Path(folder).expanduser().resolve()
    return import_many([(root, str(root))], name)[0][0]
