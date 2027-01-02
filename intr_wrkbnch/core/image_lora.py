"""LoRAs for image models: a Stable Diffusion 1.x UNet (UNet2DConditionModel) and its CLIP text encoder, or a text-to-image
transformer (core/dit.py: hooks on its compressed Linear layers, whose weights stay as they are).

    y = f(x) + strength * (alpha / r) * up(mid(down(x)))       down, (mid,) up: linear maps or convolutions

`parse` reads a .safetensors (or a state dict) in kohya, diffusers or PEFT naming and matches it to the modules of the
given models. `attach` applies it with forward hooks: no weight changes, several LoRAs add up, `remove` restores the
model exactly. `delta` is the same change as a weight tensor.

`import_lora` saves a file as a workbench LoRA artifact (type "lora", meta["image"]; the tensors in diffusers naming, each
module's alpha beside them) and `load` attaches a saved one: core/lora.py then treats it like a text model's adapter.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import db
from . import lora as LR
from .hooks import STACK
from .session import SESSION, parse_hf_ref
from .stream import StreamLinear

LINEAR = (torch.nn.Linear, StreamLinear)

_KEY = re.compile(r"(?P<base>.+?)(?:\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight|[._]lora(?:_linear_layer)?\.(?P<old>down|up|mid)\.weight"
                  r"|\.lora_(?P<kohya>down|up|mid)\.weight|\.(?P<alpha>alpha))")
_TE_PROC = {"to_q": "q_proj", "to_k": "k_proj", "to_v": "v_proj", "to_out": "out_proj"}


@dataclass
class Entry:
    name: str                          # module path inside its model
    model: str                         # "unet" | "text_encoder" | "transformer"
    module: torch.nn.Module
    down: torch.Tensor                 # float32, CPU: (r, in) or (r, in, kh, kw)
    up: torch.Tensor                   # (out, r) or (out, r, 1, 1)
    mid: torch.Tensor | None           # (r_up, r, kh, kw)
    scale: float                       # alpha / rank
    rank: int


@dataclass
class Parsed:
    format: str                        # "kohya" | "diffusers" | "peft"
    entries: list[Entry] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)      # file keys that found no module (or are not LoRA weights)
    mismatched: list[dict] = field(default_factory=list)    # {"module", "model", "reason"}


def _main(model) -> str:
    return "transformer" if any(isinstance(m, StreamLinear) for m in model.modules()) else "unet"


def _tables(unet, text_encoder) -> dict[str, tuple[dict, dict]]:
    """model -> ({dotted name: (name, module)}, {kohya name: (name, module)})."""
    out = {}
    for which, model in ((_main(unet), unet), ("text_encoder", text_encoder)):
        dotted, under = {}, {}
        for name, m in (model.named_modules() if model is not None else ()):
            if not name:
                continue
            aliases = [name]
            if which == "text_encoder":              # transformers 5 dropped the "text_model." level that files still use
                short = name.removeprefix("text_model.")
                aliases = [short, "text_model." + short]
            for a in aliases:
                dotted[a] = under[a.replace(".", "_")] = (name, m)
        out[which] = dotted, under
    return out


def _find(base: str, tables: dict):
    """A file's module name -> (model, name, module), or None."""
    main = next(k for k in tables if k != "text_encoder")
    for prefix, which in (("lora_unet_", main), ("lora_transformer_", main), ("lora_te_", "text_encoder")):
        if base.startswith(prefix):
            hit = tables[which][1].get(base[len(prefix):])
            return (which, *hit) if hit else None
    base = base.removeprefix("base_model.model.").removeprefix("model.diffusion_model.").removeprefix("diffusion_model.")
    wanted = (main, "text_encoder")
    for which in wanted:
        if base.startswith(which + "."):
            base, wanted = base[len(which) + 1:], (which,)
            break
    for which in wanted:
        name = base
        if which == "unet" and ".processor." in name:              # old attention-processor form
            name = re.sub(r"\.to_out$", ".to_out.0", name.replace(".processor.", "."))
        elif which == "text_encoder":
            name = re.sub(r"\.(to_q|to_k|to_v|to_out)$", lambda m: "." + _TE_PROC[m[1]], name)
        if name in tables[which][0]:
            return (which, *tables[which][0][name])
    return None


def _fit(mod, down, up, mid):
    """(down, up) in the shapes the module needs, or a string saying why they do not fit."""
    got = f"down {tuple(down.shape)}, up {tuple(up.shape)}" + ("" if mid is None else f", mid {tuple(mid.shape)}")
    if isinstance(mod, LINEAR):
        if down.ndim == 4 and down.shape[2:] == (1, 1):            # saved from a 1x1 convolution
            down = down.flatten(1)
        if up.ndim == 4 and up.shape[2:] == (1, 1):
            up = up.flatten(1)
        ok = (mid is None and down.ndim == up.ndim == 2 and down.shape[1] == mod.in_features
              and up.shape == (mod.out_features, down.shape[0]))
        return (down, up) if ok else f"{got} for a Linear {mod.out_features} x {mod.in_features}"
    if not isinstance(mod, torch.nn.Conv2d) or mod.groups != 1:
        return f"{type(mod).__name__} is not a Linear or an ungrouped Conv2d"
    k = mod.kernel_size
    if k == (1, 1) and down.ndim == up.ndim == 2:
        down, up = down[..., None, None], up[..., None, None]
    ok = down.ndim == up.ndim == 4 and down.shape[1] == mod.in_channels and up.shape[0] == mod.out_channels \
        and up.shape[2:] == (1, 1)
    if ok and mid is None:
        ok = down.shape[2:] == k and up.shape[1] == down.shape[0]
    elif ok:
        ok = down.shape[2:] == (1, 1) and mid.ndim == 4 and mid.shape == (up.shape[1], down.shape[0], *k)
    return (down, up) if ok else f"{got} for a Conv2d {mod.out_channels} x {mod.in_channels}, kernel {k}"


def _foreign(keys: list[str]) -> str:
    s = "\n".join(keys)
    for pat, what in ((r"\.hada_", "a LyCORIS LoHa file"), (r"\.lokr_", "a LyCORIS LoKr file"),
                      (r"lora_te[12]_|text_encoder_2|lora_unet_(input|output|middle)_blocks|add_embedding|label_emb",
                       "an SDXL LoRA (or one in the original Stable Diffusion block naming)"),
                      (r"double_blocks|single_blocks|single_transformer_blocks|(?m:^)(transformer\.transformer_blocks|lora_transformer)",
                       "a Flux or other diffusion-transformer LoRA"),
                      (r"(?<!encoder\.)layers\.\d+\.(self_attn|mlp)|\.h\.\d+\.(attn|mlp)", "an LLM (text model) LoRA")):
        if re.search(pat, s):
            return what
    return "not a LoRA of a kind this reader knows"


def parse(path_or_state_dict, unet, text_encoder=None, config: dict | None = None) -> Parsed:
    """Match a LoRA file (or state dict) to the models. ValueError when nothing matches or it is DoRA. config: a PEFT
    adapter_config.json (its alphas)."""
    meta: dict = dict(config or {})
    if isinstance(path_or_state_dict, dict):
        sd = path_or_state_dict
    else:
        path = Path(path_or_state_dict)
        if path.suffix.lower() != ".safetensors":
            raise ValueError(f"{path.name}: only .safetensors LoRA files are read")
        with safe_open(str(path), framework="pt") as f:
            meta |= json.loads((f.metadata() or {}).get("lora_adapter_metadata") or "{}")     # diffusers keeps alpha here
        sd = load_file(str(path))
    if any("dora_scale" in k or "lora_magnitude_vector" in k for k in sd):
        raise ValueError("this is a DoRA file: DoRA rescales the weight itself, which is not supported")
    out = Parsed("kohya" if any(k.startswith(("lora_unet_", "lora_te")) for k in sd)
                 else "peft" if any(".lora_A." in k for k in sd) else "diffusers")

    groups: dict[str, dict] = {}
    for key, t in sd.items():
        m = _KEY.fullmatch(key)
        if not m:
            out.unmatched.append(key)
            continue
        part = {"A": "down", "B": "up"}.get(m["ab"]) or m["old"] or m["kohya"] or "alpha"
        base = re.sub(r"[._]lora$", "", m["base"]) if part == "alpha" else m["base"]
        groups.setdefault(base, {})[part] = (key, t)

    tables, seen = _tables(unet, text_encoder), set()
    for base, g in groups.items():
        hit = _find(base, tables)
        if hit is None or "down" not in g or "up" not in g:
            out.unmatched += [key for key, _ in g.values()]
            continue
        which, name, mod = hit
        down, up = g["down"][1].float().cpu(), g["up"][1].float().cpu()
        mid = g["mid"][1].float().cpu() if "mid" in g else None
        fit = "two groups of keys name this module" if (which, name) in seen else _fit(mod, down, up, mid)
        if isinstance(fit, str):
            out.mismatched.append({"module": name, "model": which, "reason": fit})
            continue
        seen.add((which, name))
        down, up = fit
        rank = down.shape[0]
        of = lambda k: meta.get(f"{which}.{k}", meta.get(k))
        alpha = g["alpha"][1].item() if "alpha" in g else None
        if alpha is None and of("lora_alpha") is not None:
            alpha = LR._pattern(of("alpha_pattern") or {}, name, of("lora_alpha"))
        scale = 1.0 if alpha is None else float(alpha) / (math.sqrt(rank) if of("use_rslora") else rank)
        out.entries.append(Entry(name, which, mod, down, up, mid, scale, rank))

    if not out.entries:
        why = f"; {len(out.mismatched)} module(s) have other shapes, e.g. {out.mismatched[0]['module']}: " \
              f"{out.mismatched[0]['reason']} (made for another model version?)" if out.mismatched else ""
        kind = _foreign(list(sd))
        loaded = "Stable Diffusion 1.x model" if _main(unet) == "unet" else "text-to-image transformer"
        if loaded.startswith("text") and kind.startswith("a Flux"):
            kind = "a LoRA of another diffusion transformer"
        raise ValueError(f"nothing in this file matches the loaded {loaded}. It looks like {kind}"
                         f"{why}. Example keys: {list(sd)[:3]}")
    return out


def delta(entry: Entry) -> torch.Tensor:
    """The full weight change (scale included, strength 1), float32 on CPU, in the shape of the module's weight."""
    if entry.mid is not None:
        d = torch.einsum("oi,ijhw,jn->onhw", entry.up.flatten(1), entry.mid, entry.down.flatten(1))
    else:
        d = (entry.up.flatten(1) @ entry.down.flatten(1)).reshape(entry.up.shape[0], *entry.down.shape[1:])
    return d * entry.scale


def summary(parsed: Parsed) -> dict:
    modules = []
    for e in parsed.entries:
        n = delta(e).norm().item()
        w = e.module.weight.detach().float().norm().item()
        modules.append({"module": e.name, "model": e.model, "rank": e.rank, "scale": e.scale, "norm": n,
                        "relative": n / w if w else None})
    return {"format": parsed.format, "ranks": sorted({e.rank for e in parsed.entries}),
            "n_unet": sum(e.model != "text_encoder" for e in parsed.entries),
            "n_text_encoder": sum(e.model == "text_encoder" for e in parsed.entries),
            "modules": modules, "unmatched": list(parsed.unmatched), "mismatched": list(parsed.mismatched)}


class Handle:
    """One LoRA applied to the live models. `enabled` and `strength` act on the next forward call."""

    image = True                       # in core/lora.ACTIVE beside the text models' adapters

    def __init__(self, parsed: Parsed, strength: float = 1.0):
        self.enabled = True
        self.set_strength(strength)
        self._n = sum(t.numel() for e in parsed.entries for t in (e.down, e.mid, e.up) if t is not None)
        # Ahead of the Stack's hooks: its edits and captures see the LoRA's output.
        self._handles = [STACK.adapter_hook(e.module, self._hook(e)) for e in parsed.entries]

    def n_params(self) -> int:
        return self._n

    def _hook(self, e: Entry):
        factors = [e.down, e.mid, e.up]          # follow the input's device, also after the model has moved

        def hook(mod, inp, out):
            if not self.enabled or not self.strength:
                return None
            x = inp[0].float()
            if factors[0].device != x.device:
                factors[:] = [None if t is None else t.to(x.device) for t in factors]
            down, mid, up = factors
            if isinstance(mod, LINEAR):
                d = F.linear(F.linear(x, down), up)
            elif mid is None:                    # down carries the module's stride, padding and dilation
                d = F.conv2d(mod._conv_forward(x, down, None), up)
            else:
                d = F.conv2d(mod._conv_forward(F.conv2d(x, down), mid, None), up)
            return out + (d * (e.scale * self.strength)).to(out.dtype)
        return hook

    def set_strength(self, x: float):
        if not math.isfinite(x):
            raise ValueError(f"strength must be a finite number, got {x}")
        self.strength = float(x)

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    detach = remove


def attach(parsed: Parsed, strength: float = 1.0) -> Handle:
    return Handle(parsed, strength)


# =====================================================================================
# The library: finding a file, saving it as an artifact, attaching a saved one
_NAMES = ("adapter_model.safetensors", "pytorch_lora_weights.safetensors")


def _choose(files: set[str], subs: list[str] | None, where: str) -> list[str]:
    """The LoRA file of each subfolder asked for ("" = the root, a file's own name = that file, None = every subfolder)."""
    parent = lambda f: f.rsplit("/", 1)[0] if "/" in f else ""
    weights = sorted(f for f in files if f.endswith(".safetensors"))
    if subs is None:
        subs = sorted({parent(f) for f in weights} - {""}) or [""]
    out = []
    for s in subs:
        here = [f for f in weights if parent(f) == s]
        named = [f for n in _NAMES for f in here if f.rsplit("/", 1)[-1] == n]
        if s in weights:
            out.append(s)
        elif named or len(here) == 1:
            out.append((named or here)[0])
        elif here:
            raise ValueError(f"{where} holds several .safetensors files: set subfolder to one of {', '.join(here[:20])}")
        else:
            pickled = any(parent(f) == s and f.endswith((".bin", ".pt", ".ckpt")) for f in files)
            raise ValueError(f"no .safetensors LoRA file in {where} {s}".rstrip()
                             + (" (pickle files are not loaded)" if pickled else "")
                             + (f"; it has: {', '.join(weights[:20])}" if weights else ""))
    return out


def _listing(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def resolve(source: str, subfolder: str = "") -> list[tuple[Path, str]]:
    """(local .safetensors file, label) per LoRA asked for. `source` is a file, a folder or a Hugging Face repo id; a repo
    is read from the cache when the file is there, else only the LoRA file (and adapter_config.json) is downloaded."""
    source = (source or "").strip().strip('"')
    if not source:
        raise ValueError("give a source: a LoRA .safetensors file, a folder with one, or a Hugging Face repo id")
    root = Path(source).expanduser()
    if root.is_file():
        return [(root.resolve(), str(root.resolve()))]
    subs = LR._sub_list(subfolder)
    if root.is_dir():
        root = root.resolve()
        return [(root / f, str(root / f)) for f in _choose(_listing(root), subs, str(root))]
    repo = parse_hf_ref(source).strip("/")
    if not re.fullmatch(r"[\w.\-]+(/[\w.\-]+)?", repo):
        raise ValueError(f"{source!r} is not a file or folder here and not a Hugging Face repo id")
    snaps = LR._snapshots(repo)
    if subs is not None and os.environ.get("WB_UPDATE_MODELS") != "1":
        for snap in snaps:
            try:
                return [(snap / f, f"{repo} / {f}") for f in _choose(_listing(snap), subs, repo)]
            except ValueError:
                continue
    try:
        from huggingface_hub import HfApi, hf_hub_download
        files = set(HfApi().list_repo_files(repo))
    except Exception as e:
        if not snaps:
            raise ValueError(f"{source!r} is not a folder here, and the Hugging Face repo could not be read "
                             f"({type(e).__name__}: {str(e)[:200]})") from e
        return [(snaps[0] / f, f"{repo} / {f}") for f in _choose(_listing(snaps[0]), subs, repo)]
    out = []
    for f in _choose(files, subs, repo):
        config = f.rsplit("/", 1)[0] + "/adapter_config.json" if "/" in f else "adapter_config.json"
        if config in files:
            hf_hub_download(repo, config)
        out.append((Path(hf_hub_download(repo, f)), f"{repo} / {f}"))
    return out


def _blocks(parsed: Parsed) -> list[dict]:
    """The units (the workbench's layer numbers) by how much the LoRA changes their weights, the most first."""
    unit = {id(m): i for i, u in enumerate(SESSION.layers) for m in u.modules()}
    sums: dict = {}
    for e, m in zip(parsed.entries, summary(parsed)["modules"]):
        if id(e.module) in unit:
            s = sums.setdefault(unit[id(e.module)], [0.0, 0.0])
            s[0] += m["norm"] ** 2
            s[1] += e.module.weight.detach().float().norm().item() ** 2
    label = lambda i: SESSION.layers[i].meta["label"] if SESSION.kind == "unet" else f"block {i}"
    rows = [{"layer": i, "label": label(i), "relative": math.sqrt(d / w) if w else 0.0}
            for i, (d, w) in sums.items()]
    return sorted(rows, key=lambda r: -r["relative"])


def _encoder():
    """The text encoder that stays in memory (a transformer's is read and freed, so no LoRA reaches it)."""
    return SESSION._pipe.text_encoder if SESSION.kind == "unet" else None


def _meta() -> dict:
    return {"image": True, **({"family": SESSION.dit_name} if SESSION.kind == "dit" else {})}


def save(parsed: Parsed, name: str, meta: dict) -> int:
    """A workbench LoRA artifact of these entries."""
    tensors = {}
    for e in parsed.entries:
        base = f"{e.model}.{e.name}"
        tensors[f"{base}.alpha"] = torch.tensor(e.scale * e.rank, dtype=torch.float64)
        for part in ("down", "up", "mid"):
            if (t := getattr(e, part)) is not None:
                tensors[f"{base}.lora.{part}.weight"] = t.detach().cpu().contiguous().clone()
    meta = {**_meta(), **meta, "modules": [f"{e.model}.{e.name}" for e in parsed.entries]}
    aid = db.add_artifact(name, "lora", SESSION.source, meta, "")
    saved = db.artifact_dir("lora") / f"{aid}.safetensors"
    save_file(tensors, str(saved))
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(saved), aid))
    return aid


def _read(path: Path) -> tuple[Parsed, str]:
    """(the parsed file, a hash of what was read)."""
    config, extra = None, b""
    cfile = path.with_name("adapter_config.json")
    if path.name == _NAMES[0] and cfile.is_file():
        extra = cfile.read_bytes()
        config = json.loads(extra)
        LR._refuse(config)
    parsed = parse(path, SESSION.model, _encoder(), config)
    h = hashlib.sha256(extra)
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return parsed, h.hexdigest()


def import_lora(items: list[tuple[Path, str]], name: str | None = None) -> list[dict]:
    """Save LoRA files for the loaded model; all are read before the first is saved. One report per file:
    {"id", "reused", "format", "ranks", "n_unet", "n_text_encoder", "unmatched", "mismatched", "blocks"}."""
    read = []
    for path, label in items:
        try:
            read.append((*_read(path), label))
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from None
    out = []
    for parsed, sha, label in read:
        rep = {"format": parsed.format, "ranks": sorted({e.rank for e in parsed.entries}),
               "n_unet": sum(e.model != "text_encoder" for e in parsed.entries),
               "n_text_encoder": sum(e.model == "text_encoder" for e in parsed.entries),
               "unmatched": list(parsed.unmatched), "mismatched": list(parsed.mismatched), "blocks": _blocks(parsed)}
        meta = {"mode": "imported", **_meta(), "format": parsed.format, "rank": max(rep["ranks"]),
                "n_unet": rep["n_unet"], "n_text_encoder": rep["n_text_encoder"],
                "modules": [f"{e.model}.{e.name}" for e in parsed.entries],
                "layers": sorted(b["layer"] for b in rep["blocks"]), "sha256": sha, "source": label}
        aid = LR._find_import(meta)
        reused = aid is not None
        if not reused:
            short = re.split(r" / |[/\\]", label)[-1].removesuffix(".safetensors")
            title = short if not name else name if len(read) == 1 else f"{name} {short}"
            aid = save(parsed, title, meta)
        out.append({"id": aid, "reused": reused, **rep})
    return out


def read_saved(artifact: dict) -> Parsed:
    """A saved image LoRA matched to the loaded model; nothing is attached."""
    meta = artifact["meta"]
    fits = SESSION.is_text if SESSION.kind == "unet" else meta.get("family") == SESSION.dit_name
    if not meta.get("image") or not fits:
        raise ValueError(f"LoRA #{artifact['id']} ({artifact['name']}) was made for {artifact['model']}: it does not fit "
                         + ("the loaded image UNet" if SESSION.kind == "unet" else f"the loaded {SESSION.dit_name}"))
    return parse(artifact["path"], SESSION.model, _encoder())


def load(artifact: dict) -> Handle:
    """Attach a saved image LoRA to the loaded image model."""
    return attach(read_saved(artifact))
