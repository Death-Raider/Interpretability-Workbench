"""Open a .safetensors or .gguf file without running it: header, unpacked weights, and its repeated blocks grouped by
role. See docs/PLAN_1.2.1.md. Files are only read, one read at a time (no memory maps, no handle kept open)."""
from __future__ import annotations

import json
import math
import os
import re
import struct
import threading
from collections import OrderedDict

import numpy as np
import torch

EXTS = (".safetensors", ".gguf")
CACHE_BYTES = 1 << 30
CHUNK = 32 << 20                                     # stored bytes unpacked at a time
GROUPS = ("attn", "cross_attn", "mlp", "conv", "mod", "norm", "act", "other")

# safetensors dtype -> (torch dtype, short name)
ST = {"F64": (torch.float64, "f64"), "F32": (torch.float32, "f32"), "F16": (torch.float16, "f16"),
      "BF16": (torch.bfloat16, "bf16"), "F8_E4M3": (torch.float8_e4m3fn, "fp8"), "F8_E5M2": (torch.float8_e5m2, "fp8 e5m2"),
      "I64": (torch.int64, "i64"), "I32": (torch.int32, "i32"), "I16": (torch.int16, "i16"), "I8": (torch.int8, "i8"),
      "U64": (torch.uint64, "u64"), "U32": (torch.uint32, "u32"), "U16": (torch.uint16, "u16"), "U8": (torch.uint8, "u8"),
      "BOOL": (torch.bool, "bool")}
FLOATS = ("F64", "F32", "F16", "BF16")
HELPERS = (".weight_scale", ".weight_scale_2", ".pre_quant_scale", ".scale_weight")
# 4-bit float e2m1: sign bit, then these magnitudes
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
HADAMARD4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32) / 2


def _gguf():
    try:
        import gguf
    except ImportError as e:
        raise ImportError("reading .gguf files needs the gguf package: pip install interpretability-workbench[diffusion]") from e
    return gguf


def _natural(s: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]


def _cache_limit() -> int:
    try:
        import psutil
        return min(CACHE_BYTES, psutil.virtual_memory().available // 4)
    except ImportError:
        return CACHE_BYTES // 4


# ---------------------------------------------------------------- headers
def _read_safetensors(f, size: int):
    """(entries {name: {dtype, shape, start, nbytes}}, metadata)."""
    head = f.read(8)
    n = struct.unpack("<Q", head)[0] if len(head) == 8 else -1
    if not 2 <= n <= min(size - 8, 256 << 20):
        raise ValueError("not a safetensors file, or it is cut off (bad header length)")
    h = json.loads(f.read(n))
    meta = h.pop("__metadata__", None) or {}
    entries = {}
    for name, v in h.items():
        a, b = v["data_offsets"]
        if 8 + n + b > size:
            raise ValueError(f"the file is cut off: {name} ends past the end of the file")
        entries[name] = {"dtype": v["dtype"], "shape": tuple(v["shape"]), "start": 8 + n + a, "nbytes": b - a}
    return entries, meta


def _read_gguf(f, size: int):
    gg = _gguf()
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def take(n):
        b = f.read(n)
        if len(b) != n:
            raise ValueError("the file is cut off (gguf header)")
        return b

    def num(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize(fmt)))[0]

    def text():
        n = num("Q")
        if n > size:
            raise ValueError("bad string length in the gguf header")
        return take(n).decode("utf-8", "replace")

    def value(t):
        """Long arrays (tokenizer tables) are skipped and come back as None."""
        if t == 8:
            return text()
        if t != 9:
            return num(scalar[t])
        et, n = num("I"), num("Q")
        if n <= 64:
            return [value(et) for _ in range(n)]
        if et in scalar:
            f.seek(n * struct.calcsize(scalar[et]), 1)
        else:
            for _ in range(n):
                value(et)
        return None

    if take(4) != b"GGUF" or num("I") < 2:
        raise ValueError("not a gguf file (version 2 or later)")
    n_tensors, n_meta = num("Q"), num("Q")
    meta = {}
    for _ in range(n_meta):
        k = text()
        meta[k] = value(num("I"))
    infos = []
    for _ in range(n_tensors):
        name = text()
        dims = [num("Q") for _ in range(num("I"))]
        infos.append((name, tuple(dims[::-1]), num("I"), num("Q")))
    align = meta.get("general.alignment") or 32
    base = (f.tell() + align - 1) // align * align
    entries = {}
    for name, shape, t, offset in infos:
        try:
            qtype = gg.GGMLQuantizationType(t)
            block, block_bytes = gg.GGML_QUANT_SIZES[qtype]
            dtype, nbytes = qtype.name, math.prod(shape) // block * block_bytes
        except (ValueError, KeyError):
            dtype, nbytes = f"type {t}", 0
        if base + offset + nbytes > size:
            raise ValueError(f"the file is cut off: {name} ends past the end of the file")
        orig = meta.get(f"comfy.gguf.orig_shape.{name}")
        entries[name] = {"dtype": dtype, "shape": tuple(orig) if orig else shape, "start": base + offset, "nbytes": nbytes}
    return entries, meta


# ---------------------------------------------------------------- roles
_MOD = re.compile(r"adaln|modulation|scale_shift|shift_table|(^|_)mod$|^(img|txt)_mod")
_CROSS = re.compile(r"cross_?attn|(^|_)attn2$|audio_to_video|video_to_audio|a2v|v2a|encoder_attn")
_LEAF = (("norm", re.compile(r"norm|(^|_)ln_?\d*$|^scale\d$|layer_scalar|^gn\d*$")),
         ("mlp", re.compile(r"mlp|ffn|^ff($|_)|_ff$|feed_forward|^fc_?\d?$|(gate|up|down)_proj|^w[0-3]$|^w_(up|down|gate)$|linear_fc|gate_layer")),
         ("attn", re.compile(r"attn|attention|^(q|k|v|o|qkv|kv)$|^(add_)?[qkv]_(proj|img|bias)$|^to_(q|k|v|qkv|kv|out|add_out|gate_logits)$|^out_proj$")),
         ("act", re.compile(r"^act|activation|filter$")))
_PARAM = {"weight", "bias", "lora_A", "lora_B", "lora_down", "lora_up", "diff", "diff_b", "dora_scale", "default"}


def _module(comps: list[str], lora: bool) -> list[str]:
    """The tensor's module path: its relative name without the parameter words at the end."""
    c = list(comps)
    while c and (c[-1] in _PARAM or (lora and c[-1] == "alpha")):
        c.pop()
    return c


def _role(comps: list[str], ndim: int) -> str:
    low = [c.lower() for c in comps]
    if any(_MOD.search(c) for c in low):
        return "mod"
    for c in reversed(low):                          # the most specific name wins: "proj.ffn_down" is an MLP
        if c in ("alpha", "beta"):
            return "act"
        if c == "gamma":
            return "norm"
        for role, rx in _LEAF:
            if rx.search(c):
                if role in ("attn", "mlp") and any(_CROSS.search(x) for x in low):
                    return "cross_attn"
                return role
        if _CROSS.search(c):
            return "cross_attn"
    if ndim >= 3 or any(re.search(r"conv|shortcut|sample", c) for c in low):
        return "conv"
    return "other"


# ---------------------------------------------------------------- the file
class ModelFile:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.name = os.path.splitext(os.path.basename(self.path))[0]
        self.size = os.path.getsize(self.path)
        self._is_gguf = self.path.lower().endswith(".gguf")
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cached = 0
        self._closed = False
        self._parts = None
        with open(self.path, "rb") as f:
            self._all, self.meta = (_read_gguf if self._is_gguf else _read_safetensors)(f, self.size)
        self._conf = self._quant_conf()
        self._names = [n for n in self._all if not self._hidden(n)]
        self._info = {n: self._describe(n) for n in self._names}       # name -> (format, logical shape, supported)
        self.arch = self._arch()
        self.file_kind = self._kind()

    # ---- header facts
    def _quant_conf(self) -> dict[str, dict]:
        """layer -> quantization settings, from the file metadata and the comfy_quant tensors (these win)."""
        conf = {}
        if "_quantization_metadata" in self.meta:
            conf.update(json.loads(self.meta["_quantization_metadata"]).get("layers", {}))
        for n in self._all:
            if n.endswith(".comfy_quant"):
                conf[n[:-len(".comfy_quant")]] = json.loads(self._bytes(n).tobytes())
        return conf

    def _hidden(self, n: str) -> bool:
        if n.endswith((".comfy_quant", "comfy_attention.config", "scaled_fp8")):
            return True
        if any(n.endswith(s) and n[:-len(s)] + ".weight" in self._all for s in HELPERS):
            return True
        return n.rsplit(".", 1)[-1] in ("tokenizer_json", "spiece_model") and self._all[n]["dtype"] == "U8"

    def _sibling(self, name: str, suffix: str) -> str | None:
        if not name.endswith(".weight"):
            return None
        s = name[:-len(".weight")] + suffix
        return s if s in self._all else None

    def _describe(self, name: str) -> tuple[str, tuple, bool]:
        e = self._all[name]
        d, shape = e["dtype"], e["shape"]
        if self._is_gguf:
            from gguf import quants
            ok = d in ("F64", "F32", "F16", "I8", "I16", "I32", "I64") or \
                d in {t.name for t in getattr(quants, "_type_traits", {})}
            return f"gguf {d}", shape, ok
        if d not in ST:
            return d.lower(), shape, False
        conf = self._conf.get(name[:-len(".weight")] if name.endswith(".weight") else name) or {}
        how = conf.get("format")
        scaled = self._sibling(name, ".weight_scale") or self._sibling(name, ".scale_weight")
        if d in FLOATS:
            return ST[d][1], shape, True
        if d.startswith("F8") or (d == "U8" and how == "float8_e4m3fn"):
            return ("fp8" if d == "U8" else ST[d][1]), shape, True
        if d == "U8" and how == "nvfp4":
            ok = len(shape) == 2 and scaled is not None and self._sibling(name, ".weight_scale_2") is not None
            cols = shape[-1] * 2 if shape else 0
            pre = self._sibling(name, ".pre_quant_scale")
            if pre:
                cols = math.prod(self._all[pre]["shape"])
            return "nvfp4", (*shape[:-1], cols), ok
        # the stored type wins over a metadata label: some files call their int8 layers float8
        if d == "I8" and scaled and (how in (None, "int8_tensorwise") or how.startswith("float8")):
            if not conf.get("convrot"):
                return "int8", shape, True
            g = conf.get("convrot_groupsize", 256)
            ok = len(shape) == 2 and g >= 4 and 4 ** round(math.log(g, 4)) == g and shape[-1] % g == 0
            return "int8 rotated", shape, ok
        if how and d in ("I8", "U8"):
            return how, shape, False
        return ST[d][1], shape, True

    def _arch(self) -> str | None:
        m = self.meta
        for k in ("general.architecture", "modelspec.architecture"):
            if m.get(k):
                return str(m[k])
        if m.get("config"):
            try:
                c = json.loads(m["config"])
                for d in [c, *[v for v in c.values() if isinstance(v, dict)]]:
                    if d.get("_class_name"):
                        return d["_class_name"]
                return next(iter(c), None)
            except (ValueError, AttributeError):
                pass
        if m.get("base_model"):
            return str(m["base_model"])
        return next((k for k, v in m.items() if isinstance(v, str) and v.startswith("{") and not k.startswith("_")), None)

    def _kind(self) -> str:
        names = self._names
        fname, folder = self.name.lower(), os.path.basename(os.path.dirname(self.path)).lower()
        arch = (self.arch or "").lower()

        def has(rx):
            r = re.compile(rx)
            return any(r.search(n) for n in names)

        if has(r"lora_(A|B|down|up)(\.|$)"):
            return "lora"
        if re.search(r"upsampler|upscal|esrgan", f"{arch} {fname} {folder}") or has(r"\.rdb1\.|\.RDB1\."):
            return "upscaler"
        full = has(r"^model\.diffusion_model\.")          # a whole checkpoint: the picture model plus VAE and text encoder
        meta_keys = " ".join(self.meta).lower()
        if not full and ("vae" in f"{arch} {fname} {folder} {meta_keys}"
                         or (has(r"(^|\.)encoder\.conv_in\.") and has(r"(^|\.)decoder\.conv_in\."))):
            return "vae"
        if re.match(r"t5|llama|qwen\d|gemma|clip|bert|mistral|phi", arch) and "image" not in arch:
            return "text encoder"
        if not full and has(r"embed_tokens|token_embedding|token_embd|(^|\.)shared\.weight$|text_model\."):
            return "text encoder"
        if "image" in f"{arch} {fname}":
            return "image model"
        if re.match(r"ltxv|wan|hyvid|cosmos|mochi", arch) or has(r"video|temporal") or \
                any(len(s) == 5 for _, s, _ in self._info.values()):
            return "video model"
        if full or folder in ("diffusion_models", "unet", "checkpoints") or re.match(r"flux|sd|lumina|chroma|aura", arch) or \
                has(r"adaln|modulation|double_blocks|time_embed|timestep|t_embedder"):
            return "image model"
        return "other"

    # ---- public facts
    def names(self) -> list[str]:
        return list(self._names)

    def shape(self, name: str) -> tuple:
        return self._info[name][1]

    def fmt(self, name: str) -> str:
        return self._info[name][0]

    def supported(self, name: str) -> bool:
        return self._info[name][2]

    def numel(self, name: str | None = None) -> int:
        return sum(math.prod(self._info[n][1]) for n in (self._names if name is None else [name]))

    def formats(self) -> dict[str, int]:
        """format -> stored bytes, the helper tensors counted with their weight."""
        out: dict[str, int] = {}
        for n in self._names:
            b = self._all[n]["nbytes"]
            b += sum(self._all[s]["nbytes"] for s in (self._sibling(n, x) for x in HELPERS) if s)
            out[self.fmt(n)] = out.get(self.fmt(n), 0) + b
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    # ---- reading
    def _bytes(self, name: str, offset: int = 0, count: int | None = None) -> np.ndarray:
        """Writable copy of (part of) a stored tensor."""
        e = self._all[name]
        out = np.empty(e["nbytes"] - offset if count is None else count, dtype=np.uint8)
        with open(self.path, "rb") as f:
            f.seek(e["start"] + offset)
            if f.readinto(memoryview(out)) != out.size:
                raise ValueError(f"the file is cut off inside {name}")
        return out

    def _values(self, name: str) -> torch.Tensor:
        """A small stored helper tensor as float32, flat."""
        return torch.from_numpy(self._bytes(name)).view(ST[self._all[name]["dtype"]][0]).float()

    def _decoder(self, name: str):
        """(bytes per row, f(r0, r1) -> float32 rows of the logical shape). Rows are the first dimension."""
        e, (fmt, shape, _) = self._all[name], self._info[name]
        n_rows = shape[0] if shape else 1
        tail = tuple(shape[1:])
        row_bytes = e["nbytes"] // max(n_rows, 1)

        def raw(r0, r1):
            return self._bytes(name, r0 * row_bytes, (r1 - r0) * row_bytes)

        if self._is_gguf:
            return row_bytes, lambda r0, r1: self._gguf_rows(e["dtype"], raw(r0, r1), (r1 - r0, *tail))

        if fmt == "nvfp4":
            cols = shape[1]
            blocks = self._values(self._sibling(name, ".weight_scale"))
            tiles_c = math.ceil(e["shape"][1] * 2 / 16 / 4)
            total = self._values(self._sibling(name, ".weight_scale_2"))
            pre = self._sibling(name, ".pre_quant_scale")
            pre = self._values(pre) if pre else None
            c = torch.arange(e["shape"][1] * 2 // 16)

            def nvfp4(r0, r1):
                q = torch.from_numpy(raw(r0, r1)).view(r1 - r0, -1)
                v = E2M1[torch.stack((q >> 4, q & 15), -1).view(r1 - r0, -1).long()]       # even column = high nibble
                # one fp8 scale per 16 columns, stored in tiles of 128 rows x 4 blocks
                r = torch.arange(r0, r1)[:, None]
                at = (r // 128 * tiles_c + c // 4) * 512 + r % 32 * 16 + r % 128 // 32 * 4 + c % 4
                v = v.view(r1 - r0, -1, 16) * (blocks[at] * total)[..., None]
                v = v.view(r1 - r0, -1)[:, :cols]
                return v * pre if pre is not None else v           # AWQ: the layer scales its input by this

            return row_bytes, nvfp4

        dtype = torch.float8_e4m3fn if e["dtype"] == "U8" and fmt == "fp8" else ST[e["dtype"]][0]
        scale_name = self._sibling(name, ".weight_scale") or self._sibling(name, ".scale_weight")
        scale = self._values(scale_name) if scale_name and (fmt.startswith("int8") or fmt.startswith("fp8")) else None
        group = None
        if fmt == "int8 rotated":
            size = self._conf[name[:-len(".weight")]].get("convrot_groupsize", 256)
            group = torch.ones(1, 1)
            while group.shape[0] < size:
                group = torch.kron(group, HADAMARD4)

        def plain(r0, r1):
            x = torch.from_numpy(raw(r0, r1)).view(dtype).float().reshape((r1 - r0, *tail) if shape else ())
            if scale is not None:
                if scale.numel() == 1:
                    x = x * scale[0]
                elif scale.numel() == n_rows:
                    x = x * scale[r0:r1].view(-1, *[1] * len(tail))
                else:
                    raise ValueError(f"{name}: weight_scale of {scale.numel()} values does not fit {shape}")
            if group is not None:
                x = (x.reshape(-1, group.shape[0]) @ group).reshape(x.shape)
            return x

        return row_bytes, plain

    @staticmethod
    def _gguf_rows(dtype: str, data: np.ndarray, shape: tuple) -> torch.Tensor:
        gg = _gguf()
        plain = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I8": np.int8, "I16": np.int16,
                 "I32": np.int32, "I64": np.int64}.get(dtype)
        if plain:
            out = data.view(plain).astype(np.float32, copy=False)
        else:
            rows = data.reshape(max(shape[0], 1), -1) if len(shape) > 1 else data.reshape(1, -1)
            out = gg.quants.dequantize(rows, gg.GGMLQuantizationType[dtype])
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).reshape(shape)

    def _check(self, name: str):
        if self._closed:
            raise ValueError(f"{self.name} is closed")
        if not self.supported(name):
            raise ValueError(f"{name}: the format '{self.fmt(name)}' is not supported yet")

    def _unpack(self, name: str, r0: int, r1: int) -> torch.Tensor:
        shape = self.shape(name)
        row_bytes, decode = self._decoder(name)
        step = max(1, CHUNK // max(row_bytes, 1))
        out = torch.empty((r1 - r0, *shape[1:]), dtype=torch.float32)
        for a in range(r0, r1, step):
            b = min(a + step, r1)
            out[a - r0:b - r0] = decode(a, b)
        return out

    def tensor(self, name: str) -> torch.Tensor:
        with self._lock:
            self._check(name)
            if name in self._cache:
                self._cache.move_to_end(name)
                return self._cache[name]
            shape = self.shape(name)
            if len(shape) < 2:                                     # small, and one "row" is one value
                e = self._all[name]
                if self._is_gguf:
                    t = self._gguf_rows(e["dtype"], self._bytes(name), shape)
                else:
                    t = torch.from_numpy(self._bytes(name)).view(ST[e["dtype"]][0]).float().reshape(shape)
                    scale = self._sibling(name, ".weight_scale")
                    if scale and self.fmt(name) in ("int8", "fp8"):
                        t = t * self._values(scale)
            else:
                t = self._unpack(name, 0, shape[0])
            n = t.numel() * 4
            limit = _cache_limit()
            if n <= limit:
                while self._cache and self._cached + n > limit:
                    self._cached -= self._cache.popitem(last=False)[1].numel() * 4
                self._cache[name] = t
                self._cached += n
            return t

    def rows(self, name: str, r0: int, r1: int) -> torch.Tensor:
        """Rows r0..r1-1 (first dimension) as float32, reading only those."""
        with self._lock:
            self._check(name)
            shape = self.shape(name)
            if name in self._cache or len(shape) < 2:
                return self.tensor(name)[r0:r1]
            r0, r1, _ = slice(r0, r1).indices(shape[0])
            return self._unpack(name, r0, max(r0, r1))

    def close(self):
        with self._lock:
            self._cache.clear()
            self._cached = 0
            self._closed = True

    # ---- blocks
    def _build(self) -> dict[str, dict]:
        """part id -> {"id", "title", "blocks": [{"prefix", "label", "side"?, "tensors": [(full, relative comps)]}]}."""
        if self._parts is not None:
            return self._parts
        vae, lora = self.file_kind == "vae", self.file_kind == "lora"
        lists: dict[str, dict] = {}                  # list prefix -> {number (None = the VAE middle): block}
        nested = set()                               # lists whose blocks have sub-modules: real blocks, not nn.Sequential
        for name in self._names:
            c = name.split(".")
            if lora:                                 # "lora_unet_double_blocks_0_img_attn" style
                m = re.match(r"(lora_\w+?(?:blocks|layers))_(\d+)_(.+)", c[0])
                if m:
                    c = [*m.groups(), *c[1:]]
            i = next((i for i in range(1, len(c) - 1) if c[i].isdigit()), None)
            side = next((s for s in c[:-1] if s in ("encoder", "decoder")), None) if vae else None
            mid = next((j for j, x in enumerate(c[:i or -1]) if x in ("mid", "middle", "mid_block")), None) if side else None
            if mid is not None:
                key, num, cut = ".".join(c[:mid + 1]), None, mid + 1
                nested.add(key)
            elif i is not None:
                key, num, cut = ".".join(c[:i]), int(c[i]), i + 1
                if len(c) - cut >= 2:                  # "head.0.gamma" alone is a plain list of layers
                    nested.add(key)
            else:
                continue
            block = lists.setdefault(key, {}).setdefault(num, {
                "prefix": key if num is None else ".".join(name.split(".")[:cut]) if not lora else f"{key}.{num}",
                "label": "mid" if num is None else f"{key.rsplit('.', 1)[-1]} {num}" if side else str(num),
                "tensors": [], **({"side": side} if side else {})})
            block["tensors"].append((name, c[cut:]))

        parts, sided = {}, []
        for order, (key, blocks) in enumerate(lists.items()):
            if key not in nested:
                continue
            last = key.rsplit(".", 1)[-1]
            ordered = [blocks[k] for k in sorted((k for k in blocks if k is not None), reverse=last == "up")]
            ordered += [blocks[None]] if None in blocks else []
            side = ordered[0].get("side")
            if side:                                 # down, middle | middle, up
                rank = int(None in blocks) * (1 if side == "encoder" else -1)
                sided.append(((side != "encoder", rank, order), ordered))
            else:
                title = re.sub(r"^(model\.)?(diffusion_model\.)?", "", key)
                parts[key] = {"id": key, "title": title, "blocks": ordered}

        def size(p):
            return sum(self.numel(n) for b in p["blocks"] for n, _ in b["tensors"])

        order = sorted(parts.values(), key=lambda p: (-len(p["blocks"]), -size(p)))
        if sided:
            order.insert(0, {"id": "vae", "title": "encoder and decoder",
                             "blocks": [b for _, bs in sorted(sided, key=lambda x: x[0]) for b in bs]})
        self._parts = {p["id"]: p for p in order}
        return self._parts

    def parts(self) -> list[dict]:
        out = []
        for p in self._build().values():
            names = [n for b in p["blocks"] for n, _ in b["tensors"]]
            out.append({"id": p["id"], "title": p["title"], "n": len(p["blocks"]), "tensors": len(names),
                        "numel": sum(self.numel(n) for n in names)})
        return out

    def blocks(self, part_id: str) -> list[dict]:
        lora = self.file_kind == "lora"
        out = []
        for index, b in enumerate(self._build()[part_id]["blocks"]):
            modules: dict[tuple, list] = {}
            for name, rel in b["tensors"]:
                modules.setdefault(tuple(_module(rel, lora)), []).append(name)
            groups: dict[str, list] = {}
            for mod, names in modules.items():           # all tensors of one layer (weight, bias, LoRA pair) stay together
                ndim = max(len(self.shape(n)) for n in names)
                groups.setdefault(_role(list(mod) or [b["prefix"].rsplit(".", 2)[0]], ndim), []).extend(names)
            out.append({"index": index, "prefix": b["prefix"], "label": b["label"],
                        **({"side": b["side"]} if "side" in b else {}),
                        "groups": [{"name": g, "tensors": sorted(groups[g], key=_natural)} for g in GROUPS if g in groups]})
        return out

    def rest(self, part_id: str) -> list[str]:
        part = self._build().get(part_id)
        inside = {n for b in part["blocks"] for n, _ in b["tensors"]} if part else set()
        return [n for n in self._names if n not in inside]


# ---------------------------------------------------------------- listing
_PEEK: dict[str, tuple] = {}


def peek(path: str) -> dict:
    """What a file is, from its header. A broken file gives an "error" entry instead of raising."""
    path = os.path.abspath(path)
    out = {"path": path, "name": os.path.splitext(os.path.basename(path))[0], "size": 0, "kind": "other",
           "arch": None, "formats": {}, "n_blocks": 0}
    try:
        st = os.stat(path)
        out["size"] = st.st_size
        key = (st.st_mtime_ns, st.st_size)
        if path in _PEEK and _PEEK[path][0] == key:
            return dict(_PEEK[path][1])
        mf = ModelFile(path)
        parts = mf.parts()
        out.update(kind=mf.file_kind, arch=mf.arch, formats=mf.formats(), n_blocks=parts[0]["n"] if parts else 0)
        mf.close()
        _PEEK[path] = (key, out)
    except Exception as e:                           # any damaged header: report it, keep listing the folder
        out["error"] = f"{type(e).__name__}: {e}"
    return dict(out)


def scan(folders: list[str]) -> list[dict]:
    """peek() of every model file below the folders, sorted by kind then name."""
    found = {}
    for folder in folders:
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                if f.lower().endswith(EXTS):
                    p = os.path.abspath(os.path.join(root, f))
                    found[os.path.normcase(p)] = p
    return sorted((peek(p) for p in found.values()), key=lambda x: (x["kind"], x["name"].lower()))
