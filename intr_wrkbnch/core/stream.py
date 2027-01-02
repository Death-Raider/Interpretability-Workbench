"""Weights that stay compressed: the stored bytes sit in (pinned) RAM or on the GPU and are unpacked on the device for
every call. They can also stay in the file: memory-mapped, or read block by block just before they are used (Reader).
See docs/PLAN_1.4.md and docs/PLAN_1.5.md."""
from __future__ import annotations

import functools
import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from .modelfile import E2M1, HADAMARD4, ModelFile

PLAIN = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
BLOCKS = {"Q4_0": (32, 18), "Q4_1": (32, 20), "Q8_0": (32, 34), "Q6_K": (256, 210),
          "Q4_K": (256, 144)}                   # (values, stored bytes)
CHUNK = 1 << 22                                 # values unpacked at a time: keeps the temporaries small


def _f16(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16)


def _blocks(b: torch.Tensor, fmt: str, work: torch.dtype) -> torch.Tensor:
    """Quantized blocks (n, bytes) -> (n, values) in `work` precision, the layouts of ggml."""
    n = b.shape[0]
    if fmt == "Q8_0":
        return b[:, 2:].contiguous().view(torch.int8).to(work).mul_(_f16(b[:, :2]))
    if fmt == "Q4_K":
        return _q4_k(b, work)
    low = b[:, :128].reshape(n, 2, 1, 64)                                   # Q6_K: 4 low bits, then 2 high bits per value
    low = torch.cat([low & 15, low >> 4], 2).reshape(n, 256)
    high = b[:, 128:192].reshape(n, 2, 1, 32)
    high = torch.cat([(high >> s) & 3 for s in (0, 2, 4, 6)], 2).reshape(n, 256)
    q = (low | (high << 4)).to(work).sub_(32)
    scale = b[:, 192:208].contiguous().view(torch.int8).to(work) * _f16(b[:, 208:210])
    return q.reshape(n, 16, 16).mul_(scale[:, :, None]).reshape(n, 256)


def _q4_k(b: torch.Tensor, work: torch.dtype) -> torch.Tensor:
    """Q4_K blocks (n, 144) -> (n, 256): d, dmin (f16), 12 bytes of 6-bit scales and minima of 8 sub-blocks, 128 bytes of
    4-bit values."""
    n = b.shape[0]
    ds, ms, high = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    scale = torch.cat([ds & 63, (high & 15) | ((ds >> 2) & 48)], 1).to(work).mul_(_f16(b[:, :2]))
    low = torch.cat([ms & 63, (high >> 4) | ((ms >> 2) & 48)], 1).to(work).mul_(_f16(b[:, 2:4]))
    pairs = F.embedding(b[:, 16:].int(), _pairs("Q4_K", b.device, work))            # (n, 128, 2): low, high nibble
    # per 32 bytes: the 32 low nibbles, then the 32 high ones
    q = pairs.reshape(n, 4, 32, 2).transpose(2, 3).reshape(n, 8, 32)
    return q.mul(scale[:, :, None]).sub_(low[:, :, None]).reshape(n, 256)


_PAIRS: dict = {}


def _pairs(fmt: str, device, dtype) -> torch.Tensor:
    """(256, 2): the two 4-bit values of a byte, low first."""
    key = fmt, device, dtype
    if key not in _PAIRS:
        b = torch.arange(256)
        _PAIRS[key] = (torch.stack([b & 15, b >> 4], 1) - (8 if fmt == "Q4_0" else 0)).to(device, dtype)
    return _PAIRS[key]


def _q4(raw: torch.Tensor, fmt: str, dtype: torch.dtype) -> torch.Tensor:
    """Q4 blocks -> (n, 32) with the values in the order of the bytes: 0, 16, 1, 17, ... One table look-up is several times
    faster than splitting the nibbles, and StreamLinear reorders its input instead of the weight."""
    head = 2 if fmt == "Q4_0" else 4
    # Q4_1 adds an offset of about the size of the values: in bf16 that rounds twice too coarsely, so it sums in f16
    work = torch.float16 if fmt == "Q4_1" and dtype != torch.float32 else dtype
    b = raw.view(-1, 16 + head)
    v = F.embedding(b[:, head:].int(), _pairs(fmt, raw.device, work)).view(len(b), 32)
    v.mul_(_f16(b[:, :2]).to(work))
    if fmt == "Q4_1":
        v.add_(_f16(b[:, 2:4]).to(work))
    return v.to(dtype)


def interleave(x: torch.Tensor) -> torch.Tensor:
    """Reorder the last axis, 32 at a time, from 0..31 to 0, 16, 1, 17, ... (the order _q4 leaves the columns in)."""
    return x.unflatten(-1, (-1, 2, 16)).transpose(-1, -2).flatten(-3)


def unpack(raw: torch.Tensor, fmt: str, shape: tuple, dtype: torch.dtype, interleaved: bool = False) -> torch.Tensor:
    """Stored bytes (1-D uint8) -> the tensor, on the bytes' device. Always a new tensor.
    interleaved: Q4 only, leave the columns in byte order (see interleave)."""
    if fmt in ("Q4_0", "Q4_1"):
        v = _q4(raw, fmt, dtype)
        if not interleaved:
            v = v.view(-1, 16, 2).transpose(1, 2)
        return v.reshape(shape)
    if fmt in PLAIN:
        return raw.view(PLAIN[fmt]).reshape(shape).to(dtype, copy=True)
    size, nbytes = BLOCKS[fmt]
    blocks = raw.view(-1, nbytes)
    out = torch.empty(len(blocks) * size, dtype=dtype, device=raw.device)
    # the stored scales are half precision, so that is enough (and half the memory traffic) unless float32 is wanted
    work = torch.float32 if dtype == torch.float32 else torch.float16
    step = CHUNK // size
    for a in range(0, len(blocks), step):
        v = _blocks(blocks[a:a + step], fmt, work)
        out[a * size:a * size + v.numel()] = v.reshape(-1)
    return out.reshape(shape)


def mapping(mf: ModelFile) -> np.ndarray | None:
    """The file as a read-only memory map when it is larger than half of the free RAM, else None."""
    if os.path.getsize(mf.path) <= psutil.virtual_memory().available / 2:
        return None
    return np.memmap(mf.path, dtype=np.uint8, mode="r")


def read_raw(mf: ModelFile, name: str, pin: bool = False, mapped: np.ndarray | None = None) -> tuple[torch.Tensor, str]:
    """(the stored bytes of one tensor, its format). mapped: a view of the file instead of a copy (never written to)."""
    e = mf._all[name]
    fmt = e["dtype"]
    if not mf._is_gguf and mf.fmt(name).startswith("int8"):
        fmt = mf.fmt(name)                                  # "int8" or "int8 rotated": read_linear adds the scales
    elif fmt not in PLAIN and (fmt not in BLOCKS or not mf._is_gguf):
        raise ValueError(f"{name}: the format '{mf.fmt(name)}' cannot run; supported: gguf Q4_0, Q4_1, Q8_0, Q6_K, Q4_K, int8, "
                         "BF16, F16, F32")
    shape = mf.shape(name)
    if fmt in BLOCKS and shape[-1] % BLOCKS[fmt][0]:
        raise ValueError(f"{name}: a {fmt} tensor with rows of {shape[-1]} values cannot be unpacked")
    if mapped is not None:
        view = mapped[e["start"]:e["start"] + e["nbytes"]]
        if view.size != e["nbytes"]:
            raise ValueError(f"the file is cut off inside {name}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                 # "not writable": nothing here writes into stored bytes
            return torch.from_numpy(view), fmt
    raw = torch.empty(e["nbytes"], dtype=torch.uint8, pin_memory=pin)
    with open(mf.path, "rb") as f:
        f.seek(e["start"])
        if f.readinto(memoryview(raw.numpy())) != raw.numel():
            raise ValueError(f"the file is cut off inside {name}")
    return raw, fmt


@functools.lru_cache(maxsize=8)
def hadamard(size: int, device="cpu") -> torch.Tensor:
    """The rotation of "convrot" int8 weights, (size, size): symmetric and orthogonal."""
    h = torch.ones(1, 1)
    for _ in range(round(math.log(size, 4))):
        h = torch.kron(h, HADAMARD4)
    return h.to(device)


def _rotated(x: torch.Tensor, group: int) -> torch.Tensor:
    """The last axis, `group` values at a time, times the rotation (in float32)."""
    return (x.float().reshape(-1, group) @ hadamard(group, x.device)).reshape(x.shape)


def read_linear(mf: ModelFile, name: str, shape: tuple, device, dtype: torch.dtype, pin: bool = False,
                mapped: np.ndarray | None = None, hold: bool = True) -> "StreamLinear":
    """A StreamLinear (without bias) of one stored weight. hold=False: its bytes stay in the file until they are needed."""
    if hold:
        raw, fmt, at = *read_raw(mf, name, pin, mapped), None
    else:
        _, fmt = read_raw(mf, name, mapped=np.memmap(mf.path, dtype=np.uint8, mode="r"))       # the checks, nothing is read
        raw, at = None, (mf.path, mf._all[name]["start"], mf._all[name]["nbytes"])
    scale, group = None, 0
    if fmt.startswith("int8"):
        scale = mf._values(mf._sibling(name, ".weight_scale") or mf._sibling(name, ".scale_weight"))
        if fmt == "int8 rotated":
            group = mf._conf[name[:-len(".weight")]].get("convrot_groupsize", 256)
    return StreamLinear(raw, fmt, shape, device, dtype, scale, group, at)


def read_into(at: tuple, out: torch.Tensor | None = None) -> torch.Tensor:
    """The bytes at (path, offset, count) of a file, into the front of `out` or a new tensor."""
    path, start, n = at
    out = torch.empty(n, dtype=torch.uint8) if out is None else out[:n]
    view = memoryview(out.numpy())
    with open(path, "rb", buffering=0) as f:
        f.seek(start)
        while len(view):
            got = f.readinto(view)
            if not got:
                raise ValueError(f"the file is cut off: {path}")
            view = view[got:]
    return out


class StreamLinear(torch.nn.Module):
    """A Linear whose weight stays as the file stores it. A bias, when there is one, is an ordinary parameter.
    int8: `scale` is one number per row (or one in all); `group` > 0: the stored rows are rotated in groups of that size.
    raw None: the bytes are in the file, at `at` = (path, offset, count). `lora` = (A, B, factor), added to the weight."""

    def __init__(self, raw: torch.Tensor | None, fmt: str, shape: tuple, device, dtype: torch.dtype,
                 scale: torch.Tensor | None = None, group: int = 0, at: tuple | None = None):
        super().__init__()
        self.out_features, self.in_features = shape
        self.group = group
        self.register_parameter("bias", None)
        self.register_buffer("scale", scale, persistent=False)
        self.raw, self.fmt, self.device, self.dtype, self.at = raw, fmt, torch.device(device), dtype, at
        self.nbytes = at[2] if raw is None else raw.numel()
        self.gpu: torch.Tensor | None = None            # the bytes on the GPU, when place() keeps them there
        self.lent: torch.Tensor | None = None           # the bytes in one of Reader's buffers, while the block runs
        self.lora: tuple | None = None

    def hold(self):
        """Read the bytes into RAM and keep them. Not pinned: Windows refuses to pin more than about 10 GB, and the failed
        call leaves the CUDA context unusable."""
        if self.raw is None:
            self.raw = read_into(self.at)

    def stored(self) -> torch.Tensor:
        """The bytes on the CPU: held, lent, or read from the file now."""
        if self.raw is not None:
            return self.raw
        return self.lent if self.lent is not None else read_into(self.at)

    def _bytes(self, device) -> torch.Tensor:
        if self.gpu is not None:
            return self.gpu
        # a lent buffer is filled again soon: that copy must have finished
        return self.stored().to(device, non_blocking=self.raw is not None)

    def _base(self, device, dtype) -> torch.Tensor:
        if self.scale is not None:
            w = self._bytes(device).view(torch.int8).float().reshape(self.out_features, self.in_features)
            w = w * self.scale.to(w.device).view(-1, 1)
            return (_rotated(w, self.group) if self.group else w).to(dtype)
        return unpack(self._bytes(device), self.fmt, (self.out_features, self.in_features), dtype)

    def _unpack(self, device, dtype) -> torch.Tensor:
        if self.lora is None:
            return self._base(device, dtype)
        a, b, factor = self.lora
        w = self._base(device, torch.float32)
        return (w + (b.to(w.device).float() @ a.to(w.device).float()) * factor).to(dtype)

    @property
    def weight(self) -> torch.Tensor:
        """The unpacked matrix, the LoRA included (a copy: writing into it changes nothing)."""
        return self._unpack(self.device, self.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self._product(x)
        if self.lora is not None:                       # on the input as it is, not the rotated one
            a, b, factor = (v.to(x.device, x.dtype, non_blocking=True) if torch.is_tensor(v) else v for v in self.lora)
            y = y + F.linear(F.linear(x, a), b) * factor
        return y

    def _product(self, x: torch.Tensor) -> torch.Tensor:
        if self.fmt in ("Q4_0", "Q4_1"):
            w = unpack(self._bytes(x.device), self.fmt, (self.out_features, self.in_features), x.dtype, interleaved=True)
            return F.linear(interleave(x), w, self.bias)
        if self.scale is not None:
            # x (W R)^T = (x R) W^T, R being symmetric: rotating the input is far cheaper than rotating the weight
            if self.group:
                x = _rotated(x, self.group).to(x.dtype)
            w = self._bytes(x.device).view(torch.int8).to(x.dtype).reshape(self.out_features, self.in_features)
            y = F.linear(x, w)
            y = (y.float() * self.scale.to(y.device)).to(y.dtype)
            return y if self.bias is None else y + self.bias
        return F.linear(x, self._base(x.device, x.dtype), self.bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, {self.fmt}"


class Reader:
    """Blocks whose bytes are neither on the GPU nor held in RAM: read from the file just before the block runs, into two
    fixed sets of buffers (one in use, one being filled by a thread, one block ahead). Fresh tensors for every read would
    stay with the allocator and fill the RAM."""

    def __init__(self, blocks):
        self.parts = [linears(b) for b in blocks]
        self.buffers, self.ahead = [None, None], None
        self.pool = ThreadPoolExecutor(1)
        for i, block in enumerate(blocks):
            block.register_forward_pre_hook(lambda _m, _a, i=i: self._before(i))
            block.register_forward_hook(lambda _m, _a, _o, i=i: self._after(i), always_call=True)

    def _missing(self, i: int) -> bool:
        return any(m.gpu is None and m.raw is None for m in self.parts[i])

    def _read(self, i: int, k: int) -> list[torch.Tensor]:
        if self.buffers[k] is None:
            sizes = [max(parts[j].nbytes for parts in self.parts) for j in range(len(self.parts[0]))]
            self.buffers[k] = [torch.empty(n, dtype=torch.uint8) for n in sizes]
        return [read_into(m.at, b) if m.raw is None else m.raw for m, b in zip(self.parts[i], self.buffers[k])]

    def _before(self, i: int):
        k = 1
        if self._missing(i):
            if self.ahead and self.ahead[0] == i:
                (_, job, k), self.ahead = self.ahead, None
                data = job.result()
            else:
                if self.ahead:                          # it writes into a buffer: let it finish
                    self.ahead[1].result()
                    self.ahead = None
                k = 0
                data = self._read(i, k)
            for m, d in zip(self.parts[i], data):
                m.lent = d
        n = len(self.parts)
        after = next((j % n for j in range(i + 1, i + n) if self._missing(j % n)), None)
        if after is not None and self.ahead is None:
            self.ahead = after, self.pool.submit(self._read, after, 1 - k), 1 - k

    def _after(self, i: int):
        for m in self.parts[i]:
            m.lent = None


def add_lora(model: torch.nn.Module, names: dict[str, str], lora: ModelFile, dtype: torch.dtype) -> int:
    """Give each StreamLinear the adapter the LoRA file holds for it ("diffusion_model.<name in the model file>.lora_A /
    .lora_B / .alpha"). Returns how many."""
    n = 0
    for path, m in model.named_modules():
        if not isinstance(m, StreamLinear):
            continue
        key = "diffusion_model." + names[path + ".weight"].removesuffix(".weight")
        if key + ".lora_A.weight" not in lora._all:
            continue
        a, b = (load_tensor(lora, f"{key}.lora_{x}.weight", "cpu", dtype) for x in "AB")
        if (b.shape[0], a.shape[1]) != (m.out_features, m.in_features):
            raise ValueError(f"the LoRA does not fit the model at {key}")
        alpha = float(lora._values(key + ".alpha")[0]) if key + ".alpha" in lora._all else a.shape[0]
        m.lora = a, b, alpha / a.shape[0]
        n += 1
    return n


def fill(model: torch.nn.Module, mf: ModelFile, names: dict[str, str], device, dtype: torch.dtype,
         on_demand: str | None = None) -> torch.nn.Module:
    """A model made on the meta device gets its tensors from the file (names: the model's name -> the file's): Linear
    weights stay compressed, everything else (biases too) is unpacked. on_demand: the Linears whose name starts with this
    are not read at all (hold() or a Reader does that); the others are held."""
    mapped = None if on_demand else mapping(mf)
    pin = str(device).startswith("cuda") and mapped is None
    linear = {n + ".weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    for name, want in model.state_dict().items():            # a weight comes before its bias
        parent, _, leaf = name.rpartition(".")
        if name in linear:
            above, _, child = parent.rpartition(".")
            setattr(model.get_submodule(above), child,
                    read_linear(mf, names[name], tuple(want.shape), device, dtype, pin, mapped,
                                hold=not (on_demand and name.startswith(on_demand))))
            continue
        module = model.get_submodule(parent)
        raw, fmt = read_raw(mf, names[name])
        if leaf in module._buffers:
            module._buffers[leaf] = unpack(raw, fmt, tuple(want.shape), torch.float32)
        else:
            module._parameters[leaf] = torch.nn.Parameter(unpack(raw, fmt, tuple(want.shape), dtype), requires_grad=False)
    return model


def linears(module: torch.nn.Module) -> list[StreamLinear]:
    return [m for m in module.modules() if isinstance(m, StreamLinear)]


def numel(module: torch.nn.Module) -> int:
    """Parameters of a module, the compressed weights counted as weights."""
    return sum(p.numel() for p in module.parameters()) + sum(m.in_features * m.out_features for m in linears(module))


def place(modules, budget_bytes: float) -> int:
    """Keep the first modules (blocks) that fit into the budget on the GPU, still compressed; the rest stays in RAM.
    Returns how many are on the GPU. A budget of 0 takes everything off."""
    n, used, fits = 0, 0, True
    for block in modules:
        parts = linears(block)
        used += sum(m.nbytes for m in parts)
        fits = fits and used <= budget_bytes
        for m in parts:
            if not fits or m.device.type != "cuda":
                m.gpu = None
            elif m.gpu is None:
                m.gpu = m.stored().to(m.device, non_blocking=m.raw is not None)
        n += int(fits and all(m.device.type == "cuda" for m in parts))
    return n


def load_tensor(mf: ModelFile, name: str, device, dtype: torch.dtype) -> torch.Tensor:
    """One tensor of a file, unpacked on the device. int8 (plain or rotated) and nvfp4 are unpacked there too, not on
    the CPU."""
    e, fmt, shape = mf._all[name], mf.fmt(name), mf.shape(name)
    if fmt == "nvfp4" and not mf._is_gguf:
        return _nvfp4(mf, name, device, dtype)
    if fmt.startswith("int8") and not mf._is_gguf:
        x = torch.from_numpy(mf._bytes(name)).to(device).view(torch.int8).float().reshape(shape)
        scale = mf._values(mf._sibling(name, ".weight_scale") or mf._sibling(name, ".scale_weight")).to(device)
        x = x * (scale[0] if scale.numel() == 1 else scale.view(-1, *[1] * (len(shape) - 1)))
        if fmt == "int8 rotated":
            size = mf._conf[name[:-len(".weight")]].get("convrot_groupsize", 256)
            x = (x.reshape(-1, size) @ hadamard(size, device)).reshape(shape)
        return x.to(dtype)
    if e["dtype"] in PLAIN:
        return unpack(torch.from_numpy(mf._bytes(name)).to(device), e["dtype"], shape, dtype)
    return mf.tensor(name).to(device, dtype)


def _nvfp4(mf: ModelFile, name: str, device, dtype: torch.dtype) -> torch.Tensor:
    """The layout of core/modelfile.py (4-bit values, one fp8 scale per 16 columns), 512 rows at a time on the device."""
    (rows, half), (_, cols) = mf._all[name]["shape"], mf.shape(name)
    q = torch.from_numpy(mf._bytes(name)).view(rows, half).to(device)
    scales = mf._values(mf._sibling(name, ".weight_scale")).to(device)
    scales = scales * mf._values(mf._sibling(name, ".weight_scale_2")).to(device)
    pre = mf._sibling(name, ".pre_quant_scale")
    pre = mf._values(pre).to(device) if pre else None
    tiles = math.ceil(half * 2 / 16 / 4)
    c = torch.arange(half * 2 // 16, device=device)
    lut = E2M1.to(device)
    out = torch.empty(rows, cols, dtype=dtype, device=device)
    for a in range(0, rows, 512):
        b = min(a + 512, rows)
        x = q[a:b]
        v = lut[torch.stack((x >> 4, x & 15), -1).view(b - a, -1).long()]
        r = torch.arange(a, b, device=device)[:, None]
        at = (r // 128 * tiles + c // 4) * 512 + r % 32 * 16 + r % 128 // 32 * 4 + c % 4
        v = (v.view(b - a, -1, 16) * scales[at][..., None]).view(b - a, -1)[:, :cols]
        out[a:b] = v * pre if pre is not None else v
    return out
