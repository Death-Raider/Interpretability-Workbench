"""The weight tools on image UNets and text-to-image transformers (docs/PLAN_JOIN.md, 2.0.4). A layer is a UNet unit or a
transformer block; its tensors are read one at a time. Compressed weights are unpacked and never written."""
from __future__ import annotations

import contextlib
import functools
import os

import torch

from ..core import diffusion as D
from ..core import datasets as DS
from ..core import dit, stream
from ..core import picture_acts as PA
from ..core import pictures as PI
from ..core import plots as P
from ..core import weights as W
from ..core.conditions import condition, parse as parse_condition
from ..core.hfcache import resolve_local
from ..core.hooks import STACK
from ..core.modelfile import ModelFile
from ..core.picture_form import unset
from ..core.session import SESSION, find_unet
from .circuit_pictures import _names, _prompt
from .stack import parse_layers, parse_steps

NO_LANDSCAPE = ("Weight landscapes are not available on a compressed transformer (its weights stay compressed and are never "
                "written): use weight_diff, weight_compare, or switch parts off with the Stack.")
NO_GRADIENT = ("Gradients are not available on a compressed transformer: use model:<other model file> or random:<seed> "
               "as the direction.")
SOURCES = "random[:seed] | model:<other checkpoint> | wdir:<artifact id> | grad[:<dataset>] (image UNets)"
RANDOM_TWO = "random:0\nrandom:1"


def layers_of(text: str, spread: int = 1) -> list[int]:
    """The chosen layers, each once; blank = `spread` of them over the model."""
    if text.strip():
        return sorted(set(parse_layers(text)))
    n = SESSION.n_layers
    return [n // 2] if spread == 1 else PA.record_steps(None, n)


# ----------------------------------------------------------------------------- the weights of the loaded model
def _linears(layer: int) -> dict:
    if SESSION.kind != "dit":
        return {}
    return {f"{n}.weight": m for n, m in SESSION.layers[layer].named_modules() if isinstance(m, stream.StreamLinear)}


def shapes(layer: int) -> dict[str, tuple]:
    out = {k: (m.out_features, m.in_features) for k, m in _linears(layer).items()}
    out.update({k: tuple(p.shape) for k, p in SESSION.layers[layer].named_parameters()})
    return out


def _unpacked(m: stream.StreamLinear) -> torch.Tensor:
    return m._base(SESSION.device, torch.float32).cpu()


def mine(layer: int, name: str) -> torch.Tensor:
    """One tensor of the loaded model, float32 on the CPU (a compressed one without its LoRA)."""
    m = _linears(layer).get(name)
    if m is not None:
        return _unpacked(m)
    return dict(SESSION.layers[layer].named_parameters())[name].detach().float().cpu()


# ----------------------------------------------------------------------------- another checkpoint
class _Other:
    """Another checkpoint of the loaded model: a diffusers UNet, or a model file of a transformer."""

    def __init__(self, ref: str):
        ref = ref.strip().removeprefix("model:")
        if not ref:
            raise ValueError("name another checkpoint: " + ("a model file (.safetensors or .gguf)" if SESSION.kind == "dit"
                                                            else "a diffusers model folder or id"))
        self.ref = ref
        if SESSION.kind == "dit":
            if not os.path.isfile(ref):
                raise ValueError(f"{ref!r} is not a model file")
            self.mf = ModelFile(ref)
            family = dit.family()
            if dit.family_of(self.mf) is not family:
                raise ValueError(f"{ref} is not a {family.name} file: architectures differ")
            self.names = family.names(self.mf, dit._names(self.mf))
        else:
            src = resolve_local(ref)[0]
            found = find_unet(src)
            if found is None:
                raise ValueError(f"{ref!r} is not a diffusers image UNet")
            sub = {"subfolder": found[0]} if found[0] else {}
            self.model = type(SESSION.model).from_pretrained(src, torch_dtype=torch.float32, low_cpu_mem_usage=False, **sub).eval()
            self.params = dict(self.model.named_parameters())

    def _file_name(self, full: str, shape: tuple) -> str:
        n = self.names.get(full)
        if n is None or tuple(self.mf.shape(n)) != shape:
            raise ValueError(f"{self.ref} lacks {full} in this shape: architectures differ")
        return n

    def linear(self, full: str, shape: tuple) -> stream.StreamLinear:
        return stream.read_linear(self.mf, self._file_name(full, shape), shape, SESSION.device, SESSION.dtype)

    def param(self, full: str, like: torch.Tensor) -> torch.Tensor:
        """A tensor the loaded model holds as a parameter, in its dtype."""
        if SESSION.kind == "dit":
            return stream.load_tensor(self.mf, self._file_name(full, tuple(like.shape)), "cpu", like.dtype)
        p = self.params.get(full)
        if p is None or p.shape != like.shape:
            raise ValueError(f"{self.ref} lacks {full} in this shape: architectures differ")
        return p.detach().to(like.dtype)

    def tensor(self, layer: int, name: str) -> torch.Tensor:
        """The tensor `name` of one layer, float32 on the CPU."""
        if SESSION.kind == "dit":
            full = f"{dit.family().blocks}.{layer}.{name}"
        else:
            child, rest = name.split(".", 1)
            full = f"{SESSION.layers[layer].paths[child]}.{rest}"
        m = _linears(layer).get(name)
        if m is not None:
            return _unpacked(self.linear(full, (m.out_features, m.in_features)))
        return self.param(full, dict(SESSION.layers[layer].named_parameters())[name]).float().cpu()


@contextlib.contextmanager
def _swapped(ref: str):
    """The live model with the other checkpoint's weights; its own are put back exactly."""
    other = _Other(ref)
    params, linears = [], []
    if SESSION.kind == "dit":
        linears = [(n, m) for n, m in SESSION.model.named_modules() if isinstance(m, stream.StreamLinear)]
    todo = [(p, other.param(n, p)) for n, p in SESSION.model.named_parameters()]
    new = [other.linear(n + ".weight", (m.out_features, m.in_features)) for n, m in linears]
    keys = ("raw", "fmt", "group", "nbytes", "at", "gpu", "lent")
    try:
        with torch.no_grad():
            for p, t in todo:
                params.append((p, p.detach().clone()))
                p.copy_(t)
        kept = [({k: getattr(m, k) for k in keys}, m.scale) for _, m in linears]
        try:
            for (_, m), o in zip(linears, new):
                for k in keys:
                    setattr(m, k, getattr(o, k))
                m.scale = o.scale
            yield
        finally:
            for (_, m), (old, scale) in zip(linears, kept):
                for k, v in old.items():
                    setattr(m, k, v)
                m.scale = scale
    finally:
        with torch.no_grad():
            for p, t in params:
                p.copy_(t)


@contextlib.contextmanager
def version(spec: str):
    """core/conditions.condition on an image model: model:<checkpoint> parts swap the weights."""
    refs = [p.strip()[6:] for p in (spec or "").split("+") if p.strip().lower().startswith("model:")]
    rest = "+".join(p for p in (spec or "").split("+") if not p.strip().lower().startswith("model:")) or "base"
    parse_condition(rest)
    with _swapped(refs[-1]) if refs else contextlib.nullcontext():
        with condition(rest):
            yield


# ----------------------------------------------------------------------------- directions
def _prompts(text: str) -> list[str]:
    got = [_prompt(p.strip()) for p in text.splitlines() if p.strip()]
    if not got:
        raise ValueError("no prompts")
    return got


def _shot(opt: dict, prompt: str, seed: int, use_stack: bool = False) -> PI.Shot:
    size = opt.get("size") or (256 if SESSION.kind == "dit" else None)
    g = opt.get("guidance", -1)
    return PI.render(_prompt(prompt), seed=seed, steps=opt.get("steps") or None, size=size, guidance=None if g < 0 else g,
                     use_stack=use_stack)


def _gradient(dataset: str, layers: list[int], opt: dict, ctx) -> dict:
    """The gradient of the prediction's strength <new, old> / |old|^2 over a few prompts, at the recorded steps."""
    if SESSION.kind == "dit":
        raise ValueError(NO_GRADIENT)
    if dataset:
        texts = [r.get("input") or r.get("text") or r.get("a") for r in DS.rows(dataset, 4)]
    else:
        texts = _prompts(opt["prompts"])[:4]
    params = {l: dict(SESSION.layers[l].named_parameters()) for l in layers}
    flat = [p for d in params.values() for p in d.values()]
    was = [p.requires_grad for p in flat]
    total = [torch.zeros(p.shape) for p in flat]
    try:
        for i, text in enumerate(ctx.progress(texts, desc="gradient")):
            run = _shot(opt, text, opt["seed"] + i).run
            for s in PA.record_steps(parse_steps(opt.get("record", "")), len(run.timesteps)):
                x = run.xs[s].to(SESSION.device, SESSION.dtype)
                for p in flat:
                    p.requires_grad_(True)
                with torch.enable_grad(), STACK.run(use_stack=False, step=s):
                    new = D.call(run, x, run.timesteps[s]).float()
                    old = new.detach()
                    got = torch.autograd.grad((new * old).sum() / (old ** 2).sum().clamp(min=1e-12), flat, allow_unused=True)
                for t, g in zip(total, got):
                    if g is not None:
                        t += g.float().cpu() / len(texts)
    finally:
        for p, r in zip(flat, was):
            p.requires_grad_(r)
    it = iter(total)
    return {l: {k: next(it) for k in d} for l, d in params.items()}


def directions(spec: str, layers: list[int], opt: dict, ctx) -> dict[int, dict]:
    """{layer: {tensor name: float32}} of one spec. opt: prompts and how the pictures are made (for grad)."""
    spec = spec.strip()
    kind, _, arg = spec.partition(":")
    if kind == "random":
        seed = int(arg or 0)
        out = {}
        for l in layers:
            g = torch.Generator().manual_seed(seed * 1000 + l)
            out[l] = {k: torch.randn(s, generator=g) for k, s in shapes(l).items()}
        return out
    if kind == "model":
        other = _Other(arg)
        return {l: {k: other.tensor(l, k) - mine(l, k) for k in shapes(l)}
                for l in ctx.progress(layers, desc="reading the other checkpoint")}
    if kind == "grad":
        return _gradient(arg, layers, opt, ctx)
    if kind == "wdir":
        a = W.db.get_artifact(int(arg), "wdir")
        t = W.load_file(a["path"])
        out = {l: {k[len(f"L{l}."):]: v for k, v in t.items() if k.startswith(f"L{l}.")} for l in layers}
        rest = [l for l in layers if not out[l]]
        if rest:
            src = a["meta"].get("source", "")
            if not src or src == spec:
                raise KeyError(f"{spec} has no layer {rest} and no recipe to rebuild it")
            made = directions(src, rest, a["meta"].get("options") or opt, ctx)
            out.update({l: normalise(made[l], l, a["meta"].get("norm", "none")) for l in rest})
        for l in layers:
            if {k: tuple(v.shape) for k, v in out[l].items()} != shapes(l):
                raise ValueError(f"{spec} was made on another model: layer {l} has other tensors")
        return out
    raise ValueError(f"bad weight direction {spec!r} on an image model ({SOURCES})")


def normalise(d: dict, layer: int, how: str) -> dict:
    return d if how == "none" else W.normalise(d, layer, how, {k: mine(layer, k) for k in d})


def _norm(layer: int, name: str) -> float:
    return float(mine(layer, name).norm())


def _columns(per_layer: list[dict]) -> tuple[list[str], list[list]]:
    """Layers differ in their tensors: one column per name, None where a layer has none."""
    names = list(dict.fromkeys(k for d in per_layer for k in d))
    return names, [[d.get(k) for k in names] for d in per_layer]


def _mean(row: list) -> float:
    got = [v for v in row if v is not None]
    return sum(got) / len(got)


def _options(inp) -> dict:
    return {k: getattr(inp, k) for k in ("prompts", "steps", "size", "guidance", "seed", "record")}


# ----------------------------------------------------------------------------- the tools
def weight_direction(inp, ctx):
    PI.require()
    layers = layers_of(unset(inp, "layers", ""))
    source = unset(inp, "source", "random:0")
    dirs = directions(source, layers, _options(inp), ctx)
    dirs = {l: normalise(dirs[l], l, inp.norm) for l in layers}
    rel = [{k.replace(".weight", ""): float(v.norm()) / max(_norm(l, k), 1e-12) for k, v in dirs[l].items()} for l in layers]
    short, z = _columns(rel)
    labels = [_names()[l] for l in layers]
    name = inp.name or source.replace(":", "_").replace("/", "_").replace("\\", "_")
    aid = W.save_wdir(name, dirs, {"source": source, "norm": inp.norm, "picture": True, "options": _options(inp)})
    return {"text": f"saved weight direction wdir:{aid} '{name}' over {len(layers)} layers ({', '.join(labels)}).",
            "plots": [P.heatmap(z, short, labels, f"|delta| / |W| per tensor ({source})", "tensor", "layer"),
                      P.lines({"mean rel. size": [_mean(r) for r in z]}, labels, "relative size per layer", "layer")],
            "artifacts": [aid], "data": {"wdir": aid}}


def weight_compare(inp, ctx):
    PI.require()
    specs = [s.strip() for s in unset(inp, "directions", RANDOM_TWO).splitlines() if s.strip()]
    if len(specs) < 2:
        raise ValueError("give at least two directions")
    layers = layers_of(unset(inp, "layers", ""), spread=4)
    ds = {s: directions(s, layers, _options(inp), ctx) for s in specs}
    pairs = [(a, b) for i, a in enumerate(specs) for b in specs[i + 1:]]
    z = [[W.cosine(ds[a][l], ds[b][l]) for l in layers] for a, b in pairs]
    labels, names = [f"{a} | {b}" for a, b in pairs], [_names()[l] for l in layers]
    out = {"text": "cosine over all tensors of each layer (random pairs sit near 0 in this many dimensions).",
           "plots": [P.heatmap(z, names, labels, "cosine(direction A, direction B) per layer", "layer",
                               colorscale="RdBu", zmin=-1, zmax=1),
                     P.lines(dict(zip(labels, z)), names, "cosine per layer", "layer", "cosine")],
           "data": {"pairs": labels, "layers": layers, "cos": z}}
    if inp.detail_layer in layers:
        L, keys = inp.detail_layer, list(shapes(inp.detail_layer))
        out["table"] = P.table(["pair"] + [k.replace(".weight", "") for k in keys],
                               [[f"{a} vs {b}"] + [round(W.cosine({k: ds[a][L][k]}, {k: ds[b][L][k]}), 4) for k in keys]
                                for a, b in pairs])
    return out


def weight_diff(inp, ctx):
    PI.require()
    ref = unset(inp, "other", "").strip()
    other = _Other(ref)
    rel = []
    for l in ctx.progress(range(SESSION.n_layers), desc="layers"):
        row = {}
        for k in shapes(l):                     # one tensor at a time
            w = mine(l, k)
            row[k.replace(".weight", "")] = float((other.tensor(l, k) - w).norm()) / max(float(w.norm()), 1e-12)
        rel.append(row)
    names = _names()
    short, z = _columns(rel)
    per_tensor = [_mean([r[i] for r in z]) for i in range(len(short))]
    top = sorted(((v, names[l], k) for l, r in enumerate(rel) for k, v in r.items()), reverse=True)[:10]
    return {"text": f"{other.ref} vs {SESSION.source}: most-changed tensors: " + ", ".join(f"{l} {k} {v:.3%}" for v, l, k in top),
            "plots": [P.heatmap(z, short, names, "relative change |dW|/|W|", "tensor", "layer"),
                      P.lines({"mean": [_mean(r) for r in z]}, names, "mean relative change per layer", "layer"),
                      P.bars(short, per_tensor, "mean relative change per tensor type")],
            "data": {"tensors": short, "rel": z}}


def _axis(text: str, n: int) -> list[float]:
    a, b = [float(x) for x in text.replace(" ", "").split(",")]
    return torch.linspace(a, b, n).tolist() if n > 1 else [a]


def perturb_landscape(inp, ctx):
    PI.require()
    if SESSION.kind == "dit":
        raise ValueError(NO_LANDSCAPE)
    layers = layers_of(unset(inp, "layers", ""))
    n = unset(inp, "steps", 5)
    A = _axis(unset(inp, "alpha", "-0.2,0.2"), n)
    two = bool(inp.d2.strip())
    B = _axis(unset(inp, "beta", "-0.2,0.2"), n) if two else [0.0]
    opt = {"prompts": inp.prompt, "steps": inp.denoise_steps, "size": inp.size, "guidance": inp.guidance, "seed": inp.seed,
           "record": inp.record}
    make = functools.partial(_shot, opt, inp.prompt, inp.seed, inp.use_stack)
    ctx.log("making the picture ...")
    m = PI.Measure(make().run, parse_steps(inp.record), "", inp.use_stack)
    names = [_names()[l] for l in layers]
    d1 = directions(inp.d1, layers, opt, ctx)
    d1 = {l: normalise(d1[l], l, inp.norm) for l in layers}
    notes, d2 = [], None
    if two:
        d2 = directions(inp.d2, layers, opt, ctx)
        d2 = {l: normalise(d2[l], l, inp.norm) for l in layers}
        for l in layers:
            notes.append(f"{_names()[l]}: cos(d1,d2) before orthogonalising = {W.cosine(d1[l], d2[l]):.4f}")
            if inp.orthogonalise:
                d2[l] = W.orthogonalise(d2[l], d1[l])
    ends_a, ends_b = (0, len(A) - 1), (0, len(B) - 1)
    wanted = list(dict.fromkeys([(i, j) for i in ends_b for j in ends_a] + [(len(B) // 2, len(A) // 2)]))
    z = [[0.0] * len(A) for _ in B]
    shots = {}
    with contextlib.ExitStack() as held:                # restores the weights, also after an error or a cancel
        setters = [(l, held.enter_context(W.perturbed(l))) for l in layers]
        for i, j in ctx.progress([(i, j) for i in range(len(B)) for j in range(len(A))], desc="grid"):
            for l, setw in setters:
                setw([(A[j], d1[l])] + ([(B[i], d2[l])] if two else []))
            z[i][j] = m.change(m.predict())
            if (i, j) in wanted:
                shots[i, j] = make()
    notes.append(f"restore check: change of the prediction after the run = {m.change(m.predict()):.2e} (should be 0)")
    title = f"change of the prediction, {', '.join(names)}"
    if two:
        plots = [P.surface(z, A, B, title, "alpha (d1)", "beta (d2)", "change"),
                 P.heatmap(z, A, B, title, "alpha (d1)", "beta (d2)")]
    else:
        plots = [P.lines({"change": z[0]}, A, title, "alpha", "change")]
    plots.append(PI.strip([shots[k] for k in wanted],
                          [f"a={A[j]:.2g}" + (f" b={B[i]:.2g}" if two else "") for i, j in wanted],
                          "pictures at the corners and the centre"))
    return {"text": f"{len(A)}x{len(B)} grid over {', '.join(names)}, largest change {max(map(max, z)):.4g}.\n" + "\n".join(notes),
            "plots": plots, "data": {"alpha": A, "beta": B, "layers": layers, "change": z}}
