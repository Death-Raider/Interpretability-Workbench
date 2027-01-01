"""Model files, view only (docs/MODEL_FILES.md): the model folders, switching part, the file report.
The folders are only ever read."""
from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from ..core import db, plots
from ..core.registry import tool
from ..core.session import SESSION

ENV = "WB_MODEL_DIRS"


def _store() -> Path:
    return db.DATA / "model_folders.json"


def _saved() -> list[str]:
    try:
        return [str(p) for p in json.loads(_store().read_text(encoding="utf-8"))]
    except (OSError, ValueError):
        return []


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def folders() -> list[dict]:
    """[{"path", "source": "env" | "user"}]: WB_MODEL_DIRS first, then the ones added in the app."""
    out: list[dict] = []
    for source, paths in (("env", os.environ.get(ENV, "").split(os.pathsep)), ("user", _saved())):
        for p in paths:
            if p.strip() and not any(_same(p, f["path"]) for f in out):
                out.append({"path": os.path.abspath(os.path.expanduser(p.strip())), "source": source})
    return out


def set_folder(path: str, remove: bool = False) -> str:
    text = path.strip().strip('"')
    if not text:
        raise ValueError("give the path of a folder with model files")
    full = os.path.abspath(os.path.expanduser(text))
    saved = _saved()
    if remove:
        if not any(_same(full, p) for p in saved):
            why = f"it comes from {ENV}" if any(_same(full, f["path"]) for f in folders()) else "it is not in the list"
            raise ValueError(f"cannot remove {full}: {why}")
        saved = [p for p in saved if not _same(full, p)]
    else:
        if not os.path.isdir(full):
            raise ValueError(f"no folder {full}")
        if any(_same(full, f["path"]) for f in folders()):
            return full
        saved.append(full)
    db.write_text_atomic(_store(), json.dumps(saved, indent=1))
    return full


def listing() -> dict:
    """The model folders and every model file below them (headers only)."""
    from ..core.modelfile import scan
    fs = folders()
    return {"folders": fs, "files": scan([f["path"] for f in fs]) if fs else []}


class FolderIn(BaseModel):
    path: str = Field("", description="a folder with .safetensors / .gguf files (it is only read). Empty = just list")
    remove: bool = Field(False, description="take the folder off the list (nothing on disk is touched)")


@tool("model_folder", "Model", "Model folders", "Add or remove a folder of model files and list what is in them.", FolderIn, needs_model=False)
def model_folder(inp: FolderIn, ctx):
    head = ""
    if inp.path.strip():
        head = f"{'Removed' if inp.remove else 'Added'} {set_folder(inp.path, inp.remove)}. "
    data = listing()
    rows = [[f["name"], f["kind"], round(f["size"] / 1e9, 2), ", ".join(f["formats"]), f["arch"] or "", f.get("error") or "", f["path"]]
            for f in data["files"]]
    return {"text": head + f"{len(rows)} model file(s) in {len(data['folders'])} folder(s). Open one with load_model and its path.",
            "table": {"columns": ["file", "kind", "GB", "formats", "arch", "problem", "path"], "rows": rows}, "data": data}


class PartIn(BaseModel):
    part: str = Field(..., description="which list of blocks to show", json_schema_extra={"choices": "parts"})


@tool("model_file_part", "Model", "Show part", "Model files: switch which list of blocks is shown.", PartIn, kinds=("file",))
def model_file_part(inp: PartIn, ctx):
    _need_file()
    info = SESSION.set_part(inp.part.strip())
    return {"text": f"Showing {info['part']} ({info['n_layers']} blocks)", "data": info}


def _need_file():
    if SESSION.model is None:
        raise RuntimeError("No model loaded. Run 'load_model' with the path of a model file first.")


class ReportIn(BaseModel):
    part: str = Field("", description="the part for the heatmap (empty = the one shown)", json_schema_extra={"choices": "parts"})


def _bytes(mf, name: str) -> int:
    """Stored bytes of one visible tensor, its unpacking helpers included (as ModelFile.formats() counts them)."""
    from ..core.modelfile import HELPERS
    helpers = (mf._sibling(name, x) for x in HELPERS)
    return mf._all[name]["nbytes"] + sum(mf._all[s]["nbytes"] for s in helpers if s)


@tool("file_report", "Model", "File report",
      "Model files: parts, blocks, tensors, size and format per role, and a heatmap of weight RMS per block and role.",
      ReportIn, long=True, kinds=("file",))
def file_report(inp: ReportIn, ctx):
    _need_file()
    mf, info = SESSION.model, SESSION.info()
    part = inp.part.strip() or info["part"]
    ids = [p["id"] for p in info["parts"]]
    if part and part not in ids:
        raise ValueError(f"no part {part!r}: this file has {', '.join(ids) or 'no repeated blocks'}")

    def row(part_id, role, n_blocks, names):
        fmts = sorted({mf.fmt(n) for n in names})
        return [part_id, role, n_blocks, len(names), round(sum(mf.numel(n) for n in names) / 1e6, 3),
                round(sum(_bytes(mf, n) for n in names) / 1e6, 2), ", ".join(fmts)]
    rows, inside = [], set()
    for pid in ids:
        roles: dict = {}
        for i, b in enumerate(mf.blocks(pid)):
            for g in b["groups"]:
                names, blocks = roles.setdefault(g["name"], ([], set()))
                names += g["tensors"]
                blocks.add(i)
                inside.update(g["tensors"])
        rows += [row(pid, role, len(blocks), names) for role, (names, blocks) in roles.items()]
    outside = [n for n in mf.names() if n not in inside]
    if outside:
        rows.append(row("(outside the parts)", "", 0, outside))
    plot, skipped = [], []
    if part:
        blocks = mf.blocks(part)
        roles = list(dict.fromkeys(g["name"] for b in blocks for g in b["groups"]))
        sums = {(r, i): [0.0, 0] for i, b in enumerate(blocks) for r in (g["name"] for g in b["groups"])}
        todo = [(i, g["name"], n) for i, b in enumerate(blocks) for g in b["groups"] for n in g["tensors"]]
        for i, role, name in ctx.progress(todo, desc="reading weights"):
            if not mf.supported(name):
                skipped.append(name)
                continue
            for x in mf.tensor(name).reshape(-1).split(1 << 22):
                sums[role, i][0] += float(x.double().square().sum())
                sums[role, i][1] += x.numel()
        z = [[(s[0] / s[1]) ** .5 if (s := sums.get((r, i))) and s[1] else None for i in range(len(blocks))] for r in roles]
        plot = [plots.heatmap(z, x=[str(b.get("label", i)) for i, b in enumerate(blocks)], y=roles,
                              title=f"weight RMS per block and role ({part})", xlabel="block")]
    text = (f"{Path(info['source']).name}: {info['file_kind']}, {info['arch'] or 'unknown architecture'}, {info['size_gb']} GB, "
            f"{len(mf.names())} tensors, {info['params_M']} M parameters, {len(ids)} part(s).")
    if skipped:
        text += f" {len(skipped)} tensor(s) in a format that cannot be read are left out of the heatmap."
    return {"text": text, "plots": plot,
            "table": {"columns": ["part", "role", "blocks", "tensors", "params (M)", "size (MB)", "format"], "rows": rows},
            "data": {"part": part, "parts": info["parts"], "skipped": skipped[:50]}}
