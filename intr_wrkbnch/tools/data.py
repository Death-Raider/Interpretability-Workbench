"""Dataset tools: built-in, uploaded file, HF link, pasted text; preview; delete."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..core import datasets as D
from ..core import db
from ..core.registry import tool

Kind = Literal["corpus", "probe", "contrast"]
COLS_HELP = 'JSON map of our field -> your column, e.g. {"text": "body"} or {"input": "q", "target": "a"}. Blank = guess.'


def _cols(s: str) -> dict:
    import json
    return json.loads(s) if s and s.strip() else {}


def _progress(ctx):
    """Callback for the dataset builders: shows 'what, rows so far' in the Jobs panel and lets Cancel stop the download."""
    import time
    from intr_wrkbnch.core.registry import Cancelled
    t0 = time.time()

    def cb(desc, done, total):
        j = getattr(ctx, "job", None)
        if not j:
            return
        if j.cancel:
            j.raised = True
            raise Cancelled()
        j.desc = f"{desc}: {done}/{total} rows"
        if total:
            j.progress = min(1.0, done / total)
            j.eta = (time.time() - t0) / done * (total - done) if done else None
    return cb


def _done(d):
    return {"text": f"dataset '{d['name']}' ({d['kind']}, {d['n_rows']} rows) saved",
            "data": {k: d[k] for k in ("name", "kind", "source", "n_rows")}}


class BuiltinIn(BaseModel):
    key: str = Field("probe_words", json_schema_extra={"choices": "builtins"})
    name: str = Field("", description="blank = same as key")
    samples_per_source: int = Field(300, description="corpus_mix only")


@tool("dataset_builtin", "Data", "Add built-in dataset", "corpus_mix (SmolLM3 CorpusBuilder), probe_words, contrast_sentiment.",
      BuiltinIn, long=True, needs_model=False)
def ds_builtin(inp: BuiltinIn, ctx):
    return _done(D.add_builtin(inp.key, inp.name or None, inp.samples_per_source, cb=_progress(ctx)))


class HFIn(BaseModel):
    link: str = Field("Salesforce/wikitext", description="HF dataset id or huggingface.co/datasets/... link")
    name: str = "wikitext_sample"
    kind: Kind = "corpus"
    config: str = Field("", description="subset/config name, e.g. wikitext-103-raw-v1 or main; blank = default")
    split: str = "train"
    columns: str = Field("", description=COLS_HELP)
    max_rows: int = 2000


@tool("dataset_hf", "Data", "Add dataset from HF link", "Streams the first max_rows rows.", HFIn, long=True, needs_model=False)
def ds_hf(inp: HFIn, ctx):
    return _done(D.add_hf(inp.link, inp.name, inp.kind, inp.config or None, inp.split, _cols(inp.columns), inp.max_rows, cb=_progress(ctx)))


class UploadIn(BaseModel):
    file: str = Field(..., description="pick a file already uploaded, or press 'Upload file…' to add one from your computer",
                      json_schema_extra={"choices": "uploads", "upload": True})
    name: str = "my_dataset"
    kind: Kind = "corpus"
    columns: str = Field("", description=COLS_HELP)
    max_rows: int = 0


@tool("dataset_upload", "Data", "Add dataset from uploaded file", "txt (one text per line), csv, jsonl, json, parquet.",
      UploadIn, needs_model=False)
def ds_upload(inp: UploadIn, ctx):
    return _done(D.add_upload(str(db.DATA / "uploads" / inp.file), inp.name, inp.kind, _cols(inp.columns),
                              inp.max_rows or None))


class ImagesIn(BaseModel):
    files: str = Field(..., description="uploaded pictures, comma-separated (png, jpg, webp, bmp, gif, tiff), and/or .zip files of pictures, "
                                        "and/or .parquet files of an HF image dataset (also a local path, e.g. one in the HF cache). 'Upload files…' accepts several at once",
                       json_schema_extra={"choices": "uploads", "upload": True, "multi_upload": True})
    name: str = "my_images"
    max_images: int = Field(0, description="keep at most this many (0 = all)")


@tool("dataset_images", "Data", "Add image dataset",
      "Pictures for vision-encoder SAEs and transcoders (sites vis_*, proj_out): upload several images or a .zip of them. "
      "Stored like the other datasets and listed with them (kind images).", ImagesIn, needs_model=False)
def ds_images(inp: ImagesIn, ctx):
    names = [n.strip() for n in inp.files.split(",") if n.strip()]
    if not names:
        raise ValueError("no files given: upload pictures or a .zip first")
    paths = []
    for n in names:
        p = db.DATA / "uploads" / n
        if not p.is_file() and Path(n).is_file():       # a local path (e.g. a parquet in the HF cache) works too
            p = Path(n)
        if not p.is_file():
            raise ValueError(f"no uploaded file or local path {n!r}")
        paths.append(p)
    d = D.add_images(paths, inp.name, inp.max_images or None)
    res = _done(d)
    sk = d["spec"].get("skipped") if isinstance(d.get("spec"), dict) else None
    if sk:
        res["text"] += f" ({sk} unreadable file(s) skipped)"
    return res


class InlineIn(BaseModel):
    name: str = "pasted"
    kind: Kind = "corpus"
    text: str = Field("", description="corpus: one per line | probe: input || target || category | contrast: a || b",
                      json_schema_extra={"multiline": True})


@tool("dataset_paste", "Data", "Add dataset by pasting", "Quick datasets typed or pasted in.", InlineIn, needs_model=False)
def ds_paste(inp: InlineIn, ctx):
    return _done(D.add_inline(inp.name, inp.kind, inp.text))


class PreviewIn(BaseModel):
    name: str = Field(..., json_schema_extra={"choices": "datasets"})
    n: int = 20


@tool("dataset_preview", "Data", "Preview dataset", "First n rows.", PreviewIn, needs_model=False)
def ds_preview(inp: PreviewIn, ctx):
    rows = D.rows(inp.name, inp.n)
    cols = list(rows[0].keys()) if rows else []
    d = D.get(inp.name)
    return {"text": f"{d['name']}: {d['kind']} from {d['source']}, {d['n_rows']} rows",
            "table": {"columns": cols, "rows": [[r.get(c, "") for c in cols] for r in rows]}}


class DelIn(BaseModel):
    name: str = Field(..., json_schema_extra={"optional": True, "choices": "datasets"})


@tool("dataset_delete", "Data", "Delete dataset", "", DelIn, needs_model=False)
def ds_delete(inp: DelIn, ctx):
    D.delete(inp.name)
    return {"text": f"deleted {inp.name}"}
