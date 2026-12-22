"""SQLite store: datasets, artifacts (activations, SAEs, vectors, ...) and the run log.
Large payloads live as files under data/; the DB holds metadata and paths."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# WB_DATA picks the folder. Default: data/ of the source checkout when running from one (python app.py, pip install -e .),
# else ~/.interpretability_workbench (an installed package must not write into site-packages).
DATA = Path(os.environ["WB_DATA"]).expanduser() if os.environ.get("WB_DATA") else (
    ROOT / "data" if (ROOT / "pyproject.toml").exists() and (ROOT / "intr_wrkbnch").is_dir() else Path.home() / ".interpretability_workbench")
for sub in ("datasets", "artifacts", "runs", "models", "uploads"):
    (DATA / sub).mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()
_conn = sqlite3.connect(DATA / "workbench.db", check_same_thread=False)
_conn.row_factory = sqlite3.Row
_conn.executescript("""
CREATE TABLE IF NOT EXISTS datasets(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE, kind TEXT, source TEXT, spec TEXT,
  path TEXT, n_rows INTEGER, created REAL);
CREATE TABLE IF NOT EXISTS artifacts(
  id INTEGER PRIMARY KEY, name TEXT, type TEXT, model TEXT, meta TEXT, path TEXT, created REAL);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, tool TEXT, inputs TEXT, stack TEXT, model TEXT,
  status TEXT, summary TEXT, result_path TEXT, started REAL, seconds REAL);
CREATE TABLE IF NOT EXISTS seq(name TEXT PRIMARY KEY, last INTEGER);
""")
_conn.commit()


def q(sql: str, args=(), one=False):
    with _lock:
        cur = _conn.execute(sql, args)
        rows = [dict(r) for r in cur.fetchall()]
        _conn.commit()
        return (rows[0] if rows else None) if one else rows


def insert(sql: str, args=()) -> int:
    with _lock:
        cur = _conn.execute(sql, args)
        _conn.commit()
        return cur.lastrowid


# ---------- artifacts ----------
# Caches and files are keyed by artifact id, so the id of a deleted artifact must never be handed out again
# (a plain SQLite rowid reuses the newest one). `seq` remembers the highest id ever deleted.
_LAST_ID = """SELECT MAX(IFNULL((SELECT last FROM seq WHERE name='artifacts'), 0),
                        IFNULL((SELECT MAX(id) FROM artifacts), 0))"""


def add_artifact(name: str, type_: str, model: str | None, meta: dict, path: str) -> int:
    return insert(f"INSERT INTO artifacts(id,name,type,model,meta,path,created) VALUES(({_LAST_ID})+1,?,?,?,?,?,?)",
                  (name, type_, model, json.dumps(meta), path, time.time()))


def write_text_atomic(path: Path, text: str) -> None:
    """Write next to the target, then rename over it: a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def get_artifact(aid: int, *want: str) -> dict:
    """want = the artifact types the caller can use: any other type is refused by name instead of failing on the file."""
    a = q("SELECT * FROM artifacts WHERE id=?", (aid,), one=True)
    if not a:
        raise KeyError(f"artifact {aid} not found")
    if want and a["type"] not in want:
        raise ValueError(f"artifact #{aid} ({a['name']}) is a {a['type']}, not a {' or '.join(want)}")
    a["meta"] = json.loads(a["meta"] or "{}")
    return a


def list_artifacts(type_: str | None = None) -> list[dict]:
    rows = q("SELECT * FROM artifacts" + (" WHERE type=?" if type_ else "") + " ORDER BY id DESC",
             (type_,) if type_ else ())
    for r in rows:
        r["meta"] = json.loads(r["meta"] or "{}")
    return rows


def delete_artifact(aid: int) -> None:
    """Remove an artifact's files and its row (permanent)."""
    import shutil
    a = get_artifact(aid)
    p = Path(a["path"]) if a.get("path") else None
    if p and p.is_dir():
        shutil.rmtree(p)
    elif p and p.exists():
        p.unlink()
    q(f"INSERT OR REPLACE INTO seq(name,last) VALUES('artifacts', ({_LAST_ID}))")
    q("DELETE FROM artifacts WHERE id=?", (aid,))


def artifact_dir(type_: str) -> Path:
    d = DATA / "artifacts" / type_
    d.mkdir(parents=True, exist_ok=True)
    return d
