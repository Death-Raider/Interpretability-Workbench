"""The web pages and the files they load. No model needed.
Run:  .venv\\Scripts\\python -m pytest tests/test_routes.py -q
"""
import re
from pathlib import Path

from fastapi.testclient import TestClient

import interpretability_workbench
from intr_wrkbnch.server import STATIC, app

client = TestClient(app)

HTML_REF = re.compile(r"""\b(?:src|href)\s*=\s*["']([^"']+)["']""")
JS_IMPORT = re.compile(r"""(?:\bfrom\s*|\bimport\s*\(?\s*)["']((?:\.{1,2}|/static)/[^"']+)["']""")
CSS_REF = re.compile(r"""url\(\s*["']?([^"')]+)["']?\s*\)|@import\s+["']([^"']+)["']""")


def test_pages():
    for path in ("/", "/ui", "/classic"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers["content-type"].startswith("text/html"), path
    assert client.get("/").content == client.get("/ui").content
    assert client.get("/").content != client.get("/classic").content


def test_v2_redirects_to_root():
    r = client.get("/v2", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/"


def _resolve(ref: str, base: Path) -> Path | None:
    """The file a reference points to, or None if it is not a file of ours (a route, an anchor, a data: URL)."""
    ref = ref.split("?")[0].split("#")[0]
    if not ref or ref.startswith(("data:", "http:", "https:")):
        return None
    if ref.startswith("/static/"):
        return STATIC / ref[len("/static/"):]
    return None if ref.startswith("/") else (base.parent / ref).resolve()


def _refs(f: Path) -> list:
    text = f.read_text(encoding="utf-8")
    if f.suffix == ".html":
        return HTML_REF.findall(text) + JS_IMPORT.findall(text) + [a or b for a, b in CSS_REF.findall(text)]
    if f.suffix == ".css":
        return [a or b for a, b in CSS_REF.findall(text)]
    if f.suffix == ".js" and not f.name.endswith(".min.js"):
        return JS_IMPORT.findall(text)
    return []


def test_every_referenced_file_exists():
    todo = [STATIC / "ui" / "index.html", STATIC / "index.html"]
    seen, missing = set(todo), []
    while todo:
        f = todo.pop()
        for ref in _refs(f):
            target = _resolve(ref, f)
            if target is None or target in seen:
                continue
            seen.add(target)
            if target.is_file():
                todo.append(target)
            else:
                missing.append(f"{f.relative_to(STATIC).as_posix()} -> {ref}")
    assert not missing, missing
    names = {p.relative_to(STATIC).as_posix() for p in seen}
    # the walk really followed the imports
    assert {"ui/js/main.js", "ui/vendor/OrbitControls.js", "ui/vendor/three.core.js", "plotly.min.js"} <= names, names


def test_release_metadata():
    root = Path(__file__).resolve().parents[1]
    version = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    assert version == interpretability_workbench.__version__
    readme = (root / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"!\[[^\]]*\]\(([^)\s]+)", readme) + re.findall(r'<img[^>]*\bsrc="([^"]+)"', readme)
    assert links and all(x.startswith("https://") for x in links), links
