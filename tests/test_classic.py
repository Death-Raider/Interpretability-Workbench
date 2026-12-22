"""Static checks of the /classic page (intr_wrkbnch/static/index.html): it is served, it handles every schema hint the
tools use, and it never blocks the browser with alert() / confirm().

    .venv\\Scripts\\python -m pytest tests/test_classic.py -q
"""
import re
from pathlib import Path

from intr_wrkbnch import server

PAGE = (Path(server.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
# hints the plain page deliberately leaves as an ordinary field
PLAIN = {"curve_editor"}


def test_classic_is_served():
    assert Path(server.index_classic().path).read_text(encoding="utf-8") == PAGE


def test_every_schema_hint_is_handled():
    standard = {"type", "title", "description", "default", "enum", "anyOf", "items", "const", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
    used = {k for t in server.TOOLS.values() for p in t.schema()["schema"].get("properties", {}).values() for k in p} - standard
    assert {"choices", "show_if"} <= used
    missing = [k for k in used - PLAIN if not re.search(rf"\.{k}\b", PAGE)]
    assert not missing, f"/classic ignores schema hint(s): {missing}"


def test_no_blocking_dialogs():
    assert not re.search(r"(?<![\w.])(window\.)?(alert|confirm|prompt)\(", PAGE)


def test_escape_covers_quotes():
    assert "'\"':'&quot;'" in PAGE and '"\'":\'&#39;\'' in PAGE
