"""Static check after a refactor (no model, no server, no GPU):
every module compiles, every tool registers, tool schemas/titles/groups are byte-identical to a saved reference,
and the Learning-tab lessons only use real input fields.
usage: .venv\\Scripts\\python tests/check_static.py <reference tools_schema.json>"""
import json
import os
import py_compile
import sys
from pathlib import Path

os.environ["WB_DEVICE"] = "cpu"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

bad = []
for p in [ROOT / "app.py", *ROOT.glob("intr_wrkbnch/**/*.py")]:
    try:
        py_compile.compile(str(p), doraise=True)
    except py_compile.PyCompileError as e:
        bad.append(f"compile {p.name}: {e.msg}")

import intr_wrkbnch.tools as T                      # noqa: E402  registers every tool
from intr_wrkbnch.core.registry import TOOLS        # noqa: E402
from intr_wrkbnch import lessons, tool_help         # noqa: E402

if T.LOAD_ERRORS:
    bad.append(f"tool load errors: {T.LOAD_ERRORS}")
now = {t["name"]: t for t in (s.schema() for s in TOOLS.values())}
ref = {t["name"]: t for t in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
for n in sorted(set(ref) | set(now)):
    if n not in now:
        bad.append(f"tool missing: {n}")
    elif n not in ref:
        bad.append(f"new tool: {n}")
    elif json.dumps(ref[n], sort_keys=True) != json.dumps(now[n], sort_keys=True):
        diff = [k for k in set(ref[n]) | set(now[n]) if ref[n].get(k) != now[n].get(k)]
        bad.append(f"schema changed: {n} ({diff})")
for l in lessons.LESSONS:
    for s in l["steps"]:
        props = now.get(s["tool"], {}).get("schema", {}).get("properties", {})
        bad += [f"lesson {l['id']}: {s['tool']}.{k} not a field" for k in s["inputs"] if k not in props]
missing_help = [n for n in now if n not in tool_help.HELP]
print(f"{len(now)} tools, {len(missing_help)} without help: {missing_help}")
print("\n".join(bad) if bad else "STATIC CHECK OK")
sys.exit(1 if bad else 0)
