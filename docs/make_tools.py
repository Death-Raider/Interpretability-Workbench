"""Build docs/TOOLS.md: the reference of every tool of the app.

Reads the tool registry (TOOLS), the in-app help (HELP) and the notes in docs/tools_notes/*.json (format: see
docs/tools_intro.md and the notes spec). Writes docs/TOOLS.md with docs/tools_intro.md at the top.

    python docs/make_tools.py            write docs/TOOLS.md
    python docs/make_tools.py --check    exit 1 if docs/TOOLS.md on disk is not what this would write
    options for testing: --notes DIR, --out FILE
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import intr_wrkbnch.tools  # noqa: E402,F401  (importing it registers every tool)
from intr_wrkbnch.core.registry import TOOLS  # noqa: E402
from intr_wrkbnch.tool_help import HELP  # noqa: E402

NOTES_DIR = ROOT / "docs" / "tools_notes"
INTRO = ROOT / "docs" / "tools_intro.md"
OUT = ROOT / "docs" / "TOOLS.md"

MODEL_WORDS = {"lm": "language models (vision-language too)", "unet": "image UNets",
               "image_vae": "image VAEs", "dit": "text-to-image and text-to-video transformers", "file": "model files"}
CHOICE_WORDS = {"datasets": "datasets loaded in the workbench", "uploads": "files you uploaded",
                "directions": "saved vectors and SAE feature directions", "layers": "layers of the loaded model",
                "sites": "sites of the loaded model", "builtins": "built-in items", "parts": "parts of the loaded model",
                "wdirs": "saved weight directions"}
HELP_SECTIONS = {"When to use it": "When to use it", "How to read the output": "How to read the output",
                 "How to read it": "How to read the output"}
SECTION = re.compile(r"^\*\*([^*]+?)\.?\*\*\.?\s*(.*)$")
RESULT_KEYS = ("text", "table", "plots", "data", "artifacts")


def fail(msg: str):
    print(f"make_tools: {msg}", file=sys.stderr)
    raise SystemExit(1)


def load_notes(folder: Path = NOTES_DIR) -> dict:
    notes: dict = {}
    for f in sorted(folder.glob("*.json")):
        for name, note in json.loads(f.read_text(encoding="utf-8")).items():
            if name in notes:
                fail(f"{name} is in more than one notes file (again in {f.name})")
            notes[name] = note
    missing = [n for n in TOOLS if n not in notes]
    if missing:
        fail("no notes for tool(s): " + ", ".join(missing))
    unknown = [n for n in notes if n not in TOOLS]
    if unknown:
        fail("notes for tool(s) that do not exist: " + ", ".join(unknown))
    return notes


def cell(s) -> str:
    return str(s).replace("|", "\\|").replace("<", "&lt;").replace("\n", " ")


def anchor(name: str, title: str) -> str:
    """GitHub's anchor for the heading '### `name`: Title'."""
    text = f"{name}: {title}".lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def help_parts(text: str) -> dict:
    parts: dict = {}
    cur = None
    for line in (text or "").strip().splitlines():
        m = SECTION.match(line)
        if m:
            cur = m.group(1).strip()
            parts[cur] = [m.group(2)] if m.group(2) else []
        elif cur is not None:
            parts[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in parts.items()}


def type_words(p: dict) -> str:
    if "enum" in p:
        return "one of: " + ", ".join(str(v) for v in p["enum"])
    t = p.get("type")
    if t == "boolean":
        return "yes/no"
    if t in ("integer", "number"):
        base = "whole number" if t == "integer" else "number"
    else:
        base = "list" if "comma" in p.get("description", "").lower() else "text"
    lim = []
    if "minimum" in p:
        lim.append(f"at least {p['minimum']}")
    if "exclusiveMinimum" in p:
        lim.append(f"more than {p['exclusiveMinimum']}")
    if "maximum" in p:
        lim.append(f"at most {p['maximum']}")
    return base + (", " + ", ".join(lim) if lim else "")


def default_words(p: dict, required: bool) -> str:
    if required or "default" not in p:
        return "required"
    v = p["default"]
    if isinstance(v, bool):
        return "yes" if v else "no"
    if v == "":
        return "blank"
    return f"`{v}`"


def choice_words(kind: str) -> str:
    if kind in CHOICE_WORDS:
        return CHOICE_WORDS[kind]
    if kind.startswith("artifacts:"):
        return "saved " + " or ".join(kind[10:].split(",")) + " artifacts from earlier runs"
    if kind.startswith("datasets:"):
        return "datasets of kind " + " or ".join(kind[9:].split(",")) + " (Data tab)"
    return kind


def meaning(name: str, p: dict) -> str:
    bits = [p.get("description", "")]
    if p.get("show_if"):
        conds = []
        for k, want in p["show_if"].items():
            vals = [str(w).lower() if isinstance(w, bool) else str(w) for w in (want if isinstance(want, list) else [want])]
            vals = [f"{v[:-1]}…" if v.endswith("*") else v for v in vals]
            conds.append(f"{k} = {' or '.join(vals)}")
        bits.append("Only when " + " and ".join(conds) + ".")
    if p.get("choices"):
        bits.append(f"Dropdown, filled from {choice_words(p['choices'])}; the app fills the first one in when the field is empty.")
    if p.get("optional"):
        bits.append("Can be left blank.")
    if p.get("hidden"):
        bits.append("Not shown in the app form.")
    if p.get("only_kind"):
        bits.append(f"Only for {p['only_kind']} models.")
    if p.get("upload"):
        bits.append("Pick a file to upload in the app." + (" Several files allowed." if p.get("multi_upload") else ""))
    if p.get("curve_editor"):
        bits.append("Drawn as a curve in the app.")
    return " ".join(b for b in bits if b)


def py_literal(v) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if v is None:
        return "None"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(py_literal(x) for x in v) + "]"
    return "{" + ", ".join(f"{json.dumps(k)}: {py_literal(x)}" for k, x in v.items()) + "}"


def app_value(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, list):
        return ",".join(str(x) for x in v)
    return str(v)


def kinds_table(kinds) -> list[str]:
    pairs = kinds.items() if isinstance(kinds, dict) else [tuple(x)[:2] for x in kinds]
    rows = ["| Kind | What it does |", "|---|---|"]
    rows += [f"| `{cell(k)}` | {cell(v)} |" for k, v in pairs]
    return rows


def tool_block(name: str, spec, note: dict) -> list[str]:
    schema = spec.Inputs.model_json_schema()
    props = schema.get("properties", {})
    required = set(schema.get("required", []))
    models = "no model" if not spec.needs_model else (
        "any model" if spec.kinds is None else ", ".join(
            MODEL_WORDS.get(k, k) if k != "dit" or spec.video is None else f"text-to-{'video' if spec.video else 'image'} transformers"
            for k in spec.kinds))
    runs = "background job (progress bar; cancel it from the app or Ctrl+C in code)" if spec.long else "quick"
    out = [f"### `{name}`: {spec.title}", "",
           f"**In the app:** {spec.group} > {spec.title} · **Works on:** {models} · **Runs:** {runs} · "
           f"**Needs a model:** {'yes' if spec.needs_model else 'no'}", "",
           f"**What it does.** {note['does']}", ""]
    parts = help_parts(HELP.get(name, ""))
    for label in ("When to use it", "How to read the output"):
        text = next((parts[k] for k in parts if HELP_SECTIONS.get(k) == label), "")
        if text:
            out += [f"**{label}**", "", text, ""]
    out += ["**Inputs**", ""]
    if props:
        out += ["| Name | Type | Default | Meaning |", "|---|---|---|---|"]
        for k, p in props.items():
            out.append(f"| `{k}` | {cell(type_words(p))} | {cell(default_words(p, k in required))} | {cell(meaning(k, p))} |")
    else:
        out.append("This tool has no inputs.")
    out.append("")
    ret = note.get("returns", {})
    out += ["**Returns**", ""] + [f"- **{k}**: {ret[k]}" for k in (*RESULT_KEYS, *(x for x in ret if x not in RESULT_KEYS)) if k in ret] + [""]
    out += [f"**Changes.** {note['changes']}", "", f"**Stack.** {note['stack']}", ""]
    if name == "stack_add" and "kinds" in note:
        out += ["**Kinds** (the `kind` field)", ""] + kinds_table(note["kinds"]) + [""]
    ex = note.get("example", {})
    fields = ", ".join(f"`{k}` to `{app_value(v)}`" for k, v in ex.items())
    out += [f"**Run it in the app.** Open Tools > {spec.group} > {spec.title}," + (f" set {fields}," if fields else "") +
            " then press Run.", ""]
    out.append("**Run it in code.**")
    out.append("")
    if note.get("needs"):
        out += [f"Needs: {note['needs']}", ""]
    args = "".join(f", {k}={py_literal(v)}" for k, v in ex.items())
    out += ["```python", "import interpretability_workbench as iwb", "",
            f"r = iwb.run({json.dumps(name)}{args})", "```", ""]
    return out


def render(notes_dir: Path = NOTES_DIR) -> str:
    notes = load_notes(notes_dir)
    if not INTRO.exists():
        fail(f"missing {INTRO.name}")
    groups: dict[str, list[str]] = {}
    for name in TOOLS:
        groups.setdefault(TOOLS[name].group, []).append(name)
    lines = ["# Tool reference", "", "<!-- Generated by docs/make_tools.py. Do not edit by hand. -->", "",
             INTRO.read_text(encoding="utf-8").strip(), "", "## Index", ""]
    for g, names in groups.items():
        lines += [f"**{g}**", "", "| Tool | What it does |", "|---|---|"]
        for n in names:
            first = notes[n]["does"].split(". ")[0].rstrip(".")
            lines.append(f"| [`{n}`](#{anchor(n, TOOLS[n].title)}) | {cell(first)} |")
        lines.append("")
    for g, names in groups.items():
        lines += [f"## {g}", ""]
        for n in names:
            lines += tool_block(n, TOOLS[n], notes[n])
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str]):
    notes_dir, out = NOTES_DIR, OUT
    if "--notes" in argv:
        notes_dir = Path(argv[argv.index("--notes") + 1])
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    text = render(notes_dir)
    if "--check" in argv:
        if not out.exists() or out.read_text(encoding="utf-8") != text:
            print(f"{out} is out of date: run python docs/make_tools.py", file=sys.stderr)
            raise SystemExit(1)
        print(f"{out} is up to date")
        return
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
