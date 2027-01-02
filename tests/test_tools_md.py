"""docs/TOOLS.md stays in step with the tools: notes for every tool, none for a missing tool, valid examples."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import intr_wrkbnch.tools  # noqa: E402,F401  (registers every tool)
from intr_wrkbnch.core.registry import TOOLS  # noqa: E402

_spec = importlib.util.spec_from_file_location("make_tools", ROOT / "docs" / "make_tools.py")
make_tools = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_tools)


def test_every_tool_has_notes():
    notes = make_tools.load_notes()  # exits if a tool is missing or an unknown name has notes
    assert set(TOOLS) == set(notes)


def test_examples_use_real_fields_and_validate():
    for name, note in make_tools.load_notes().items():
        example = note.get("example", {})
        assert set(example) <= set(TOOLS[name].Inputs.model_fields), name
        TOOLS[name].Inputs(**example)


def test_stack_add_has_kinds_table():
    assert "kinds" in make_tools.load_notes()["stack_add"]


def test_tools_md_is_up_to_date():
    assert make_tools.OUT.read_text(encoding="utf-8") == make_tools.render()
