# Contributing

Thanks for looking. This is a research tool with one maintainer, so small, focused changes are easiest to review. Open an issue first for anything large; the plan is in [ROADMAP.md](ROADMAP.md).

## Dev install

Python 3.10+ (developed on 3.11).

```bash
git clone https://github.com/Death-Raider/Interpretability-Workbench
cd Interpretability-Workbench
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install -e .                  # install torch from pytorch.org first if you want CUDA
pip install pytest
```

`pip install -e .` also installs the `interpretability-workbench` command. For plots from Python add `pip install plotly`.

## Run the server

```bash
python app.py
```

Open <http://localhost:8770/ui>. The first start downloads `Qwen/Qwen3-0.6B`. Useful variables: `WB_MODEL` (model to load), `WB_DEVICE` (`cpu` or `cuda`), `WB_PORT` (default 8770), `WB_AUTOLOAD=0` (start without a model), `WB_DATA` (where runs and artifacts go). The full table is in the README. The front end is plain files in `intr_wrkbnch/static/`, so a browser refresh picks up changes there; Python changes need a server restart.

## Run the tests

```bash
pytest tests/
```

`tests/test_vlm.py` builds a tiny random LLaVA in a temp directory (no model download, CPU, a minute or two). It borrows the `Qwen/Qwen3-0.6B` tokenizer and skips itself if that is not in your Hugging Face cache. The other files in `tests/` (`check_static.py`, `regress.py`) are scripts you run directly, not pytest tests.

## How tools are defined

A tool is a function in `intr_wrkbnch/tools/` (one module per family; every module in that folder is imported at start, and one that fails to import is reported rather than taking the server down). Open `intr_wrkbnch/tools/vision_tools.py` for a worked example. The pattern:

```python
class OcclusionIn(BaseModel):                      # the inputs; the web form is built from this model
    prompt: str = Field("<image>\nWhat is in this picture?", description="...")
    block: int = Field(3, description="side of the square block of patches ablated at a time")

@tool("occlusion_scan", "Vision", "Occlusion scan",    # name, group, title,
      "Ablate the image patches block by block ...",    # one-line description,
      OcclusionIn, long=True)                          # inputs model; long=True runs it as a background job
def occlusion_scan(inp: OcclusionIn, ctx):
    ...
    return {"text": "...", "table": {...}, "plots": [...], "data": {...}}   # every key optional
```

The decorator is `intr_wrkbnch/core/registry.py`, which also explains the result format and the input hints (`json_schema_extra={"choices": "datasets"}` makes a dropdown). Every call is written to the run log, so `iwb.run("occlusion_scan", ...)` and the Run button behave the same.

Each tool also needs a **HELP entry**: `HELP["occlusion_scan"] = r"""..."""` in `intr_wrkbnch/tool_help.py`. Follow the others: *What it does*, *When to use it*, *Inputs that matter*, *How to read the output*. It is the text behind the tool's help button, and it is re-read on every request, so edits show without a restart. Say what was measured and on which model; if nothing was measured, say that.

Hooks and the Stack live in `intr_wrkbnch/core/hooks.py`. Stack edits are forward hooks and must not change stored weights.

## Verification

The core tools are compared with TransformerLens ([docs/VERIFICATION.md](docs/VERIFICATION.md); scripts in `tests/verify/`). Vision-language support is compared with plain Hugging Face on a real LLaVA ([docs/VERIFICATION_VLM.md](docs/VERIFICATION_VLM.md); rerun with `python tests/verify/verify_llava.py <scratch dir>`), and [docs/RUNPOD_VLM_CHECK.md](docs/RUNPOD_VLM_CHECK.md) is the runbook for the 7B check. If you add a tool that computes something another library also computes, a comparison like these is the best test. If you could only test on a tiny model or on CPU, say so in the pull request.

## Pull requests

- Keep one change per pull request, and say which model and device you tried it on.
- Add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.
- Do not commit anything from `data/` (runs, artifacts, datasets) or model weights.
- Bug reports and model-support reports have forms under Issues; a load error with the versions of torch and transformers is the most useful thing you can send.
