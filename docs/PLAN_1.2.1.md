# Plan for 1.2.1: open any model file

Scope: open a `.safetensors` or `.gguf` file (one file, or a folder of files such as a ComfyUI `models` folder), see its parts in the 3D view and look at its real
weights. Nothing runs: no forward pass, no edits, no training. Files are only ever read.

Rule zero holds: text models, VL models and UNets look, behave and compute exactly as in 1.2.0.

## Words

- **View-only model**: `SESSION.kind == "file"`. `SESSION.model` is a `ModelFile`, not an `nn.Module`.
- **Part**: one list of repeated blocks in the file (`transformer_blocks`, `token_refiner.blocks`, `visual.blocks`, `encoder.down` ...). The longest list is shown
  first; the others are picked from a "Part" menu, so the scene stays clean.

## Reading (`core/modelfile.py`)

- `ModelFile(path)`: reads the header only. `names()`, `shape(name)` (the logical shape, after unpacking), `fmt(name)` (e.g. `bf16`, `int8 rotated`, `gguf Q4_K`),
  `tensor(name) -> float32`, `rows(name, r0, r1)` where the format allows a partial read, `meta`, `size`. Small LRU cache by bytes (default 1 GB, never more than a quarter of free RAM).
- Helper tensors (`weight_scale`, `weight_scale_2`, `comfy_quant`, `pre_quant_scale`, `comfy_attention.config`, `_quantization_metadata`) are hidden and used for unpacking.
- Formats: plain float / int; GGUF through the `gguf` package (shape reversed); ComfyUI `int8_tensorwise` (scale per tensor or per row), with `convrot`; `float8_e4m3fn`; `nvfp4`.
  Any other format: the part is listed, its weight view says which format is not supported.
- **convrot** (checked against MOSS-Image, which exists as bf16 and int8: relative error 0.9%): `w = q * scale`, then each group of `convrot_groupsize` columns is
  multiplied by the Kronecker power of the symmetric 4x4 matrix `[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] / 2` (256 = 4 levels). It is its own inverse.
- Our own code from the written format description. Nothing copied from ComfyUI (GPL-3) or comfy-kitchen (Apache-2.0); they may be used outside the repo as a check.

## Structure

- Parts are found by `<prefix>.<number>.` in the names. Nested lists (resnets inside a VAE level) stay inside their block.
- VAEs: encoder blocks then decoder blocks, one column each side of the latent.
- A block's tensors are grouped by role, so each block looks like a text layer: attention, cross-attention, MLP, modulation, norms, other. By leaf name, not by parent, because
  some files keep attention and MLP under one parent (MOSS `proj.qkv`, `proj.ffn_down`).
- Same node format as `core/structure.py`, so the existing scene and inspector draw it: group name on top, children with their real relative names.
- Kind of file (image / video model, text encoder, VAE, LoRA, other) from GGUF `general.architecture`, safetensors config metadata or name patterns.

## Backend

- `load_model` with a file path opens it view-only (and frees the model that was loaded). `info()`: `kind: "file"`, `file_kind`, `arch`, `n_layers`, `d_model`, `size_gb`, `formats`, `parts`, `part`.
- Model folders: `WB_MODEL_DIRS` (path-separated) plus folders added in the UI, kept in the data folder. `GET /api/modelfiles` lists files with kind, size, format, arch (headers only, cached by
  path + mtime). Tools `model_folder` (add / remove a folder) and `model_file_part` (switch part).
- Tool `file_report` (kinds file): parts, blocks, tensors, parameters, size and format per role; heatmap of weight RMS per block and role (reads the file with progress, can be cancelled).
- The weight endpoints work on `kind == "file"` through the same `_param` / `_view2d` path.
- Everything that needs a forward pass answers "view only: <file> can be looked at but not run".

## UI

- "Open a model file" in the library: the files of the model folders grouped by kind, with size and format; click = open. Empty state: a box to add a folder.
- Model chip: short file name + "view only". Part menu next to the level buttons, only for files with more than one part.
- "See through: weights" works; neurons / residuals are disabled with a reason. Tools that need a run are hidden.

## Done when

- Every model file in a real ComfyUI folder (21 files, 0.2 to 19.5 GB) opens without error, the largest in seconds and with little extra RAM, and has been looked at in the browser.
- int8 rotated weights equal the bf16 original within int8 rounding; GGUF equals the `gguf` package; nvfp4 equals a reference decoder on a few tensors.
- CI uses tiny files written by the tests.
- Opening a file, then a text model, then a UNet leaves nothing behind.

## Interfaces (fixed; the three parts are built at the same time)

`core/modelfile.py` (no import of session, hooks or server):

- `ModelFile(path: str)`; attributes `path`, `name` (file name without extension), `size` (bytes), `meta: dict`, `file_kind` ("image model" | "video model" | "text encoder" | "vae" | "lora" | "upscaler" | "other"), `arch: str | None`.
- `names() -> list[str]` (visible tensors), `shape(name) -> tuple`, `fmt(name) -> str`, `supported(name) -> bool`, `numel()`, `formats() -> dict[str, int]` (format -> bytes).
- `tensor(name) -> torch.Tensor` (float32, CPU, cached; raises `ValueError` naming the format when unsupported), `rows(name, r0, r1)`, `close()`.
- `parts() -> list[dict]`: `{"id": "transformer_blocks", "title", "n", "tensors", "numel"}`, longest first. VAEs: one part whose blocks carry `"side": "encoder" | "decoder"`.
- `blocks(part_id) -> list[dict]`: `{"index", "prefix", "label", "side"?, "groups": [{"name": "attn" | "cross_attn" | "mlp" | "mod" | "norm" | "other" | ..., "tensors": [full names]}]}`.
- `rest(part_id) -> list[str]`: tensors outside that part.
- `peek(path) -> dict`: `{"path", "name", "size", "kind", "arch", "formats", "n_blocks", "error"?}` from the header only, cached by path + mtime + size.
- `scan(folders: list[str]) -> list[dict]`: `peek` of every `.safetensors` / `.gguf` below them, sorted by kind then name.
- Every open file handle and memory map is released by `close()` (Windows locks mapped files).

Session: `SESSION.kind == "file"`, `SESSION.model` is the `ModelFile`, `SESSION.part` the current part id; `SESSION.set_part(id)`. `info()` adds `kind`, `file_kind`, `arch`, `size_gb`, `formats`, `parts` (as `parts()`), `part`, `view_only: true`; `class` is the arch or file kind; `dtype` the main format; `device` "disk"; `n_layers` = blocks of the part; `d_model` may be null.

Structure (`GET /api/model/structure`): `{"kind": "file", "model": info, "part", "layers": [{"index", "label", "side"?, "modules": [node...]}], "rest": [{"name", "shape", "fmt"}]}`. Nodes are exactly the `_node` dicts of text models (`name`, `type`, `kind`, `params: {short: shape}`, `children`, `ran`), so the existing scene and inspector draw them. A group is a top-level node (`attn`, `mlp`, ...; `kind` as for text models), its children are `<group>.<leaf>` (`attn.to_q`) with `params: {"weight": shape}`. Extra fields on a child: `"tensors": {short: full name in the file}` and `"fmt": {short: format}`, for hover and the inspector. Leaf names are unique inside a block (add the parent's name when two would clash).
The UI asks for a weight as it does today, `model.layers.<block>.<group>.<leaf>.weight`; the backend maps it to the file's tensor. Full file names work too.

HTTP: `GET /api/modelfiles` -> `{"folders": [{"path", "source": "env" | "user"}], "files": [peek...]}`; `POST /api/modelfiles/folder {"path", "remove"?: bool}`; `POST /api/model/part {"part"}` -> info. Opening a file is the `load_model` tool with `source` = its path.
