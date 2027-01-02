# Definition of done

The bare minimum for **anything new**: a tool, a site, a model family, a coder kind, a dataset type, a backend
change, a Python-API call, a panel or a 3D element. Nothing counts as done until every line below is pass or n/a
(with a reason). Sections that don't apply to a change are marked n/a as a whole, with one line saying why.

Rule zero: **adding something must not change how anything that already exists looks, behaves or computes.** A change
that breaks an existing view, tool, number or API call is a bug in the change, not in the old code.

Rule one: **every part of the model gets every view.** Text layers, MoE experts, vision-encoder blocks, the projector
and anything added later (audio, diffusion) get the same views and controls. The parity table in section 3 is filled in
for each kind of part; an empty cell is a fail. "Not possible" needs a reason written in the cell, and the UI must say
so where the user would look for it, not just show nothing.

How to use it: copy the headings into the task, mark each line pass / fail / n/a with a note, attach numbers for
"correct" items and screenshots for "look" items. Web UI checks are in `/` (the same page as `/ui`); `/classic` is under "Later".

---

## 0. Scope and design (before writing code)

- [ ] 01 One sentence: what it is, who uses it, from where (UI, Python API, both).
- [ ] 02 Where it lives: which module / tool group / site family; no second copy of logic that already exists.
- [ ] 03 Which models it applies to (text, MoE, each VLM family); what it does on the others (hidden, clean error, n/a).
- [ ] 04 Cost: memory and time on a 0.5B and a 7B-class model; does it need a background job, progress and cancel?

## 1. Correctness (backend)

- [ ] 11 Numbers checked against a reference (plain Hugging Face, a hand computation, or a published result), with the
      tolerance stated; results in `docs/VERIFICATION*.md` when they are model-level.
- [ ] 12 Devices and dtypes: cuda and cpu; bf16, fp16, fp32. No device-mismatch errors; precision-sensitive measures
      (logit deltas, small differences) computed in fp32.
- [ ] 13 Inputs at the edges: empty / very long prompts, batch of one, many image tokens, tensors > 16 M elements,
      layer −1, out-of-range indices → a clear error message, never a stack trace in the UI.
- [ ] 14 Interaction with the **Stack**: respects `use_stack`; edits from the Stack change its result when they should;
      it never leaves hooks, edits or temporary state behind after it finishes or fails (check with a plain run after).
- [ ] 15 Deterministic where it claims to be (seeds fixed, sampling stated).
- [ ] 16 Memory freed after the run (no growing GPU memory over 20 runs); long runs report progress and can be cancelled.
- [ ] 17 Weights nested one level down (a wrapper around a Linear, e.g. `q_proj.linear.weight`) are found, listed under
      their real names, and can be viewed and edited.

## 2. Regression: everything that already existed still works

Check on **three models**: a dense text model (Qwen3-0.6B), an MoE model (a saved qwen3_moe), and the VLM
(llava-interleave-qwen-0.5b). The change must not alter A1–A20 on any of them, nor the backend checks R1–R4.

- [ ] R1 `pytest` suite green (text tests + `tests/test_vlm.py`); the expected-failure list unchanged.
- [ ] R1b Edits on one site apply in Stack order and a capture at that site sees them, on every site (`tests/test_hook_order.py`).
- [ ] R2 `tests/verify/*` scripts still PASS (identical to HF) for the families they cover.
- [ ] R3 Every existing tool still runs with its defaults on the three models (smoke run).
- [ ] R4 Python API: `import interpretability_workbench as iwb`, `iwb.run(...)`, `iwb.stack`, `iwb.set_image`,
      `iwb.start_server()` behave as before.

- [ ] A1 **Boot**: `/` loads with no console errors; model name, status line, layer count correct; no 404s in the network log.
- [ ] A2 **Model view**: all layers drawn, evenly spaced, labels readable, nothing overlapping, nothing floating below/behind the grid.
- [ ] A3 **Layer view / Component view** and the layer slider ("all N layers") still select and frame the right layers.
- [ ] A4 **Opening a layer** (click): staged open (abstract boxes → click a box → its parts), neighbours slide aside,
      click again / Esc closes, camera frames the opened part. Same on LM layers, MoE layers and vision blocks.
- [ ] A5 **Camera**: wheel zooms toward the cursor and *stays*; drag orbits; right/middle/shift-drag and WASD/QE pan;
      double-click orbits around a point; arrows move focus; Alt+wheel slides layers; home button resets. No snap-back,
      no sideways drift from trackpad scroll. Fly-to animations finish and a wheel cancels them. Wheel over a window
      scrolls the window, not the scene.
- [ ] A6 **Trace / forward-pass animation**: Run plays the glow through every block in order (including any new blocks
      on the path, e.g. vision → projector → LM); pause/stop work; the glow reflects the *current* run.
- [ ] A7 **Residuals toggle**: LM tiles and the vision residual panel; expanding a layer with residuals on does not push
      blocks into other layers.
- [ ] A21 **Legend**: anything new drawn in the scene gets a row (colour, name, a few plain words) in the panel behind the
      "Legend" button; no paragraphs over the scene. Only short live messages go in the note at the bottom left.
- [ ] A8 **See-through toggle**: all three modes (blocks → neurons → weights) change **every** block and opened part: text
      attention / MLP / norms, MoE experts, vision blocks (closed and opened), the projector. Step through the modes once
      while looking at each kind of block; a block that stays plain in a mode is a fail (only exception: norms in neuron
      mode, they have no neurons). The blocks nearest the camera are painted first. With no image set, neuron mode
      says that the vision blocks need one.
- [ ] A0 **First-time user** (before a release): a person or agent who has never seen the UI gets 4-5 tasks, with a limit of
      8 clicks or looks each; getting stuck on a task is a finding.
- [ ] A9 **Inspector**: clicking any part opens a panel with facts, children, and the weight view; panels can be
      pinned, minimised, maximised, closed, and several can be open without overlapping the scene controls. Esc closes
      only the topmost thing (popup → full-view plot → window).
- [ ] A10 **Weights view** (wview.js) on every tensor kind (q/k/v/o, MLP up/gate/down, norms, biases, embeddings,
      experts, vision fc1/fc2, projector): rows and columns named (neuron, residual dim, head × dim; never plain
      "row / column" for a known part), strength strips, "where to look" list, fixed picture size while zooming, sensible contrast zoomed out *and* zoomed in, scale fixed while panning,
      threshold slider readout = true weight count, per-head split where heads exist, "whole matrix", click a weight
      to select it, neuron box, "see this neuron's output", "Zero weights by size" both ways, edits go to the Stack. Works on cuda and cpu,
      bf16 and fp32, and on tensors > 16 M elements (embeddings).
- [ ] A19 **Neuron view** ("Output", outview.js) on every MLP and attention part, text **and** vision: brightness fits the
      typical values (one huge value does not turn the rest dark), colour key, whole grid visible in the small and the
      enlarged window, one labelled row per head, strongest list, unit card (text: value per token + words it writes
      toward / against; vision: map over the picture's patches), pick by click / drag / slider, edit goes to the Stack and
      shows up on re-reading, "with the Stack" switch. An edited head's box lights up in the scene.
- [ ] A20 **Weights | Output switch** is offered on the same kinds of parts everywhere, remembers the choice, and an enlarged
      window stays enlarged when a link inside it opens another part.
- [ ] A11 **Left panels**: Stack (items, toggle, remove, count), Model facts, Jobs (progress, cancel), collapsible.
- [ ] A12 **Right library**: saved models, MoE training, transcoders, SAEs, CLTs, LoRAs, datasets, runs, filter box
      (matches names, descriptions and group); rows open their tools; connecting a coder draws its wires.
- [ ] A13 **Top bar**: Run / Pause / Stop, Queue, Residuals, See through, History (list renders, items reopen), classic-UI link.
- [ ] A14 **Tool forms** (render.js): every tool opens, defaults are valid for the loaded model, autofill/linked fields,
      pickers (datasets, artifacts, sites, layers) — one click on Run always runs — uploads, show-if fields, results
      render (tables, plotly figures, markdown), errors show as readable toasts, not stack traces.
- [ ] A15 **Tutorial / Learn** panel lessons still run end to end.
- [ ] A16 **History tab** layout intact; old results still open.
- [ ] A17 **Phone width** (≈ 400 px): app still usable to the same degree as before (drawers, top bar, inspector).
- [ ] A18 **Performance**: no new per-frame work that drops the frame rate on the 28-layer models; no texture/geometry
      leak when switching models or opening/closing layers 20×.

## 3. Integration: the new thing is wired in everywhere it belongs

Parity table (fill in per kind of part; pass / fail / not possible + reason):

| Must have | Text layer | MoE expert | Vision block | Projector |
|---|---|---|---|---|
| Opens in stages (A4) | | | | |
| Weight view (A10) | pass (Gemma) | not re-checked 2026-12-22 | pass (Gemma) | not re-checked 2026-12-22 |
| Neuron view (A19) | pass (Gemma) | built 2026-12-23: one value per hidden neuron of the picked expert, `expert_scale` edits (`tests/test_expert_scale.py`); not yet checked in the browser | pass (Gemma) | pass: one value per residual dim of its output |
| Attention heads view (A19) | pass | not possible: an expert has no heads | pass (Gemma, 12 heads) | not possible: no heads |
| See through: neurons (A8) | pass (Gemma, Layer view) | not re-checked 2026-12-22 | pass, closed and opened; norms plain (no neurons) | pass |
| See through: weights (A8) | pass (Gemma, Layer view) | not re-checked 2026-12-22 | pass, closed and opened, norms too | pass |
| Residuals (A7) | | | | |
| Trace glow (A6) | | | | |
| Stack edit: weights, neurons, heads (B6) | | | | |
| Lights up when edited (B5) | | | | |
| SAE / transcoder training (B10) | | | | |

Backend / API:
- [ ] I1 Registered like its siblings (tool registry, site list, model-family table); appears in `iwb` and in the
      generic tool runner; HELP entry (what it does, how to read the result, cost).
- [ ] I2 Form schema: enums / pickers instead of free text where the values are known; defaults valid for every
      supported model; fields that don't apply to the loaded model (or picked artifact) hidden.
- [ ] I3 Artifacts it makes (coders, datasets, activations, snapshots) carry model, site, layer and modality metadata,
      are listed in the library and reload after a restart.
- [ ] I4 Queue and History: runs can be queued, appear in History, reopen with their inputs and replay.
- [ ] I5 Result shape: summary text, table, figures, and `data` (incl. `patch_grid` / layer / site) so the scene and
      other tools can use it; figures readable at the 320 px panel width and when expanded.

Web UI (skip with a reason for backend-only changes):
- [ ] B1 **3D presence**: it has a place in the scene (block, part, overlay or panel) consistent with the existing
      visual language, with clear labels that never overlap.
- [ ] B2 **Open/close**: if it is a block, it opens with the same staged behaviour as LM layers (A4) and closes with Esc.
- [ ] B3 **Selection & picking**: hover highlights, click selects, selection mark shows, `parseId` understands its ids,
      picking from elsewhere (search, Stack item, tool result) flies to it.
- [ ] B4 **Inspector**: facts, children, real parameter names (via `real_name`), weight view for each tensor (A10).
- [ ] B5 **Stack highlight**: any Stack item that targets it lights *it* — and only it. Toggling/removing the item updates the glow.
- [ ] B6 **Edits from the UI**: weight edits, neuron filters, "Confirm changes" create correct Stack items for it;
      the edit actually changes the model output (checked with a generate before/after).
- [ ] B7 **Trace / animation**: it takes part in the forward-pass glow at the right moment in the order of computation.
- [ ] B8 **Residuals / see-through / arcs**: it respects both toggles, in every mode of each (A8); if it has a stream, it is shown like the LM stream.
- [ ] B9 **Tool forms**: site dropdowns, layer pickers and autofill list it when (and only when) the loaded model has it;
      layer numbering is explained in the field help when it differs from LM layers.
- [ ] B10 **Inspector actions**: every action offered for LM layers that makes sense for it is offered for it,
      prefilled; actions that don't make sense are hidden, not broken.
- [ ] B11 **Results in the scene**: tool results about it are drawn on it (heatmaps, activations, wires), with a legend
      and a hide toggle, and cleared when the input changes (new image, new model, new prompt).
- [ ] B12 **Library**: artifacts it produces appear in the right library section, labelled with the model and site.
- [ ] B13 **Queue & History** from the UI (I4) work for it.
- [ ] B14 **Tutorial**: a short lesson or hint mentions it if it is a user-facing feature.
- [ ] B15 **Late answers**: an async reply that arrives after a window moved on (other part, tool, image or model) does
      not write into it.
- [ ] B16 **Double-click** works as well as single click: nothing opens then closes, runs twice or breaks.
- [ ] B17 Labels and opened parts stay clear of the inspector and the caption bar.

## 4. Data, state and persistence

- [ ] C1 Stack items survive a server restart (or the UI warns before they are lost).
- [ ] C2 Active image / selected dataset / connected coders are restored or clearly reset after reload and restart.
- [ ] C3 Switching model clears or migrates everything that belongs to the old model (images, overlays, highlights,
      open inspectors, caches) without errors.
- [ ] C4 Concurrent use: a running job does not freeze the scene or the API; two browser tabs stay consistent.
- [ ] C5 Two reads at once on a slow model: the second waits; it does not say "busy with a job" when no job is running.

## 5. Portability

- [ ] D1 Text-only models: nothing new appears; no console errors; same screenshots and same numbers as before.
- [ ] D2 Model families: works (or is cleanly hidden) on Qwen, Llama, Mistral, Gemma, GPT-2/Pythia layouts, MoE, and each
      VLM family supported (LLaVA, InternVL, Qwen-VL, Gemma 3/4).
- [ ] D3 Devices / dtypes (see 12).
- [ ] D4 Sizes: 0.5B and 7B-class models; long prompts; many image tokens (729+); tensors > 16 M elements.
- [ ] D5 Browsers: Chrome desktop; phone width (A17). Server reachable on 0.0.0.0 from another device.
- [ ] D6 Python API: the same feature is reachable from `iwb` and stays in sync with the open UI.
- [ ] D7 Install: new dependencies in `pyproject.toml` and `requirements.txt`; a clean `pip install` of the package works.
- [ ] D8 Tested on one model per architecture family, not one model for all: include post-norm blocks (Gemma) and more
      than 5 modules per layer.
- [ ] D9 Non-square pictures (wide and tall): grids, heatmaps and the 3D picture keep the right shape and positions.
- [ ] D10 Processors that return flattened patches (Gemma 4, Qwen-VL) instead of a picture: the picture shown, the grid
      and the patch order are right.

## 6. Tests, docs, sign-off

- [ ] E1 Automated test for the backend part (pytest, tiny model, < 2 min), including a failure case.
- [ ] E2 Numbers that matter checked against plain Hugging Face (see 11).
- [ ] E3 HELP entry for every new or changed tool; README / docs guide updated; ROADMAP ticked; CHANGELOG line.
- [ ] E4 **Browser check in a real browser** (mouse and keyboard, not scripted), with screenshots of: the new thing
      closed, opened, selected, with a Stack edit lit, during Trace, with residuals on, and its results — plus
      A2/A4/A5/A10 on a text model. `node --check` is not a UI test.
- [ ] E5 Console clean (no errors or warnings) through the whole E4 run.
- [ ] E6 No secrets, tokens, personal paths or large data files in the diff; uploads, artifacts and caches stay ignored.

## Later (not required now)

- `/classic` parity for every item above.

## Status of the vision work against this list

Code audit 2026-12-21 (browser checks pending). Batches: 1 scene.js + activity hooks, 3 inspector/wview, 4 render/panels, 5 server/lessons.

| Item | Status | Problem | Fix / batch |
|------|--------|---------|-------------|
| A6/B7 Trace | fixed (glow through vision not yet caught on screen) | forward glow + /api/activity are LM-only; vision blocks and projector never glow | activity hooks on vision + projector, glow in scene.js (batch 1) |
| A7/B8 Residuals | built (vision residuals: patch-norm map + patch vector per block via /api/model/vis_resid; not yet checked in the browser) | residual tiles/arcs were only for LM layers | vis_resid_post captures + tiles (batch 1) |
| A8 See-through | done 2026-12-22 for text, vision blocks and projector (checked in the browser on Gemma 4 E2B) | neuron mode skipped the vision blocks ("weights only"); the old wording of A8 did not catch it | neuron images for vision blocks from one encoder run |
| A19 Neuron view | done 2026-12-22 for text, vision blocks and projector (Gemma 4 E2B); MoE experts done 2026-12-23 (Qwen3 MoE, checked in the browser) | vision blocks had only the weight view | Output view with a patch map; new site vis_attn_heads |
| A10 Weights | fixed; per-head split on vision k_proj checked in browser | no per-head split on vision q/k/v/o; pending edits not drawn on LLaVA LM weights (name mismatch); full-tensor .float() copy before subsampling | wview.js + server _qs (batches 3, 5) |
| A12/B12 Library | fixed, browser check pending | vision-site coders drawn on the LM layer with the same index | vision anchor in sourcesOf/sitePoint (batch 1) |
| A14/B9/D1 Tool forms | fixed; Vision tools hidden on Qwen3-0.6B (checked) | Vision tools and vis_* site options shown for text models; no vision layer-numbering help | model-gated options + vlm_only flag (batch 4) |
| B1/B2 3D, open/close | pass (browser); neighbour spacing fixed | | browser pass |
| B3 Selection | fixed, browser check pending | picking a vision weight edit flies to LM layer K | layersOfSel/reveal (batch 1) |
| B4/B10 Inspector | fixed; actions checked in browser | vision blocks: no actions, no output toggle, not rebuilt on model change | batch 3 |
| B5 Stack highlight | pass; "V12 vis_attn_out" label checked | Stack panel label ambiguous ("L5 vis_mlp_out") | "V" prefix (batch 4) |
| B6 Edits | browser/pytest pending | | |
| B11 Results on image | fixed (image version key, History button), browser check pending | image cache keyed by file name; heat not cleared on model change; History runs don't repaint | batches 1, 4, 5 |
| B14 Tutorial | fixed (vision lesson) | no vision lesson | batch 5 |
| C1 Stack persistence | pass | saved per model, restored at server start (`tests/test_persist.py`) | `core/persist.py` |
| C2 Image/coders after restart | partial | image and LoRAs restored at restart, or with `load_model` restore; selected dataset / connected coders not checked | `core/persist.py` |
| C3 Model switch | fixed; text↔LLaVA live switch checked in browser | caches and vision inspector windows not cleared | batch 3 |
| D2–D5 | browser/per-family pending | | browser pass |
| D6 Python API | pass | | |

### Browser pass 2026-12-21 (vision tools, LLaVA 0.5B, mouse + keyboard only)

| Item | Result | Found | Fix |
|---|---|---|---|
| Vision tools (5) run from forms | pass | figures squashed, text on every patch, attention washed out by sink patches, titles cut, bf16 occlusion deltas = noise | vision_tools.py figure rewrite, p99 clip, fp32 occlusion logits — figures re-checked in browser |
| Results on image (B11) | pass after fix | heat on a tiny thumbnail, no way to zoom, stale hover readout | bigger picture, fly-to close-up, "zoom to image", readout cleared |
| Vision blocks show results | pass after fix | vision_layers not drawn in 3D | blocks tinted by rewrite (checked) |
| Library search (B9) | pass after fix | "image" found 2 of 5 vision tools | match description + group |
| Image dataset → collect → SAE / transcoder (B12) | pass | site not switched to vis_*; transcoder sites free text; text-only fields on vision feature browser | auto-switch, dropdowns, fields hidden (forms not re-run after fix) |
| Vision feature viewer | pass after fix | grey noise squares, stretched pictures, no patch size | encoder view, faint grid, "patch = 14 px of 384, 27×27" (checked) |
| "show" patch box (new) | pass | popup opened off screen near the bottom | re-placed after the picture loads (checked) |
| Coder labels on one block | fixed, not re-checked | SAE + transcoder labels overlapped on V12 | stacked |
| Open: library row says "L12" for vision coders; Esc closes the tool window too; SAE quality (77 % dead features on 600 VOC pictures) | open | | |
| Vision residuals (A7/B8) | pass (browser) | 3D tiles occluded each other (only V0–V3 visible), then 3D strip too small and labels collided | docked 2D panel: 27×27 patch-norm map per block (emb, V0–V25, proj), hover lights the 3D block and shows that block's vector, click picks a patch — checked |
| Esc in a tool window | fixed (browser) | Esc from full-view plot or patch popup closed the whole window; Plotly resize error in console | Esc handled in capture phase; resize skipped for detached plots |
| Set image Run (all picker fields) | fixed (browser) | first click on Run after typing a file name did nothing: the suggestion list closed on mousedown and moved Run before mouseup | list closes after the press ends; hidden on an exact match — one click works in all three cases |
| Weight view (A10), 2026-12-21 | pass (browser), wheel not checked | LM down_proj and vision fc1: readable zoomed out, rescaled when zoomed in (no saturation); slider count = true count (48 of 2,883,584); click selects a weight; Confirm weight limit → Stack item lights only that layer (L12 red) | wheel zoom: the test browser's scroll does not send wheel events to canvases — check by hand |
| Stack buttons (A11) | fixed (browser) | × and on/off often needed several clicks: the status poll redrew the left rail every second and replaced the button under the pointer | rail rewritten only when its HTML changes; one click works |
| Vision weight edits (B5) | pass (browser) after 2 fixes | weight limit on V12 fc1: fc1 and V12 turn red, LM L12 stays green; but the Stack row said "L12" and the badge covered the "vision encoder" title | Stack label reads the tensor's module (V12 / proj); vision badges hidden in the whole-model view like LM badges |
| Vision feature graph | pass (browser) | feature_graph failed on vision SAEs (vocab labels, text-only input, LM-lane drawing); library rows said "L6" for vision artifacts | image-dataset path, plain feature labels, V-ordering, own lane at the vision column; library rows print V<k> for vis sites; test_feature_graph_between_vision_saes |
| Weight view threshold (A10) | fixed (browser) | with the slider on, every kept weight was drawn at full brightness and an additive halo ran even on dense selections: V15 q_proj at 0.031 turned white, single-head view solid cream/blue | kept weights keep size-brightness (floor 0.3); halo only when < 3% of pixels are lit; checked V16 q_proj all heads (0.008, 0.041) and H15 |
| Image in tool forms (VLM) | pass (browser), upload button not clicked | no way to pick or upload the picture from Generate / image tools; Generate with chat off on LLaVA returned blank cells | image bar (thumbnail, uploads picker, Upload image…, clear, "insert <image>" hint) on Vision tools and prompt-taking tools; Generate explains an empty output and fills result text |
