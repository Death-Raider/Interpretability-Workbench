# UI definition of done

Every new tool, site, model family, panel or 3D element must pass this list **in `/ui`** before it counts as done.
`/v2` and `/classic` are out of scope for now (tracked under "Later" at the end).

Rule zero: **adding something must not change how anything that already exists looks or behaves.** A change that
breaks an existing view is a bug in the change, not in the view.

How to use it: copy the section headings into the task, mark each line pass / fail / n/a with a note, and attach
screenshots for every "look" item. "n/a" needs a reason.

---

## A. Regression: everything that already existed still works

Check on **three models**: a dense text model (Qwen3-0.6B), an MoE model (a saved qwen3_moe), and the VLM
(llava-interleave-qwen-0.5b). The new thing must not change A1–A12 on any of them.

- [ ] A1 **Boot**: `/ui` loads with no console errors; model name, status line, layer count correct; no 404s in the network log.
- [ ] A2 **Model view**: all layers drawn, evenly spaced, labels readable, nothing overlapping, nothing floating below/behind the grid.
- [ ] A3 **Layer view / Component view** and the layer slider ("all N layers") still select and frame the right layers.
- [ ] A4 **Opening a layer** (click): staged open (abstract boxes → click a box → its parts), neighbours slide aside,
      click again / Esc closes, camera frames the opened part. Same on LM layers, MoE layers and vision blocks.
- [ ] A5 **Camera**: wheel zooms toward the cursor and *stays*; drag orbits; right/middle/shift-drag and WASD/QE pan;
      double-click orbits around a point; arrows move focus; Alt+wheel slides layers; home button resets. No snap-back,
      no sideways drift from trackpad scroll. Fly-to animations finish and a wheel cancels them.
- [ ] A6 **Trace / forward-pass animation**: Run plays the glow through every block in order (including any new blocks
      on the path, e.g. vision → projector → LM); pause/stop work; the glow colour is the weight glow, not flat yellow;
      the animation reflects the *current* run, not a stale one.
- [ ] A7 **Residuals toggle**: tube thickness/colour per layer, arcs above (green = same direction, pink = cancel),
      expanding a layer with residuals on does not push blocks into other layers.
- [ ] A8 **See-through toggle**: blocks / parts transparency modes still apply to every block, new ones included.
- [ ] A9 **Inspector**: clicking any part opens a panel with facts, children, and the weight view; panels can be
      pinned, minimised, maximised, closed, and several can be open without overlapping the scene controls.
- [ ] A10 **Weights view** (wview.js) on every tensor kind (q/k/v/o, MLP up/gate/down, norms, biases, embeddings,
      experts, vision fc1/fc2, projector): sensible contrast zoomed out *and* zoomed in, scale fixed while panning,
      threshold slider readout = true weight count, per-head split where heads exist, "whole matrix", click a weight
      to select it, neuron filter, invert + "Confirm weight limit", edits go to the Stack. Works on cuda and cpu,
      bf16 and fp32, and on tensors > 16 M elements (embeddings).
- [ ] A11 **Left panels**: Stack (items, toggle, remove, count), Model facts, Jobs (progress, cancel), collapsible.
- [ ] A12 **Right library**: saved models, MoE training, transcoders, SAEs, CLTs, LoRAs, datasets, runs, filter box;
      rows open their tools; connecting a transcoder/CLT draws its wires; nothing duplicated or missing.
- [ ] A13 **Top bar**: Run / Pause / Stop, Queue, Residuals, See through, History (list renders, items reopen), classic-UI link.
- [ ] A14 **Tool forms** (render.js): every tool opens, defaults are valid for the loaded model, autofill/linked fields,
      pickers (datasets, artifacts, sites, layers), uploads, show-if fields, results render (tables, plotly figures,
      markdown), errors show as readable toasts, not stack traces.
- [ ] A15 **Tutorial / Learn** panel lessons still run end to end.
- [ ] A16 **History tab** layout intact; old results still open.
- [ ] A17 **Phone width** (≈ 400 px): app still usable to the same degree as before (drawers, top bar, inspector).
- [ ] A18 **Performance**: no new per-frame work that drops the frame rate on the 28-layer models; no texture/geometry
      leak when switching models or opening/closing layers 20×.

## B. The new thing is wired into the UI everywhere it belongs

- [ ] B1 **3D presence**: it has a place in the scene (block, part, overlay or panel) consistent with the existing
      visual language (glass blocks, plates, tube, labels, colours), with clear labels that never overlap.
- [ ] B2 **Open/close**: if it is a block, it opens with the same staged behaviour as LM layers (A4) and closes with Esc.
- [ ] B3 **Selection & picking**: hover highlights, click selects, selection mark shows, `parseId` understands its ids,
      picking from elsewhere (search, Stack item, tool result) flies to it.
- [ ] B4 **Inspector**: facts, children, real parameter names (via `real_name`), weight view for each tensor (A10).
- [ ] B5 **Stack highlight**: any Stack item that targets it (site edits, weight edits/masks, bypass, LoRA, MoE patch)
      lights *it* — and only it (no lighting the LM layer with the same index). Toggling/removing the item updates the glow.
- [ ] B6 **Edits from the UI**: weight edits, neuron filters, "Confirm changes" create correct Stack items for it;
      the edit actually changes the model output (checked with a generate before/after).
- [ ] B7 **Trace / animation**: it takes part in the forward-pass glow at the right moment in the order of computation.
- [ ] B8 **Residuals / see-through / arcs**: it respects both toggles; if it has a stream, it is drawn like the LM stream.
- [ ] B9 **Tool forms**: site dropdowns, layer pickers and autofill list it when (and only when) the loaded model has it;
      layer numbering is explained in the field help when it differs from LM layers.
- [ ] B10 **Inspector actions**: every action offered for LM layers that makes sense for it (train SAE / transcoder /
      CLT, collect activations, logit lens, ablate, steer, patch) is offered for it, prefilled; actions that don't make
      sense are hidden, not broken.
- [ ] B11 **Results in the scene**: tool results about it are drawn on it (heatmaps, activations, wires), with a legend
      and a hide toggle, and cleared when the input changes (new image, new model, new prompt).
- [ ] B12 **Library**: artifacts it produces (coders, datasets, snapshots) appear in the right library section, are
      labelled with the model and site, and reconnect after a reload.
- [ ] B13 **Queue & History**: runs involving it can be queued, appear in History, and re-open with their inputs.
- [ ] B14 **Tutorial**: a short lesson or hint mentions it if it is a user-facing feature.

## C. Data, state and persistence

- [ ] C1 Stack items survive a server restart (or the UI warns before they are lost). *(Known gap: the Stack was
      empty after a restart on 2026-12-21.)*
- [ ] C2 Active image / selected dataset / connected coders are restored or clearly reset after reload and restart.
- [ ] C3 Switching model clears or migrates everything that belongs to the old model (images, overlays, highlights,
      open inspectors) without errors.
- [ ] C4 Concurrent use: a running job does not freeze the scene; two browser tabs stay consistent.

## D. Portability

- [ ] D1 Text-only models: nothing new appears; no console errors; same screenshots as before.
- [ ] D2 Model families: works (or is cleanly hidden) on Qwen, Llama, Mistral, Gemma, GPT-2/Pythia layouts, MoE, and each
      VLM family supported (LLaVA, InternVL, Qwen-VL, Gemma 3).
- [ ] D3 Devices / dtypes: cuda and cpu; bf16, fp16, fp32. No device-mismatch errors (e.g. quantile on cuda).
- [ ] D4 Sizes: 0.5B and 7B-class models; long prompts; many image tokens (729+); tensors > 16 M elements.
- [ ] D5 Browsers: Chrome desktop; phone width (A17).
- [ ] D6 Python API: the same feature is reachable from `iwb` and stays in sync with the open UI (`iwb.stack`, `iwb.set_image`, …).

## E. Tests, docs, sign-off

- [ ] E1 Automated test for the backend part (pytest, tiny model, < 2 min).
- [ ] E2 Numbers that matter checked against plain Hugging Face (docs/VERIFICATION*.md).
- [ ] E3 HELP entry for every new or changed tool; README / docs guide updated; CHANGELOG line.
- [ ] E4 **Browser check in a real browser**, with screenshots of: the new thing closed, opened,
      selected, with a Stack edit lit, during Trace, and with residuals on — plus A2/A4/A5/A10 on a text model.
      `node --check` is not a UI test.
- [ ] E5 Console clean (no errors or warnings) through the whole E4 run.

## Later (not required now)

- `/v2` and `/classic` parity for every item above.

## Status of the vision work against this list

Code audit 2026-12-21 (browser checks pending). Batches: 1 scene.js + activity hooks, 3 inspector/wview, 4 render/panels, 5 server/lessons.

| Item | Status | Problem | Fix / batch |
|------|--------|---------|-------------|
| A6/B7 Trace | fixed (glow through vision not yet caught on screen) | forward glow + /api/activity are LM-only; vision blocks and projector never glow | activity hooks on vision + projector, glow in scene.js (batch 1) |
| A7/B8 Residuals | built (vision residuals: patch-norm map + patch vector per block via /api/model/vis_resid; not yet checked in the browser) | residual tiles/arcs were only for LM layers | vis_resid_post captures + tiles (batch 1) |
| A8 See-through | fixed, browser check pending | applySee ignores vis: parts and projector | vis branch with real names (batch 1) |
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
| C1 Stack persistence | fail | Stack is in memory only | **deferred by user (later)** |
| C2 Image/coders after restart | fail | image lost on restart/model load | later, with C1 |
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
