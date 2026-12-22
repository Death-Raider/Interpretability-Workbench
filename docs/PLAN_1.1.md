# Plan for 1.1.0

Three features, in this order. Each ships on its own and passes [DEFINITION_OF_DONE.md](DEFINITION_OF_DONE.md).
No new top-bar buttons, no new library sections, no new floating panels: everything uses a place that already exists.

| | Feature | Where it shows |
|---|---|---|
| A | Patch trajectories: one image patch's way through the vision blocks and the language model | the bands "Above the model", next to the logit lens |
| B | Patterns: a different multiplier per group of units, in one Stack item, saved and reused | the edit box of the Output view; "Saved stacks" |
| C | Neuron view and neuron edits for MoE experts | the expert's own window, the same Weights / Output switch |

Not in 1.1: the per-head curve editor and 3D drawing in `/classic`. New tools reach `/classic` through its generic form
(with a normal plot), and copying scene code there would mean maintaining it twice.

## What each one touches

| | A | B | C |
|---|---|---|---|
| Stack | read only; compare with / without | `scale` gets a factor per unit | new kind `expert_scale` |
| Persistence, `stack_save`, snapshots, distil | - | yes: plain lists, already storable | yes: plain lists |
| Old saved Stacks | - | unchanged (`factor` stays) | unchanged |
| 1.0.x reading a 1.1 Stack | - | cannot read `factors`: say so in the changelog | unknown kind |
| Logit lens band | shares the space above the model | - | - |
| Saved trajectory sets | new item kind inside the same artifact type | - | - |
| Tool count, help, tutorial, tests | +1 tool | 0 | 0 |
| `scene.js` | yes | colour of an item only | lights the expert's box |
| `outview.js` | - | yes | yes: **after B** |

So A is independent; B before C, because both change the Output view and C reuses B's factors.

## A. Patch trajectories

Tool `patch_trajectory` (group Vision, "Patch trajectories").

**Inputs.** `patches`: "r,c; r,c" or a box "r0-r1,c0-c1" (its average, for an object); blank = 4 patches chosen automatically (far
apart in the last block's residual, outliers skipped). At most 6 paths. `prompt`, `chat`, `into_lm` (default on), `compare_stack`.

**Numbers.** Two widths, so two halves with their own PCA: vision (`vis_resid_pre` 0, `vis_resid_post` of every block) and language
model (`resid_post` at that patch's image token). In each block the mean over ALL patches is removed and the result divided by the
RMS spread of all patches there; the PCA is fitted on all patches. A path then reads: how this patch differs from the rest of the
picture, not norm growth. Massive-norm outlier patches are left out of mean, spread and fit (norm > 4x the median, as in `vis_resid`).
Merged grids (Qwen-VL, InternVL, Gemma 4): a patch maps to the token of the cell it falls in; several tiles: a clear error or the first tile, stated.
The language-model half carries the logit-lens top words per layer. Result also gives a table (patch, path length, where it turns
most, words) and a normal 3D plot for the tool window and `/classic`.

**Drawing.** `buildTraj` learns a second item kind. The vision half floats above the vision blocks, the language-model half in the
existing trajectory band. No line joins them: a gap at the projector, as the axes are not the same. A coloured square on the
picture marks each patch. Only the clicked path shows words, as today.

**Not overloading the view**
- One trajectory family at a time: a new run (text or patch) replaces the previous trajectory run; the eye brings it back.
- The logit-lens band keeps its place above it; height does not grow beyond today's text trajectories + lens.
- At most 6 paths; no end labels until a path is clicked; one legend row; the "Above the model" list is the key.
- See-through, Residuals and the Trace glow are untouched. With the residual strip open, picking a patch there marks the same patch.
- Entry: the tool, and one small "path" button in the patch pop-up (the "show" box) that runs it for that patch.

## B. Patterns

`scale` takes `factors` (one number per entry of `dims`) as an alternative to `factor`. One Stack item, one switch, one label
("L0 neurons: 630 off, 697 ×0.5").

**Output view.** One new button, "Add to pattern", beside "Add to Stack". It moves the picks, with their multiplier, into a pattern:
filled cells in the colours the Stack uses (grey off, yellow reduced, red boosted). Only then a row appears: "Pattern: 630 off ·
697 ×0.5 · clear" with a name field. "Add to Stack" adds the pattern (plus any picks still open) as one item. Users who never
press the button see what they see today.

**Save and reuse.** A pattern is a Stack item, so "Save stack" already keeps it; the pattern row gets "save", which writes only this
item as a saved stack. No new artifact type.

**Everything that reads `factor`** must know `factors`: `hooks._apply`, item text and class in `store.js` / `scene.js` (mixed when both
reduce and boost), `outview.js` `stacked()`, `/classic`'s Stack list, `tool_help`, `api.py`.

## C. MoE experts

**Seeing.** `/api/model/moe_expert_act` already computes every expert's neurons for one token. The Output view gets a site
`expert_neurons`: expert picker (shared with the weight view's), token picker that marks the tokens really sent to this expert;
for the others it says "not sent here: what it would compute".

**Editing.** `expert_scale` {expert, dims, factor or factors}: a hook after the experts module adds (f − 1) · a_i · down[:, i] · routing weight
for the tokens sent to that expert. Checked against editing the same column of `down_proj` in the weights: must match exactly up to dtype.
Fused and separate experts; the shared expert of Qwen / DeepSeek style is a normal MLP and out of scope.

## Risks

- A forward pass on a 7B on CPU takes about 10 s: A runs once per run (twice with compare), as a job with progress and cancel.
- `scene.js` is about 2,900 lines. New drawing goes into its own functions; nothing existing moves.
- Two agents never edit the same file at the same time.
