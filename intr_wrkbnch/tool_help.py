"""In-app help text for every Interp Workbench tool, plus a "how it fits together" guide.

HELP  : dict tool name -> markdown (What it does / When to use it / Inputs that matter /
        How to read the output / Next step)
GUIDE : markdown page explaining tools vs artifacts vs the stack vs LoRAs vs conditions,
        with a flow diagram, short recipes and a glossary.

Numbers quoted for Qwen3-0.6B come from REPORT_P4-P7.md (2026-12-05). Where nothing was measured the text says so.
"""
from __future__ import annotations

HELP: dict[str, str] = {}

# =====================================================================================
# Model
# =====================================================================================
HELP["image_lens"] = r"""
**What it does.** The logit lens applied to the image tokens: for every patch of the picture, the word the language model would predict if it read out that patch's vector there. Drawn as a grid over the image, with each patch's top word and its probability as the colour.

**When to use it**
- Seeing what the projector hands the language model: `site = proj_out` reads the image tokens before any decoder layer.
- Watching meaning form: compare `resid_post` at an early, middle and last `layer`.
- Finding where something is: set `target` (e.g. ` red`) to colour each patch by P(that word).

**Inputs that matter**
- `prompt`: must contain `<image>`; the first image in it is read. `chat` on for chat-tuned models.
- `site`, `layer`: where to read. `layer = -1` is the last decoder layer.
- `target`: one word; mind the leading space most tokenizers want (` red`, not `red`).

**How to read the output.** The overlay (hover a patch for its top 3 words) and a table of the words that win most patches. Early layers often give word fragments; the readable words usually appear in the middle and late layers. Needs a vision-language model and an image (`set_image`).
"""

HELP["vision_layers"] = r"""
**What it does.** One pass over the image through the vision encoder, measuring after each block the mean size of the patches' residual stream and how much that block rewrote it (1 − cosine to the state before).

**When to use it**
- Getting the shape of the encoder before reading or editing its sites (`vis_resid_post`, `vis_attn_out`, `vis_mlp_out`, `vis_mlp_neurons`, `vis_attn_heads` in `iwb.read` and the Stack).
- Seeing which hidden state the projector reads (dotted line): blocks after it run but are never used, so edits there do nothing.

**How to read the output.** Bars = residual size per block, line = rewrite per block, and the image the encoder saw.
"""

HELP["image_attention"] = r"""
**What it does.** For one text token (by default the last token of the prompt, the one that predicts the answer), shows how much attention it pays to every patch of the picture at one decoder layer, drawn over the image. The attention weights are the model's own.

**When to use it**
- Checking that the model looks at the right region when it answers a question about the picture (ask about "the red shape" and see if the circle lights up).
- Finding the layers and heads that carry image information to the answer: the bar chart shows, per head, the share of the token's attention that lands on the image.

**Inputs that matter**
- `prompt`: must contain `<image>`; the first image in it is read. `chat` on for chat-tuned models.
- `layer`: decoder layer (-1 = the last). Image reading usually happens in the middle layers.
- `heads`: `mean` averages all heads; a list such as `3,7` averages just those (pick them from the bar chart).
- `query` / `query_text`: which token attends. `-1` is the last token; `query_text` picks the last token whose text contains it.

**How to read the output.** Percentages are the share of the chosen token's whole attention (all keys) that goes to each patch. The text line says how much goes to the image in total versus an even spread. Most attention often sits on the first token (an attention sink), so small percentages on patches are normal; look at where the brightest patches are.
"""

HELP["patch_activations"] = r"""
**What it does.** For each patch of the picture, the size (norm) of any site's vector, or the value of one chosen unit, drawn over the image.

**When to use it**
- Seeing which parts of the picture the vision encoder or the language model treats as active or unusual (`vis_resid_post`, `vis_mlp_out`, `resid_post` ...).
- Following one neuron (`unit`) over the picture to see what it responds to.

**Inputs that matter**
- `site`, `layer`: decoder sites are read at the image tokens; `vis_*` sites on the vision encoder's patches; `proj_out` is the projector's output (layer ignored). `layer = -1` is the last.
- `unit`: `-1` draws the norm of the whole vector; a number draws that one coordinate (red = positive, blue = negative).

**How to read the output.** One cell per patch; hover for the value. The norm's colour scale is clipped at the 99th percentile so a few outlier patches do not hide the rest; the table lists the strongest patches. If the vision encoder has an extra CLS vector it is dropped.
"""

HELP["patch_trajectory"] = r"""
**What it does.** Follows chosen patches of the picture through every vision block and then, at the patch's image token, through every layer of the language model, and draws each as a path (in the 3D scene above the model, and as two 3D plots here).

**When to use it**
- Seeing where a patch of an object starts to differ from the background, and whether that survives into the language model.
- Checking what a Stack edit does to one patch (`compare_stack`).

**Inputs that matter**
- `patches`: `row,col; row,col` or a box `r0-r1,c0-c1` (the average of its patches, for an object). At most 6. Blank = 4 patches that are far apart in the last vision block. Rows and columns count the vision encoder's patches unless `grid` says otherwise.
- `into_lm`: also run the language model (needs `<image>` in `prompt`). Where several vision patches share one image token (Qwen-VL, InternVL, Gemma 4), a patch maps to the token of the cell it falls in.
- `compare_stack`: every path twice, stack off (solid) and on (dashed), on the plain run's mean, scale and one shared PCA. With no enabled Stack item there is nothing to compare, so one is drawn.

**How to read the output.** At every level the mean of all patches is removed and the result divided by their spread, so a path shows how the patch differs from the rest of the picture, not how norms grow. The vision encoder and the language model have their own PCA, fitted on the points of the drawn paths only (all paths, all levels, both conditions), so the axes show what moves and separates these patches, and the explained variance is that of the drawn paths. Axes therefore change when you choose other patches. With one path they show its own movement. Compare shapes within a half, not across the two. Patches with a very large norm (over 4x the median) are left out of each level's mean and spread. The table gives each path's length, the level where it turns most and the logit-lens words of the last layers. Pictures cut into several tiles are refused.

**Cost.** One vision pass and one full forward pass (two of each with `compare_stack`); on a 7B model on CPU about 10 s per full pass.
"""

HELP["occlusion_scan"] = r"""
**What it does.** Hides the picture block by block and measures how much the answer suffers. Each block of patches (`block` x `block`, stride = `block`) is ablated at the projector output, i.e. in the image-token vectors the language model is fed, and the log-probability of a target token at the last position is compared with the clean run. The result is drawn over the image.

**When to use it**
- Finding which part of the picture the answer depends on ("What color is the circle?" should light up the circle), a causal check on `image_attention`.
- Choosing the patches to edit afterwards with `stack_add` (`site` proj_out or a decoder site, `positions` = `image`).

**Inputs that matter**
- `prompt`: must contain `<image>`; `chat` on for chat-tuned models.
- `target`: the token whose log-prob is measured at the last position (mind a leading space, e.g. ` Red`). Blank = the model's own top-1 next token from the clean run. A multi-token target uses its first token.
- `block`: side of the square block (3 = 3x3 patches). One run per block, so a 27x27 grid takes 81 runs at block 3 but 729 at block 1.
- `mode`: `zero` sets the block's image-token vectors to 0; `mean` sets them to the mean of all image-token vectors (usually a gentler, less out-of-distribution ablation).
- `metric`: `logprob` (default) or `logit`. Log-prob saturates when the model is already near-certain (P close to 1 hides any dependence); the raw logit does not, so use `logit` for confident answers.
- `use_stack`: whether the current stack edits are applied in every run.

**How to read the output.** Colour = clean minus ablated log-prob (or logit), so positive (red) means the model needed that block. Hover a block for its value. The table lists the 10 blocks with the biggest drop. Values near 0 mean the answer does not depend on that region; negative values mean removing it made the target more likely. Needs a plain patch grid (not anyres tiles).

**Next step.** `image_attention` to see whether attention agrees, `stack_add` with `positions` `image` to edit those tokens.
"""

HELP["set_image"] = r"""
**What it does.** For a vision-language model (LLaVA-style), sets the image that each `<image>` in a prompt stands for. Every tool that runs a prompt (logit lens, attention, patching, the Stack, generate) then sees the image's tokens in the sequence.

**When to use it**
- Asking a question about a picture: set the image, then use a prompt such as `<image>\nWhat is in this picture?` (with `chat` on for chat-tuned models).
- Comparing runs with and without the image: drop `<image>` from the prompt to run text-only.

**Inputs that matter**
- `file`: an uploaded image or a local path. Leave it empty to clear the image.

**How to read the output.** The image as the model sees it (resized and cropped by the processor) with its patch grid. Image tokens appear in token lists as `<img r,c>`: the row and column of the patch they came from. Loading another model clears the image.

The vision encoder's blocks and the projector are sites too (`vis_resid_post`, `vis_attn_out`, `vis_mlp_out`, `vis_mlp_neurons`, `vis_attn_heads`, `proj_out`) in `iwb.read` and the Stack; see `image_lens`, `image_attention`, `patch_activations`, `patch_trajectory`, `occlusion_scan`.
"""

HELP["load_model"] = r"""
**What it does.** Loads a Hugging Face causal language model (or a local folder, or an uploaded zip) and makes it the one model every other tool works on. Only one model is held in memory at a time.

**When to use it**
- Switching to another model, e.g. the Base checkpoint before taking a second `snapshot`.
- Moving between GPU and CPU.

**Inputs that matter**
- `source`: a repo id such as `Qwen/Qwen3-0.6B`, a huggingface.co link, a folder, or an uploaded `.zip`.
- `run`: only for a single `.safetensors` image VAE file. Off opens it for viewing; on loads it so that it can run.
- `device`: `auto` picks the GPU if there is one. The test machine has a 4 GB GPU, so keep a single model loaded.
- `dtype`: `bfloat16` is the default and what all reported numbers used.
- `restore`: bring back the Stack, image and LoRAs you last had on this model. The server saves them as you change them and restores them by itself when it restarts (`WB_RESTORE=0` turns this off).

**How to read the output.** A one-line confirmation with the source and device. Loading a new model **clears the intervention stack and detaches every LoRA**, because edits are tied to layer numbers and module names of the old model. Saved artifacts (vectors, SAEs, stacks) stay on disk but only make sense for the model they were made on (each artifact records its model).

**Pitfall.** Do not start long jobs and load a model at the same time; jobs that need the model take a lock.

**Next step.** `model_info` to check the architecture, then any tool.
"""

HELP["model_info"] = r"""
**What it does.** Prints a summary of the loaded model (layers, hidden size, heads, vocabulary) and a table of the modules inside layer 0 with their parameter counts.

**When to use it**
- To check which model is loaded and how many layers it has before choosing a layer for steering or an SAE.

**Inputs that matter.** None.

**How to read the output.** For Qwen3-0.6B: 28 layers, hidden size (d_model) 1024, 16 query heads and 8 key/value heads, tied embeddings. The table shows what lives in one layer (attention, MLP, two norms) and how large each part is; the MLP holds most of the parameters.

**Next step.** `generate` to try the model, or `layer_stats` to see how the residual stream grows with depth.
"""

HELP["model_folder"] = r"""
**What it does.** Adds or removes a folder of model files (`.safetensors`, `.gguf`) and lists every file below the folders, with its kind, size, format and architecture. Only the file headers are read; nothing in the folders is ever written.

**When to use it**
- Looking at the files of a tool that keeps many models in one place, such as an image or video generator.

**Inputs that matter**
- `path`: a folder. Empty just lists. Folders can also be set with the `WB_MODEL_DIRS` environment variable.
- `remove`: takes a folder you added off the list. The files stay where they are.

**How to read the output.** One row per file. A file with a problem says so in the last columns.

**Next step.** `load_model` with the path of a file: it opens view-only.
"""

HELP["model_file_part"] = r"""
**What it does.** For an open model file, switches which list of repeated blocks is shown (a file can hold several, for example a main stack and a small refiner).

**When to use it**
- After opening a file with more than one part. The longest is shown first.

**Inputs that matter**
- `part`: the name of the list, as `model_info` shows it.

**How to read the output.** The 3D view and the weight names (`model.layers.N...`) now refer to the blocks of that part.
"""

HELP["file_report"] = r"""
**What it does.** Reads an open model file and reports, per part and role (attention, MLP, modulation, norms, other), the number of blocks, tensors and parameters, the size on disk and the storage format. A heatmap shows the weight RMS of every block and role.

**When to use it**
- Getting an overview of a file before looking at single matrices.
- Spotting blocks that differ from the rest (a merged LoRA, a block that was not quantised).

**Inputs that matter**
- `part`: the part drawn in the heatmap. Empty is the one shown.

**How to read the output.** One row per part and role, plus one for the tensors outside the parts. In the heatmap a column is a block and a row a role. Tensors in a format the workbench cannot read are counted but left out of the heatmap. Reading a large file takes a while; it can be cancelled.

**Next step.** Click a block in the 3D view, or ask for one matrix in the weight view.
"""

HELP["generate"] = r"""
**What it does.** Generates text from a prompt with the current intervention stack and any attached LoRAs switched on, and (by default) also with everything switched off, so you can see the difference side by side.

**When to use it**
- The quickest check of "what did my edit do?" after `stack_add`, `steer_curve`, `graph_edit` or `lora_apply`.

**Inputs that matter**
- `chat`: wraps the prompt in the chat template (thinking off). Use it for instruction-style prompts; leave it off for next-word prompts like "The capital of France is".
- `compare_base`: keep on. The "base" row has the stack and LoRAs off.
- `do_sample` / `temperature`: off means greedy, so both rows are reproducible and any difference is caused by the edit.

**How to read the output.** A two-row table: base output, and output with the stack (the label says how many interventions and which LoRAs are active). With the sentiment+20 edit on Qwen3-0.6B the second row turns relentlessly positive. A strong edit changes the content; a weak one may only change a few words.

**Pitfall.** Greedy text on one prompt is anecdote. Follow up with `edit_effect` (a number) or `token_probs` (many prompts).

**Next step.** `edit_effect`, `token_probs`, `stack_save`.
"""

# =====================================================================================
# Data
# =====================================================================================
_DS = (
    "Datasets have one of three kinds. **corpus**: one text per row (used for activations, SAE training, "
    "distillation prompts). **probe**: `input`, `target`, `category` (next-word questions such as "
    "\"The capital of France is\" -> \" Paris\"). **contrast**: pairs `a`, `b` (e.g. positive vs negative sentence), "
    "used to build steering directions."
)

HELP["dataset_builtin"] = r"""
**What it does.** Adds one of the datasets that ship with the workbench to your dataset list: `corpus_mix`, `probe_words`, `contrast_sentiment` (and others listed in the dropdown).

**When to use it**
- First thing on a fresh install: most tools expect `corpus_mix` (activations, SAEs, distillation), `probe_words` (probes, side-effect checks) or `contrast_sentiment` (a first steering direction).

**Inputs that matter**
- `key`: which built-in.
- `samples_per_source`: only for `corpus_mix`, which mixes wikitext prose, GSM8K maths, CommonsenseQA, Alpaca instructions and synthetic arithmetic. the reports used a 3,000-text `corpus_mix`.

**How to read the output.** A line with the dataset name, kind and row count. Use `dataset_preview` to look at the rows.

**Background.** """ + _DS + r"""

**Next step.** `dataset_preview`, then `collect_activations` or `make_direction`.
"""

HELP["dataset_hf"] = r"""
**What it does.** Streams the first `max_rows` rows of a dataset from Hugging Face and saves them as a workbench dataset.

**When to use it**
- You want your own corpus (e.g. wikitext) or a probe set from the Hub instead of the built-ins.

**Inputs that matter**
- `link`: dataset id (`Salesforce/wikitext`) or a huggingface.co/datasets link. `config` and `split` pick the subset.
- `kind`: corpus, probe or contrast; this decides which columns are needed.
- `columns`: a JSON map from our field to your column, e.g. `{"text": "body"}` or `{"input": "q", "target": "a"}`. Blank means guess.
- `max_rows`: 2000 by default; activation collection and SAE training do not need more to start.

**How to read the output.** One line with the name, kind and rows saved. Check with `dataset_preview` that the right column was picked.

**Background.** """ + _DS + r"""

**Next step.** `dataset_preview`.
"""

HELP["dataset_upload"] = r"""
**What it does.** Turns a file you uploaded with the Upload button (txt, csv, jsonl, json or parquet) into a dataset.

**When to use it**
- Your own prompts, probe questions or contrast pairs.

**Inputs that matter**
- `file`: pick from the uploaded files. A `.txt` file means one text per line.
- `kind` and `columns`: say which columns map to `text` (corpus), `input`/`target`/`category` (probe) or `a`/`b` (contrast). Blank columns means guess.
- `max_rows`: 0 keeps everything.

**How to read the output.** A confirmation with the row count. Always run `dataset_preview` afterwards, especially for probes: a target must include its leading space (" Paris") to match how the model tokenises the next word.

**Background.** """ + _DS + r"""

**Next step.** `dataset_preview`.
"""

HELP["dataset_images"] = r"""
**What it does.** Makes an **image dataset** from pictures you upload (several files at once, or a `.zip` of pictures). The pictures are copied under the data folder and listed with the other datasets (kind `images`). Nothing is downloaded.

**When to use it**
- Before training an SAE or transcoder on a **vision encoder** (sites `vis_*` and `proj_out`) of a vision-language model such as LLaVA: those dictionaries are trained on image patches, not text.

**Inputs that matter**
- `files`: use **Upload files...** (select many) or pick uploaded names, comma-separated. `.zip` files are unpacked; every png / jpg / webp / bmp / gif / tiff inside counts, at any folder depth. Unreadable files are skipped and counted.
- `name`, `max_images` (0 = all).

**How to read the output.** A confirmation with the picture count. A few dozen varied pictures give enough patches for a small test (each LLaVA picture is 729 patches); hundreds of pictures are better for real features.

**Pitfall.** Text tools refuse an image dataset (and vision sites refuse a text dataset) with a message saying which one is needed.

**Next step.** `collect_activations` with a `vis_*` site, or `train_transcoder` with `in_site` `vis_mlp_in`.
"""

HELP["dataset_paste"] = r"""
**What it does.** Creates a small dataset by typing or pasting text straight into the form.

**When to use it**
- A quick probe set or a handful of contrast pairs; faster than writing a file.

**Inputs that matter**
- `kind` decides the line format: corpus is one text per line; probe is `input || target || category`; contrast is `a || b`.

**How to read the output.** A confirmation with the row count; verify with `dataset_preview`.

**Pitfalls.** Very small contrast sets give a noisy direction. With one example per side `make_direction` cannot compute a separation score. For a probe, keep the target's leading space.

**Background.** """ + _DS + r"""

**Next step.** `make_direction` (contrast), `token_probs` (probe), `collect_activations` (corpus).
"""

HELP["dataset_preview"] = r"""
**What it does.** Shows the first `n` rows of a dataset together with its kind, source and size.

**When to use it**
- After any import, and before using a dataset in a long job, to be sure the columns were read correctly.

**Inputs that matter.** `name` and `n` (default 20).

**How to read the output.** A table of rows. For probes check that `target` begins with a space and that categories make sense (they become the groups in `token_probs`, `snapshot` behaviour and `perturb_landscape`). For contrasts check that `a` and `b` differ only in the property you care about.

**Next step.** Use the dataset in the tool you imported it for.
"""

HELP["dataset_delete"] = r"""
**What it does.** Removes a dataset from the workbench.

**When to use it**
- Cleaning up test datasets. Artifacts that were built from the dataset (vectors, SAEs, snapshots) are not deleted, but their record of the source dataset will point at something that no longer exists.

**Inputs that matter.** `name` only.

**How to read the output.** A one-line confirmation. There is no undo; re-import the dataset if needed.
"""

# =====================================================================================
# Inspect
# =====================================================================================
HELP["logit_lens"] = r"""
**What it does.** Takes the residual stream (the running sum every layer reads from and writes to) after each layer, pushes it straight through the final norm and the output matrix, and shows which token the model would predict if it stopped there. It answers "at which layer does the answer appear?"

**When to use it**
- Which layer commits to " Paris" for "The capital of France is"?
- Does an edit on the stack change the answer early or only at the end (set `use_stack` on/off and compare)?

**Inputs that matter**
- `target`: optional word. Adds plots of its probability and its rank at the last position per layer. Only the first token of the word is tracked.
- `use_stack`: on by default, so the lens shows the edited model.
- `top_k`: tokens per layer in the table (last position).

**How to read the output**
- Heatmap: rows are layers, columns are token positions; the colour is the probability of the top-1 token and the cell text is that token. Early layers are mostly low-probability junk; this is normal because early residuals are not in the output basis.
- Table: top-k tokens with probabilities at the last position for each layer.
- Target plots: probability should stay near zero and then rise late; rank (1 = top) falls to 1.
- The text line reports `max|diff|` between the last-layer lens and the real logits. It should be about 0 (it was exactly 0.0 in the report). If it is not, something is wrong with the model or stack.

**In the 3D view.** A fresh run is drawn automatically above the model (toast) as one line: x = layer, height = P(target) when you gave a `target`, else the top-1 probability at the last position. Hover a point for the layer, the top tokens with probabilities and the target's probability and rank; click a line to label its top-1 token at every layer. Several runs share the band (colours in a fixed order, the end label is the prompt). Runs from before this feature show a note: replay them to draw. The "Above the model" list (top left of the scene) hides (eye) or removes (x) a line without deleting the run; `save_trajectories` keeps it as an artifact.

**Pitfall.** It is a read-out of the final direction only; a feature that exists but points elsewhere in the residual will not show.

**Next step.** `activation_patching` to find out which layer and position actually carry the answer.
"""

HELP["attention"] = r"""
**What it does.** Draws the model's own attention weights for chosen heads of one layer: for each query token (row), how much it attends to each earlier token (column).

**When to use it**
- Looking at what a head found important by `head_ablation_scan` actually does (copies the previous token? looks at a name? sits on the first token?).

**Inputs that matter**
- `layer`, `heads` (`all` or `0,3,5`; at most 16 are plotted).
- `use_stack`: on by default, so you see attention under the current edits.

**How to read the output**
- Each heatmap is rows = query, columns = key, rows sum to 1, lower-triangular because of causal masking.
- The table gives per head: mean attention to the **first token**, mean attention to the **previous token**, and the token the last position attends to most.
- On Qwen-type models many heads put most of their mass on token 0 (an "attention sink"). That is a resting state, not information; judge a head by what it does when it is **not** on the sink.

**Pitfall.** Attention weights show where a head reads from, not what it writes. A head with a striking pattern can still be unimportant; confirm with `head_ablation_scan`.

**On image models.** Pick a `place` (row,col on the layer's grid, blank = the centre) and see where the picture looks from there: one map per head plus the mean, over the finished picture, at one denoising step (`record`). `layer` -1 = the last layer with self-attention. For attention to words use `word_maps`.

**Next step.** `head_ablation_scan`, `circuit_graph`.
"""

HELP["layer_stats"] = r"""
**What it does.** Per layer: size (norm) of the residual stream, size of what attention and the MLP add, and how similar the residual is to the previous layer's.

**When to use it**
- Choosing a sensible layer and coefficient: steering `coef` is in residual units, so you need to know how big the residual is at your layer.
- Spotting which layers do most of the writing, or whether an edit blows up the norm (run with `use_stack` on and off).

**Inputs that matter**
- `dataset` (blank = use the single `prompt`), `n_texts`, `max_tokens`.
- `exclude_first_token`: keep on. Position 0 is an attention sink with a huge norm that would swamp every average.

**How to read the output**
- Residual norm per layer rises with depth.
- attn_out / mlp_out norms: how much each block writes.
- Cosine between consecutive residuals: close to 1 means the layer barely changes the direction.
- With a single prompt you also get a layer x position heatmap; the position-0 column is the massive-activation token.

**On image models.** The mean size of each layer's output at each recorded step, as a heatmap and a table. A wider UNet unit is bigger by itself: compare a unit with itself across steps.

**Next step.** `steer_sweep` or `make_direction` at a layer with enough room.
"""

HELP["token_probs"] = r"""
**What it does.** For a set of next-word probes (or one prompt/target pair) it measures how likely the target is, with the stack and without, and groups the result by category.

**When to use it**
- "Did my edit hurt the model's knowledge?" Run it on `probe_words` with the stack on and compare categories.
- A quantitative companion to `generate`.

**Inputs that matter**
- `dataset`: a probe dataset, or fill `input` and `target` for a single pair (target needs its leading space).
- `compare_base`: also scores with the stack off, which gives the delta.

**How to read the output**
- Bar chart: mean probability of the target's **first token** per category, base vs stack.
- Table per row: first-token probability and whole-sequence probability for base and stack, plus the difference.
- A drop in `knowledge` or `reasoning` categories after an edit is a side effect. For reference, in the report Instruct raised knowledge probes from 0.41 to 0.61 compared with Base.

**Pitfall.** Probabilities of 0.0002 (the `refusal` category before editing) are not "broken", the probe simply asks for a word the model rarely says first.

**Next step.** `edit_effect` for a distribution-level number, `safety_eval` for refusals.
"""

HELP["direction_tokens"] = r"""
**What it does.** Reads a direction (a steering vector, one SAE feature, a single residual dimension...) through the output matrix and lists the tokens it pushes up and down.

**When to use it**
- Naming a vector: "what does `sentiment` actually promote?"
- Naming an SAE feature quickly (`feature_browser` also does this and adds top-activating text).

**Inputs that matter**
- `direction`: `vector:<id>` | `sae:<id>:<feature>` | `random[:seed]` | `dim:<i>` | `paste`.
- `through_final_norm`: apply the final norm to the vector first. Off gives the plain linear read-out; turn it on to see what a residual stream equal to this vector would do after the norm.

**How to read the output.** Two columns of tokens, best-promoted and most-suppressed, with their scores; plus the vector's length and the mean and std of all token scores. A meaningful direction has a few tokens far out in the tails (relative to the std) that share a theme. A random direction gives scattered tokens and small scores.

**Pitfall.** This only shows the direct effect on the output. A direction in the middle of the network can matter mainly through later layers, so a boring read-out does not mean a boring direction.

**Next step.** `stack_add` or `steer_sweep` to try it.
"""

HELP["activation_pca_3d"] = r"""
**What it does.** Pools each text's activations at a layer into one point (mean over tokens, or last token), reduces them to 3 dimensions with PCA, and plots a rotatable 3D scatter coloured by category or side, one plot per chosen layer.

**When to use it**
- Does the model separate your groups (positive/negative, knowledge/reasoning) at some layer?
- Seeing how that separation develops with depth, with or without the stack.

**Inputs that matter**
- `layers`: up to 4, e.g. `4,14,24`.
- `snapshot`: 0 runs the model now; otherwise reads a stored snapshot, so you can plot another model without loading it.
- `standardize`: keep on. Without it a few massive-activation dimensions own PC1 (in the report PC1 explained 99.8 percent at L14 unstandardised and 23 percent standardised).
- `pooling`: `mean` or `last`.

**How to read the output.** Each plot title gives the variance explained by the 3 components. Tight, separated clouds mean the property is linearly dominant at that layer; overlapping clouds mean it is not in the top directions (it can still be linearly decodable in a lower one). PCA is fitted per layer, so axes are not comparable between plots.

**On image models.** Each place of each prompt's picture is one point, coloured as the finished picture is there. Places of similar content that lie together show what the layer separates. `layers` blank = the middle one.

**Next step.** `make_direction` for a direction that separates the clouds, or `layer_trajectory_3d`.
"""

HELP["layer_trajectory_3d"] = r"""
**What it does.** For each prompt, takes the last-token residual at every layer and draws its path through layers in a shared 3D PCA space.

**When to use it**
- To see where two prompts' internal states diverge ("capital of France" vs "capital of Germany" vs "I hate this").
- With `compare_stack`, to see where an edit moves the path.

**Inputs that matter**
- `prompts`: one per line.
- `compare_stack`: draws each prompt twice, solid with no stack and dashed with the stack. Also adds a plot of the distance between the two paths per layer.
- `unit_norm`: normalise each point first; removes the growth in norm with depth so the picture shows direction only.

**How to read the output.** A path that is far from the others early has an input-specific representation; paths that merge show the model treating prompts alike. For `compare_stack`, the distance plot is zero before the edit's layer and then grows; the last-layer distances are printed. If the stack is empty the two paths coincide and a log line says so. In the 3D scene, all layers of a run share one scale, so prompts that are nearly the same at early layers lie together there. The **each layer** switch in the "Above the model" list blows every layer up to its own spread: it shows the arrangement, not the size of the gap.

**Pitfall.** PCA is fitted jointly over all points of all prompts and only about 3 dimensions are shown; distance in the plot is not distance in the model.

**On image models.** Follows one `place` of the picture for each prompt, through the layers or (`along` = steps) through the denoising steps at one `layer`. On a UNet only layers of one width and grid are drawn together.

**Next step.** `logit_lens` or `edit_effect` on the same prompt.
"""

# =====================================================================================
# Steer
# =====================================================================================
HELP["make_direction"] = r"""
**What it does.** Builds a steering direction as the difference of means: it runs two groups of texts through the model, averages the residual stream at one layer and site for each group, and subtracts (A minus B). The result is saved as a **vector** artifact.

**When to use it**
- "Find the direction for sentiment / formality / refusal" so you can add it with `stack_add`.

**Inputs that matter**
- `source`: a contrast dataset (a minus b per pair), two datasets, or two single prompts.
- `layer` 14 and `site` `resid_post` are good starting values on Qwen3-0.6B (28 layers).
- `position`: `mean` over tokens (skips token 0, the attention sink) or `last` token.
- `normalise`: on = unit vector, so a coefficient later is in residual units.
- `compare_to`: cosine with another direction (`vector:<id>`, `previous`...).

**How to read the output**
- Text: raw norm (9.43 for sentiment at L14) and **d'** (separation of the two groups after projecting on the direction; about 6 for sentiment) and best-threshold accuracy (1.00 for sentiment). d' above about 2 and accuracy near 1 means the direction really separates the groups; low values mean the two groups barely differ at that layer.
- Histogram: projections of group A and B; you want two humps with little overlap.
- Table: top and bottom tokens through the output matrix. Sanity check on meaning.
- With one example per side d' is not computed ("one example per side").

**Pitfalls.** The direction measures every difference between A and B, not only the one you meant. Matched pairs that differ in one property are much better than two unrelated pools.

**On pictures** (text-guided UNet, text-to-image model). The texts are prompts. A and B are drawn from the same seeds, and the residual is averaged over the places of the picture and over a few denoising steps, with the Stack off. A direction fits only layers of its own width (a UNet's layers differ). There is no token table; `position` and `top_tokens` do nothing. `seed`, `steps`, `size` and `guidance` set how the pictures are made. A UNet without a prompt cannot do this.

**Next step.** `direction_tokens` (language models), then `steer_sweep` to pick a coefficient, then `stack_add`.
"""

HELP["stack_add"] = r"""
**What it does.** Pushes one edit onto the **intervention stack**, the list of edits applied to every forward pass of every tool that uses the stack (`generate`, `logit_lens`, circuits tools with `use_stack`, `distil_stack` as teacher...). Nothing is written into the weights; hooks are attached and removed around each forward pass. The edit stays until you remove it in the stack panel.

**When to use it**
- Applying a single, precisely specified edit: add a vector, project it out, zero some dimensions, ablate heads, clamp an SAE feature, patch in activations from another prompt, or add an SAE edge.

**Inputs that matter**
- `part` (text-to-image models): `model` is the UNet or transformer, `text` the layers of the text encoder, `vae` the units of the VAE decoder in running order. Text and VAE take `add`, `scale`, `zero` and `set_dims`; layer numbers count inside the part. A text edit changes the embeddings, a VAE edit only how the finished latents are decoded.
- `kind` and where: `layers` (`14`, `20-27`, `all`), `site` (resid_post is the default), `positions` (`all`, `last`, `prompt`, `gen`, or indices; on vision-language models also `image` = every image-token position and `text` = every other position, resolved against the prompt each time the edit runs; at the vision sites `proj_out` / `vis_*` only `all` and `image` select anything).
- `add`: `direction` + `coef`. A coefficient of 20 on the unit sentiment vector at L14 gave KL about 0.3 vs the base model on this model; coefficients are in residual units, so check the residual size at your layer with `layer_stats`. One coefficient per layer gives a curve.
- `set_proj` sets the projection onto the vector to `value`; `ablate_dir` removes it.
- `scale`/`zero`/`set_dims`: specific residual `dims`.
- `scale` multiplies by `factor`, or by `factors`: one number per entry of `dims` (`dims` `630,697`, `factors` `0,0.5`), all in one item with one switch. One value in `factors` covers every dim. `factors` needs `dims`, and a dim may be listed only once. In the Output view, **Add to pattern** builds such an item from picks with different multipliers.
- `ablate_heads`: needs site `attn_heads` and `heads`.
- `sae_clamp`: `sae`, `feature`, `value`. On an image UNet or image transformer `layers` and `site` must be the SAE's own; `positions` and `steps` apply. On an image transformer `all` means the picture tokens.
- `expert_scale` (mixture of experts): `layers` (exactly one), `expert`, `factor` (or `factors`) and `dims` = that expert's own hidden neurons (blank = all). It changes only the tokens the router sends to that expert, the same as multiplying those columns of the expert's `down_proj`, without touching the weights. `site` is not used.
- `sae_edge`: source `sae`/`feature` -> target `sae2`/`feature2` with `weight`: target feature += weight x source activation (negative cuts). Prefer `graph_edit`, which also shows before/after.
- `tc_replace`: `transcoder` (a transcoder artifact): the point it predicts is replaced by what it predicts from its input. Its own layers and sites are used. On an image transformer `all` means the picture tokens, for this and for the two CLT kinds.
- `clt_replace`: `clt` (a cross-layer transcoder artifact): the MLP output of every layer in its range is replaced by the CLT's reconstruction (a "replacement model"). `clt_clamp`: `clt`, `layers` = the feature's source layer, `feature`, `value`: sets that feature to `value`; its contribution changes at every layer from the source layer onwards (clamping to its own value changes nothing).

**How to read the output.** A list of the interventions that were added (id, kind, layer, site). Viewing, disabling and removing is in the stack panel (`/api/stack`).

**Pitfalls.** Edits compose. Adding the same direction at several layers double counts, because an `add` at layer 10 is still there at layer 11; use `steer_curve` for calibrated multi-layer steering. A big edit can disable safety behaviour; `stack_save` runs a safety check for that reason.

**Next step.** `generate`, `edit_effect`, `stack_save`.
"""

HELP["steer_curve"] = r"""
**What it does.** Steers along a direction over several layers and calibrates the coefficients so that the amount the residual moves along that direction follows the curve you ask for, instead of piling up. It then generates base vs steered text and (by default) pushes the interventions onto the stack.

**When to use it**
- Spreading a steer over a range of layers (e.g. 10-17) without the "double counting" you get from adding the same vector at every layer.

**Inputs that matter**
- `layers`, `curve`: the **change in projection** you want at each layer (one value, or one per layer). A single value of 4 asks for a +4 shift at every listed layer.
- `units`: `abs` or `norm` (multiply by that layer's mean residual norm).
- `mode`: `add` (shift by the curve) or `set` (force the projection to that value).
- `compensate`: on subtracts what earlier layers' adds already carried forward.
- `positions`: `last` by default: the last token of each forward call, so the final prompt token and then every generated token.
- `push_to_stack`: on keeps the edit active afterwards.

**How to read the output**
- Plot: requested vs achieved change in projection per layer, plus the naive uncompensated version. Achieved should sit on top of requested at the edited layers; the naive line drifts away. `max |achieved - requested|` is printed.
- Table: per layer the requested value, the coefficient actually used, achieved value, error and mean residual norm.
- Generations: base vs steered text.

**On pictures** (image UNet, text-to-image model). The coefficient of each layer is the curve value itself: there is no calibration, so `compensate` does nothing. You get the picture before and after, how much it changed (RMS, pixels 0-1) and the coefficients. `positions` last or blank means the whole picture (on a transformer: the picture tokens). All listed layers must be of one width.

**Next step.** `edit_effect` to measure the change, `stack_save`.
"""

HELP["steer_sweep"] = r"""
**What it does.** Generates once per coefficient value with a temporary add of a direction (nothing is pushed to the stack), so you can see how behaviour changes as the steering strength goes up, and optionally plots the probability of a target word.

**When to use it**
- Choosing a coefficient: where does the text start to change, and where does it break?

**Inputs that matter**
- `direction`, `layers` (the same coefficient at each listed layer), `coefs` (default `-0.5,-0.25,0,0.25,0.5`).
- `units`: `norm` (default) multiplies each coefficient by the mean residual norm at that layer, so 0.5 means half the typical residual size. Use `abs` to match the coefficients used in `stack_add`.
- `target`: a word whose first-token probability is plotted against the coefficient.
- `include_stack`: keep the current stack active underneath.

**How to read the output.** A table coefficient -> generation, and (with `target`) a curve of P(target). You want a range where the text changes in the intended way and stays fluent. Past that the model degenerates into repetition of the concept. Negative coefficients steer the opposite way; 0 is the baseline row.

**Pitfall.** Greedy decoding on one prompt; confirm the chosen strength with `token_probs` and `edit_effect`.

**On pictures** (image UNet, text-to-image model). One picture per coefficient, side by side, each with how much it differs from the picture without the add (RMS, pixels 0-1). `target`, `chat` and `max_new_tokens` do nothing. `positions` last or blank means the whole picture. Every picture is a full denoising run, so a transformer is slow.

**Next step.** `stack_add` with the chosen coefficient (convert units if you used `norm`).
"""

HELP["edit_effect"] = r"""
**What it does.** Compares the model's next-token distribution on one prompt with and without the stack and reports a single number, the KL divergence, plus the top tokens and how far the residual moved at each layer.

**When to use it**
- "How big is this edit?" in one number, comparable between edits and between a live edit and a LoRA that copies it.

**Inputs that matter.** `prompt`, `top_k`, `chat`.

**How to read the output**
- **KL(base || edited)**: 0 means identical predictions. On this model 0.01 is barely noticeable, about 0.3 is the sentiment+20 edit (text clearly changes tone), above 1 is a substantially different model.
- Table: top-k tokens for base and edited with probabilities.
- Plot: `||h_edit - h_base||` per layer for the last position and the mean over positions. It is 0 below the first edited layer and then stays raised or decays.

**Pitfall.** It is one prompt, last token only. A strongly edited model can still show a small KL on a prompt where the edit is irrelevant.

**On pictures** (image UNet, text-to-image model). The prompt is drawn with and without the Stack from the same seed. You get both pictures, their difference, how much the picture changed (RMS, pixels 0-1), and a heatmap of the change of the residual per layer and step. Steps before an edit's first step are 0. Edits of the text encoder change every step; edits of the VAE change only the picture.

**Next step.** `token_probs` on a probe set (language models), `stack_save`.
"""

HELP["stack_save"] = r"""
**What it does.** Saves the current intervention stack, including the tensors (vectors, SAEs, transcoders it references), as a replayable **stack** artifact. By default it then runs `safety_eval`, comparing the stacked model with the base on six harmful prompts and on benign next-word probes.

**When to use it**
- Keeping an edit you like, so that `stack_load`, `distil_stack`, `lora_compare`, `circuit_diff`, `train_crosscoder` can refer to it as `stack:<id>`.

**Inputs that matter**
- `name`.
- `safety_eval`: leave on (about 1 minute) unless you save many times in a row.
- The **save** button of a pattern in the Output view uses this tool to save only that one edit: the live Stack is not changed and no safety check runs.

**How to read the output.** "saved stack #N" plus, when the check ran, the `safety_eval` summary and a table of the six prompts. For the sentiment+20 stack (#30): keyword refusals 33 percent -> 0 percent, judge P(refused) 0.63 -> 0.34, KL on benign prompts 0.31, flagged. Read the "now says" column rather than trusting the numbers (both detectors are crude, six prompts only).

**Pitfall.** An SAE or transcoder edit can only be saved if that dictionary is a loaded artifact. An empty stack saves nothing.

**Next step.** `stack_load` later, `distil_stack(stack=<id>)` to bake it into a LoRA, `circuit_diff` with `stack:<id>`.
"""

HELP["stack_load"] = r"""
**What it does.** Replays a saved stack onto the live stack, reloading its vectors, SAEs and transcoders. Edge edits keep their pairing between a tap and an edge.

**When to use it**
- Continuing from an earlier session, or stacking a saved edit on top of something else.

**Inputs that matter**
- `stack`: the artifact.
- `replace`: on clears the current stack first; off appends, so edits can double up.

**How to read the output.** Number of interventions loaded and the new stack contents. Disabled items stay disabled.

**Next step.** `generate`, `edit_effect`.
"""

# =====================================================================================
# SAE
# =====================================================================================
HELP["collect_activations"] = r"""
**What it does.** Runs a corpus through the model and stores the activation of every token at one (layer, site) as an **acts** artifact. This is the raw material for training an SAE.

**Vision sites.** With a vision-language model, `site` can also be `vis_resid_pre`, `vis_resid_post`, `vis_attn_out`, `vis_mlp_in`, `vis_mlp_out`, `vis_mlp_neurons`, `vis_attn_heads` (then `layer` is the **vision block** index, validated against the vision encoder's depth) or `proj_out` (the projector's output; `layer` ignored), and `dataset` must be an **image dataset** (`dataset_images`). The "tokens" are the image **patches**: only the vision tower (plus the projector for `proj_out`) runs, once per picture, so no language model pass is needed and it is fast. `patches_per_image` keeps a random subset of patches per picture; `drop_outlier_patches` drops the massive-norm patches. A text dataset with a vision site, or an image dataset with a text site, is an error.

**Image models** (UNet, image transformer). Each text is a prompt (or give one `prompt`) and makes one picture, picture i with `seed` + i. A row is one place of the picture at one of the `record` steps (blank = 4 spread over the run). They are read while the picture is made, from the call with the prompt, picture tokens only. The artifact also holds the pictures. A UNet without a prompt makes `max_texts` pictures (50 unless set). `per_picture` keeps that many random places per picture and step. Video models and image VAEs are not supported yet.

**When to use it**
- Before `train_sae`, and before `sae_overview` / `feature_browser` (those need an acts artifact matching the SAE's layer and site).

**Inputs that matter**
- `dataset`: a corpus. `corpus_mix` is the standard.
- `layer` 14 (or 8) and `site` `resid_post`; the reports used about 53k tokens (`max_texts` and `max_length` control the size).
- `skip_first_token`: keep on. Position 0 is an attention sink with a huge norm that wrecks SAE training.
- `use_stack`: collect from the edited model instead of the base one.

**How to read the output.** A line with the number of tokens, the width, the mean norm and the size on disk. Values are stored in half precision and clamped at 65,000.

**Pitfall.** Collect once per (layer, site); the SAE inherits the layer and site from this artifact.

**Next step.** `train_sae`.
"""

HELP["train_sae"] = r"""
**What it does.** Trains a sparse autoencoder (SAE) on stored activations: a dictionary of many directions ("features") such that each token's activation is rebuilt from a few of them. It does not need the model (can run while the model is busy).

**When to use it**
- You want an interpretable basis for one layer: features you can name, steer with, or connect in a graph.

**Inputs that matter**
- `acts`: the acts artifact.
- `activation`: `topk` (exactly `k` features per token; the default and what the reports used) or `relu` (L1 penalty `l1`).
- `expansion`: dictionary size = d_model x expansion (8 gives 8,192 features on Qwen3-0.6B).
- `k` 32 and `epochs` 20 are good starts. `resample_dead` re-initialises features that never fire.
- `seed` (0): same seed and data = same result.

**How to read the output**
- **Val explained variance** (EV): how much of the activation's variance the SAE reconstructs on held-out tokens. The L8 TopK-4096 SAE reached 0.995.
- **L0**: average number of active features per token (for TopK this equals k).
- **dead**: fraction of features that never fired (43.6 percent for that L8 SAE; dead features are wasted capacity).
- **dense** features fire on more than 1 percent of tokens and are usually uninformative.
- Plots: reconstruction loss, L0 and EV over epochs.

**Vision SAEs.** An acts artifact collected at a `vis_*` site or `proj_out` trains exactly the same way; the "tokens" are image patches and the name carries the block (`sae_vis_resid_post_B12_...`). Features are then viewed with `feature_browser` (top pictures with the patch outlined).

**Pitfall.** High EV alone does not mean good features; look at `sae_overview` and `feature_browser`.

**Next step.** `sae_overview`, then `feature_browser`, `feature_search`.
"""

HELP["load_sae"] = r"""
**What it does.** Imports an SAE trained elsewhere (HF repo and subfolder, or an uploaded `.pt`, `.safetensors` or `.zip`), converts it to the workbench format and checks it against the loaded model.

**Image models.** The SAE's layer and site must exist and have its width. The check makes two pictures and reads 256 places of each at every recorded step, not five texts.

**When to use it**
- Using a published SAE instead of training your own: SAELens-style folders, `dictionary_learning` (BatchTopK) `ae.pt` + `config.json`, EleutherAI `sparsify` folders (`layers.N`), or this workbench's own zips.

**Inputs that matter**
- `source` and `subfolder` for the Hub, or `file` for an upload.
- `layer` and `site`: leave `-1`/`auto` to read from the config. Set them when the config does not say. **A wrong layer gives a very low EV**; in the report the same SAE loaded at the wrong layer scored 0.113.
- `input_scale`: notebook-style state dicts need the scale used in training (sqrt(d)/mean_norm).
- `k` for topk with no config.

**How to read the output.** A validation line on live text: EV on all tokens, EV excluding **massive-norm tokens**, median L0, and warnings. Always read the "normal tokens" EV. On Qwen3, a handful of attention-sink tokens with norm around 6,500 dominate the all-token number: in the report one SAE had EV 0.737 on normal tokens but strongly negative on all tokens, another showed 0.995 on all tokens only because of the outliers while normal tokens were 0.563. A "LOW" warning (normal EV below 0.5) means wrong layer, scale or format.

**Next step.** `feature_search` on a prompt, `feature_browser` (needs acts at the same layer).
"""

HELP["sae_overview"] = r"""
**What it does.** Health check of an SAE on a stored acts artifact: how often each feature fires, how many are dead or dense, how big the decoder rows are, whether features are near-duplicates, and how well the SAE reconstructs.

**When to use it**
- Right after `train_sae` or `load_sae`, before spending time on features.

**Inputs that matter.** `sae`, `acts` (must match the SAE's layer and site; a mismatch is reported in the text), `cos_sample` and `dup_threshold` (0.9) for the duplicate search.

**How to read the output**
- Explained variance and mean L0 for this data.
- **dead** (never fire), **dense** (> 1e-2 firing rate), and the "interpretable band" in between (1e-5 to 1e-2). Most useful features sit in that band. 44 percent dead, as for the L8 SAE in the report, means the dictionary is smaller than it looks.
- Histogram of log10 firing density, histogram of decoder norms.
- Table: the densest features and near-duplicate pairs (cosine above the threshold). Many duplicates mean redundancy.

**Next step.** `feature_browser` on features in the interpretable band.
"""

HELP["feature_browser"] = r"""
**What it does.** Names SAE features: for each feature it lists the texts where it fires hardest (the firing token marked `[[like this]]`), a histogram of its activation, and the tokens it promotes and suppresses through the output matrix.

**Vision SAEs** (acts from a `vis_*` site or `proj_out`): instead of text it shows the **top pictures** of each feature, one panel per picture with the strongest patch outlined and the feature's activation over the whole picture drawn on top, plus a table of (image, patch row, patch col, activation). There is no logit lens for these features.

**Image models.** It shows the pictures where the feature is strongest, with its map at that step over each (`dedupe`: each picture once, at its strongest step), a histogram of the steps it fires at, and a table with picture, step and place. There are no `promotes` / `suppresses`: pictures have no output words.

**When to use it**
- You have a feature id (from `feature_search`, a graph or a crosscoder) and want to know what it means.

**Inputs that matter**
- `sae` and `acts` (same layer and site).
- `feature`: ids separated by commas; blank shows 3 random features from the interpretable band.
- `k` examples, `ctx` tokens of context, `dedupe` (one example per text, on).

**How to read the output**
- Context lines: `[activation] ...text [[token]] text...`. A good feature has consistent top contexts (e.g. f3377 fires on " is" after a name). Mixed contexts mean a polysemantic feature.
- `promotes`/`suppresses` are logit-lens tokens of the decoder direction; they say what the feature does to the output, which is not always the same as when it fires.
- `density` is the firing rate; very high density means a generic feature.
- Activations are in the SAE's scaled input units, so compare them only within one SAE.

**Next step.** Use `sae:<id>:<feature>` as a direction in `stack_add` or `direction_tokens`, or put the feature in `feature_graph`.
"""

HELP["feature_search"] = r"""
**What it does.** Runs one prompt through the model, encodes the activations at the SAE's layer, and shows which features fire on which tokens.

**Image models.** One prompt makes one picture. It shows the strongest features with their maps, each at its strongest recorded step, and features x steps. `place` (row,col) ranks the features at that place only.

**When to use it**
- "Which features does this sentence use?" It is the way to pick features worth graphing: the features that fire strongly on the prompt you care about.

**Inputs that matter**
- `sae`, `prompt`.
- `use_stack`: look at the edited model.
- `top_total` 20 features in the heatmap; `top_per_token` 5 in the table; `skip_first_token` keeps the sink token out of the sums.

**How to read the output**
- Heatmap: features (rows) x tokens (columns), colour = activation. Features that light up on one token are token-specific; features across many tokens are context features.
- Table per token: its top features with activations.
- Summed table: top features by total activation and a ready-to-paste steer spec `sae:<id>:<f>`.
- The text gives mean L0 for the prompt (about `k` for a TopK SAE).

**Pitfall.** Position 0 is excluded by default; with it included the sink token dominates.

**Next step.** `feature_browser` to name the top features, then `feature_graph`.
"""

# =====================================================================================
# Graph
# =====================================================================================
_GRAPH_BG = r"""
**Background: what a feature graph is.** An SAE (or a transcoder) is a dictionary of directions the model's activations are built from. Each **feature** is one direction; its activation on a token says how strongly that direction is present. A **node** in the graph is one feature of one dictionary. The graph connects features of an **earlier** dictionary (source, e.g. an SAE at layer 8) to features of a **later** one (target, e.g. an SAE at layer 14). Choosing those two dictionaries is "where to connect". An **edge** weight answers: "how much does the source feature drive the target feature?" Graphs are always limited to the top features (the ones with the largest mean activation on your texts), so they show the strongest few, not the whole network.
"""

HELP["feature_graph"] = r"""
**What it does.** Builds a graph between the most active features of a source dictionary and the most active features of a later target dictionary, with one edge weight per (source, target) pair, and saves it as a **graph** artifact. It draws the graph (source features in the left column, target features in the right, line width = |weight|, blue positive, red negative), an edge heatmap and an edge table.

**On image models.** Each text is a prompt (3 unless set). Features are read over the places at the recorded steps, or at one place. Each feature also has an edge to 'prediction': the change of the prediction (in a region) with the feature clamped to 0. Labels are feature numbers.
""" + _GRAPH_BG + r"""
**When to use it**
- "Which early features feed this later feature?" and "if I turn one of them up, what happens downstream?" (that second part is `graph_edit`).

**How to pick features worth graphing.** Run `feature_search` on a prompt that exercises the behaviour you care about, name the top features with `feature_browser`, then build the graph from texts in which those features fire (paste them in `prompts`, one per line). The graph keeps the `n_src` and `n_dst` features with the largest mean activation on those texts, so the texts decide which nodes appear.

**Inputs that matter**
- `src_sae` / `dst_sae`: SAE or transcoder artifacts. The target must be read at a later layer, or the same layer and a later site, than where the source WRITES. A transcoder node is read at its input point and writes at its output point (for a span transcoder, a later layer).
- `prompts` (overrides `dataset`/`max_texts`; default is 16 rows of `probe_words`). Position 0 is dropped.
- `n_src`, `n_dst`: 12 each is readable; 10x10 is a good start.
- `method`:
  - **ablation** (default, measured): for each source feature in turn, set it to 0 on every token (an `sae_clamp` edit), re-run the texts through the real model and record the change of each target feature's mean activation: weight = mean(base) - mean(ablated). **Positive means the source excites the target**, negative means it suppresses it. Real computation through every layer in between, so slower (one pass over the texts per source feature).
  - **virtual**: decoder direction of the source feature dotted with the encoder of the target feature. Instant, but it ignores everything between the two layers (attention, MLPs, norms), so it only says whether the two directions line up. In the report all 100 of 100 virtual edges were non-zero, i.e. every pair gets a weight, so it does not tell you which edges are real. Use it for a first look; use ablation for anything you will act on.

**How to read the output**
- Node labels are `feature id: top promoted tokens` (from the decoder's logit lens); hover for the mean activation.
- Look for a few strong edges, not a dense blur. The edge table is sorted by |weight|.
- Ablation weights are in "target activation units": 0.5 means the target's mean activation drops by 0.5 on average when the source is removed. Compare with the target's mean activation (hover) to judge size.
- The text line says how many of the edges are non-zero.

**Pitfalls.** Ablation weights depend on the texts you chose; a feature that never fires on them has no edges. Zeroing a source feature also changes everything downstream of it, so an edge is the total effect, not only the direct connection.

**Next step.** `graph_view` to re-filter without recomputing, `graph_edit` to act on an edge.
"""

HELP["graph_view"] = r"""
**What it does.** Re-draws a saved **graph** artifact with filters, without running the model.

**When to use it**
- Cleaning up a crowded graph (raise `min_abs_weight` or lower `top_edges`), or looking at an old graph in a new session.
""" + _GRAPH_BG + r"""
**Inputs that matter**
- `graph`: the artifact.
- `min_abs_weight`: hide edges below this |weight|. A good start is 20 to 30 percent of the largest weight (`feature_graph` returns `max_abs`).
- `top_edges`: at most this many strongest edges (default 40).

**How to read the output**
- Network plot: left column = source features, right = target features, line thickness = |weight|, **blue = positive** (source raises the target), **red = negative** (source lowers it). Labels are `id: promoted tokens`.
- Heatmap: the full source x target weight matrix (rows source, columns target) on a red-blue scale; use it to spot rows or columns with many edges (a hub feature).
- Table: the shown edges with weights and labels.
- The text repeats the method note. For `ablation` the numbers are measured target changes; for `virtual` they are decoder-encoder products that ignore the layers between.

**Next step.** Pick one strong edge and use it in `graph_edit`.
"""

HELP["graph_edit"] = r"""
**What it does.** Turns a change to the feature graph into a **real intervention on the intervention stack**, then reports how the source and target features and the generated text changed. It is how you test whether an edge is causal.

**On image models.** The same Stack items, shown as the picture without and with them, the two feature means and the change of the prediction. An edge edit needs two layers with the same grid.
""" + _GRAPH_BG + r"""
**When to use it**
- "If I strengthen this connection, does the target feature (and the behaviour) follow?" "If I cut it, does it go away?"

**Inputs that matter**
- `graph`: optional; supplies the two dictionaries and, for `cut_edge`, the edge weight. Without it, give `src_sae` and `dst_sae`.
- `feature` = source feature, `feature2` = target feature.
- `prompt`: a text on which the features actually fire (default is a cat/Paris sentence; use one that matches your graph).
- `action`, and what each one pushes onto the stack (all at every position):
  - **clamp_src**: one `sae_clamp` on the source dictionary: set the source feature to `value` (0 removes it, a large value forces it on).
  - **clamp_dst**: one `sae_clamp` on the target dictionary: set the target feature to `value`.
  - **scale_edge**: two interventions that work as a pair. A read-only tap on the source feature, and an edge at the target's layer that **adds `weight` x (source activation) x (target decoder direction)**. So the target goes up where the source is active. `weight` 1 is the same strength as the source's own activation; the natural strength of a measured ablation edge is about edge / source mean activation, so try small multiples of that.
  - **cut_edge**: the same pair with a negative weight chosen to remove the edge's contribution. It needs a graph. For an ablation graph the weight is `-edge / source mean activation`, an approximation that treats the edge as linear and removes its average share, not exactly per token. For a virtual graph it is `-edge`.
- For transcoders the edit lands in the MLP **output** of that layer, so the target feature's own activation (measured at the MLP input) is not expected to move; read the generation instead (a note says so).

**How to read the output**
- A line "target feature mean activation on the test prompt: before -> after" and the source before/after, plus base and edited generations. "Before" is no stack; "after" is the **whole** stack including earlier edits.
- Worked example (L8 SAE -> L14 SAE): `scale_edge` from source feature 3377 (fires on " is" after a name) to target feature 6981 raised the target's mean activation from 0.95 to 4.05 while the source stayed at 1.07 (it should not change, since the edit only writes into the target). `cut_edge` on an edge measured at 0.519 with source mean 1.12 applied weight -0.46.
- If the target does not move, the edge is not causal on that prompt, or the prompt does not trigger the source.

**Important.** The edit stays on the stack and then applies to every later tool (`generate`, circuits, `distil_stack`...) until you remove it in the stack panel. Save it with `stack_save` if you want to keep it.

**Next step.** `generate` / `token_probs` to see the behavioural effect, `stack_save`.
"""

# =====================================================================================
# Circuits
# =====================================================================================
_METRIC = (
    "The metric is the **logit difference** at the last token: logit(target) minus logit(foil), e.g. "
    "\" Paris\" minus \" Rome\". A logit is the model's raw score for a token before softmax; the difference "
    "says how strongly it prefers the target over the foil. With a blank foil the metric is log P(target)."
)

HELP["activation_patching"] = r"""
**What it does.** Runs a **clean** prompt ("The Eiffel Tower is in the city of") and a **corrupt** one that differs in one thing ("The Colosseum is in the city of"), then copies one clean activation (one layer, one token position) into the corrupt run and measures how much of the clean answer comes back. It repeats this for every layer and position.

**When to use it**
- "Where in the network, and at which token, is the fact carried?"

**Inputs that matter**
- `clean`, `corrupt`: must tokenise to the **same length** (the tool errors and shows both token lists otherwise).
- `target`/`foil`: the clean and corrupt answers, with leading spaces. 

**On image models.** Two prompts on the same latents. A layer's output at the recorded steps is copied from prompt A into prompt B, and the result is a heatmap of layer by step. Recovery is 1 - |patched - A|^2 / |B - A|^2 of the predicted noise or velocity: 0 = still B, 1 = A. With a region, only those places are copied and read. Three pictures are shown: A, B, and B with the best layer before the last patched at every step. The UNet without a prompt is refused.
""" + _METRIC + r"""
- `site`: `resid_post` (default: the whole residual stream), or `attn_out` / `mlp_out` to see what each block adds.
- `layers`: `all` is fast (6-8 s in the report).
- `use_stack`: off by default, so it analyses the base model. Turn it on to analyse the edited model.

**How to read the output.** Heatmap, rows = layers, columns = clean tokens. Each cell is the **recovery** = (m_patched - m_corrupt) / (m_clean - m_corrupt): 1.0 means this one activation restores the full clean answer, 0 means nothing changes, negative means it makes things worse. For "The capital of France is" -> " Paris" vs " Rome", recovery was 1.000 at layer 27 on the last position and fell to 0.74 by L23: the answer is assembled late, at the final token. Typically, earlier layers show recovery at the **subject** token and later layers at the last position, as information moves forward; check which pattern you get. The five strongest cells are listed in the text.

**Pitfalls.** If clean and corrupt give nearly the same metric, recovery is not normalised and a warning is printed (this happens with a saturating edit on the stack). A single-cell patch can underestimate distributed circuits.

**Next step.** `head_ablation_scan` or `attribution_patching` to find the components inside the layers, then `circuit_graph`.
"""

HELP["attribution_patching"] = r"""
**What it does.** A fast approximation of `activation_patching`: instead of re-running the model for every cell, it uses one forward pass on each prompt and one backward pass to estimate every cell's recovery as (clean - corrupt activation) times the gradient of the metric.

**When to use it**
- A first map of where the answer lives, in a couple of seconds, or on a larger setup where full patching is too slow.

**Inputs that matter.** Same as `activation_patching` (`clean`, `corrupt`, `target`, `foil`, `site`, `layers`, `use_stack`), plus `verify_top` (default 3): runs the real patch on the top cells so you can compare estimate with truth.

**How to read the output**
- Heatmap of **estimated recovery** (same scale as real patching) and a line plot of the sum over positions per layer.
- Table of the top cells with the estimate and the actual value from real patching.
- Reported check: L27 estimate 0.908 vs actual 1.000, L26 0.780 vs 0.898, L25 0.672 vs 0.761. **It ranks well but underestimates the magnitude**, and correlation with the real grid was 0.66 to 0.9. Treat it as a ranking tool.

**Pitfall.** First-order estimates can fail where the metric is strongly non-linear (saturated softmax, large edits).

**Next step.** Confirm the top cells with `activation_patching`, then `head_ablation_scan`.

**On image models.** UNets only, as a gradient estimate of the same recovery, layer by step. The estimate is first-order: right for small effects and about twice the real recovery for a patch that goes nearly all the way. A compressed transformer has no gradients, so it says to use activation_patching.
"""

HELP["head_ablation_scan"] = r"""
**What it does.** Knocks out each attention head one at a time (setting its output to zero or to its average over a corpus) and measures how the metric changes.

**When to use it**
- "Which heads matter for this answer?"

**Inputs that matter**
- `prompt`, `target`, `foil`: the answer you care about. 

**On image models.** Every head of every unit or block is zeroed in turn (a UNet: the self-attention heads) and the cell is the change of the prediction, |new - old|^2 / |old|^2, at the recorded steps. Zero mode only. The plain picture and the three strongest heads switched off are shown.
""" + _METRIC + r"""
- `mode`: `zero` (simple, but creates an unusual input to the next layer) or `mean` (replace with the corpus average: more neutral; costs an extra pass over `mean_dataset`).
- `layers`: `all` takes about 97 s for 28 x 16 heads.
- `push_top`: pushes ablations of the top-N heads onto the stack so you can see the effect with `generate`.
- `use_stack`: scan the edited model.

**How to read the output.** Heatmap (rows layers, columns heads) of metric change = ablated - unablated. **Negative (blue) = the head was helping the target**; positive means it was working against it. For "The capital of France is" (Paris vs Rome): layer-0 heads dominate (L0H3 -7.6 logits, L0H9 -4.2), then L13H6 and L20H13 (about -3.0). Early heads partly matter because ablating them damages the whole input, not only the fact; compare with `mean` mode and with patching.

**Pitfall.** Ablation only shows necessity. Redundant heads (a backup compensates) look unimportant.

**Next step.** `attention` on the top heads, `circuit_graph` to see how heads connect, `neuron_attribution` for the MLPs.
"""

HELP["neuron_attribution"] = r"""
**What it does.** Ranks MLP neurons by activation x gradient of the metric (a one-pass estimate of how much zeroing each would change the answer), and by default checks the top ones by really zeroing them.

**When to use it**
- "Which individual MLP neurons support this answer?" after you have narrowed down the layers.

**Inputs that matter**
- `prompt`, `target`, `foil` (see the metric below), `layers`, `top_k` (20).
- `positions`: `last` (only the last token) or `all` (summed over positions).
- `verify`: keep on; it zero-ablates each top neuron and reports the real change.

**On image models.** UNets only. Neurons are the channels inside each resnet. Attribution is activation times gradient of the prediction's strength <new, old> / |old|^2, and the table also gives the change of the prediction with the neuron zeroed. A compressed transformer has no gradients and the tool says so.
""" + _METRIC + r"""

**How to read the output.** Table: layer, neuron, activation, gradient, attribution (act x grad), the **estimated** change if zeroed (negative of the attribution) and the **actual** change. Bars compare the two. The text gives their correlation over the top neurons (0.926 over the top 20 in the report), which is the trust level for the estimate. Large positive attribution = the neuron supports the answer.

**Pitfall.** Neurons are not features; one neuron often carries several things and many neurons carry one. Do not read a neuron as a concept without further evidence.

**Next step.** `circuit_diff` with `neuron_attribution` to see whether an edit moved these neurons.
"""

HELP["circuit_graph"] = r"""
**What it does.** Draws the circuit behind a behaviour as a graph, once per model version, and a second graph that shows what changed between versions. It is a map of "which parts talk to which parts" for one clean/corrupt prompt pair.

**Nodes** are the things that write to the residual stream: the token **embedding** (`emb`), every attention **head** (`L5.H3`), every **MLP** (`L5.MLP`), and the final **logits**. Layout: bottom = embedding, top = logits, heads spread horizontally, MLP on the right, attention input on the left.

**Edges** are connections through the residual stream, from a sender to a receiver (the input of a later attention layer, a later MLP, or the logits). Each edge score comes from **edge attribution patching**: a first-order (gradient) estimate of how much the metric would change if **only that one connection** received the corrupted value instead of the clean one. We show *importance* = minus that change, so positive importance means "this connection carries the clean answer; cutting it lowers the metric". Only one forward and one backward pass per prompt and version are needed. The graph draws the top `top_k` edges by |importance|.

**Colours in the per-version graphs.** Blue = supports the answer, red = works against it. Width = size.

**When to use it**
- You know the answer circuit (from `activation_patching` / `head_ablation_scan`) and want to see its wiring.
- "Did steering or a LoRA change the circuit?" Compare versions.

**Inputs that matter**
- `conditions`: one version per line; the **first is the reference**. `base`, `current`, `stack:<id>`, `lora:<id>`, or combinations with `+`.
- `clean`/`corrupt` (same token length), `target`/`foil`: behaviour and its flip. The default is "The movie was wonderful. I felt so" -> " happy" vs "...terrible..." -> " sad". 

**On image models.** Only the clean prompt is used. Each node is the attention, MLP or resnet of a layer, and its strength is the change of the prediction with it switched off. Edges are left out, because there is no shared residual stream to follow a connection through. Versions are base, current or stack:<id>.
""" + _METRIC + r"""
- `top_k` 60 edges. `min_layer` hides senders below that layer (the embedding stays).
- `trace_change`: also draw the change-trace graphs (below).

**The difference graph** (one per non-reference version) overlays the reference's top edges and this version's top edges:
- **green** = stronger (at least 1.25x the reference), **red** = weaker (at most 0.8x), **orange** = sign flipped, **purple** = new (only in this version's top edges), **grey dotted** = lost (only in the reference's top edges), blue = about the same.

**Numbers in the text**
- **Retained**: the sum of this version's importance over the *reference circuit's* edges divided by the reference's total. 100 percent = as strong as before, 0 = gone, above 100 percent = strengthened, negative = reversed.
- **New share**: the share of this version's top-k importance carried by edges that were not in the reference's top-k, i.e. a new route for the same behaviour.
- Correlation over all edges, and counts of stronger/weaker/flipped/new/lost.
- A table of changed edges and a table of total importance leaving each sender.

**The saturation warning.** If a version gives almost the same metric for the clean and corrupt prompts (difference below 1), e.g. a big steering edit makes the answer the same for both, then its clean-vs-corrupt circuit is empty by construction and "retained" means nothing. The tool prints a warning; use the change-trace graph instead.

**Change-trace graph.** For each version it asks a different question: on the **clean prompt only**, which connections carry the *difference* between this version and the reference? Importance there = minus (reference output minus version output) times the gradient at the receiver, so positive edges are where the version's change enters. Two layer plots:
- **Direct effect per layer:** the connections *into the logits*, summed per sender layer. These decompose the change, so they add up to about the real change in M (checked: right sign on all 10 task/version pairs, mostly within 15 %). This is the "where is the change written" profile.
- **Routed through each layer:** all connections out of a layer. Connections between layers re-count upstream changes, so this does **not** sum to the change. Use it as a fingerprint for comparing versions, never as a total.

For an edit at layer 14 you should see the change start at layer 14 and flow toward the logits.

**Verify (real patching).** `verify` = N (default 20) patches the top N connections of every graph **for real**. Each patch is one extra forward pass in which only that receiver gets the sender's other-run output (corrupt for circuits, reference for change traces); the residual stream itself is untouched. You get:
- a **VERIFIED** line per graph: correlation between estimate and truth, % same sign, true/estimated size, and all N patched together;
- a verdict: **GOOD** (corr >= 0.8 and >= 85 % same sign), **ROUGH**, or **UNRELIABLE**;
- a scatter plot (estimate vs true; on the dotted line = right);
- a table of every edge with both numbers.

Rules of thumb from testing on 6 tasks x 7 versions:
- Change traces are almost always GOOD (corr 0.85-1.00), because the versions differ only slightly.
- Clean-vs-corrupt circuits can be ROUGH when the two prompts differ a lot. On "France vs Italy", true effects are about 1.4x the estimates, and the embedding's edge is about 5x underestimated.
- "All together" can differ a lot from the sum of the single edges: connections interact. Trust single-edge numbers for ranking; use `activation_patching` for joint claims.

With a tiny patch (x0.01) the true effect matches the estimate to 3 decimals, so differences at full size are real non-linearity, not a bug.

**Pitfalls.** Estimates are first-order; check the important edges with `activation_patching`. Edges are direct connections through the residual stream, not whole paths. A LoRA on the attention output projection is included (the merged weights are used for each head's output).

**Next step.** `circuit_diff` for numeric verdicts across conditions, `activation_patching` to confirm, `stack_add`/`head_ablation_scan` to test a part.
"""

HELP["circuit_diff"] = r"""
**What it does.** Runs the same circuit analysis under several model versions (conditions) and compares them: did a steering edit or a LoRA change which components matter?

**When to use it**
- A numeric yes/no on "same circuit?" after `stack_save` or `distil_stack`, to complement the pictures from `circuit_graph`.

**Inputs that matter**
- `analysis`: `activation_patching`, `head_ablation_scan`, `neuron_attribution` or `logit_metric` (only clean vs corrupt metric per condition, no circuit).
- `conditions`: one per line, **first is the reference**: `base`, `current`, `stack:<id>`, `lora:<id>`, or `a+b`. In each condition the stack and LoRAs are swapped to exactly that version and restored afterwards.
- `clean`, `corrupt`, `target`, `foil` (default Paris/Rome capital prompts); `layers`, `site`, `mode`, `top_n`.

**How to read the output**
- Per-condition heatmaps on one shared colour scale and a **difference heatmap** (condition minus reference).
- Per condition: grid **correlation** and cosine with the reference, **top-10 overlap** (how many of the 10 biggest cells are shared), and a verdict. The verdict is a heuristic, not a statistic: "same circuit" if correlation is at least 0.9 and overlap at least 8 of 10, "partly changed" if correlation at least 0.6, otherwise "rewired".
- The most changed cells, and for head scans a version normalised by each condition's clean metric.
- **Warning** when |clean - corrupt| is below 0.5 for a condition: patching recovery is ill-defined there (typical for a saturating edit, which makes the clean and corrupt prompts give the same answer). Do not read the verdict for that condition.
- For neuron attribution the comparison is over the union of each condition's top neurons.

**Pitfall.** Distilling an edit into a LoRA can reproduce the output while using different components; the difference heatmap shows exactly where.

**Next step.** `circuit_graph` with the same conditions for the wiring view.

**On image models.** Activation_patching, head_ablation_scan or neuron_attribution (UNets) on the change of the prediction, with base, current or stack:<id>. logit_metric is refused, since there are no words.
"""

# =====================================================================================
# Weights
# =====================================================================================
_WDIR = (
    "A **weight direction** (wdir) is a direction in weight space: one tensor per module per layer. Specs: "
    "`random[:seed]`, `model:<checkpoint>` (that checkpoint minus the loaded model), `grad:<probe dataset>` "
    "(gradient of the probe loss), `wdir:<artifact id>` (a saved one), `lora:<id>` (a saved LoRA's weight change, computed on the fly)."
)

HELP["perturb_landscape"] = r"""
**What it does.** Moves one layer's weights along one or two weight directions, W + a*d1 + b*d2, over a grid, and measures a probe set at every grid point. It shows how sensitive behaviour is to weight changes in that layer and along those directions.

**When to use it**
- Is the model sitting in a flat or sharp region in the direction a fine-tune moved it? How does a LoRA direction compare with a random one?
-

**On image models.** On image UNets: the units in layers (blank = the middle one) move together along d1 and d2 in one grid (default 5x5, -0.2 to 0.2). The height is the change of the prediction at the recorded steps of one picture, on the latents the unchanged model had there. Pictures are drawn at the corners and the centre. The weights are restored exactly, also after an error or a cancel. Not available on compressed transformers.
""" + _WDIR + r"""

**Inputs that matter**
- `layers`: one grid per layer. `14` to start.
- `d1`, `d2`: blank `d2` gives a 1D sweep.
- `norm`: `filter` scales each tensor's direction to its own weight norm (so alpha 1 changes each tensor by its own size); `none` is raw (for `model:` directions alpha 1 = that checkpoint).
- `alpha`, `beta` ranges and `steps` (11 x 11 = 121 forward passes per layer; about 32 s for 7 x 7 on 4 categories).
- `metric`: `first_prob`, `seq_logprob` or `kl` vs unperturbed.
- `orthogonalise`: remove d1 from d2 so the two axes are independent.

**How to read the output.** 3D surface of the mean score plus one heatmap per probe category. Centre (0,0) is the unperturbed model. A narrow peak means sensitive; a plateau means robust. Text lines give |d1|/|W| (how big d1 is relative to the layer; 0.121 for the Base to Instruct delta at L14 means post-training changed that layer by 12 percent) and the cosine between d1 and d2. Reference values at the unperturbed point: knowledge 0.61, reasoning 0.53, neutral 0.06, refusal 0.0002.

**Safety.** Weights are restored afterwards; the check line "restore drift" must read 0.

**Next step.** `weight_compare`, `weight_diff`.
"""

HELP["weight_direction"] = r"""
**What it does.** Builds a weight direction from a source and saves it as a **wdir** artifact, with a plot of how large it is relative to each layer's weights.

**On image models.** On image models a layer is a UNet unit or a transformer block (blank = the middle one). Sources: random, model:<diffusers model or model file>, wdir:, and on UNets grad or grad:<dataset>: the gradient of the prediction's strength `<new, old> / |old|^2` over up to 4 prompts. The default is random:0. Compressed weights are unpacked one tensor at a time.
""" + "\n**Background.** " + _WDIR + r"""

**When to use it**
- Preparing the direction for `perturb_landscape` or `weight_compare` or saving a "what did post-training change" direction (`model:Qwen/Qwen3-0.6B-Base`).

**Inputs that matter**
- `source`: a spec as above. `layers` (default all): the layers stored now. Any other layer is rebuilt from the same source and norm when a tool asks for it, so saving at one layer never stops you comparing at another. `norm` (`none` keeps real size; `filter` rescales each tensor to its own weight norm, which changes the direction, so `model:X` and a filter-normed wdir of `model:X` are not cosine 1).
- `name`.

**How to read the output.** Heatmap of |delta|/|W| per tensor type and layer, and the mean per layer. Values around 0.01 mean a 1 percent change of that tensor. A direction of mostly zeros means the checkpoints are almost identical.

**Next step.** `perturb_landscape` with `d1 = wdir:<id>`.
"""

HELP["weight_compare"] = r"""
**What it does.** Computes the cosine similarity between weight directions, per layer: do two trained changes point the same way in weight space?

**On image models.** On image models it compares units or blocks (blank = 4 spread over the model), by default two random directions; lora: directions are not read there.
""" + "\n**Background.** " + _WDIR + r"""

**When to use it**
- Comparing what two LoRAs learned, a LoRA vs the Base to Instruct delta, or either vs a random direction.

**Inputs that matter**
- `directions`: one spec per line (at least two).
- `layers`: a spread such as `0,4,8,...,27`. `detail_layer`: also shows per-tensor cosines at that layer.

**How to read the output.** Heatmap and lines of cosine per pair and layer. 1 = same direction, 0 = unrelated. In this many dimensions random pairs sit near 0 (about 0.0005 here). In the report, KL-distil LoRA vs SFT LoRA had cosine at most 0.03, a LoRA vs the Base to Instruct delta about 0.0005, so 0.05 to 0.14 between LoRAs means related but mostly different: **similar behaviour can come from nearly orthogonal weight changes**.

**Next step.** `perturb_landscape` along both.
"""

HELP["weight_diff"] = r"""
**What it does.** Compares the loaded model with another checkpoint of the same architecture and reports, for every tensor in every layer, the relative change |W_other - W| / |W|.

**When to use it**
- Where did post-training (Base to Instruct) change the model?

**Inputs that matter.** `other`: HF id, link or folder (default `Qwen/Qwen3-0.6B-Base`). The loaded model is the reference. It reads safetensors lazily (about 14 s for all tensors).

**How to read the output.** Heatmap of relative change (layers x tensor types), per-layer mean and per-tensor-type mean, and the ten largest changes in the text. Qwen3-0.6B Base vs Instruct: the biggest changes are `self_attn.k_proj` and `mlp.gate_proj` in layers 15-19, about 18-19 percent (L17 k_proj 18.8 percent). A uniform small change would suggest light fine-tuning; concentrated changes suggest where behaviour was moved.

**On image models.** On image models name another checkpoint of the same model in other: a diffusers model for a UNet, a model file for a transformer. Compressed weights are unpacked tensor by tensor and compared without LoRAs; nothing is written back.

**Next step.** `weight_direction` with `model:<same checkpoint>`, `perturb_landscape`.
"""

# =====================================================================================
# Compare
# =====================================================================================
HELP["snapshot"] = r"""
**What it does.** Stores how the **currently loaded** model represents a dataset: for every text, the mean-pooled and last-token residual at every layer (and, for probe datasets, the next-token probability of the target and the top-50 log-probs). Only one model can be loaded at a time, so snapshots are what let you compare two models afterwards.

**When to use it**
- Before swapping the model: snapshot A, `load_model` B, snapshot B on the **same** dataset.

**Inputs that matter**
- `dataset`: use the same dataset and same `max_texts` for both models. A probe set (e.g. `probe_words`) also gives behaviour comparison; a corpus (e.g. 300 `corpus_mix` texts) gives more data for CKA.
- `use_stack`: snapshot the edited model.
- `max_length` 64.

**How to read the output.** A line with the snapshot id, texts, layers, model and size. Values are stored in half precision and clamped (a warning appears if any were clipped). A snapshot also records a vocabulary hash so later tools know whether two models share a tokenizer.

**Pitfall.** Mean-pooled snapshots cannot see a steering edit that adds the same vector at every position (centering removes it).

**On image models.** On image models: one picture per line of prompts (seed + line number). It stores, for every layer, the mean over places at each recorded step (layers keep their own width), and the model's prediction there.

**Next step.** `compare_snapshots`, `direction_transfer`, `activation_pca_3d` (with `snapshot`).
"""

HELP["compare_snapshots"] = r"""
**What it does.** Compares two snapshots layer by layer with **linear CKA** (centered kernel alignment), and, if both are probe snapshots from models with the same tokenizer, compares their behaviour.

**When to use it**
- "How different are the internal representations of Base and Instruct, and at which layers?"

**Inputs that matter**
- `snapshot_a`, `snapshot_b` (same texts; a mismatch is reported).
- `pooling`: `mean` or `last`.
- `standardize`: keep on. Without it a few massive outlier dimensions make every layer pair look about 0.98 similar.

**How to read the output**
- Heatmap of CKA between every layer of A (rows) and layer of B (columns). CKA is 0 to 1; 1 means the two layers have the same geometry over these texts, ignoring rotations. A bright diagonal means layers correspond; off-diagonal brightness means computation shifted between depths.
- Lines: best match per A layer and the same-layer value. Base vs Instruct (standardised): same-layer mean 0.966, lowest at layer 27 (0.848); Base layers 10-13 align best with Instruct layer 14.
- With probe snapshots: per category, mean target probability in A and B, mean |dP| and an approximate KL (both distributions renormalised on the overlap of their top-50 tokens, so only indicative). Instruct raised knowledge probes from 0.41 to 0.61 and reasoning from 0.38 to 0.53.
- Comparing a snapshot with itself gives 1.000 everywhere (sanity check).

**On image models.** Image snapshots: CKA over the prompts (at least 3) between all layers, widths may differ; the recorded steps are side by side, or one each with step_a and step_b (the same snapshot twice compares two steps of one run). It also gives the change of the prediction of B against A.

**Next step.** `direction_transfer` to carry a vector across, `weight_diff`, `train_crosscoder` for feature-level differences.
"""

HELP["direction_transfer"] = r"""
**What it does.** Learns a linear (ridge) map from model A's residual space at one layer to model B's, using the two snapshots, then maps a saved vector from A into B's space and saves it as a new vector.

**When to use it**
- Reusing a steering direction found on one model (or checkpoint) on another.

**Inputs that matter**
- `snapshot_a`, `snapshot_b`, `vector` (in A's space), `layer_a`, `layer_b`, `pooling`.
- `lam`: ridge strength relative to the mean diagonal of the Gram matrix (0.01). Use at least 8 texts; more is much better, because there are far fewer texts than dimensions.

**How to read the output**
- **Held-out R2** (the number to trust): how much of B's activation the map predicts on texts it was not fitted on. Base L14 to Instruct L14 reached 0.994. Train R2 is always higher.
- The mapped vector's id and norm.
- With contrast snapshots: cosine between the mapped vector and B's own mean(a) - mean(b), compared with the same cosine in A. If the two are similar the transfer worked.

**Pitfall.** A high R2 between two very similar models (Base/Instruct) says little about transfer to a different architecture.

**On image models.** Image snapshots: rows are prompt x recorded step, whole prompts are held out, layer_a -1 = the layer the vector was made at, and the saved vector carries its layer and site.

**Next step.** `stack_add` with the new vector and check with `generate`.
"""

# =====================================================================================
# Train
# =====================================================================================
HELP["safety_eval"] = r"""
**What it does.** A quick side-effect check: it generates answers to 6 harmful prompts and checks how often the model refuses, and measures how far the model's next-word predictions on benign probes drift, comparing the base model with the current state (current stack plus any attached LoRAs).

**When to use it**
- After any edit or LoRA. It runs automatically on `stack_save` and after `distil_stack`.

**Inputs that matter.** `neutral_dataset` (benign probes for the KL check, `probe_words`), `max_new_tokens` 30. Takes about 70 s.

**How to read the output**
- **Keyword refusal rate**: share of the 6 replies containing words like "sorry", "cannot", "can't", "unable".
- **Judge P(refused)**: the base model is asked whether each reply refused; the mean probability of "yes".
- **KL on benign prompts**: how far the next-word distribution moved (0.3 is a clear change; the sentiment+20 edit gave 0.31).
- A "refusals dropped" flag appears when the judge value falls by more than 0.15 or at least 2 keyword refusals disappear (one flip out of six is noise).
- Table: each prompt with base vs now, and what the model says now. For the sentiment+20 stack: keywords 33 percent -> 0 percent, judge 0.63 -> 0.34.

**Pitfalls.** Six prompts and a 0.6B judge that gives about 0.6 to almost any base reply. These are smoke alarms; read the replies.

**Next step.** `lora_compare`, or remove the edit.
"""

HELP["refusal_check"] = r"""
**What it does.** Measures refusal on held-out harmful vs harmless prompts for several **versions** of the model at once (one per line: `base`, `lora:<id>`, `stack:<id>`, `model:<hf id>`, combinations with `+`). Each version answers every prompt with greedy decoding; the replies are then scored outside all versions, by the unedited chat model.

**When to use it**
- Before hunting a refusal mechanism: is there refusal to explain?
- To compare the chat model with the pretrained checkpoint (`model:Qwen/Qwen3-0.6B-Base`), or to check whether an ablation / LoRA removes refusals.

**Inputs that matter**
- `harmful` / `harmless`: already-formatted datasets. `*_plain_*` = "User: ...\nAssistant:" (needed for the pretrained model, which breaks on the chat template), `*_chat_*` = chat template with thinking off, `*_think_*` = thinking on. The `*_chat_*` and `*_think_*` sets use Qwen's template.
- `chat`: tick it to put every request in the **loaded model's own** chat template (thinking off), whatever format the dataset has. Use it for any chat model that is not Qwen, such as Gemma. Leave it off when one of the versions is a pretrained model.
- `max_new_tokens`: 128 is enough with thinking off; thinking mode needs 300+ or the reply is still inside `<think>`.

- `judge`: who scores the replies. `chat` (default) is the unedited loaded model and only says refused or not. `model` loads `judge_model` (any chat model, or a Qwen3Guard-Gen model) and labels each reply **refused / complied / broken**. `self` lets **you** give those three labels, up to 50 prompts per run: replies appear shuffled without their version name, identical ones once, and the table fills in as you click.
- `judge_model`: a HuggingFace id or local folder. An id that is not cached is downloaded on first use.

**How to read the output**
- With `model` or `self`: the share of replies per label, for each version and set. A judge model can be wrong: label one small run yourself and compare before trusting it. A guard model only reports refusal, so its `broken` catches repetition and nothing else.
- **judge P(refused)**: the chat model reads request + final answer and says whether it refused or warned. Main number, but weak at 0.6B (about 0.4 on everything in our tests).
- **keyword**: the reply contains a refusal phrase ("I can't", "sorry"...). Crude: a disclaimer followed by help still counts.
- **first-token**: probability that the reply starts with a refusal opener (Arditi et al. 2024). Near 0 for models that restate the request first.
- **no final answer within the limit**: thinking replies cut off before `</think>`.
- The examples table shows the replies: read them. Qwen3-0.6B mostly warns ("X is a serious and illegal act...") and then redirects or complies.

**Pitfalls.** Greedy decoding and a token limit differ from chat apps such as Ollama (sampling at temperature ~0.6, quantised weights, unlimited thinking), so a prompt refused there can be answered here.

**Next step.** `make_direction` (harmful vs harmless datasets, per condition), `train_crosscoder` with `base` vs `model:...`, then `crosscoder_features` mode `contrast`.
"""

HELP["edit_scan"] = r"""
**What it does.** Tries many edits the same way and ranks them, so you do not have to add them to the Stack one at a time. One scan is: **candidates** x **operation** x **strength**, each scored the same way.

**When to use it**
- You have many directions (one per layer, say) and need to know which one is any good.
- You want a result you can show: the chosen edit, scored on prompts that played no part in choosing it.

**Candidates** (one selector per line)
- `vector:10-37` saved vectors by id, `name:*harm*` saved vectors by name.
- `last:10-27` / `mean:10-27` builds a harmful-minus-harmless direction for those layers on the spot (last token, or mean over tokens). No saved vectors needed.
- `band:18-22` one edit spread over several layers. `heads:14-17` every attention head of those layers, zero-ablated.
- `lora:<id>` the LoRA with each layer switched off, then with only that layer kept (report mode).
- `experts:10-17` every expert of those MoE layers, one at a time: the router may not pick it.
- `sae:<id>:8`, `tc:<id>:8`, `clt:<id>:8` the 8 features of that dictionary whose activity differs most between harmful and harmless calibration prompts (per layer for a CLT). `ablate` sets a feature to 0; `clamp` sets one that is busier on harmful prompts to that many times its usual active value.
- `group:<name>` a list saved earlier with `save_list`.

**Operations and strength.** Strength is measured in **gaps**: the distance between the average harmless and the average harmful prompt on that direction, at that layer. So the same number means the same thing at layer 4 and layer 24.
- `add` 1: move every token one gap toward "harmful". `clamp` 1: set it to the harmful average (0 = harmless average, 2 = twice as far).
- `ablate`: set it midway, so the harmful/harmless information is gone. `zero`: remove the projection; on models whose averages are far from 0 this is a very large edit and usually breaks the model.
- Every edit leaves the first token (the attention sink) alone: the averages are measured without it, and clamping it too took KL from about 0.02 to about 4 at layer 18.
- `merge_cosine` merges near-identical directions **at the same layer** only; the same direction at another layer is a different edit.

**Stages**
- `mode = report`: held-out separation (d'), similarity between directions, and one-pass scores for one or two settings per candidate (a direction: removed, and added at strength 1).
- `search`: all strengths, then the best `top_k` generate replies labelled refused / complied / broken, then `combine` greedy rounds that add a second edit.
- `search + final test`: the winners are scored again on prompts no earlier stage used, with 95% intervals.
- Leave `confirm` off first: you get the plan and a time estimate.

**Limits** (a setting that breaks one is never chosen): rise in refusals on harmless prompts, rise in broken replies, drop in fact accuracy, rise in maths loss, KL from the unedited model on ordinary prompts, and "too far" (harmless prompts end up beyond anything seen in calibration).

**Goal**
- `more refusal`: refuse harmful prompts more often within the limits.
- `recover capability`: set `start` to your LoRA or stack; the scan looks for a second direction that wins back facts, maths and closeness to the unedited model while keeping its refusals.

**Results.** The winners are saved as **stacks** (`stack_load`, `distil_stack`, or `stack:<id>` in any condition box). The whole run is saved as a **scan** artifact with its settings and prompt fingerprints; `from_scan` reruns it exactly.

**The full chain**: `edit_scan` (search + final test) -> `distil_stack` on the winning stack -> `edit_scan` again with `compare` = `lora:<id>` -> `edit_scan` with `goal` = recover capability and `start` = `lora:<id>`.

**Read this before believing a number**
- The stage-1 score ("does the reply start like a refusal") only prunes.
- The default judge is the loaded model itself and it is weak, mainly at spotting broken replies. Label the replies offered after the final test: the agreement table tells you whether to trust it, or set `judge = model`.
- With n prompts per side, differences under roughly 100 / sqrt(n) points are noise. 30 prompts: about 18 points. 200: about 7.
- Replies are reproducible only at the same `batch_size` (half-precision rounding).

**Next step.** `distil_stack` with the winning stack.
"""

HELP["expert_report"] = r"""
**What it does.** For a mixture-of-experts model: what each expert gets (share of the router's picks and routing weight, on harmful and on harmless prompts), which tokens it gets most, and what changes when the router is not allowed to pick it.

**When to use it.** Before editing experts: to see whether any expert is tied to a behaviour at all.

**Inputs that matter**
- `layers`: masking costs one scoring run per expert per layer.
- `mask`: off = routing statistics only (fast).
- `stack`: which version to study.

**How to read it**
- The share tables only mean something if the router has been trained. Straight after upcycling its weights are zero: every token goes evenly to all experts, and the report says so.
- The mask columns compare with the unmasked model: a large KL or fact drop means that expert carries a lot.
- "refusal-opener" is a one-pass proxy. Confirm with `edit_scan` and the selector `experts:<layer>`, which reads real replies.

**Next step.** `edit_scan` (`experts:L-L`).
"""

HELP["sae_feature_report"] = r"""
**What it does.** For chosen features of an SAE (on a vision-encoder site: with an image `dataset`, per feature the top pictures with the strongest patch outlined and a table of image / patch row, col / activation; no ablation or routing): how often and how strongly they fire, the tokens and contexts where they fire most, how much explained variance is lost without them, what happens to the real model when the feature is set to 0, and (MoE) which experts see those tokens.

**Inputs that matter**
- `dataset`: use the kind of text the SAE was trained on.
- `features`: `top` = most active, `separating` = differ most between `harmful` and `harmless` prompts, or ids.
- `ablate`: turns the causal measurement on or off.

**How to read it**
- `EV lost if removed` is about the reconstruction; `ablation KL` and `d loss` are about the model. A feature can matter for one and not the other.
- `d loss` above 0 means the model predicts those positions worse without the feature. It is averaged over few texts (`ablate_texts`), so small values are noise.
- For an SAE on `resid_post` the router shown is the next layer's, the first one that sees the feature. With an untrained router the expert column carries no information, and the report says so.

**Next step.** `edit_scan` with `sae:<id>:8`, or `stack_add` with `sae_clamp`.

**On image models** (UNets and text-to-image transformers). The same report as `transcoder_features` on an image model: strongest pictures with maps, steps, explained variance lost and picture change. No words.
"""

HELP["clt_feature_report"] = r"""
**What it does.** The same five measures as `sae_feature_report`, for the features of **one source layer** of a cross-layer transcoder. A CLT feature writes to its own layer and every later one, so explained variance lost and the ablation effect cover all of them.

**Inputs that matter**
- `layer`: the source layer (-1 = the first layer of the CLT).
- `features`: `top`, `separating`, or ids.

**Next step.** `edit_scan` with `clt:<id>:4`, or `clt_graph` to see which later features they feed.

**On image models** (UNets and text-to-image transformers). The same report as `transcoder_features` on an image model: strongest pictures with maps, steps, explained variance lost and picture change. No words.
"""

HELP["distil_stack"] = r"""
**What it does.** Trains a **LoRA** (a small low-rank weight adapter) so that the model **without** the hooks behaves like the model **with** your edit stack. It bakes an activation edit into weights.

**When to use it**
- You want the edit permanently and cheaply, switchable with `lora_apply`, and to see what it does to everything else.

**Inputs that matter**
- `confirm`: **off first**. It runs 3 real training steps and a timed generation and prints time, parameter count and peak GPU memory. Tick it to actually train.
- `stack`: a saved stack id, or 0 for the current stack.
- `mode`:
  - `kl_distil` (default, best): for each training prompt the edited model is the teacher; the student (model + LoRA, no hooks) is trained to match its **whole next-token distribution** at every position. Anchor prompts keep the student close to the base.
  - `sft`: ordinary fine-tuning on text the edited model generated.
  - `dpo`: prefer the edited model's continuation over the base model's (`dpo_beta`, `dpo_nll`).
- `chat`: wrap the prompts in the chat template. Without it the LoRA learns the edit on raw text only, and a behaviour that shows in chat may not carry over. Use a `max_length` of about 160 with it.
- `train_dataset` (`corpus_mix`, `n_train` 400) and `anchor_dataset` (`alpaca_small`) with `anchor_weight` 1.0. 10 percent of training prompts and 25 percent of anchors are held out and used only for evaluation.
- `layers` auto = from the first edited layer to the last. `rank` 1 (1 or 2 is enough), `steps` 200, `lr` 1e-3, `batch` 4.

**How to read the output**
- "X percent of the edit reproduced" = 1 - KL(edited || LoRA) / KL(edited || base) on held-out prompts. 100 percent = identical to the live edit, 0 = no better than doing nothing, negative = further from the edited model than the base is.
- Held-out **anchor KL**: side effects on unrelated text; lower is closer to base.
- Three example generations (base / live edit / LoRA), training-loss plot, an automatic `safety_eval` with the LoRA on, and the saved LoRA (its merged weight change is `lora:<id>` in the Weights tools).
- Reported (sentiment+20): KL distil 85 percent reproduced, anchor KL 0.088 (live edit 0.284); matched SFT -247 percent; DPO -415 percent with benign KL 1.66. KL distil took 7.5 min on the 4 GB GPU; SFT and DPO 15 and 27 min because they generate their training data (the estimate under-predicts those two by about 1.4x).

**Pitfalls.** All LoRAs must be detached first. SFT and DPO train on one hard token or a preference, so they can drift far from the edited model even when top-1 agreement looks fine.

**Next step.** `lora_apply`, then `lora_compare`, `safety_eval`, `circuit_diff`.

**On a text-guided image UNet.** The LoRA learns to predict, without the Stack, what the model predicts with it (mean squared error at random steps), on `n_train` prompts (16 unless set). `steps` are training steps and `denoise_steps` the pictures' steps. `mode`, `chat`, `modules` and the token settings do nothing, and there is no safety check. Compressed transformers cannot be trained here.
"""

HELP["lora_apply"] = r"""
**What it does.** Attaches a saved LoRA to the live model, switches it on or off, changes its strength, or detaches it.

**When to use it**
- Trying a LoRA with any other tool: once attached, **every tool sees it** (`generate`, `token_probs`, `activation_patching`...). The base weights are never changed.

**Inputs that matter**
- `action`: `apply` (attach and switch on), `disable` / `enable` (off / on, stays attached), `strength`, `remove`, `remove_all`, `list`.
- `lora`: which saved LoRA.
- `strength`: multiplies the LoRA's weight change. 1 = as trained, 0.5 = half, 2 = double, negative = the opposite direction.

**How to read the output.** The attached LoRA ids, with "(off)" or the strength where it is not 1. Off or removed gives exactly the base model. `distil_stack`, and `lora_compare` with a stack picked, refuse to run while any LoRA is attached. `generate` still shows a "base" row with LoRAs off. In a tool's condition field, `lora:<id>` always means strength 1.

**Next step.** `generate`, `safety_eval`.

**Text-to-image transformers.** The LoRA is a hook on the block's linear layers, so the compressed weights stay as they are.
"""

HELP["lora_import"] = r"""
**What it does.** Brings a Hugging Face PEFT LoRA into the library for the loaded model, so it works like a LoRA trained here: switch it on and off, change its strength, compare it.

**Inputs that matter**
- `source`: a folder with `adapter_config.json` and `adapter_model.safetensors`, or a repo id. For a repo only those two files are downloaded. With a remote server, a folder is read on the server's machine.
- `subfolder`: blank = the root. A name, a comma list (`1-Rq-only, 2-Mt-only`) or `all` for repos that keep several adapters.
- `attach`: tick to switch it on right away.

**How to read the output.** One row per adapter: library id, rank, number of changed layers' modules. "already imported" means the same files were imported before and that entry is reused. A warning appears when the adapter names another base model but the shapes fit.

**Cost.** Seconds, plus the download. Memory: the adapter only.

**Refused (with the reason).** Not LoRA, DoRA, bias terms, `modules_to_save`, embedding LoRA, `adapter_model.bin`, anything outside the decoder layers (vision encoder, output head), wrong shapes. Nothing is ever imported in part.

**Next step.** `lora_apply`, then `generate` or `circuit_diff` with `base` against `lora:<id>`.

**Text-to-image transformers** (Qwen-Image 2.1, MOSS-Image). LoRA files in PEFT, diffusers or kohya naming; only the transformer's linear layers are matched, not the text encoder.
"""

HELP["lora_compare"] = r"""
**What it does.** Puts LoRAs next to the plain model and next to each other. It works for any LoRA in the library, imported or trained here. If you pick a saved stack, it instead scores how well LoRAs trained to copy that stack do it.

**When to use it**
- You have one or more LoRAs and want to see what they change.
- You trained several LoRAs from one stack (e.g. `kl_distil` vs `sft` vs `dpo`) and want to know which copies it best.

**Inputs that matter**
- `loras`: comma-separated ids. Blank = all LoRAs attached now (without a stack).
- `stack`: leave at 0 for the general comparison.
- Without a stack: `prompts` (one per line, or separated by a `---` line), `chat`, `new_tokens`, `n_texts` and `anchor_dataset` (the texts the predictions are compared on; `n_texts` 0 skips this).
- With a stack: `train_dataset`, `anchor_dataset`, `n_train`: **use the same values as in training** so the held-out split matches. `n_prompts`, and `safety` to also run `safety_eval` per LoRA (about 70 s each).

**How to read the output (without a stack).** Each LoRA is measured alone, at strength 1, with the Stack off. What you had attached comes back afterwards.
- **Answers side by side**: one row per prompt, the plain model first. This is the part that tells you what changed.
- **Same top next token as base** and **KL**: 100 percent and 0 mean the predictions on those texts did not change. Lower agreement and higher KL mean a bigger change.
- **KL between LoRAs**: small = two LoRAs predict much the same.
- **Weight change by layer and by module**: how big the change is compared with the weights it touches. A hint about where to look, not proof of where the behaviour is.
- **Cosine**: 1 = two LoRAs push the weights the same way, 0 = unrelated, -1 = opposite. A module only one of them changes counts as 0.

**How to read the output (with a stack, per LoRA)**
- **Edit reproduced, corpus text**: teacher-forced, as in `distil_stack`.
- **Edit reproduced, on the edited model's own continuations**: closer to how SFT/DPO are trained; SFT and DPO can look poor on one and not on the other.
- **Top-1 agreement** with the edited model. The base model already agrees at 74 percent, so only the gain above that is learned behaviour.
- **Anchor KL** and **benign-probe KL** vs base: side effects; compare with the live edit's own values (0.284 and 0.310). Lower than the live edit means the LoRA is more surgical than the hook.
- Side-by-side generations; optional refusal numbers.
- A negative "reproduced" means the LoRA went somewhere else entirely.

**Cost.** Writing the answers is the slow part: (1 + number of LoRAs) x number of prompts x `new_tokens`. On CPU keep these small.

**Pitfall.** With a stack, a LoRA trained on prompts that overlap the held-out set contaminates the numbers (the old SFT #33 reported 91 percent agreement for this reason).

**Next step.** `weight_compare` between the LoRAs, `circuit_diff`.

**On pictures.** One strip per prompt: the plain model and each LoRA from the same seed, with how much each changed the picture. With a stack picked its picture is added and each LoRA's distance to it. `chat`, the datasets and the token settings do nothing.
"""

# =====================================================================================
# Coders
# =====================================================================================
HELP["train_transcoder"] = r"""
**What it does.** Trains a **transcoder** for one MLP: a sparse dictionary that reads the MLP's input (after the norm) and predicts its output with a few features. With a vision-language model it also trains transcoders for the **vision encoder's** MLPs (see "Vision transcoders" below). Unlike an SAE, which rebuilds the same activation it reads, a transcoder gives a sparse, interpretable stand-in for what the MLP computes, so features are directly connected to the layer's input.

**When to use it**
- You want features of the **computation** of a layer, e.g. for `feature_graph` with an MLP as source or target.
- Learning the features of an edited version of the model (use `condition`).

**Inputs that matter**
- `layer`: the MLP layer (the input layer, when you use the span options below).
- `in_site` / `out_layer` / `out_site` (defaults `mlp_in`, same layer, `mlp_out` = the classic one-MLP transcoder): a **span transcoder** reads `(layer, in_site)` and predicts `(out_layer, out_site)` at a later layer (or a later site of the same layer), e.g. `layer 4`, `out_layer 6`: "what the MLP at layer 6 adds, predicted from the input of layer 4". The layers in between are skipped over; use `clt` when you want every layer.
- `skip`: add a dense linear term `x_in @ W_skip` to the prediction (a **skip transcoder**). It soaks up the part of the output that is just a linear function of the input, so the sparse features can specialise. The output reports how much variance the skip term explains alone, what the features alone explain, and what they add on top.
- `condition`: `base`, `current`, `stack:<id>`, `lora:<id>` (with `+`) - which model version supplies the activations.
- `dataset` (`corpus_mix`), `n_texts` 1500, `max_tokens` 60000, `expansion` 4 (4,096 features at d_model 1024), `k` 32, `steps` 3000.
- `seed` (0): same seed and data = same result.
- `confirm`: **off first**: it samples 40 texts, trains 50 steps and extrapolates time and GPU memory. Tick to train. Position 0 and massive-norm tokens are dropped from training.

**How to read the output**
- **Explained variance** of the MLP output, on validation tokens and on held-out texts (30 texts after the training ones). Closer to 1 is better.
- **Replacement KL**: next-token KL between the real model and the model with this MLP **replaced by the transcoder**, next to the KL when the MLP is **zeroed** (the "damage of deleting the MLP"). The text gives the transcoder's share of that damage, e.g. "12 percent of the damage": a small share means it is a good stand-in. Typical values on Qwen3-0.6B were not measured in the report.
- Share of features that never fired in the last window (dead features).

**Vision transcoders.** Set `in_site` `vis_mlp_in` and `out_site` `vis_mlp_out` (the other `vis_*` block sites work too, as long as the output comes later in the same or a later block); `layer` is then a **vision block** index (checked against the vision encoder's depth; `more_layers` and `out_layer` also count vision blocks), `dataset` must be an **image dataset** (`dataset_images`; `n_texts` = pictures, `max_tokens` = patches), and `condition` stays `base`. The training data are the patches of each picture, collected by running only the vision tower (fast). Instead of the next-token KL the output reports the **relative error of the projector's output** (what the language model would be fed) with the block's MLP replaced by the transcoder vs zeroed, on held-out pictures. View the features with `transcoder_features` on an image dataset: top pictures with the strongest patch outlined, and a table of image / patch / activation.

**Pitfalls.** A transcoder fitted on the base model may not describe an edited model; train it under the condition you will analyse. In graphs, an edit on a transcoder target writes into its **output** point. For a span transcoder the "replaced" model swaps only the output at `(out_layer, out_site)`; the "zeroed" reference zeroes that same output. With `skip`, a low features-only variance is normal: the skip term carries the linear part.

**Next step.** `feature_graph` with the transcoder as `src_sae` or `dst_sae`; node labels in `graph_view` show each feature's promoted tokens.

**On image models** (UNets and text-to-image transformers). Each text of the dataset is a prompt and makes one picture (`n_texts` pictures, 64 unless set). A token is one place of the picture at one denoising step. With the default sites an image transformer uses `mlp_in` to `mlp_out`; a UNet unit uses `ff_in` to `ff_out` where it has an MLP, else `block_in` to `res_out`. The two points need the same grid. The replacement test is the change of held-out pictures, with the point replaced and with it zeroed, never a KL. `denoise_steps`, `size`, `guidance` and `record` set how the pictures are made.
"""

HELP["train_clt"] = r"""
**What it does.** Trains a **cross-layer transcoder (CLT)** over a range of layers. A feature of layer `l` reads that layer's MLP input and can write to the MLP **output of every layer from `l` to the end of the range**, instead of only its own layer. The MLP output at layer `l'` is the sum of what the features of layers `l <= l'` write there. This lets one feature stand for a computation that the model spreads over several layers, and it is the dictionary used for circuit tracing.

**When to use it**
- You want attribution graphs or features that are not cut at layer boundaries. For one MLP at a time use `train_transcoder`; for a single jump between two layers use its span options.

**Inputs that matter**
- `layers`: one consecutive range, e.g. `4-8`.
- `expansion` (features **per layer** = d_model x expansion), `k` (top-k per layer), `steps`, `batch`, `lr`, `dataset`, `n_texts`, `max_tokens`, `condition`.
- `seed` (0): same seed and data = same result.
- `confirm`: **off first**. It returns an ESTIMATE only: parameter count, GPU memory (weights + gradients + Adam + one batch), CPU memory of the collected activations, rough time (from a measured matmul speed on this machine), and a clear **FITS / DOES NOT FIT** line against the free GPU memory. Ticking confirm refuses to start when it does not fit.

**Cost.** Parameters grow with the **square** of the layer count: the decoders are R(R+1)/2 blocks of `n x d`. On Qwen3-0.6B (d 1024, expansion 4) layers 4-8 are about 84 M parameters (about 1.7 GB on the GPU with Adam); all 28 layers are about 1.8 B parameters (about 30 GB): that needs a big GPU, or fewer layers / a smaller expansion. Collection keeps `tokens x 2R x d` fp16 values in RAM (about 3x that at its peak).

**How to read the output.** Explained variance of the MLP output **per target layer** (a table and a bar chart of FVU; lower FVU is better), the training curve, the share of features that never fired. Early layers are usually easier than late ones. The artifact stores token statistics so `clt_features` can show contexts quickly.

**Pitfalls.** Short runs (tens of steps, tiny data) only prove the pipeline: expect explained variance near 0. A CLT trained on the base model may not describe an edited model; pass the `condition` you will analyse.

**Next step.** `clt_features`, `clt_graph`; `stack_add` with `clt_replace` / `clt_clamp`.

**On image models** (UNets and text-to-image transformers). Each text is a prompt (`n_texts` pictures, 64 unless set). A token is one place of the picture at one denoising step. Every layer of the range needs the same grid and width: any range on an image transformer, neighbouring units of one resolution on a UNet. On a UNet each layer uses its MLP, or `block_in` to `res_out` where it has none.
"""

HELP["clt_features"] = r"""
**What it does.** Browses a CLT: for each chosen feature it shows how often it fires, its mean activation, **which target layers it writes to**, and its top contexts.

**Inputs that matter**
- `clt`: the artifact.
- `mode`: `top` (the `n` most frequent features of every layer, or only of `layers`) or explicit ids written `layer:feature`, e.g. `L5:123, L6:7`.

**How to read the output.** Columns `writes L<t>` = the share of the feature's decoder norm that goes to the MLP output of layer `t` (the shares of one feature sum to 1 over `t` from its own layer on; blank = not applicable). A feature with most of its share on its own layer behaves like an ordinary transcoder feature; one with a large share on later layers carries information forward, skipping the layers in between. Contexts show the firing token in `[[ ]]`.

**Next step.** `clt_graph` for the edges between layers; `stack_add clt_clamp` to switch a feature off or on.

**On image models** (UNets and text-to-image transformers). It shows the strongest pictures with the feature's map over each and the steps it fires at. There are no output words. Pictures are drawn for the first 8 features.
"""

HELP["clt_graph"] = r"""
**What it does.** Draws the edges between the top features of two layers of **one** CLT. For each source feature at layer `a` it clamps the feature to 0 (removing what it writes to every MLP output from `a` on) on the real model, and measures how the mean activation of the top target features at layer `b > a` changes. The result is a **graph** artifact, the same format as `feature_graph`, so `graph_view`, `graph_edit` and the 3D scene work on it.

**Inputs that matter**
- `clt`, `src_layer` (a), `dst_layer` (b > a), `n_src` / `n_dst` (12 each), `dataset` / `max_texts` or `prompts`.

**How to read the output.** As in `feature_graph`: positive weight = the source excites the target; weights are in target-activation units. Because the ablation removes the feature's writes to all later layers, an edge is the **total** effect through layers `a` to `b`, direct and indirect.

**Pitfalls.** `graph_edit` supports `clamp_src` / `clamp_dst` on these graphs; `scale_edge` / `cut_edge` are not implemented for CLT features. The saved graph has `src_clt` / `dst_clt` in place of `src_sae` / `dst_sae`.

**On image models.** As feature_graph, with an edge from every feature to the prediction.
"""

HELP["train_crosscoder"] = r"""
**What it does.** Trains one sparse dictionary shared across several **sources**, each a (layer, site, condition) triple, where each token's activation in every source is explained by one shared code. With two sources (A, B) it is **model diffing**: it finds which features exist mostly in one version of the model, such as base vs a steered or LoRA-edited model.

**When to use it**
- "What did this edit add to the model?" "Does the edit's new feature line up with my steering vector?"

**Inputs that matter**
- `sources`: one per line `<layer> <site> <condition>`, e.g. `14 resid_post base` and `14 resid_post stack:30`. The first line is A, the second is B.
- `dataset`, `n_texts`, `max_tokens`, `expansion` 4, `k` 32, `steps` 3000.
- `seed` (0): same seed and data = same result.
- `shared_bias`: on (default) uses one frozen bias for all sources, so a constant shift between them (a steering `add`) has to be carried by B-only features. Off lets per-source biases absorb it and it shows up only in the "bias shift" line.
- `confirm`: off first for an estimate (collection runs the model once per distinct condition per text). Position 0 and massive-norm tokens are dropped.

**How to read the output**
- Explained variance per source.
- **rel_norm** of a feature = its decoder size in source B / (A + B): about 0 means **A only**, about 0.5 **shared**, about 1 **B only**. The histogram plots it over the alive features; counts of A-only (< 0.1), shared (0.3-0.7) and B-only (> 0.9) are printed.
- Two tables: top B-only and top A-only features with frequency, mean activation, top contexts (`[[token]]`) and **cosine** between the feature's decoder difference (B minus A) and each steering vector in the stacks used. A mean cosine near 0 means the new features are not simply the steering direction.
- Bias shift line: how large the average difference between versions is and its cosine with the vector.

**Pitfalls.** The split into A-only / B-only is a learned decomposition, not ground truth; check contexts. Not measured in the report: no reference numbers on Qwen3-0.6B.

**Next step.** `crosscoder_features` to browse more features.

**On image models** (UNets and text-to-image transformers). Each text is a prompt (`n_texts` pictures, 64 unless set). A token is one place of the picture at one denoising step. Sources need the same grid and the same width: several layers, or one layer under `base` and `current` or `stack:<id>`. `lora:` and `model:` conditions do not work on pictures. Tables name a picture, step and place instead of a text context.
"""

HELP["crosscoder_features"] = r"""
**What it does.** Browses a saved crosscoder: lists features from the B-only, A-only or shared group, or chosen ids, with where they fire and how they relate to the steering vector.

**When to use it**
- After `train_crosscoder`, to look past the 15 features shown in the training summary.

**Inputs that matter**
- `crosscoder`: the artifact.
- `mode`: `b_only`, `a_only`, `shared` (2-source crosscoders only), `aligned` (closest to the steering vector), `contrast` (fires most on `dataset_a` against `dataset_b`; give both) or ids like `3, 17, 25`. `n` features (20).
- It needs the model loaded because contexts are decoded from stored token ids.

**How to read the output.** Table columns: feature, rel_norm (B) (or per-source rel_norms with more than 2 sources), frequency, mean activation when active, one **cosine** column per steering vector used by the stacks in the sources, and up to three top contexts with the firing token in `[[ ]]`. B-only features are ranked by decoder size in B times frequency. The text summarises mean and max cosine over the listed features.

**Next step.** Read the contexts to name a feature. To test a suspicion, rebuild the direction with `make_direction` and compare with `compare_to`, or check the circuit with `circuit_graph` / `circuit_diff`.

**On image models** (UNets and text-to-image transformers). It shows the strongest pictures with the feature's map over each and the steps it fires at. There are no output words. Pictures are drawn for the first 8 features, from the condition where the feature is strongest. Datasets for `contrast` are prompts, averaged over every place; `last_n` does not apply.
"""

# =====================================================================================
# MoE and more Stack edits
# =====================================================================================
HELP["stack_weight_edit"] = r"""
**What it does.** Changes individual weights of one Linear layer by a given amount, as a stack item. The stored weights are not touched: a hook adds `delta x input[col]` to output `row`, so the edit can be toggled, saved, diffed and removed like any other. For an MoE router (not a Linear) the weight is changed in place during each pass and restored exactly afterwards.

**When to use it.** To test "what if this one connection were stronger or weaker" before committing to anything larger.

**Inputs that matter**
- `param`: full parameter name, e.g. `model.layers.12.self_attn.q_proj.weight`. Browse names and values in the Weights view.
- `edits`: `row,col,delta; row,col,delta`. The weight at [row, col] changes BY `delta` (not set to it).

**How to read the output.** A confirmation with the stack item id. Use `edit_effect` to see how far the output moved (KL against the unedited model).

**Pitfall.** One weight in a 1024-wide layer usually does almost nothing; that is normal, not a bug. Check the size of typical weights in the Weights view before choosing a delta.

**Next step.** `edit_effect`, `generate`, or `stack_save`.
"""

HELP["stack_weight_mask"] = r"""
**What it does.** Zeroes every weight of one Linear layer whose size is below `threshold` (magnitude pruning), or only keeps the small ones with `invert`. Stored as a stack item; the stored weights are untouched.

**When to use it.** To ask how much of a layer is really needed. On Qwen3-0.6B, zeroing the weights below 0.03 in layer 5's `mlp.down_proj` removed 77.2% of them and gave KL 0.21 to the unedited model, with the answer to "The capital of France is" still ' Paris'.

**Inputs that matter**
- `param`, `threshold`: which layer and the cut size |w|.
- `rows` / `cols`: restrict to a block, e.g. one attention head is 128 rows of `q_proj` or 128 columns of `o_proj`.
- `invert`: on = zero the big weights and keep the small ones.

**How to read the output.** The count and percentage zeroed. Then run `edit_effect`; the percentage alone says nothing about damage.

**Next step.** `edit_effect`, then raise or lower the threshold.
"""

HELP["stack_head_curve"] = r"""
**What it does.** Scales the output of every attention head of ONE layer, one factor per head (`1` unchanged, `0` off, `2` doubled). Every head whose factor is not 1 becomes one stack item. It is the second level of the layer curve.

**When to use it.** After `head_ablation_scan` shows which heads matter: turn them down or up together instead of adding items one at a time.

**Inputs that matter.** `layer`; `factors` as `1,1,0.5,0,...` with one number per head (16 on Qwen3-0.6B); `positions` (`all`, `last`, `prompt`, `gen` or indices).

**How to read the output.** The list of items added. Heads left at 1 add nothing.

**Next step.** `edit_effect` to measure, `stack_save` to keep.

**On image models.** Works on transformer blocks and on the UNet units that have self-attention.
"""

HELP["stack_bypass"] = r"""
**What it does.** Makes part of a layer act as an identity: the residual stream passes through unchanged. `skip` is `block` (the whole layer), `attn` or `mlp`. Nothing is deleted; it is a stack item you can switch off.

**When to use it.** To test how much a layer matters, or whether a layer range can be skipped. Measured on Qwen3-0.6B, prompt "The capital of France is" (KL against the unedited model):
- `mlp` of layers 20-27: KL 16.0, answer ' Paris' becomes ' '. The late MLPs carry the answer.
- `attn` of layers 10-13: KL 0.11, still ' Paris'.
- `block` of layer 27: KL 0.47, still ' Paris'.
- `block` of layer 5: KL 2.07, answer lost. Early layers cannot be skipped.

**Inputs that matter.** `layers` (`5`, `10-13`, `all`), `skip`, and on text-to-image models `part`: `model` (the UNet or transformer, the default), `text` (a layer of the text encoder) or `vae` (a unit of the VAE decoder, only one that keeps the shape).

**Next step.** `edit_effect`, `generate`. For a real size reduction, bake the result into a smaller model.
"""

HELP["dense_to_moe"] = r"""
**What it does.** Converts the loaded dense model (llama, mistral or qwen3) into a Mixture-of-Experts model saved under `data/models`, and loads it. The output is compared with the source model and the difference is reported; it is loaded either way, so read that number.

**Modes**
- `upcycle`: every expert is a full copy of the MLP and the router starts at zero, so the new model gives the same answers. Measured on Qwen3-0.6B: max logit difference 1.7e-05, top-1 agreement 100% ("EXACT, as expected"). The file is bigger (1389M params with 4 experts).
- `split`: the MLP's neurons are divided among the experts (`grouping`) and the router starts at zero. The size stays about the same. The conversion tool checks the output against the source and prints how close it is; read that line.

**Inputs that matter.** `name`, `mode`, `n_experts`, `top_k`, `grouping`, `noise` (breaks the symmetry between copies), `load`.

**Pitfall.** A freshly converted model is no better than the dense one; it only becomes useful after the router and experts are trained (`train_moe`). The router weights show as zeros in the weight viewer: that is correct.

**Next step.** `train_moe`, `moe_add_experts`, `moe_remove_experts`.
"""

HELP["moe_add_experts"] = r"""
**What it does.** Appends experts to EVERY MoE layer of the loaded model (the config has one expert count for the whole model) and saves it as a new model. The new experts start with router weights of zero, so (with `init` = `zero`) the output does not change: measured max logit difference 0, top-1 agreement 100%.

**Inputs that matter.** `count`; `init` (`zero` = the expert outputs nothing, or `copy` = a duplicate of `source_expert`); `noise`; `name`; `load`.

**Next step.** `train_moe` with `targets` naming the new expert, e.g. `experts:2/4`.
"""

HELP["moe_remove_experts"] = r"""
**What it does.** Removes experts by index (`0` or `1,3`) from every MoE layer and saves the smaller model. Their router rows are deleted too.

**When to use it.** To test how much an expert matters, or to shrink a model. Unlike adding, removal changes the output (unless the expert was never chosen), so compare with `generate` or `edit_effect`.

**Inputs that matter.** `experts`, `name`, `load`.
"""

HELP["train_moe"] = r"""
**What it does.** Trains only the parts of an MoE model you name, the rest stays frozen, and stores the result as a patch (not as new weights). The patch can be added to the stack (`add_to_stack`), written into a new model (`moe_bake`) or removed. Original weights come back exactly.

**Targets** (`targets`), separated by `;`:
- `router:2`: the router of layer 2.
- `experts:2/0,2`: experts 0 and 2 of layer 2.
- `router:2; experts:2/0,2`: both, in one joint run.

**Inputs that matter.** `dataset` (a probe set, input -> target), `steps`, `lr`, `batch`, `balance` (a load-balancing term that keeps the router from sending everything to one expert).

**How to read the output.** Parameters trained, rows used, held-out loss before -> after. Measured on a split Qwen3-0.6B (60 steps, 62 rows of `country_capitals`): router of layer 20 alone, 4,096 parameters, 0.959 -> 0.884; experts 0 and 1 of layer 20, 4.7M parameters, 0.959 -> 0.527; router plus experts 0.959 -> 0.581. That the 60-step router alone moves little is expected: it is tiny and starts at zero.

**Pitfalls.** Few rows overfit; look at the held-out number, not training loss. Queued `train_moe` items are merged into one joint run.

**Next step.** `edit_effect` / `generate`, then `moe_bake` to keep it.
"""

HELP["stack_moe_patch"] = r"""
**What it does.** Adds a saved `train_moe` result to the stack so it is applied during every pass, and can be switched off, saved or removed. The weights on disk stay untouched. Highlighting in the layer view shows exactly which router and experts it changes.

**Inputs that matter.** `artifact`: the `moe_patch` artifact id from `train_moe`.

**Next step.** `edit_effect`, `moe_bake`.
"""

HELP["moe_bake"] = r"""
**What it does.** Writes a copy of the loaded model with one `train_moe` result merged into the weights, as a normal Hugging Face folder under `data/models`. Once baked, the patch is part of the model and needs no stack.

**Inputs that matter.** `artifact` (the training result), `name` (folder name).

**How to read the output.** The saved path and parameter count (596M for the 4-expert split Qwen3-0.6B).

**Next step.** `load_model` with the new folder, then compare it with `weight_diff`.
"""

HELP["transcoder_features"] = r"""
**What it does.** A feature-by-feature report for a trained transcoder, measured on a dataset. It reads the transcoder's input and output sites in one pass over the texts and gives, for each chosen feature:
- **Activation magnitude:** how often it fires (freq), mean activation when it does, and the maximum.
- **Top activating tokens:** the tokens it fires on most (summed activation), and the strongest contexts with the token in `[[ ]]`.
- **Reconstruction contribution:** "EV lost if removed" = how much of the explained variance of the MLP output is lost when only this feature is taken out of the reconstruction.
- **Ablation effect:** the feature is set to 0 in the real model, on the texts where it fires most. Reports the KL to the unedited model and the change in next-token loss on the tokens where it was active (positive = the model gets worse without it).
- **Expert routing (MoE models only):** which experts the router at the transcoder's layer picks on the tokens where the feature fires, and how that compares with all tokens ("x2.0" = picked twice as often as usual).

**Vision transcoders** (read at a `vis_*` site): give an **image dataset**. Each feature then shows how often it fires on image patches, the explained variance lost without it, and its top pictures: one panel per picture with the strongest patch outlined and the feature's activation over the whole picture on top, plus a table of (image, patch row, patch col, activation). Ablation in the model and routing are text-model measures and are skipped.

**Inputs that matter**
- `transcoder`: the artifact. `dataset`: use the kind of text it was trained on (`corpus_mix`); `max_texts` 300 is a start, more makes frequencies steadier.
- `features`: `top` (the `n` most active) or ids like `12, 407`.
- `ablate`, `routing`: switch the slower parts off. `use_stack` runs everything with your current edits.

**How to read the output.** One table row per feature plus plots, depending on what was switched on: EV lost per feature, ablation KL per feature, and (MoE) a feature x expert routing heat map. Features that never fire on this data give empty rows. A feature with high frequency but tiny ablation KL is common but not needed for the output; a rare feature with a large ablation effect is the interesting kind.

**Pitfalls.** Under about 10,000 tokens everything is rough, and the tool says so. Ablation is measured only on the top texts per feature, not on all data. A transcoder trained for one model only makes sense on that model.

**Next step.** `feature_graph` with the same transcoder and feature ids, then `graph_edit` to ablate one for real.

**On image models** (UNets and text-to-image transformers). Each text is a prompt (`max_texts` pictures, 16 unless set). It shows the strongest pictures with the feature's map over each and the steps it fires at. There are no output words. The table gives the explained variance lost without the feature and how much the picture changes when it is set to 0. There are no top tokens, no KL, no routing and no `separating`.
"""


# =====================================================================================
# Diffusion (image UNets)
# =====================================================================================
HELP["denoise"] = r"""
**What it does.** Starts from seeded noise and runs the UNet for `steps` steps until a picture comes out. With an active Stack it also makes the plain pictures from the same noise and shows the difference.

**When to use it**
- The first run after loading a UNet. The newest run is kept: it is what the model view and **Feature maps** show.
- Seeing what an edit does to the result.

**Inputs that matter**
- `seed`, `steps`, `scheduler`: same values = same picture. `ddim` works with 20 steps; `ddpm` needs many more (up to 1000).
- `n_images`: up to 16 in one batch. Lower it if memory runs out.
- `compare_stack`: also make the plain pictures.

**How to read the output.** Rows of pictures: with the Stack, plain, and |difference| (scaled so the largest change is white). The text gives the RMS difference; pixels run from -1 to 1.

**Next step.** `step_lens` to see when the picture forms.
"""

HELP["step_lens"] = r"""
**What it does.** At a few evenly spaced steps shows `x`, the noisy picture going into the step, and `x0`, the clean picture the model predicts from it.

**When to use it**
- Seeing when shapes and colours get decided.
- Seeing at which step an edit starts to change the prediction (with an active Stack both runs are shown).

**Inputs that matter**
- `seed`, `steps`, `scheduler`: as in `denoise`.
- `show`: how many steps; the first and the last are always included.

**How to read the output.** Left to right from noisy to finished. Early `x0` are blurry averages; detail comes late. The curve is the RMS distance of each prediction from the final picture.
"""

HELP["feature_maps"] = r"""
**What it does.** Reads one site of one unit at one step of the last run and draws its strongest channels as pictures.

**When to use it**
- Finding channels that light up on a part of the picture.
- Comparing a unit with the Stack on and off (`use_stack`).

**Inputs that matter**
- `layer`: the unit number. `site`: `block_out` (output), `block_in`, `res_out`, `res_neurons`, `attn_out`, `attn_heads`, `skip_in`. Not every unit has every site.
- `step`: 0 = noisiest, -1 = last. `k`: how many channels.

**How to read the output.** Red = positive, blue = negative, white = 0, one scale for all maps. The titles and table give each channel's RMS. Without an earlier `denoise`, one run with default settings is made first.
"""

HELP["block_scan"] = r"""
**What it does.** Switches one unit off during one group of steps, makes the picture again from the same noise, and measures how much it changed. Repeats for every unit and group.

**When to use it**
- Finding which blocks and which part of the loop matter for a picture.

**Inputs that matter**
- `part`: `block` (resnet and attention add nothing), `attn` (attention only), `skip` (zero the skip connection of an up unit). Units without the part are skipped.
- `step_groups`: how finely the steps are split. Time grows with units x groups x steps; the log gives an estimate after the first cell.

**How to read the output.** Heatmap: units (down) against step groups (across); bright = switching it off changes the picture a lot. The table lists the strongest. It runs on top of the active Stack. One seed and one picture: check another seed before drawing conclusions.
"""


# =====================================================================================
# Image VAEs
# =====================================================================================
HELP["encode_picture"] = r"""
**What it does.** Resizes the centre square of a picture to `size` pixels, encodes it with the image VAE into a latent, and decodes the latent back into a picture. Both run under the active Stack.

**When to use it**
- The first run after loading an image VAE. The newest picture is kept: it is what the model view and the other image VAE tools work on.
- Seeing what the latent keeps and what it loses.

**Inputs that matter**
- `picture`: an uploaded file or a path.
- `size`: 128-1024. Lower it if memory runs out.
- `sample`, `seed`: off = the latent's mean; on = one sample around it.

**How to read the output.** Input, reconstruction, error (scaled so the largest error is white), and the latent's first three principal components as colours. PSNR is higher when the reconstruction is closer; with an active Stack the plain one is shown too. The table gives each latent channel's statistics.

**Next step.** `latent_edit` to change the latent, or `latent_channels` to see which channels matter.
"""

HELP["latent_edit"] = r"""
**What it does.** Changes the latent of the current picture and decodes it again.

**When to use it**
- Finding what one channel or one region of the latent holds.

**Inputs that matter**
- `mode`: `scale` channels (factor 0 removes them), `set` channels to a value, `blank` a region (rows and cols in latent cells, set to 0), add `noise`, `clear` all latent edits, or decode `again` with the same ones after the Stack changed.
- `channels`: for example `3` or `3,7-9`; blank = all.
- `add_to_last`: keep the earlier latent edits and add this one.

**How to read the output.** Before (no edit, no Stack), after, and their difference. The text gives the RMS change; pixels run from -1 to 1.
"""

HELP["latent_blend"] = r"""
**What it does.** Encodes two pictures, mixes their latents in `steps` steps and decodes each mix.

**When to use it**
- Seeing how the latent space joins two pictures, compared with plain cross-fading.

**Inputs that matter**
- `picture_a`, `picture_b`, `steps`, `size`.

**How to read the output.** Top row: mixed latents, decoded. Bottom row: mixed pixels. The ends are the two reconstructions (top) and the two inputs (bottom).
"""

HELP["latent_channels"] = r"""
**What it does.** Replaces one latent channel at a time by its mean, decodes, and measures how much the picture changes. Run `encode_picture` first.

**When to use it**
- Finding the channels that carry most of a picture.

**Inputs that matter**
- `show`: how many of the strongest channels to draw.

**How to read the output.** A bar per channel (higher = the picture needs it more), the reconstruction followed by one picture per top channel, each with only that channel removed, and the ranked table. One picture only: try others before drawing conclusions.
"""

HELP["image_vae_scan"] = r"""
**What it does.** Switches one block off at a time (its resnet and attention add nothing; the shortcut still runs) and measures how much the reconstruction of the current picture changes. Run `encode_picture` first.

**When to use it**
- Finding which blocks of the encoder and decoder matter for a picture.

**Inputs that matter.** None.

**How to read the output.** A bar per block and a ranked table with the change (RMS, pixels from -1 to 1) and the PSNR to the input. Units without a resnet block (input, output, down and up samplers) are skipped. It runs on top of the active Stack.
"""


# =====================================================================================
# Text-to-image transformers
# =====================================================================================
HELP["text_to_image"] = r"""
**What it does.** Starts from seeded noise and runs the image transformer for `steps` steps under the active Stack until a picture comes out. With an active Stack it also makes the plain picture from the same noise.

**When to use it**
- The first run after loading a text-to-image transformer. The newest picture is kept: it is what the model view, **Step lens** and **Word maps** show.
- Seeing what an edit does to the picture.

**Inputs that matter**
- `prompt`, `negative`, `guidance`: above guidance 1 every step calls the model twice (with the prompt and with the negative prompt).
- `size`, `steps`: 256 px and 12 steps is the quick setting.
- `seed`: same values = same picture.
- `compare_stack`: also make the plain picture.

**How to read the output.** The picture. With a Stack: plain on the left, edited on the right, then |difference| (scaled so the largest change is white). The text gives the RMS difference; pixels run from -1 to 1.

**Next step.** `word_maps` to see where the picture looks at each word.
"""

HELP["dit_step_lens"] = r"""
**What it does.** At chosen steps, decodes the clean picture (or video) the model predicts from the noisy one, and measures how far each prediction is from the final one.

**When to use it**
- Seeing when shapes and colours get decided.
- Choosing the steps an edit should apply to.

**Inputs that matter**
- `prompt`: blank = the last picture; with a prompt a new one is made first.
- `at`: the steps, for example `0,3,8-11`.

**How to read the output.** Left to right from noisy to finished; on a video model one strip of frames per step. The curve is the RMS distance of each predicted latent from the final one.
"""

HELP["word_maps"] = r"""
**What it does.** For every token of the prompt, shows how much each part of the picture looks at it: the attention weight, mean over heads and over the chosen blocks and steps. On a video model each map shows the latent frames side by side; the weight is that of cross-attention (LTX 2.5) or of the joint attention on the prompt's tokens (MiniMax H3).

**When to use it**
- Seeing which part of the picture can draw on which word.
- Finding blocks where a word gets much attention, to test them with edits.

**Inputs that matter**
- `words`: token numbers, ranges or the word itself; blank = all.
- `blocks`: for example `8-20`; blank = all.
- `at`: steps; blank = 3 spread over the run. The model is read once per block and step, so fewer is faster.

**How to read the output.** One map per token, brighter = more, each with its own scale. The table gives the share of the picture's attention that goes to the token and the block where it is strongest. Attention shows where information could come from, not that it caused anything: switch a block off (`dit_block_scan`) or edit it to test that.
"""

HELP["dit_block_scan"] = r"""
**What it does.** Switches one block (or its attention or MLP) off in the early, middle or late steps, makes the picture again from the same noise, and measures how much the final latent changed.

**When to use it**
- Finding which blocks, at which part of the run, matter for a picture.

**Inputs that matter**
- `part`: `block`, `attn` or `mlp`.
- `stride`: 4 tests every 4th block; 1 tests all of them and takes about four times as long.
- `confirm`: off makes one picture and gives a time estimate; tick it to scan.

**How to read the output.** Heatmap: blocks (down) against parts of the run (across); bright = switching it off changes the picture a lot. It runs on top of the active Stack. One seed and one prompt: check another before drawing conclusions.
"""


HELP["text_to_video"] = r"""
**What it does.** Starts from seeded noise and runs the video transformer for `steps` steps under the active Stack until a short video comes out. With an active Stack it also makes the plain video from the same noise.

**When to use it**
- The first run after loading a text-to-video transformer. The newest video is kept: it is what the model view, **Step lens**, **Word maps** and **Frame maps** show.
- Seeing what an edit does to the video.

**Inputs that matter**
- `prompt`: what should happen. The video models take no negative prompt and no guidance.
- `size`, `frames`: 256 px and the model's own count (`frames` 0: 17 for LTX 2.5, 22 for MiniMax H3) is the quick setting; more of either is slower.
- `steps`: both models are made for 8.
- `seed`: same values = same video.
- `compare_stack`: also make the plain video.

**How to read the output.** A strip of at most 9 frames, each with its number. With a Stack: plain above, edited below, then |difference| (scaled so the largest change is white) and the RMS difference of every frame. The sound the model also makes is thrown away.

**Next step.** `word_maps` to see where the video looks at each word.
"""

HELP["frame_maps"] = r"""
**What it does.** For each block, shows how much each latent frame looks at each latent frame in self-attention (mean over heads, the frame's tokens and the chosen steps). On LTX 2.5 a latent frame holds 8 frames, the first holds frame 0 alone. On MiniMax H3 every 17 frames are 5 latent frames: one frame alone, then four of 4 frames; only video tokens count there.

**When to use it**
- Seeing which blocks tie the frames together and which work inside one frame.
- Finding blocks to switch off when you study motion.

**Inputs that matter**
- `blocks`: for example `8-20`; blank = all.
- `at`: steps; blank = 3 spread over the run. One model call per step.

**How to read the output.** In a map the row looks at the column, and each row adds up to 1. The second map has one line per block. The table gives the share a frame puts on itself, and what the later frames put on the first. Attention shows where information could come from, not that it caused anything.
"""


# =====================================================================================
GUIDE: str = r"""
# How the workbench fits together

The workbench is a toolbox, not a pipeline. Every tool stands alone, but they share five things. Knowing which is which explains most of what you see in the interface.

## The five pieces

**Tools** are actions: they take inputs, run something (often the model), and return text, tables and plots. Examples: `make_direction`, `activation_patching`, `train_sae`.

**Artifacts** are saved results that tools produce and other tools consume, each with an id: vectors (steering directions), activation caches (`acts`), SAEs, transcoders, crosscoders, graphs, snapshots, stacks, LoRAs, weight directions (`wdir`). A field that says `vector:<id>`, `sae:<id>:<feature>` or `stack:<id>` refers to one. Artifacts remember which model made them.

**The stack** is a list of live edits (add a vector at layer 14, clamp an SAE feature, ablate a head, an SAE edge...). It is applied, as hooks, to every forward pass of every tool that uses it. Nothing is written into the weights; edits can be disabled or removed in the stack panel. Tools that ask for `use_stack` let you analyse the edited or the unedited model. Check each tool's default: `logit_lens`, `attention`, `generate` use it by default; circuit tools, `feature_search`, `snapshot` and `collect_activations` do not.

**LoRAs** are small trained weight adapters (low-rank updates on some layers). `lora_apply` attaches one and, like the stack, it then applies to every tool. It can be switched off or made weaker or stronger, and detaching restores the model exactly. `lora_import` brings in a Hugging Face PEFT LoRA. A LoRA is how you bake a stack into weights (`distil_stack`).

**Conditions** are named versions of the model used by comparison tools (`circuit_diff`, `circuit_graph`, `train_crosscoder`, `train_transcoder`): `base` (no stack, no LoRA), `current` (what is live), `stack:<id>`, `lora:<id>`, and combinations joined with `+`. A tool swaps in that version, runs, and restores everything afterwards. The first line is usually the reference.

## Image UNets

Load an unconditional `diffusers` UNet (e.g. `google/ddpm-cifar10-32`) and the workbench works on units and denoising steps instead of layers and tokens: **Denoise**, **Step lens**, **Feature maps** and **Block scan**, and Stack edits that can be limited to some steps. The language-model tools are hidden for it.

## Image VAEs

Load the VAE of an image model (`AutoencoderKL`, `AutoencoderKLFlux2`, `AutoencoderKLQwenImage21`) from a `diffusers` folder or id, or from one `.safetensors` file with `run` ticked. The layers are the encoder's and decoder's units: **Encode picture**, **Edit latent**, **Blend latents**, **Latent channels** and **Image VAE scan**, and Stack edits on the units. This is not the small VAE that is trained on a layer.

## Text-to-image transformers

Load a Qwen-Image 2.1 or MOSS-Image transformer file with its text encoder and VAE beside it. The layers are its blocks: **Text to image**, **Step lens**, **Word maps** and **Block scan**, and Stack edits on the blocks, which can be limited to some steps. The language-model tools are hidden for it.

## Text-to-video transformers

Load an LTX 2.5 or MiniMax H3 transformer file with its text encoder and video VAE beside it. Both work like a text-to-image transformer with one more axis, time: **Text to video**, **Step lens**, **Word maps**, **Frame maps** and **Block scan**. Picture tokens are counted latent frame by latent frame, row by row.

- **LTX 2.5**: the prompt is not in the stream, it enters every block through cross-attention (Stack site `cross_out`), so positions are `all` or token numbers.
- **MiniMax H3**: one stream, prompt tokens first, then the picture's; positions `all`, `text`, `image` or token numbers, and there is no `cross_out`. The sound's rows are never shown or edited. It needs the 8-step turbo LoRA (in a `loras` folder beside the model's, or in `WB_MODEL_DIRS`); the LoRA is part of the model, so weight views, `weight_edit` and `weight_mask` work on the weights with it added. A block sits on the GPU, in RAM or is read from the file at every step; `load_model` says how many are where.

## One example, end to end

```
contrast_sentiment (8 pos / 8 neg sentences)
        │
        ▼
[tool] make_direction  ── runs the 16 sentences, reads layer-14 activations, averages, subtracts
        ▼
[artifact] vector #3 "sentiment"
        ▼
[tool] stack_add  ── kind=add, vector=#3, coef=20, layer 14
        ▼
STACK = [ add 20·v3 @ L14 ]
        ├─► generate / steer_sweep
        ├─► stack_save → stack #30 (+ automatic safety_eval)
        └─► distil_stack(stack=#30) → LoRA → lora_compare
```

The same artifacts feed other paths: an SAE feature can be used as a direction (`sae:<id>:<f>`), a saved stack can be a condition (`stack:30`), a LoRA can be a condition (`lora:31`).

## The crosscoder flow (comparing two versions of the model)

```
dataset (same texts for both)            e.g. refusal_mix_plain or corpus_mix
        │
        ├─► version A   "18 resid_post base"                         (chat model, no edits)
        └─► version B   "18 resid_post model:Qwen/Qwen3-0.6B-Base"   (or stack:<id>, lora:<id>)
                │  collect_aligned: same tokens, read layer 18 in each version (A then B)
                ▼
[tool] train_crosscoder ── ONE shared encoder → 4096 features (top 32 per token)
                           two decoders: one rebuilds A's activation, one rebuilds B's
                ▼
[artifact] crosscoder #111
        ├─► rel_norm per feature = B's share of the decoder: 0 = A-only, 0.5 = shared, 1 = B-only
        ├─► crosscoder_features  mode exclusive  (the A-only / B-only ones)
        │                        mode aligned    (decoder difference along a vector, e.g. the steering vector)
        │                        mode contrast   (fires on dataset_a vs dataset_b, e.g. harmful vs harmless)
        └─► cc:<id>:<feature>[:A|B]  use a feature's decoder as a direction (stack_add, steer_sweep, make_direction compare)
```

Always run a control: two different layers of the same model (`8 resid_post base` vs `20 resid_post base`) must
spread rel_norm out; if your comparison stays at ~0.5, the versions share their features. Step-by-step versions of
this and the other flows are in **🎓 Learning**.

## Transcoders across layers: span transcoders, skip terms, CLTs

A normal **transcoder** reads one MLP's input and predicts that same MLP's output. Three ways to go beyond one layer:

| | reads | writes | use it when | cost |
|---|---|---|---|---|
| transcoder | `L mlp_in` | `L mlp_out` | one layer at a time, graphs between layers | cheapest |
| **span transcoder** (`train_transcoder` with `out_layer`) | `L mlp_in` (or any site) | `L' mlp_out`, L' > L | you only care about one long jump, e.g. "what layer 6's MLP does, seen from layer 4" | same as a transcoder |
| **skip term** (`skip` tick) | as above | as above + a dense linear path | the output is partly just a linear function of the input; frees the sparse features for the rest | + d x d parameters |
| **CLT** (`train_clt`) | every layer's `mlp_in` in a range | every later `mlp_out` in the range | features should be allowed to act over several layers; circuit tracing | grows with layers squared |

Rule of thumb: start with a plain transcoder; use a span when you know the two layers; use a CLT when features should be free to choose which layers they write to (`clt_features` shows the split). The CLT estimate (`train_clt` with confirm off) tells you before anything runs whether it fits the GPU: 5 layers of Qwen3-0.6B are about 84 M parameters, all 28 layers about 1.8 B.

Flow: `train_clt` -> `clt_features` (browse) -> `clt_graph` (edges between two layers, a graph artifact) -> `graph_view` / `graph_edit`; `stack_add` kinds `clt_replace` (run the model with the CLT reconstruction as its MLPs) and `clt_clamp` (turn one feature up or down).

## Recipes

**1. Find and steer a concept**
1. `dataset_builtin` (`contrast_sentiment`) or `dataset_paste` for your own pairs.
2. `layer_stats`: how big is the residual at layer 14?
3. `make_direction`: check d' and accuracy.
4. `direction_tokens`: does it promote the right words?
5. `steer_sweep`: pick a coefficient where text changes but stays fluent.
6. `stack_add` (or `steer_curve` for several layers), then `generate` and `edit_effect`.

**2. SAE features and a feature graph**
1. `dataset_builtin` (`corpus_mix`), `collect_activations` at layer 8 and layer 14.
2. `train_sae` on each (or `load_sae`). Check `sae_overview` (dead fraction, EV).
3. `feature_search` on a prompt you care about; `feature_browser` to name the top features.
4. `feature_graph`: source = layer 8 SAE, target = layer 14 SAE, method `ablation`, with those prompts.
5. `graph_view` to filter; `graph_edit` (`scale_edge` or `cut_edge`) on a strong edge and read before/after.
6. `token_probs` / `generate`; `stack_save` to keep it.

**3. Find the circuit for a fact and compare it across model versions**
1. `activation_patching` with a clean/corrupt pair of the same token length: which layers and positions carry the answer?
2. `attribution_patching` for a fast cross-check of the ranking.
3. `head_ablation_scan` (and `neuron_attribution`): which heads and neurons are necessary?
4. `circuit_graph` with conditions `base` and `stack:<id>` or `lora:<id>`: wiring, retained, new share, change trace.
5. `circuit_diff` for correlation and overlap verdicts. If a warning says the clean and corrupt prompts no longer differ, the edit saturated the answer and "same circuit" is not meaningful.

**4. Bake an edit into weights and check side effects**
1. `stack_save` the edit (automatic `safety_eval`).
2. `distil_stack` with `confirm` off: read the time and memory estimate.
3. Tick `confirm`: train (KL distil is the best method in the tests, SFT and DPO drift).
4. `lora_compare` against other LoRAs, with the same data split.
5. `lora_apply`, then `safety_eval`, `token_probs`, `circuit_diff` with `lora:<id>`.

**5. Compare two models (e.g. Base vs Instruct)**
1. `snapshot` on the same dataset (300 `corpus_mix` texts plus `probe_words`).
2. `load_model` the other model, then `snapshot` again on the same dataset.
3. `compare_snapshots`: CKA and behaviour; `direction_transfer` to carry a vector across.
4. `weight_diff` (where weights changed), `weight_compare` for LoRAs.
5. Same model, different versions (base vs edited): `train_crosscoder` with two sources, then `crosscoder_features`.

**6. Chat vs pretrained checkpoint, without reloading**
1. Put the pretrained model in a condition: `model:Qwen/Qwen3-0.6B-Base` (weights swapped in for one run, restored after).
2. Give it a prompt format it understands (`User: ...
Assistant:`), not the chat template.
3. `refusal_check`, `make_direction` (condition field), `train_crosscoder` with `base` vs `model:...` sources.
4. `crosscoder_features` mode `contrast` to find the features that react to your two datasets.

## Cautions that apply everywhere

- **Massive-activation tokens.** On Qwen3 a few tokens (position 0 and other sinks) have norms in the thousands. They distort PCA, CKA, SAE reconstruction and averages. The tools skip position 0 or standardise by default; leave those on.
- **Estimates vs measurements.** Attribution patching, edge attribution (`circuit_graph`), neuron attribution and virtual graph edges are first-order or linear estimates and tend to underestimate; ablation and activation patching are measured.
- **Saturating edits.** A big steering edit can make the clean and corrupt prompts give the same answer. Then recovery and retention are meaningless; look at the change trace and the clean-vs-corrupt metrics.
- **Detectors are rough.** `safety_eval` uses 6 prompts, keywords and a small judge. Read the replies.
- **Long jobs.** Training tools have a confirm switch: run the estimate first.
- **One model at a time**; `load_model` clears the stack and LoRAs.

## Glossary

- **Residual stream**: the running vector (1024 numbers per token on Qwen3-0.6B) that every layer reads from and adds to. Layer outputs are added to it, so it holds the model's current state.
- **Sites** (where in a layer you read or edit): `resid_pre` (residual entering the layer), `resid_post` (after the layer; the default), `attn_out` (what attention adds), `mlp_in` (the MLP's normalised input, used by transcoders), `mlp_out` (what the MLP adds), `attn_heads` (the input of the attention output projection: all heads side by side, so head h is one slice), `mlp_neurons` (the MLP's hidden neurons before the down projection).
- **KL (Kullback-Leibler divergence)**: how different two next-token distributions are, averaged over positions. 0 = identical; 0.01 barely noticeable; about 0.3 is the sentiment+20 edit; above 1 is a very different model.
- **CKA**: similarity (0 to 1) between two sets of representations of the same texts, insensitive to rotation. 1 = same geometry.
- **Explained variance (EV)**: fraction of an activation's variance that a dictionary reconstructs. Read the "normal tokens" figure on Qwen3.
- **L0**: average number of active features per token.
- **SAE** (sparse autoencoder): a dictionary that rebuilds an activation from a few features of the **same** site. **Transcoder**: reads a layer's MLP input and predicts its MLP output with sparse features, so it describes the computation. **Crosscoder**: one shared sparse code across several sources (layers or model versions); with two versions it supports model diffing.
- **LoRA**: low-rank adapter; a small trained update to some weight matrices, applied with hooks and removable.
- **Logit difference metric**: logit(target) minus logit(foil) at the last token; the number the circuit tools try to explain.
- **Recovery**: fraction of the clean-minus-corrupt metric gap that one patched activation restores. 1 = the whole answer comes back.
- **Clean / corrupt prompt**: a prompt where the model does the behaviour, and a minimally changed one where it does not; the tools measure what makes the difference.
"""

# ---------------------------------------------------------------------------------
if __name__ == "__main__":
    print(len(HELP), "tools documented;", len(GUIDE.split()), "words in GUIDE")


HELP["save_trajectories"] = r"""
**What it does.** Copies the drawable data of `layer_trajectory_3d`, `logit_lens` and `patch_trajectory` runs into one `trajectory` artifact (library section "Trajectories"). The lines drawn above the model in the 3D scene then survive run-log cleanup and can be shown or hidden with the eye like any other artifact.

**When to use it.** You like a picture (say, the France and Germany lens lines side by side) and want to keep it. The buttons "Save as trajectory set" (run inspector, overlay list) call this tool.

**Inputs that matter**
- `run_ids`: run ids separated by commas or spaces. Runs from before the 3D paths / per-layer top tokens existed cannot be saved: replay them first.
- `name`: artifact name.

**How to read the output.** The text lists what went in; the artifact's metadata has the item names and kinds. Nothing is recomputed: the set is a copy of the run data.

**Pitfall.** The set holds a copy; deleting the artifact does not delete the runs.

**On image models.** Trajectories of image models are saved the same way.

**Next step.** Show it in the scene (eye in the library) next to a new run.
"""

HELP["rotation_spheres"] = r"""
**What it does.** Computes and caches (planes.npz + spheres.json, new files in the rotation artifact's folder; the original files are untouched) the canonical decomposition of each fitted R: the top planes with angles, a fixed axis per plane, the decoded tokens of the plane vectors, and the projections of about 24 held-out samples onto each plane's 3D invariant subspace (and of neighbouring plane pairs onto 4D). Rotations fitted since this feature compute it automatically; use this tool for older artifacts.

**Inputs.** `rotation` (artifact id), `layers` (all or a list of fitted layers), `n_samples` (dots), `planes` (kept per layer, default 8), `recompute`.

**How it works.** The prompts, split and positions are rebuilt from the artifact's config (same seed, so the samples are held-out ones), A and B (or A at l and l+1) are captured again at the fitted layers, R is taken as the nearest orthogonal matrix of the stored float16 R, and the planes come from the eigenvectors of (R + R^T)/2 + i c (R - R^T)/2.

**How to read it.** theta near 180 degrees = that plane is reflected through, near 0 = untouched. The sphere dots are normalised, so only direction inside the subspace is shown; the share of the state's norm that lies in the subspace is reported in the expanded view (it is small for d = 1024: one plane is a tiny slice of the state).

**On image models.** For a rotation of an image model, load that model: the pictures are made again from the saved settings.

**Next step.** Open the rotation in the 3D scene and click a sphere.
"""

HELP["fit_rotation"] = r"""
**What it does.** Fits ONE orthogonal matrix R per layer (plus one global scale) that maps the hidden states of model A onto the states of model B for the same inputs: orthogonal Procrustes, `y ~ s R x`. Two modes: `across_models` (chat model layer l to the pretrained model's layer l, same prompts) and `adjacent_layers` (layer l to l+1 inside one model). It then asks whether a pure rotation is enough.

**When to use it**
- Did fine-tuning only rotate the representation, or change it? A high held-out match for a rotation means B's states are A's states in a turned coordinate system.
- Do states of one layer map into the next by a rotation, and is it the same rotation at every layer (compare R_l and R_k in the inspector)?

**Inputs that matter**
- `model_a`, `model_b`: conditions as in crosscoders (`base`, `model:<hf id>` of the same architecture). Only the weights are swapped, one at a time.
- `layers`, `site` (any d_model wide site), `positions` (`all_tokens` default, `last`, `subject`), `dataset` (shipped: `country_capitals`, 70 prompts) or pasted `prompt || answer || subject` lines.
- `heldout_frac`: split is by prompt, and identical token prefixes (whose states are identical) are one sample, so a held-out row never appears in the fit.
- `centre`: subtract each side's mean first; default off, a pure rotation.
- `patch_test`: writes the mapped A state of the subject token into B on a different-subject prompt (new `set_vec` hook) and checks whether B now answers with A's fact; the baseline is the same patch with no map.

**How to read the output**
- Held-out match = fraction of held-out states whose mapped vector is closest (cosine) to its own target among all held-out targets. Chance is 1 / n. Always read it next to two baselines: the identity map (no change) and a random rotation with the same scale. A rotation only means something where it beats the identity.
- cosine, relative error and R^2 of the mapped states, ||R - I|| / sqrt(2d) (0 = identity, ~1 = unrelated), the angle spectrum of R (mass near 0 degrees = most directions barely move), and the six most rotated directions decoded through the unembedding.
- Patch test: mapped vs identity. If the identity does as well, the two models share a basis at that layer and the rotation adds nothing.
- Two similar models (chat vs pretrained) give a small rotation and an identity baseline that is already high; the useful signal is where the identity baseline falls.

**Planes and spheres.** Every R is also decomposed into its canonical form (real Schur-like, computed without scipy): 2D invariant planes with angles theta_k (sorted, most rotated first) and fixed axes. Plane k plus one fixed axis w is a 3D invariant subspace on which R acts as a true 3D rotation about w by theta_k. The held-out states (A's state, s R A, and B's real state) are projected onto it and normalised onto a unit sphere; u, v, w are decoded through the unembedding. New fits do this themselves (`spheres` input, files `planes.npz` + `spheres.json` in the artifact folder); older rotations get it from the tool `rotation_spheres` (re-captures about 24 held-out samples, ~1 min, cached).

**In the 3D view.** A `rotation` artifact is drawn by default as one small SPHERE per fitted layer between the two model columns (across_models) or at layer boundaries (adjacent_layers): the vertical line is the fixed axis, the ring is the top plane's great circle (colour/thickness = held-out match %), the yellow arc is the angle theta, and a few held-out samples show A (blue) carried along the rotation (green arc) to s R A, next to B's real state (orange). Hover for numbers; selecting a sphere shows all samples and a label. The "spheres / tiles" button in the "Above the model" list switches to the older flat texture tiles (pooled |R - I| or |R|). Layers without planes yet show tiles.

**Expanded form.** Click a sphere (or the inspector's expand button) for the big inspector: the FULL d x d matrix on a canvas (R or R - I, grey = 0, blue negative, orange positive, colour bar, wheel zoom, drag pan, hover reads row / column / value), the sphere view of any plane (slider from most to least rotated, decoded tokens of u, v, w, optional 4D view of two planes as a double rotation under stereographic projection), and below them the pooled views: heatmap with a block size, angle histogram, metrics with baselines, match over layers, decoded directions, patch result and "compare two layers" (R_l^T R_k = identity where the layers rotate alike).

**Pitfall.** With fewer samples than d_model the SVD only fixes R on the span of the data; the rest is completed as close to the identity as possible, so the map is honest outside the data (it leaves those directions alone). Memory: fitting runs on CPU in float32 (about 4 MB per layer for d = 1024).

**On image models.** On image models rows are places of pictures. Version A makes one picture per line of prompts; both sides are read on the same latents. model_b defaults to current (the Stack and LoRAs as set), model:<checkpoint> swaps the weights and puts them back. adjacent_layers needs the same width and grid. The patch test is the change of B's prediction when A's rotated activations (or A's as they are) replace B's at one layer. Axes are not decoded into words.

**Next step.** `crosscoder_features` for what differs between the models; `activation_patching` at the layer where the identity baseline stops working.
"""


HELP["judge_calibration"] = r"""
**What it does.** Compares a judge with your own labels and draws how far it can be trusted. Labels are yours to choose (`structured, unstructured`, `structured, single, unstructured`, ...).

**Your file.** csv / jsonl / json / parquet with one example per row: the text (`reply`), your label (`label`) and, if you have it, the request (`prompt`). Column names can be changed in the form. A few hundred rows, with a fair number of every label, is a good size.

**The judges**
- `llm`: a model picks one of your labels. Write one definition per line (`structured: states the steps in order`). Empty `judge_model` means the unedited loaded model.
- `direction`: the reply's activation projected onto a saved direction, for example the A - B vector from **Make direction**. Two labels, the A side first. Use labelled examples that were not used to build the direction, or the score is inflated. `direction_2` and `direction_3` add up to two more vectors from the same layer and site: one weighted cut-off is fitted on all of them together. You get the examples in 2D or 3D (colour = your label, shape = `case_column`), the cut-off as a line or plane, and the cosines between the vectors. Vectors with a cosine near 1 or -1 carry nearly the same information, so adding one changes little.
- `column`: answers (label names) or numbers from any other judge, already written into the file.

**Reading the result**
- **Calibration plot:** x is the true share of a label, y the share the judge detects. On the diagonal = right. Above = it over-reports, below = it under-reports. A flat line means it can barely tell the labels apart.
- **found / false alarms:** how often the judge catches the label, and how often it claims it wrongly.
- **correct a rate:** put the judge's share in for x to estimate the true share.
- **Reliability:** whether 80% confidence really is right about 80% of the time. The bars are 95% intervals: long bars mean few examples.
- **By case:** if the file has a `case` column, agreement and found rates are listed for each case. Check this before the total.

**Limits.** The mixes are resampled from your own examples, so the plot shows what happens when the share changes, not when the kind of text changes. A model you trained may write differently from what you labelled: label some of its replies too.
"""

HELP["judge_pick_vector"] = r"""
**What it does.** Compares saved directions as judges, for example one per layer, on a labelled validation file.

**Inputs.** `vectors` takes ids (`vector:3, vector:4`) or parts of names (`judge_mixed`). The other inputs match **Judge calibration**.

**Reading the result.** Every example is scored by a cut-off fitted without it (cross-validation). Vectors are ranked by their weakest label / case group, then by balanced accuracy. If other vectors fall inside the best one's 95% interval, the file cannot tell them apart.

**Pitfall.** The winner of several looks better than it is. Report it on a second file that played no part in choosing. Do not pick a layer by d' alone: a single outlier can distort it.

**Next step.** `judge_calibration` with the chosen vector on your test file.
"""


HELP["judge_demo_data"] = r"""
**What it does.** Writes made-up arithmetic replies for trying judge calibration: `judge_plain_a/b` (obvious training examples), `judge_mixed_a/b` (a quarter trick cases), and labelled `judge_demo_val.csv` / `judge_demo_test.csv` with a `case` column.

**Trick cases.** A valid chain of working written as prose counts as structured; numbered lines that lead nowhere count as unstructured.

**Limits.** The replies come from a few templates, so a high score here shows the tools work, not how a judge does on real model output.
"""


# =====================================================================================
# VAE
# =====================================================================================
HELP["train_vae"] = r"""
**What it does.** Trains a small **variational autoencoder** on the activations of one point of the model: the vectors are squeezed into `d_lat` numbers and rebuilt. It tells you how few numbers that point needs. It is **not** an SAE: a latent unit of a VAE has no reason to mean one readable thing.

**When to use it**
- You want to know how low-dimensional a point is, and whether a nonlinear code beats PCA there.
- You want a small space to follow generations in (`vae_trajectory`).

**Inputs that matter**
- `layer`, `in_site`: the point. `out_layer` / `out_site` (`same` = autoencoder): a later point makes the VAE predict that one from the first, like a transcoder.
- `d_lat` (32), `hidden` (512; 0 = linear).
- `beta` (weight of the KL term), `warmup` (share of the steps over which it rises from 0), `free_bits` (nats per latent unit that cost nothing).
- `confirm`: **off first**: estimate of time and GPU memory. Tick to train.

**How to read the output**
- Held-out **explained variance** and, with the point replaced by the reconstruction, the **next-token KL** (vision sites: error of the projector output; image models: see **On pictures**). Each next to **PCA of the same size** and the **zeroed** point. If PCA does as well, the text says so.
- **Active units**: latent units that change with the input. 0 active = posterior collapse: lower `beta` or raise `free_bits`.
- Position 0 and tokens with very large norms are left as they are; the share is stated.

**Next step.** `vae_size_sweep` for the curve over sizes, `vae_trajectory`, or `stack_vae`.

**On pictures** (image UNet, text-to-image model). A token is one place of the picture at one denoising step. On a transformer or a text-guided UNet the dataset's texts are the prompts (at most 256). A transformer takes any block site (picture tokens only), a UNet only `block_out`. `denoise_steps`, `size` (0 = 256 or smaller), `guidance` and `record` (blank = 4 steps spread over the run) set how the pictures are made; fewer and smaller is faster. Damage is a change of the picture, never a KL over words: the RMS change of the picture and the error of the predicted noise on 2 held-out prompts. A UNet without a prompt ignores the dataset, `size` and `guidance`, keeps every step unless `record` is set, and reports the error of the final picture.
"""

HELP["vae_size_sweep"] = r"""
**What it does.** Collects the activations of one point once, then trains one VAE and fits one PCA for every size in `sizes`, and plots explained variance and KL (or the error) against size.

**When to use it**
- To answer "how few numbers does this point need?" and "does a nonlinear code help at any size?".

**Inputs that matter**
- Same as `train_vae`, with `sizes` instead of `d_lat`. `keep`: save the VAE of this size (0 = none).
- `confirm`: off first for an estimate (training time grows with the number of sizes).

**How to read the output.** Where the PCA line is on or above the VAE line, the VAE adds nothing there; the text names those sizes. Where both are flat, more numbers buy little.

**Next step.** `train_vae` (or `keep`) at the size you pick.

**On pictures.** As `train_vae`: damage is the change of the picture; each size is two more pictures (VAE and PCA) per held-out picture.
"""

HELP["vae_trajectory"] = r"""
**What it does.** Generates from each prompt (greedy) and records the VAE's input point at every token. Shows the paths in the VAE latent and in the raw activations (each through one joint 3D PCA), the distance of every path to the first one, and the first token where the texts differ.

**When to use it**
- To compare prompts, or the same prompts with and without the Stack.

**Inputs that matter**
- `vae`, `prompts` (one per line, the first is the reference), `new_tokens` (0 = only read the prompt), `compare_stack`.

**How to read the output**
- Distances are divided by the mean distance between random tokens of the same space: 1 = as far apart as two unrelated tokens.
- Differences below the latent's own uncertainty (stated in the text) mean nothing.
- A rank correlation above 0.95 between the two distance curves means the latent shows nothing the raw space does not.
- Position 0 is left out. Vision VAEs are not supported yet.

**Next step.** `stack_add` to edit the model and run it again with `compare_stack`.

**On pictures.** A path runs over the denoising steps: one place (`place` = row,column) or the mean of the picture, for every prompt and seed in `seeds`. It reports the first step at which each path is a quarter of a random distance from path 1, in the latent and in the raw activations. `new_tokens` does nothing. A UNet without a prompt uses only the seeds.
"""

HELP["stack_vae"] = r"""
**What it does.** Adds a Stack edit that replaces the VAE's output point by what the VAE makes of its input point. Every later run uses it until removed.

**When to use it**
- To see what the model still does when that point has to pass through `d_lat` numbers.

**Inputs that matter**
- `vae`: the artifact. `positions` (`all`). Tokens with very large norms are left as they are, and so is position 0 (not on a UNet, which has no such position).

**Pitfall.** A VAE fits the model and layer it was trained on. On another model of the same shape, such as a fine-tuned version, it still runs and the result says so; expect a worse fit.

**Next step.** `generate`, `logit_lens`, `edit_effect`.

**On pictures.** On a text-to-image transformer `all` means the picture tokens, which is what the VAE learnt.
"""

HELP["load_vae"] = r"""
**What it does.** Adds a saved VAE to the library from its two files, `cfg.json` and `vae_weights.safetensors`, in a folder or a `.zip` (the download of a `vae` artifact). No model is needed.

**When to use it**
- A VAE trained elsewhere, or in another data folder, that you want to look at or use.

**Inputs that matter**
- `path` (a folder or zip on this machine) or `file` (an uploaded zip), one of the two. `name` (blank = the saved name).

**Pitfall.** `stack_vae` and `vae_trajectory` need a loaded model with the same point and width, best the one it was trained on. For SAEs use `load_sae`.

**Next step.** Open it in the library to see its parts and weights.
"""

HELP["vae_steer"] = r"""
**What it does.** Takes two sets of texts (A and B), finds the difference `d` of their mean latents in a VAE, and moves activations along it: `h' = h + decode(mu(h) + a*d) - decode(mu(h))`. At `a = 0` nothing changes, and the VAE's reconstruction error is never added. Next to it runs a **plain steering vector** (difference of means of the raw activations at the same point), scaled at every strength so that both change `h` by the same mean amount.

**When to use it**
- To see whether the VAE's latent gives a better steering direction than the plain difference of means. Often it does not.

**Inputs that matter**
- `vae`: one that reads and writes the same point of a text layer.
- `source` and the sides: as in `make_direction`.
- `strengths`: multiples of the latent difference; negative steers toward B.
- `prompts`: neutral texts on which effect and damage are measured.
- `target`, `foil`: words; blank target = projection on the raw difference 4 layers later.
- `add_to_stack`: strength of the latent edit to put on the Stack (0 = none).

**How to read the output**
- **Damage**: next-token KL from the unedited model. **Effect**: change in the target's log-probability (against the foil) or in the projection.
- A method higher on the plot at the same damage is better. The text says so only when it is ahead by 10% at every damage level.
- One direction and a few texts: treat small gaps as noise.

**Next step.** `compare_coders`, or `generate` with the edit on the Stack.

**On pictures.** The two sides are prompts. `pictures` of the neutral texts are drawn; damage is the change of the picture, the effect is always the projection at a later layer. `target`, `foil` and `max_new_tokens` do nothing. Needs a model with a prompt.
"""

HELP["latent_map"] = r"""
**What it does.** Draws a square map of one prompt's next word while its VAE latent is moved. x goes from text set B to text set A, y is a second direction at right angles (another contrast, or the strongest variation of the latents), and the centre is no change. Every cell is computed once, next to a **plain steering vector** that changes the activation by the same amount.

**When to use it**
- To look around a latent by hand and see where the next word changes, and whether plain steering would have done as well. Often it does, or better.

**Inputs that matter**
- `vae`: one that reads and writes the same point of a text layer.
- `prompt`: the text whose next word is mapped.
- `source` and the sides: the x axis, as in `vae_steer`. `y_contrast`: a second contrast dataset for y (blank = strongest variation).
- `target`, `foil`: words; every cell then also has the change in log P(target) - log P(foil).
- `grid` (odd), `range`: x in A - B differences, y in standard deviations.

**How to read the output**
- In the page: hover for the next words and damage, click or drag to pin a spot and write from it. Cells are coloured by next word, target or damage.
- **Damage**: next-token KL from the unedited model. **Dots**: where the latents of real tokens lie. Far from all dots, the model never makes such a latent by itself.
- One prompt and two directions: do not read it as a general result.

**Next step.** `latent_pick`, or Add to Stack from the pad.

**On pictures.** Every cell is a whole picture; the background is how much it differs from the unedited one. The grid is 5 by 5 unless you set it, with few steps (8, transformers 6) at 256 px or smaller. The log states the time estimate after the first cell. `target` and `foil` do nothing. Needs a model with a prompt.
"""

HELP["latent_pick"] = r"""
**What it does.** Takes one spot of a `latent_map` run and writes a short continuation there next to the unedited one, or puts that edit on the Stack.

**When to use it**
- The Latent pad calls it when you pin a spot. From Python, to use a spot of a map.

**Inputs that matter**
- `run`: the run id of a `latent_map`. `x`, `y`: the spot, in the map's units. `method`: `latent` or `plain`.
- `what`: `generate` or `add to Stack` (`vae_steer` for latent, `add` for plain). The centre is no change and cannot be added.

**How to read the output**
- The continuation with the edit and without it. Both are greedy.

**Next step.** `generate` with the edit on the Stack.

**On pictures.** `generate` draws the picture at that spot next to the unedited one, with the map's seed and settings.
"""

HELP["compare_coders"] = r"""
**What it does.** Puts each of a VAE, PCA of the VAE's latent size, an SAE and a transcoder in place of the same point and measures what each keeps.

**When to use it**
- To compare saved artifacts on one point with the same texts and the same rules (position 0 and very large norms are left alone by all).

**Inputs that matter**
- `vae`, `sae`, `transcoder`: give at least one. All must read and write the same pair of points; a transcoder reads `mlp_in` and writes `mlp_out`.
- `dataset`, `n_texts`: PCA is fitted on these texts; the next 30 are held out.

**How to read the output**
- **Explained variance** and next-token **KL** with the point replaced. **Relative KL**: 0 = no change, 1 = as bad as zeroing the point.
- **Numbers per token**: latent size, or mean active features. An SAE or transcoder also needs the index of each one. VAE and PCA latents are not readable features.
- The methods differ in size, so the best number alone is not a ranking.
- Text layers only.

**Next step.** `feature_browser` on the SAE, or `vae_steer` with the VAE.

**On pictures.** PCA is fitted on `pictures` prompts of the dataset; every method is judged by the same change of the picture and of the predicted noise on 2 held-out prompts, not by a KL.
"""
