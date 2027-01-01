"""More Learning-tab lessons (same format as intr_wrkbnch/lessons.py, but each step carries its own `fields` and `produces`).

Every number in `look_for` was measured on Qwen3-0.6B (the model these lessons assume is loaded) while writing the lesson.
Ids in `produces` are the ids of those runs; the Learn player swaps in the ids your own runs make.
"""

QWEN = "Qwen/Qwen3-0.6B"
EIFFEL = "The Eiffel Tower is in the city of"
COLOSSEUM = "The Colosseum is in the city of"
CAP = "The capital of France is"

LESSONS_MORE = [
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "setup",
        "title": "0. Set up: add the built-in datasets",
        "time": "~2 min",
        "intro": r"""
**Goal:** a fresh install has only the tiny `country_capitals` set. Add the three built-in datasets once; most other lessons
use them. This needs internet (the corpus is downloaded from the Hugging Face Hub); after that everything runs offline.

```
dataset_builtin: corpus_mix          → text for training SAEs, transcoders, crosscoders
dataset_builtin: probe_words         → next-word probes (knowledge, refusal, neutral, reasoning)
dataset_builtin: contrast_sentiment  → positive / negative pairs for steering vectors
```

Your own data works too: the other Data tools import txt, csv, jsonl, json and parquet files, or pasted text.
""",
        "steps": [
            {"tool": "dataset_builtin", "title": "Add corpus_mix",
             "inputs": {"key": "corpus_mix", "name": "corpus_mix", "samples_per_source": 300},
             "why": "The training text for dictionaries. 300 samples from each of five sources.",
             "look_for": "A dataset called corpus_mix in the Data tab. For a serious dictionary you want more than this.",
             "fields": {"key": "corpus_mix: wikitext + gsm8k + commonsense_qa + alpaca + arithmetic.",
                        "name": "The name the other tools will use.",
                        "samples_per_source": "300 per source (about 1,500 texts). Raise it for bigger runs."}},
            {"tool": "dataset_builtin", "title": "Add probe_words",
             "inputs": {"key": "probe_words", "name": "probe_words", "samples_per_source": 300},
             "why": "Short next-word prompts with the expected answer, grouped by category.",
             "look_for": "A probe dataset: input, target, category (knowledge, refusal, neutral, reasoning).",
             "fields": {"key": "probe_words.", "name": "The name the other tools will use.",
                        "samples_per_source": "Only used by corpus_mix; ignored here."}},
            {"tool": "dataset_builtin", "title": "Add contrast_sentiment",
             "inputs": {"key": "contrast_sentiment", "name": "contrast_sentiment", "samples_per_source": 300},
             "why": "Positive vs negative sentence pairs: the raw material for a steering vector.",
             "look_for": "A contrast dataset with columns a (positive) and b (negative).",
             "fields": {"key": "contrast_sentiment.", "name": "The name the other tools will use.",
                        "samples_per_source": "Only used by corpus_mix; ignored here."}},
        ],
        "takeaways": "- Datasets live in `data/datasets` and are shared by every tool.\n"
                     "- `country_capitals` ships with the app and is too small to train a dictionary on.\n"
                     "- Next: lesson 9 (logit lens) needs no dataset; lesson 13 trains an SAE on corpus_mix.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "lens",
        "title": "9. First look: what does the model 'think' at each layer?",
        "time": "~2 min",
        "intro": r"""
**Goal:** watch one answer form layer by layer. The logit lens reads the residual stream after every layer as if it were the
final layer, and shows which next word it would predict.

```
"The capital of France is"  ──► layer 0 … layer 27
                                 │        │
                         lens: top words at each layer   (is ' Paris' there yet?)
```

Nothing is trained and nothing is changed: this is the cheapest way to get a feel for a model.
""",
        "steps": [
            {"tool": "logit_lens", "title": "Follow ' Paris' through the layers",
             "inputs": {"prompt": CAP, "top_k": 5, "target": " Paris", "use_stack": False},
             "why": "One row per layer: the five most likely next words and their probabilities.",
             "look_for": "Early layers guess function words (' only', ' not', ' a'). Layers 17-21 put most weight on blanks "
                         "('____'), as if the model expected a fill-in-the-blank. ' Paris' first leads at layer 22 "
                         "(0.55) and reaches 0.79 at layer 23. The note above the table says the last-layer lens equals the "
                         "real logits exactly (max difference 0): the lens is exact there.",
             "fields": {"prompt": "A factual sentence whose next word is a clear answer.",
                        "top_k": "5 words per layer is enough to see what competes.",
                        "target": "' Paris' with the leading space, how the next word is tokenised; its probability is tracked per layer.",
                        "use_stack": "Off: the plain model, not affected by whatever edits are on your stack."}},
            {"tool": "attention", "title": "Which words does each head look at?",
             "inputs": {"prompt": "The quick brown fox jumps over the lazy dog", "layer": 0, "heads": "all", "use_stack": False},
             "why": "Attention is how words exchange information. Layer 0 is the simplest to read.",
             "look_for": "Each head has a pattern. Try layer 14 and a few heads: some look at the previous word, some at the "
                         "first token (a common 'rest' position), some at specific earlier words.",
             "fields": {"prompt": "Any sentence; a short one with distinct words is easier to read.",
                        "layer": "0: the first layer. Change it to see how patterns differ with depth.",
                        "heads": "all: every head of the layer.",
                        "use_stack": "Off: plain model."}},
            {"tool": "layer_stats", "title": "How big is the residual stream at each layer?",
             "inputs": {"prompt": CAP, "n_texts": 20, "max_tokens": 128, "exclude_first_token": True, "use_stack": False},
             "why": "Sizes matter for every later choice: a steering coefficient of 20 is huge at one layer and tiny at another.",
             "look_for": "Norms grow with depth. Use these numbers to pick a sensible coefficient before you steer.",
             "fields": {"prompt": "Used when no dataset is given.",
                        "n_texts": "20 texts for a stable average.",
                        "max_tokens": "128 tokens per text at most.",
                        "exclude_first_token": "On: the first token has huge, atypical activations that would hide the rest.",
                        "use_stack": "Off: plain model."}},
        ],
        "takeaways": "- The answer is not there from the start: it is assembled over the later layers.\n"
                     "- The lens is a view, not an explanation: a word being top-ranked at a layer does not prove that layer computes it.\n"
                     "- Always check the residual size (layer_stats) before choosing an edit strength.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "heads",
        "title": "10. Which heads and neurons does an answer depend on?",
        "time": "~3 min",
        "intro": r"""
**Goal:** find the parts of the model that push the answer from ' Rome' towards ' Paris' for one prompt.

```
metric M = logit(' Paris') − logit(' Rome')      prompt: "The Eiffel Tower is in the city of"   (M = 7.77)
   ├─ head ablation scan : switch each of the 448 heads off, one at a time, and measure the change in M
   └─ neuron attribution : estimate every MLP neuron's share from one forward + backward pass, then check the top ones for real
```
""",
        "steps": [
            {"tool": "head_ablation_scan", "title": "Switch every head off, one at a time",
             "inputs": {"prompt": EIFFEL, "target": " Paris", "foil": " Rome", "layers": "all", "mode": "zero", "use_stack": False},
             "why": "A direct measurement, not an estimate: each head is really zeroed.",
             "look_for": "Unablated M = 7.77. The biggest effects are in layer 0 (L0H3: -6.17, L0H13: -4.08, L0H2: -3.78), then "
                         "L13H6 (-3.05) and L20H13 (-2.88). Some heads work AGAINST the answer: L2H6 is +2.55 (removing it helps).",
             "fields": {"prompt": "A fact whose answer is a single word.",
                        "target": "The word the model should say.",
                        "foil": "A plausible wrong word; the metric is logit(target) - logit(foil).",
                        "layers": "all: scan every layer.",
                        "mode": "zero: replace the head's output by zeros. (Mean ablation is gentler; try it later.)",
                        "use_stack": "Off: plain model."}},
            {"tool": "neuron_attribution", "title": "Which MLP neurons matter most?",
             "inputs": {"prompt": EIFFEL, "target": " Paris", "foil": " Rome", "layers": "all", "top_k": 10, "verify": True, "use_stack": False},
             "why": "Thousands of neurons per layer are too many to zero one by one; gradient x activation estimates all of them at once.",
             "look_for": "The table lists the estimate and the real change when the neuron is zeroed. Mostly they agree: L7 n79 "
                         "estimated 2.39, real 2.37; L27 n1330 estimated 2.25, real 2.20. Not always: L1 n1898 estimated -1.73 "
                         "but really changed by -0.36. Treat estimates as a shortlist, and trust the verified column.",
             "fields": {"prompt": "The same prompt as the head scan, so the two results can be compared.",
                        "target": "As before.", "foil": "As before.",
                        "layers": "all.", "top_k": "10 neurons with the largest estimated effect.",
                        "verify": "On: zero each listed neuron for real and report the actual change.",
                        "use_stack": "Off: plain model."}},
        ],
        "takeaways": "- Early heads matter a lot for this fact; so do a few late ones. Some heads push the wrong way.\n"
                     "- Estimates from gradients are fast but can be wrong for single items: always read the verified column.\n"
                     "- 'Important for this prompt' is not 'stores the fact': one prompt and one metric only.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "patching",
        "title": "11. Activation patching: where does the answer live?",
        "time": "~3 min",
        "intro": r"""
**Goal:** locate where the fact 'Eiffel Tower → Paris' is carried, by copying activations from the clean run into a corrupt one.

```
clean   "The Eiffel Tower is in the city of" → M = +7.77   (Paris over Rome)
corrupt "The Colosseum is in the city of"    → M = −10.08  (Rome over Paris)
patch layer L, position p of the corrupt run with the clean activation → how much of the answer comes back?
   recovery 0 = still Rome, 1 = fully Paris
```
""",
        "steps": [
            {"tool": "attribution_patching", "title": "Estimate every cell at once",
             "inputs": {"clean": EIFFEL, "corrupt": COLOSSEUM, "target": " Paris", "foil": " Rome", "site": "resid_post",
                        "layers": "all", "use_stack": False, "verify_top": 3},
             "why": "A gradient estimate of the whole layer x position map in one backward pass, then the top cells verified.",
             "look_for": "Top cell: layer 27, position 9 (' of'): estimate 0.91, true patch 1.0. L26 pos 9: 0.79 vs 0.90. "
                         "Careful: L5 pos 4 (' Tower') is estimated at -0.69 but really recovers +0.62: the estimate has the "
                         "WRONG SIGN there. This is why the tool verifies.",
             "fields": {"clean": "The prompt where the model answers correctly.", "corrupt": "The same sentence with the key word swapped.",
                        "target": "The clean answer.", "foil": "The corrupt answer.",
                        "site": "resid_post: the residual stream after each layer.",
                        "layers": "all.", "use_stack": "Off: plain model.",
                        "verify_top": "3 cells are re-checked with a real patch."}},
            {"tool": "activation_patching", "title": "Measure every cell for real",
             "inputs": {"clean": EIFFEL, "corrupt": COLOSSEUM, "target": " Paris", "foil": " Rome", "site": "resid_post",
                        "layers": "all", "use_stack": False},
             "why": "No estimates: each (layer, position) is patched in a real forward pass.",
             "look_for": "Layer 27 at ' of' = 1.000 (it is the last position: patching the final residual stream just copies "
                         "the clean answer). The informative part is the earlier cells at ' Tower' (the word that differs): "
                         "the fact is moved from there to the last position by the middle layers.",
             "fields": {"clean": "As before.", "corrupt": "As before.", "target": "As before.", "foil": "As before.",
                        "site": "resid_post.", "layers": "all.", "use_stack": "Off: plain model."}},
        ],
        "takeaways": "- Patching the last position at the last layer always works: it is a sanity check, not a finding.\n"
                     "- The interesting cells are at the word that differs, in the middle layers.\n"
                     "- Estimates and real patches can disagree, even in sign. Our verification doc (docs/VERIFICATION.md) "
                     "shows both tools match TransformerLens on this pair.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "prune",
        "title": "12. Cut things out: prune weights, skip a layer, edit one weight",
        "time": "~3 min",
        "intro": r"""
**Goal:** learn how much of the model you can remove before the answer breaks. Every edit here is a **stack item**: nothing
is written to the weights, and you can switch an item off or remove it.

```
prompt "The capital of France is" → ' Paris'
 prune small weights ─┐
 skip a part of a layer ─┼─► stack ─► edit_effect: KL(base ‖ edited), does the top word change?
 nudge one weight ─────┘
```
""",
        "steps": [
            {"tool": "stack_weight_mask", "title": "Prune small weights of one layer",
             "inputs": {"param": "model.layers.5.mlp.down_proj.weight", "threshold": 0.03, "invert": False, "rows": "", "cols": "", "label": ""},
             "why": "Magnitude pruning: zero every weight smaller than the threshold.",
             "look_for": "77.2% of the weights in that matrix are below 0.03 (2,427,832 of 3,145,728) and get zeroed.",
             "fields": {"param": "The down-projection of the layer-5 MLP.", "threshold": "|w| < 0.03 is zeroed.",
                        "invert": "Off: zero the small ones.", "rows": "Empty = all rows.", "cols": "Empty = all columns.",
                        "label": "Optional name shown in the stack."}},
            {"tool": "edit_effect", "title": "How far did the output move?",
             "inputs": {"prompt": CAP, "chat": False, "top_k": 10},
             "why": "KL divergence between the plain and the edited model, plus the top words of each.",
             "look_for": "KL 0.21 and the answer is still ' Paris': three quarters of that matrix was not needed for this prompt.",
             "fields": {"prompt": "Same prompt as before.", "chat": "Off: plain text prompt.", "top_k": "10 words to compare."}},
            {"tool": "stack_bypass", "title": "Skip the late MLPs",
             "inputs": {"layers": "20-27", "part": "mlp", "label": ""},
             "why": "Turns the MLP of those layers into an identity. Remove the pruning item first if you want a clean reading.",
             "look_for": "Run edit_effect again: KL 16.0, ' Paris' becomes ' '. For comparison on their own: attention of layers "
                         "10-13 off = KL 0.11 (still Paris); the whole of layer 27 = KL 0.47 (still Paris); the whole of layer 5 = "
                         "KL 2.07 (answer lost).",
             "fields": {"layers": "20-27: the last eight layers.", "part": "mlp: only the MLP, attention stays.",
                        "label": "Optional name."}},
            {"tool": "stack_weight_edit", "title": "Nudge a single weight",
             "inputs": {"param": "model.layers.5.mlp.down_proj.weight", "edits": "0,0,0.05", "label": ""},
             "why": "The smallest edit there is: weight [0, 0] changes by +0.05.",
             "look_for": "Check with edit_effect: one weight barely moves a 1024-wide layer. That is normal.",
             "fields": {"param": "Same matrix as the pruning step.", "edits": "row,col,delta: weight [0,0] increases by 0.05.",
                        "label": "Optional name."}},
        ],
        "takeaways": "- Late MLPs carry the answer here; attention in the middle and the final block are far less critical.\n"
                     "- 77% of the weights of one matrix can go with little visible change on one prompt: one prompt is not the model.\n"
                     "- Every edit is reversible and lives in the stack: remove items between experiments.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "sae",
        "title": "13. Train a sparse autoencoder and browse its features",
        "time": "~6 min",
        "intro": r"""
**Goal:** break one layer's residual stream into thousands of sparse features, check the dictionary is healthy, and read some.

```
corpus_mix texts ─► collect activations (layer 14) ─► train SAE (4096 features, 32 active per token)
                                                          ├─ overview: explained variance, dead / dense features
                                                          └─ browser : top examples per feature
```

The numbers below come from a deliberately small run (400 texts, ~11k tokens): fine for learning the tools, too small for a real dictionary.
""",
        "steps": [
            {"tool": "dataset_builtin", "title": "Get a text corpus (needs internet once)",
             "inputs": {"key": "corpus_mix", "name": "corpus_mix", "samples_per_source": 300},
             "why": "Skip this step if you did lesson 0. A fresh install has only the tiny country_capitals set; corpus_mix mixes wikitext, math, QA and chat text.",
             "look_for": "A dataset named corpus_mix appears in the Data tab.",
             "fields": {"key": "The built-in corpus to download.", "name": "Its name in the library.",
                        "samples_per_source": "300 per source, the same as lesson 0 (running this again replaces the dataset with a fresh download)."}},
            {"tool": "collect_activations", "title": "Record layer-14 activations",
             "inputs": {"dataset": "corpus_mix", "layer": 14, "site": "resid_post", "max_texts": 400, "max_length": 64,
                        "name": "acts_L14"},
             "why": "The SAE trains on stored activations, not on the live model.",
             "look_for": "About 11,000 tokens from 400 texts.",
             "produces": {"type": "acts", "id": 14},
             "fields": {"dataset": "The corpus from the previous step.", "layer": "14: the middle of 28 layers.",
                        "site": "resid_post: the residual stream after the layer.", "max_texts": "400 texts.",
                        "max_length": "64 tokens per text.", "name": "Label in the library."}},
            {"tool": "train_sae", "title": "Train the SAE",
             "inputs": {"acts": 14, "activation": "topk", "expansion": 4, "k": 32, "epochs": 8, "name": "sae_L14"},
             "why": "A dictionary of 1024 x 4 = 4096 features; each token uses at most 32.",
             "look_for": "Finishes in minutes on a laptop.",
             "produces": {"type": "sae", "id": 15},
             "fields": {"acts": "The activations from the previous step (ours: #14; use the id your run printed).",
                        "activation": "topk: exactly k features per token.", "expansion": "4: dictionary = 4 x d_model.",
                        "k": "32 active features.", "epochs": "8 passes over the data.", "name": "Label in the library."}},
            {"tool": "sae_overview", "title": "Is the dictionary healthy?",
             "inputs": {"sae": 15, "acts": 14},
             "why": "Reconstruction quality and counts of dead (never fire) and dense (fire on >1% of tokens) features.",
             "look_for": "Explained variance 0.96 at L0 32. But 913 of 4096 features (22%) are dead and 916 are dense, with "
                         "2267 in the interpretable band. No near-duplicate decoder pairs. Good reconstruction does NOT mean good "
                         "features: dead and dense features are what small data looks like.",
             "fields": {"sae": "The SAE from the previous step (ours: #15).", "acts": "The same activations (ours: #14)."}},
            {"tool": "feature_browser", "title": "Read some features",
             "inputs": {"sae": 15, "acts": 14, "feature": "", "k": 5},
             "why": "Shows the text snippets where a feature fires hardest, and which output words it promotes.",
             "look_for": "Blank 'feature' picks 3 features from the interpretable band. Look for a shared theme in the examples "
                         "before naming a feature; with this little data many are noisy.",
             "fields": {"sae": "As before.", "acts": "As before.",
                        "feature": "Blank: three random interpretable-band features. Or a feature number.",
                        "k": "5 examples per feature."}},
        ],
        "takeaways": "- Explained variance alone is a weak health check; look at dead and dense counts.\n"
                     "- 11k tokens is enough to learn the tools and far too little for a trustworthy dictionary: use tens of thousands of tokens or more.\n"
                     "- The same activations can train transcoders and crosscoders (lessons 5-7).",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "moe",
        "title": "14. Turn a dense model into a Mixture-of-Experts",
        "time": "~6 min",
        "intro": r"""
**Goal:** convert Qwen3-0.6B into an MoE model that gives the same answers, then add and remove experts.

```
dense MLP ──upcycle──► 4 experts (each a copy), router starts at 0 ─► same output as before (checked)
          ──split────► 4 experts (each a quarter of the neurons)
MoE ──add experts──► router rows 0, new expert silent ─► same output
MoE ──remove experts─► smaller model, output changes
```

Converted models are saved under `data/models` and loaded straight away. Router weights are zero at the start, so the
weight viewer shows zeros: that is correct.
""",
        "steps": [
            {"tool": "load_model", "title": "Start from the dense model",
             "inputs": {"source": QWEN, "device": "auto", "dtype": "bfloat16"},
             "why": "Conversion works on the loaded dense model (llama, mistral or qwen3).",
             "look_for": "A confirmation. Loading clears the stack.",
             "fields": {"source": "The dense model.", "device": "auto: the GPU if there is one.", "dtype": "bfloat16: the default."}},
            {"tool": "dense_to_moe", "title": "Upcycle into 4 experts",
             "inputs": {"name": "qwen3-moe-upcycled", "mode": "upcycle", "n_experts": 4, "top_k": 2, "grouping": "contiguous",
                        "noise": 0.0, "seed": 0, "load": True},
             "why": "Copies the MLP into every expert; the output is checked against the source before loading.",
             "look_for": "'EXACT (as expected)': max logit difference 1.7e-05, top-1 agreement 100%. The file is bigger: "
                         "about 1.39B parameters instead of 0.6B.",
             "fields": {"name": "Folder name under data/models.", "mode": "upcycle: full copies of the MLP, so nothing changes.",
                        "n_experts": "4 experts per layer.", "top_k": "2 experts used per token.",
                        "grouping": "Only matters for split.", "noise": "0: exact copies. Raise it to make experts differ.",
                        "seed": "Random seed.", "load": "On: make it the loaded model."}},
            {"tool": "moe_add_experts", "title": "Add an expert",
             "inputs": {"name": "moe-more-experts", "count": 1, "init": "zero", "source_expert": 0, "noise": 0.0, "seed": 0, "load": True},
             "why": "A fifth expert in every layer; its router row is zero, so it cannot change anything yet.",
             "look_for": "Check line: max logit difference 0, top-1 agreement 100%.",
             "fields": {"name": "New folder name.", "count": "1 expert added to EVERY MoE layer.",
                        "init": "zero: the new expert outputs nothing.", "source_expert": "Only for init=copy.",
                        "noise": "Only for init=copy.", "seed": "Random seed.", "load": "On: load it."}},
            {"tool": "moe_remove_experts", "title": "Remove an expert",
             "inputs": {"name": "moe-fewer-experts", "experts": "4", "load": True},
             "why": "Delete expert 4 (and its router rows) from every layer; here that is the one we just added.",
             "look_for": "A smaller model again. Removing a used expert would change the output; compare with generate.",
             "fields": {"name": "New folder name.", "experts": "Expert indices to delete, e.g. '4' or '1,3'.", "load": "On: load it."}},
        ],
        "takeaways": "- Upcycling is exact: a converted model starts identical to the dense one, so training can only improve from there.\n"
                     "- Adding a silent expert is free; removing a used one is not.\n"
                     "- Next lesson: train the router and chosen experts.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "moetrain",
        "title": "15. Train only the router or chosen experts, then bake it in",
        "time": "~5 min",
        "intro": r"""
**Goal:** train just part of an MoE model, look at what changed, and keep the result.

```
targets "experts:20/0,1"   → experts 0 and 1 of layer 20 train, everything else frozen
targets "router:20"        → only the router of layer 20
targets "router:20; experts:20/0,1" → both, in one joint run
          │
          ▼  result = a patch (the weights on disk are untouched)
 stack item ─► edit_effect ─► moe_bake: write the patch into a new model folder
```

In the layer view, queued and applied trainings light up only the router and the experts they touch.
""",
        "steps": [
            {"tool": "load_model", "title": "Start from the dense model",
             "inputs": {"source": QWEN, "device": "auto", "dtype": "bfloat16"},
             "why": "So the conversion starts from a known model.",
             "look_for": "A confirmation.",
             "fields": {"source": "The dense model.", "device": "auto.", "dtype": "bfloat16."}},
            {"tool": "dense_to_moe", "title": "Split into 4 experts",
             "inputs": {"name": "qwen3-moe-split", "mode": "split", "n_experts": 4, "top_k": 4, "grouping": "contiguous",
                        "noise": 0.0, "seed": 0, "load": True},
             "why": "split divides the MLP neurons among the experts, so the model stays about the same size.",
             "look_for": "The check line shows how close the converted model is to the source.",
             "fields": {"name": "Folder name.", "mode": "split: neurons divided among experts.", "n_experts": "4.",
                        "top_k": "4: every token uses all four experts.",
                        "grouping": "contiguous: neighbouring neurons together.", "noise": "0.", "seed": "0.", "load": "On."}},
            {"tool": "train_moe", "title": "Train experts 0 and 1 of layer 20",
             "inputs": {"targets": "experts:20/0,1", "dataset": "country_capitals", "steps": 60, "lr": 0.0001, "batch": 2,
                        "max_len": 96, "balance": 0.01, "max_rows": 500, "seed": 0, "name": "", "add_to_stack": True},
             "why": "Trains only those experts on country -> capital facts and adds the patch to the stack.",
             "look_for": "4,718,592 parameters trained on 62 rows; held-out loss 0.959 -> 0.527. For comparison, the router of "
                         "layer 20 alone (4,096 parameters) went 0.959 -> 0.884, and router + experts 0.959 -> 0.581 in the same 60 steps.",
             "produces": {"type": "moe_patch", "id": 12},
             "fields": {"targets": "experts:20/0,1 = experts 0 and 1 of layer 20. Join several targets with ';'.",
                        "dataset": "A probe set (input -> target); country_capitals is there on a fresh install.",
                        "steps": "60: a short run.", "lr": "1e-4.", "batch": "2.", "max_len": "96 tokens.",
                        "balance": "A small penalty that keeps the router from using one expert only.",
                        "max_rows": "Use at most 500 rows (the set is smaller).", "seed": "0.", "name": "Optional label.",
                        "add_to_stack": "On: the patch is applied right away, as a stack item."}},
            {"tool": "edit_effect", "title": "What did the training change?",
             "inputs": {"prompt": CAP, "chat": False, "top_k": 10},
             "why": "KL between the model without and with the patch.",
             "look_for": "A small KL: the training is narrow. Original weights are restored exactly when you switch the item off.",
             "fields": {"prompt": "A prompt from the training family.", "chat": "Off.", "top_k": "10."}},
            {"tool": "moe_bake", "title": "Write the result into a new model",
             "inputs": {"artifact": 12, "name": "moe-trained"},
             "why": "Merges the patch into the weights and saves a normal Hugging Face folder.",
             "look_for": "'Saved qwen3_moe (596M params)'. Load the folder later with load_model.",
             "fields": {"artifact": "The training result from the previous steps (ours: #12; use your own id).",
                        "name": "Folder name under data/models."}},
        ],
        "takeaways": "- Training a router alone changes little at first: it starts at zero and has few parameters.\n"
                     "- Always read the held-out loss. 62 rows is small, and 60 steps proves the mechanism, not a better model.\n"
                     "- You can queue several trainings: compatible MoE runs are merged into one joint run.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "weightdiff",
        "title": "16. How different are two models? Chat vs Base",
        "time": "~2 min",
        "intro": r"""
**Goal:** see where fine-tuning changed Qwen3-0.6B's weights, without running a single prompt.

```
Qwen3-0.6B (chat)  vs  Qwen3-0.6B-Base   ──► relative change per tensor
```
""",
        "steps": [
            {"tool": "weight_diff", "title": "Compare the weights",
             "inputs": {"other": "Qwen/Qwen3-0.6B-Base"},
             "why": "Needs to download the other model once (about 1.2 GB).",
             "look_for": "The most-changed tensors are the attention key projections in the middle layers: L17 k_proj 18.8%, "
                         "L15 18.75%, L16 18.5%, L18 18.5%. Look at how the change spreads across layers and tensor types.",
             "fields": {"other": "The model to compare with the loaded one."}},
        ],
        "takeaways": "- A large weight change is not the same as a large behaviour change: check with snapshots or circuits.\n"
                     "- Run this first when you meet a fine-tuned model: it tells you where to look.",
    },
]


# ---- 17. can a judge be trusted: ordinary cases, trick cases, histogram, retraining -----------------------------------
_CAL = {"text_column": "reply", "prompt_column": "prompt", "label_column": "label", "labels": "structured, unstructured",
        "case_column": "case"}
_CAL_WHY = {"text_column": "The column holding the reply to classify.", "prompt_column": "The demo files have none, so it is ignored.",
            "label_column": "The column with your own label.", "labels": "Two labels, the A side of the vector first.",
            "case_column": "'case' marks each row plain or trick, so results are shown for each."}
_DIR = {"source": "two datasets", "layer": 14, "site": "resid_post", "position": "mean", "max_rows": 64}
_DIR_WHY = {"source": "Two plain text sets: one per side.", "layer": "14, the tool's default middle layer.",
            "site": "The running state after the layer.", "position": "Average over the reply's tokens.",
            "max_rows": "All 64 rows of each set."}

LESSONS_MORE.append({
    "id": "judge",
    "title": "17. Can you trust your judge? Ordinary cases, trick cases, and a fix",
    "time": "~3 min",
    "intro": r"""
**Goal:** a direction can look perfect and still judge the wrong thing. You will build a "structured reasoning" judge from
obvious examples, test it on look-alikes, and fix it.

```
plain:  ordered steps                    vs   mumbling
trick:  a valid chain written as prose   vs   numbered lines that lead nowhere
```

A judge that only learned "has numbered steps" gets the trick cases wrong.
""",
    "steps": [
        {"tool": "judge_demo_data", "title": "Make the demo examples", "inputs": {"n": 60, "seed": 0},
         "why": "Training sets without labels, plus a validation and a test file with labels and a plain / trick column.",
         "look_for": "Four datasets (judge_plain_a/b, judge_mixed_a/b) and two files (judge_demo_val.csv, judge_demo_test.csv).",
         "fields": {"n": "60 plain examples per label in each file, plus 20 trick ones.", "seed": "Same seed, same examples."}},
        {"tool": "make_direction", "title": "Build a vector from obvious examples only",
         "inputs": {**_DIR, "dataset_a": "judge_plain_a", "dataset_b": "judge_plain_b", "name": "judge_plain"},
         "why": "The average activation of structured replies minus that of unstructured ones.",
         "look_for": "Best-threshold accuracy 1.00: on its own training examples it looks perfect. That proves little.",
         "produces": {"type": "vector", "id": 79},
         "fields": {**_DIR_WHY, "dataset_a": "Obvious structured replies.", "dataset_b": "Obvious unstructured replies.",
                    "name": "So you can find it again."}},
        {"tool": "judge_calibration", "title": "Ordinary cases, then trick cases",
         "inputs": {"file": "judge_demo_val.csv", "judge": "direction", "direction": "vector:79", **_CAL},
         "why": "The same vector against your labels, split by case.",
         "look_for": "In the case table plain is 100% but trick is 57%, with only 29% of the unstructured tricks found: "
                     "numbered nonsense passes. In the histogram, the examples on the wrong side of the dashed cut-off "
                     "are the failures an overall 89% would hide.",
         "fields": {**_CAL_WHY, "file": "The validation file.", "judge": "Judge with a direction.",
                    "direction": "The vector from the previous step."}},
        {"tool": "make_direction", "title": "Retrain with trick cases included",
         "inputs": {**_DIR, "dataset_a": "judge_mixed_a", "dataset_b": "judge_mixed_b", "name": "judge_mixed", "more_layers": "8,20"},
         "why": "A quarter of each training set is now tricks. Layers 8 and 20 are saved from the same pass.",
         "look_for": "Three vectors. The note says d' is best at layer 20; the next step checks whether that layer judges best.",
         "produces": {"type": "vector", "id": 80},
         "fields": {**_DIR_WHY, "dataset_a": "Structured, a quarter as prose.", "dataset_b": "Unstructured, a quarter numbered.",
                    "name": "A second family of vectors.", "more_layers": "Two more layers to choose from."}},
        {"tool": "judge_pick_vector", "title": "Choose the layer on the validation file",
         "inputs": {"file": "judge_demo_val.csv", "vectors": "judge_plain, judge_mixed", **_CAL},
         "why": "Each vector is scored by cross-validation and ranked by its weakest label / case group.",
         "look_for": "judge_mixed_L8 gets 100% on every group. L20, which d' preferred, gets 70% on unstructured tricks, and "
                     "L14 only 35%: retraining alone was not enough, the layer mattered.",
         "fields": {**_CAL_WHY, "file": "The validation file: choosing is done here.",
                    "vectors": "Every saved vector whose name contains either of these."}},
        {"tool": "judge_calibration", "title": "Report on examples you did not choose on",
         "inputs": {"file": "judge_demo_test.csv", "judge": "direction", "direction": "vector:80", **_CAL},
         "why": "Picking the best of several vectors flatters it, so the number to report comes from the other file.",
         "look_for": "Plain and trick both 100%. These are templated sentences, so real model replies will be harder: "
                     "hand-label some and run this again before trusting the judge.",
         "fields": {**_CAL_WHY, "file": "The test file, not used for choosing.", "judge": "Judge with a direction.",
                    "direction": "The layer 8 vector from the retraining step (the first one it saved)."}},
    ],
    "takeaways": "- Perfect accuracy on training-like examples says little; test look-alikes on purpose.\n"
                 "- Look at results by case, not only the total.\n"
                 "- Choose layers on a validation file, not by d' and not on the test file.",
})


# ----------------------------------------------------------------------------------------------------------------
# Vision-language lesson. The lesson list has no per-model conditions, so the intro says what it needs; the numbers are not
# quoted because it was not measured on a particular VLM: the look_for lines say what to check, not what you will get.
_VQ = "<image>\nWhat color is the circle? Answer in one word."
LESSONS_MORE.append({
    "id": "vision",
    "title": "Look inside a vision-language model",
    "time": "~4 min",
    "intro": r"""
**Needs a vision-language model** (e.g. a LLaVA or Qwen-VL checkpoint loaded in the Model tab); with a text-only model these steps
stop with an error that says so, and nothing else in the app is affected.

**Goal:** follow one picture through the model, then break part of the vision encoder and see the answer change.

```
set_image         → the picture every <image> in a prompt stands for
image_attention   → which patches does the answering token look at?
patch_activations → how big are the vision encoder's per-patch vectors?
patch_trajectory  → where does one patch go, block by block and layer by layer?
stack_add (zero)  → switch the vision attention outputs off
generate          → ask again: is the answer still right?
```

The example file `shapes.png` ships with the app (pick it in the upload list, or upload your own picture of a coloured circle and
use its name; the question assumes there is a circle).
""",
    "steps": [
        {"tool": "set_image", "title": "Set the picture",
         "inputs": {"file": "shapes.png"},
         "why": "Every tool that sees an <image> token now uses this picture.",
         "look_for": "The picture is drawn, with the number of image tokens and the patch grid (rows x columns).",
         "fields": {"file": "An uploaded image or a local path. Empty clears the image."}},
        {"tool": "image_attention", "title": "Which patches does the answer look at?",
         "inputs": {"prompt": _VQ, "chat": True, "layer": -1, "heads": "mean", "query": -1, "use_stack": False},
         "why": "The last token is where the answer is produced; its attention over the image patches shows where it reads from.",
         "look_for": "A heat map over the picture and the % of attention per patch. Check whether the bright patches sit on the circle. "
                     "Try another layer: attention is often diffuse early and more focused later.",
         "fields": {"prompt": "The question, with <image> where the picture goes. Short answers keep the last token meaningful.",
                    "chat": "On: wrap in the chat template, as the model is normally used.",
                    "layer": "-1 = the last decoder layer. Try a middle layer too.",
                    "heads": "mean = average over all heads.",
                    "query": "-1 = the last token of the formatted prompt, the one that predicts the first answer word.",
                    "use_stack": "Off: the plain model."}},
        {"tool": "patch_activations", "title": "How large are the patch vectors?",
         "inputs": {"prompt": _VQ, "chat": True, "site": "vis_resid_post", "layer": -1, "unit": -1, "use_stack": False},
         "why": "A look at the vision encoder itself, before the language model reads anything.",
         "look_for": "A map of the size (norm) of each patch's vector in the last vision block. A few patches are often much larger "
                     "than the rest: note whether they are on the circle or on the background.",
         "fields": {"prompt": "The same prompt as before.", "chat": "On, as before.",
                    "site": "vis_resid_post: the residual stream after a vision-encoder block.",
                    "layer": "-1 = the last vision block.",
                    "unit": "-1 = the norm of the whole vector; a number draws that one coordinate.",
                    "use_stack": "Off: the plain model."}},
        {"tool": "patch_trajectory", "title": "Follow single patches through the model",
         "inputs": {"patches": "", "prompt": _VQ, "chat": True, "into_lm": True, "use_stack": False, "compare_stack": False},
         "why": "One patch at a time: how it differs from the rest of the picture after every vision block, then at its image token in the language model.",
         "look_for": "Paths above the vision blocks and above the layers, with the patches outlined on the picture. See at which block they drift apart.",
         "fields": {"patches": "Blank = 4 far-apart patches. Or 'row,col; row,col', or a box 'r0-r1,c0-c1'.", "prompt": "The same prompt as before.",
                    "chat": "On, as before.", "into_lm": "On: also follow them through the language model.",
                    "use_stack": "Off: the plain model.", "compare_stack": "Off: nothing is in the stack yet."}},
        {"tool": "stack_add", "title": "Switch off the vision attention outputs",
         "inputs": {"kind": "zero", "layers": "0-5", "site": "vis_attn_out", "positions": "all", "dims": "", "label": "no vision attn 0-5"},
         "why": "Zeroing the attention output of the first vision blocks removes what patches learn from each other there.",
         "look_for": "The edit appears in the stack panel. It stays on until you remove it, so remove it afterwards.",
         "fields": {"kind": "zero: replace the activations by zeros (all dims when 'dims' is blank).",
                    "layers": "0-5: the first six vision-encoder blocks (vision site layers count vision blocks, not decoder layers).",
                    "site": "vis_attn_out: the attention output inside a vision block.",
                    "positions": "all.", "dims": "Blank = every dimension.",
                    "label": "A name for the stack item."}},
        {"tool": "generate", "title": "Ask again with the edit on",
         "inputs": {"prompt": _VQ, "max_new_tokens": 8, "chat": True, "compare_base": True},
         "why": "compare_base also runs the plain model, so you see the answer with and without the edit side by side.",
         "look_for": "Does the edited answer differ from the plain one (a wrong colour, or no sensible answer)? If it does not, "
                     "try more blocks (e.g. 0-11), or zero vis_mlp_out instead.",
         "fields": {"prompt": "The same question.", "max_new_tokens": "Short: the answer is one word.",
                    "chat": "On, as before.", "compare_base": "On: also generate with the stack switched off."}},
    ],
    "takeaways": "- image_attention shows where the language model reads the picture; patch_activations shows the vision encoder's own state.\n"
                 "- Vision sites (vis_*) use vision-block numbers for 'layers', not decoder layers.\n"
                 "- Remove the stack item when you are done: it changes every later run, including other lessons.",
})

# Image-diffusion lesson. Like the vision lesson it needs its own model; numbers are not quoted, so the look_for lines say what to check.
_RUN = {"seed": 0, "steps": 20, "scheduler": "ddim"}
_RUN_F = {"seed": "0: the same noise every time, so runs can be compared.", "steps": "20 denoising steps.",
          "scheduler": "ddim: works well with few steps."}
LESSONS_MORE.append({
    "id": "diffusion",
    "title": "Look inside an image diffusion UNet",
    "time": "~5 min on a GPU",
    "intro": r"""
**Needs the small DDPM UNet** `google/ddpm-cifar10-32` (the first step loads it, replacing the model you have loaded; it needs
`pip install interpretability-workbench[diffusion]` and, the first time, internet). Load your language model again afterwards.

**Goal:** watch a picture appear out of noise, look inside one block, then cut the finest skip connections in the late steps only.

```
noise ──► UNet (down ─ middle ─ up, skips across) ──► a little less noise ──► … 20 times ──► picture
```
""",
    "steps": [
        {"tool": "load_model", "title": "Load the UNet",
         "inputs": {"source": "google/ddpm-cifar10-32", "device": "auto", "dtype": "float32"},
         "why": "A 32x32 unconditional picture model, small enough to run many times.",
         "look_for": "The model view changes to a U, with 28 units.",
         "fields": {"source": "The Hugging Face repo id.", "device": "auto: the GPU if there is one.",
                    "dtype": "float32: image UNets run in full precision here."}},
        {"tool": "denoise", "title": "Make a few pictures",
         "inputs": dict(_RUN, n_images=4, compare_stack=True),
         "why": "This is the run the other views look at.",
         "look_for": "Four small blurry-but-recognisable CIFAR-like pictures.",
         "fields": dict(_RUN_F, n_images="4 pictures in one batch.",
                        compare_stack="No effect yet: the Stack is empty.")},
        {"tool": "step_lens", "title": "When does the picture form?",
         "inputs": dict(_RUN, show=8),
         "why": "x0 is the clean picture the model already expects at that step.",
         "look_for": "Find the step from which the x0 picture hardly changes any more; the curve drops towards 0.",
         "fields": dict(_RUN_F, show="8 steps, first and last included.")},
        {"tool": "feature_maps", "title": "Look inside a top-level up block",
         "inputs": {"layer": 25, "site": "block_out", "step": -1, "k": 12, "use_stack": True},
         "why": "Unit 25 is in the last, full-size part of the up path.",
         "look_for": "Some channels follow outlines or colour areas of the picture, others look like noise.",
         "fields": {"layer": "25: the first 32x32 unit of the up path.", "site": "block_out: what the unit passes on.",
                    "step": "-1: the last step.", "k": "The 12 strongest channels.", "use_stack": "On (the Stack is empty)."}},
        {"tool": "stack_add", "title": "Cut the finest skips, late steps only",
         "inputs": {"kind": "zero", "layers": "25-27", "site": "skip_in", "positions": "all", "dims": "", "steps": "10-19",
                    "label": "no top skips, late"},
         "why": "Skip connections carry detail from the down path to the up path.",
         "look_for": "The edit appears in the Stack panel with its steps.",
         "fields": {"kind": "zero.", "layers": "25-27: the three 32x32 up units.", "site": "skip_in: only the skip part of their input.",
                    "positions": "all.", "dims": "Blank = every channel.", "steps": "10-19: the second half of the 20 steps.",
                    "label": "A name for the item."}},
        {"tool": "denoise", "title": "Compare with the plain model",
         "inputs": dict(_RUN, n_images=4, compare_stack=True),
         "why": "Same noise, with and without the edit.",
         "look_for": "The edited pictures turn into coloured noise: without the full-size skips the late steps no longer remove "
                     "the noise. Then try steps 0-9 in the edit and compare.",
         "fields": dict(_RUN_F, n_images="4, as before.", compare_stack="On: also make the plain pictures.")},
        {"tool": "block_scan", "title": "Which skips matter, and when?",
         "inputs": dict(_RUN, part="skip", step_groups=4),
         "why": "Remove your Stack item first, so the scan measures the plain model.",
         "look_for": "Bright cells: the unit and steps whose skip changes the picture most.",
         "fields": dict(_RUN_F, part="skip: zero one unit's skip at a time.", step_groups="4 groups of 5 steps.")},
    ],
    "takeaways": "- The loop runs the same UNet many times; an edit can act in some steps only.\n"
                 "- One seed is one example: repeat with another seed before concluding anything.\n"
                 "- Remove the Stack item and load your language model again before other lessons.",
})
