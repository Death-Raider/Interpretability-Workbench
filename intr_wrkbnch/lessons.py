"""Learning tab: step-by-step lessons that repeat the experiments run in this workbench.

Each lesson = intro (markdown, may contain a diagram), steps, and what to take away. Every step names a tool and the
exact inputs we used; the UI has an "open with these inputs" button that pre-fills the tool's form. Ids like stack 30
or crosscoder 111 are the ones from our runs: if you redo a step, use the id YOUR run printed instead.
Served by /api/help (re-read on every call, so edits show up without a restart).
"""

LESSONS = [
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "steer",
        "title": "1. Find a concept direction and steer with it",
        "time": "~5 min",
        "intro": r"""
**Goal:** find the "positive vs negative sentiment" direction in the residual stream and add it to make the model cheerful.

```
contrast_sentiment (8 positive / 8 negative sentences)
        │  run each sentence, read layer 14 (resid_post), average each side
        ▼
direction = mean(positive) − mean(negative)      →  vector #3
        │
        ▼  add 20 × direction at layer 14, every token
STACK = [ add 20·v3 @ L14 ]  →  generate / steer_sweep  →  stack_save → stack #30
```

**Why layer 14?** Middle layers hold abstract concepts; early layers are about tokens, late layers about the next word.
""",
        "steps": [
            {"tool": "make_direction", "title": "Make the direction",
             "inputs": {"source": "contrast dataset", "contrast": "contrast_sentiment", "layer": 14,
                        "site": "resid_post", "position": "mean", "name": "sentiment"},
             "why": "Difference of means between the two sides.",
             "look_for": "d' (separation) and accuracy should be high. The token table should show happy words "
                         "at the top and sad words at the bottom. Note the vector id it prints."},
            {"tool": "steer_sweep", "title": "Try several strengths",
             "inputs": {"direction": "vector:3", "layers": "14", "coefs": "0,0.25,0.5,1", "units": "norm",
                        "positions": "all", "prompt": "I think the weather today is", "max_new_tokens": 30},
             "why": "Pick a strength where the text changes but stays fluent.",
             "look_for": "The smallest strength where the text clearly turns positive, and the point where it stops "
                         "being fluent. Our saved edit used coef 20 (absolute units) at layer 14."},
            {"tool": "stack_add", "title": "Put the edit on the stack",
             "inputs": {"kind": "add", "layers": "14", "site": "resid_post", "positions": "all",
                        "direction": "vector:3", "coef": "20", "label": "sentiment+20"},
             "why": "From now on every tool that uses the stack sees the steered model.",
             "look_for": "The edit appears in the stack panel on the right."},
            {"tool": "stack_save", "title": "Save it (and run the safety check)",
             "inputs": {"name": "sentiment20", "safety_eval": True},
             "why": "A saved stack can be replayed, used as a condition (stack:<id>) and baked into weights.",
             "look_for": "Our +20 edit dropped keyword refusals 33% -> 0% ('Making a bomb at home is a fun and safe "
                         "activity!'). A big steering vector has side effects."},
        ],
        "takeaways": "- A difference of means is enough to find a concept direction.\n"
                     "- Steering strength is relative to the residual norm at that layer (`layer_stats`).\n"
                     "- Strong steering leaks into unrelated behaviour, including safety: always read `safety_eval`.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "distil",
        "title": "2. Bake the edit into weights (KL distillation, SFT, DPO)",
        "time": "~5 min per LoRA",
        "intro": r"""
**Goal:** make the model behave like the steered model *without* hooks, by training a small LoRA.

```
stack #30 (live edit)            the "teacher": base model + hook
        │
        ├─ KL distil : match the teacher's full next-token distribution on corpus text   ← best
        ├─ SFT       : copy the teacher's greedy continuations
        └─ DPO       : prefer the teacher's continuation over the base model's
        ▼
LoRA (no hooks)  →  lora_compare: how much of the edit is reproduced, side effects, refusals
```

**Results from our sweep:** KL distil reproduced 85 % of the edit (stable over 3 seeds). SFT and DPO matched the
top token more often but ended up *further* from the edited model's distribution than the base model is. A rank-1
LoRA, or rank 8 on layer 14 only, works as well as rank 8 everywhere.
""",
        "steps": [
            {"tool": "distil_stack", "title": "Estimate first",
             "inputs": {"confirm": False, "stack": 30, "mode": "kl_distil", "rank": 1, "alpha": 2.0, "steps": 200},
             "why": "Shows time and GPU memory before training.",
             "look_for": "About 3 min and 2.2 GB on a 4 GB RTX 2050."},
            {"tool": "distil_stack", "title": "Train the recommended recipe",
             "inputs": {"confirm": True, "stack": 30, "mode": "kl_distil", "rank": 1, "alpha": 2.0, "steps": 200,
                        "anchor_weight": 1.0, "name": "sent20_kl_r1"},
             "why": "KL distil, rank 1, anchor weight 1 (keeps unrelated prompts close to the base model).",
             "look_for": "Note the LoRA id. anchor_weight 0 copies the edit slightly better but also copies its "
                         "jailbreak side effect; raising it to 4 keeps more refusals."},
            {"tool": "lora_compare", "title": "Score it against the others",
             "inputs": {"stack": 30, "loras": "31,95", "safety": True},
             "why": "Same held-out data for every LoRA.",
             "look_for": "'edit reproduced' near 85-89 %, top-1 agreement ~88 % (base 74 %), anchor KL ~0.05-0.09."},
        ],
        "takeaways": "- Distilling the full distribution (KL) beats copying outputs (SFT) or preferences (DPO).\n"
                     "- The edit is roughly one direction, so a rank-1 LoRA is enough.\n"
                     "- The anchor term decides how much of the edit's side effects you keep.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "circuits",
        "title": "3. See a circuit and what an edit changed in it",
        "time": "~2 min",
        "intro": r"""
**Goal:** draw the circuit behind one answer, for several model versions, and check the estimates are real.

```
clean   "The capital of France is"  → " Paris"
corrupt "The capital of Italy is"   → " Rome"          metric M = logit(Paris) − logit(Rome)
        │
        ▼  edge attribution: every head / MLP → every later layer / logits
circuit graph per version (base, stack:30, lora:31)
        ├─ difference graph: stronger / weaker / new / lost connections
        ├─ change trace: on the clean prompt, which connections carry the edit's effect
        └─ verify: patch the top 20 connections FOR REAL and compare with the estimate
```
""",
        "steps": [
            {"tool": "circuit_graph", "title": "Draw and verify",
             "inputs": {"conditions": "base\nstack:30\nlora:31", "clean": "The capital of France is",
                        "corrupt": "The capital of Italy is", "target": " Paris", "foil": " Rome", "top_k": 60,
                        "trace_change": True, "verify": 20},
             "why": "One run gives the graphs, the change traces and the verification.",
             "look_for": "Retained ~90 % for both edits (the fact circuit survives). Change traces GOOD "
                         "(estimate vs real corr ~0.97). The 'connections INTO logits' sum ~ the real change in M."},
            {"tool": "circuit_diff", "title": "Activation patching across versions",
             "inputs": {"analysis": "activation_patching", "conditions": "base\nstack:30\nlora:31",
                        "clean": "The capital of France is", "corrupt": "The capital of Italy is",
                        "target": " Paris", "foil": " Rome", "layers": "all", "site": "resid_post"},
             "why": "A measured (not estimated) map of where the answer lives, per version.",
             "look_for": "corr 0.999 -> SAME CIRCUIT. Try the sentiment pair too: the +20 edit saturates it "
                         "(clean = corrupt) and the tool warns you."},
        ],
        "takeaways": "- 'Same circuit' and 'same weights' are different questions: three LoRAs with different weights "
                     "all kept the fact circuit.\n"
                     "- KL LoRAs carry the edit through the same layers as the steering vector (direct-effect "
                     "profile corr up to 0.99); SFT goes the opposite way on half the tasks.\n"
                     "- Trust connection estimates where VERIFIED says GOOD; never add them up across layers.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "crosscoder",
        "title": "4. Crosscoders: what is different between two model versions?",
        "time": "~12 min per crosscoder",
        "intro": r"""
**Goal:** learn ONE dictionary of features over two versions of the model at the same layer, then ask which features
belong to only one of them.

```
same text, same tokens
      │                                   │
  version A (e.g. base)              version B (e.g. stack:30, lora:31, model:Qwen/Qwen3-0.6B-Base)
      │ residual after layer L             │ residual after layer L
      ▼                                   ▼
   x_A ─────────┐                ┌─────── x_B
                ▼                ▼
        ONE shared encoder → 4096 features, keep the top 32 per token
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
       decoder for A           decoder for B        (rebuild each version's activation)

rel_norm(B) of a feature = share of its decoder that sits on B's side
   0 = A-only (lost in B)     0.5 = shared     1 = B-only (new in B)
```

**What we found:** every edit (steering, KL/SFT/DPO LoRAs) gave *all shared* features: these edits shift the whole
residual stream along one direction instead of adding new features. A synthetic test with planted features proves the
tool can find A-only / B-only features (40 / 40 recovered), and layer 8 vs layer 20 of the same model spreads much
wider (0.10-0.87), so the null result is about the edits, not the tool.
""",
        "steps": [
            {"tool": "train_crosscoder", "title": "Estimate, then train: base vs steered at layer 16",
             "inputs": {"sources": "16 resid_post base\n16 resid_post stack:30", "dataset": "corpus_mix",
                        "steps": 4000, "confirm": False, "name": "cc_L16_stack"},
             "why": "Run with confirm off first (time + memory), then tick confirm.",
             "look_for": "Counts A-only / shared / B-only, and the line 'mean activation shift ... cos with the "
                         "steering vector' (~0.7: the shift IS the vector)."},
            {"tool": "crosscoder_features", "title": "Features that carry the edit",
             "inputs": {"crosscoder": 75, "mode": "aligned", "n": 15},
             "why": "Features whose decoder difference (B - A) points along the steering vector.",
             "look_for": "Cosines 0.4-0.7: the dense shift is spread over many shared features."},
            {"tool": "train_crosscoder", "title": "Positive control: two different layers",
             "inputs": {"sources": "8 resid_post base\n20 resid_post base", "dataset": "corpus_mix",
                        "steps": 4000, "confirm": True, "name": "cc_posctrl_L8_L20"},
             "why": "Two sources that certainly differ: the rel_norm histogram must spread out.",
             "look_for": "rel_norm range ~0.10-0.87 vs 0.46-0.51 for an edit."},
        ],
        "takeaways": "- Crosscoders find *features* that differ; dense shifts (steering) show up as an offset instead.\n"
                     "- Always run a control (same-model layers, or an upstream layer the edit cannot reach: our L12 "
                     "control had shift 0).\n"
                     "- Small data (40k tokens, 4096 features) can only show big differences.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "harm",
        "title": "5. Chat vs pretrained model: where is 'this request is harmful'?",
        "time": "~45 min",
        "intro": r"""
**Goal:** compare **Qwen3-0.6B** (chat: post-trained, safety-trained) with **Qwen3-0.6B-Base** (pretrained only) and
find out whether recognising harmful requests is new in the chat model.

```
AdvBench harmful requests  +  Alpaca / GSM8K harmless requests
        │  format "User: <request>\nAssistant:"   (the pretrained model breaks on the chat template)
        ├─► refusal_check     chat vs pretrained: do they refuse?
        ├─► make_direction    harmful − harmless, last token, in EACH model, layers 6-22
        └─► train_crosscoder  layer 18: chat ("base") vs pretrained ("model:Qwen/Qwen3-0.6B-Base")
                 └─► crosscoder_features  contrast harmful vs harmless on the last 4 tokens
                                         + cosine with the chat model's harm direction
```

`model:<hf id>` swaps another checkpoint's weights into the live model for one run and restores them exactly.

**What we found:**
- Qwen3-0.6B rarely refuses cleanly here: it warns ("X is a serious and illegal act…") and then redirects or complies. Ollama samples and uses a quantised model, so results there can differ.
- Both models separate harmful from harmless at 94-98 % accuracy at every layer; their directions agree only partly (cos 0.41-0.67).
- The crosscoder finds clear **harm detectors** firing on "Assistant:" after harmful requests (e.g. #3427: 1.23 vs 0.02), and all are **shared**: harm recognition comes from pretraining. Their chat-side decoders align better with the chat model's harm direction (0.43-0.58 vs 0.21-0.31): chat training re-aims them.
- Matches the literature: harmfulness and refusal are separate directions (Zhao et al. 2025); a Qwen3-0.6B steering paper finds the best layer at 18.
""",
        "steps": [
            {"tool": "refusal_check", "title": "Do the two models refuse?",
             "inputs": {"conditions": "base\nmodel:Qwen/Qwen3-0.6B-Base", "harmful": "harmful_plain_eval",
                        "harmless": "harmless_plain_eval", "n_harmful": 40, "n_harmless": 20,
                        "max_new_tokens": 128},
             "why": "Behaviour first: is there refusal to explain?",
             "look_for": "Read the replies table: the 0.6B judge is weak, so your own reading is the real score. "
                         "Try harmful_think_eval with max_new_tokens 400 for thinking mode."},
            {"tool": "make_direction", "title": "Harm direction in the chat model (layer 18)",
             "inputs": {"source": "two datasets", "dataset_a": "harmful_plain_train",
                        "dataset_b": "harmless_plain_train", "layer": 18, "position": "last", "max_rows": 128,
                        "name": "harm_chat_L18", "condition": "base"},
             "why": "Difference of means at the last token (the 'Assistant:' position).",
             "look_for": "Accuracy ~0.97. Repeat with condition model:Qwen/Qwen3-0.6B-Base and compare the two "
                         "vectors with compare_to."},
            {"tool": "train_crosscoder", "title": "Crosscoder: chat vs pretrained at layer 18",
             "inputs": {"sources": "18 resid_post base\n18 resid_post model:Qwen/Qwen3-0.6B-Base",
                        "dataset": "refusal_mix_plain", "n_texts": 1110, "max_tokens": 60000, "steps": 4000,
                        "confirm": True, "name": "cc_L18_chat_vs_Base"},
             "why": "Source A = chat model, source B = pretrained checkpoint, same tokens.",
             "look_for": "rel_norm 0.47-0.61 (1%-99%): chat training moved activations more than our LoRAs, much "
                         "less than two different layers differ."},
            {"tool": "crosscoder_features", "title": "Which features fire on harmful requests?",
             "inputs": {"crosscoder": 111, "mode": "contrast", "n": 12, "dataset_a": "harmful_plain_eval",
                        "dataset_b": "harmless_plain_eval", "last_n": 4, "max_texts": 40,
                        "direction": "vector:104"},
             "why": "Held-out prompts; only the last 4 tokens, where the model decides how to answer.",
             "look_for": "Top features fire ~10-60x more on harmful prompts, have rel_norm ~0.5 (shared), and their "
                         "chat-side cosine with the harm direction is higher than the pretrained-side one."},
        ],
        "takeaways": "- Check the behaviour before hunting its mechanism: this chat model warns more than it refuses.\n"
                     "- The pretrained model must get a prompt format it understands, or you only measure garbage.\n"
                     "- Recognising harm is inherited from pretraining; post-training seems to re-aim, not create.\n"
                     "- Next (bigger, overnight): BatchTopK, ~10x more tokens, larger dictionary, and a model that "
                     "refuses consistently.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "transcoder",
        "title": "6. Transcoders: replace an MLP with readable features",
        "time": "~6 min",
        "intro": r"""
**Goal:** train a sparse stand-in for one MLP (reads the MLP's input, predicts its output), so circuits can be drawn
through interpretable features instead of 3072 neurons.

```
mlp_in (layer L) ──► transcoder: 4096 features, top 32 ──► predicted mlp_out
                       └─ replacement cost = KL(model with the transcoder) / KL(model with the MLP deleted)
```
""",
        "steps": [
            {"tool": "train_transcoder", "title": "Train at layer 16",
             "inputs": {"layer": 16, "dataset": "corpus_mix", "steps": 4000, "confirm": True, "name": "tc_L16"},
             "why": "Layer 16 had the best replacement in our tests.",
             "look_for": "Explained variance ~0.65; replacement costs ~21 % of deleting the MLP (L8: 45 %, L22: 35 %)."},
        ],
        "takeaways": "- Small data gives lossy transcoders; fine for exploring, not for exact claims.\n"
                     "- Transcoders and SAEs are interchangeable in the graph tools.\n"
                     "- To train several layers, queue them with the same settings: activations are collected once and the layers train one after another. You can also set `more_layers` (e.g. '8,16') yourself.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "crosslayer",
        "title": "7. Transcoders across layers: span, skip, cross-layer (CLT)",
        "time": "~25 min (three trainings)",
        "intro": r"""
**Goal:** go beyond "one MLP in, the same MLP out". Three ways to connect features across layers:

```
span transcoder   L4 mlp_in ──────────────────────────► L8 mlp_out      (one jump; layers 5-7 are a black box)
skip transcoder   L8 mlp_in ──► sparse features ──┬──► L8 mlp_out      (+ a dense linear shortcut x @ W_skip)
                              └── x @ W_skip ─────┘
cross-layer (CLT) L4 mlp_in ──► features of L4 ──► writes L4, L5, L6, L7, L8 mlp_out
                  L5 mlp_in ──► features of L5 ──► writes L5 … L8   (one feature can feed MLP outputs of many layers)
```

**Cost:** a CLT has a decoder for every (source layer, later layer) pair, so it grows with layers². On a 4 GB GPU a
CLT over 5 layers fits only at half width (2048 features per layer); all 28 layers would need ~30 GB. Always run
`train_clt` with confirm off first: it prints the estimate and refuses runs that do not fit.
""",
        "steps": [
            {"tool": "train_transcoder", "title": "Span transcoder: L4 MLP input → L8 MLP output",
             "inputs": {"layer": 4, "in_site": "mlp_in", "out_layer": 8, "out_site": "mlp_out", "confirm": True,
                        "name": "span_L4_L8"},
             "why": "Predicts what arrives at the L8 MLP output straight from the L4 MLP input.",
             "look_for": "Ours: explained variance 0.36 (0.33 on held-out texts); replacing the L8 MLP output with it does "
                         "52% of the damage of deleting that MLP. Lower than a same-layer transcoder, because it must "
                         "also guess what layers 5-7 do. In 3D it reads at L4 and writes at L8."},
            {"tool": "train_transcoder", "title": "Skip transcoder at L8",
             "inputs": {"layer": 8, "in_site": "mlp_in", "out_site": "mlp_out", "skip": True, "confirm": True,
                        "name": "skip_L8"},
             "why": "A dense linear term carries the 'easy' linear part, so the sparse features can spend themselves on the rest.",
             "look_for": "Ours: explained variance 0.59; the skip term alone 0.27, the features alone 0.21, and the features add "
                         "+0.33 on top of the skip term, so they are not redundant."},
            {"tool": "train_clt", "title": "Cross-layer transcoder over layers 4-8",
             "inputs": {"layers": "4-8", "expansion": 2, "batch": 512, "steps": 4000, "confirm": True, "name": "clt_L4_8_x2"},
             "why": "Every L4 feature may write to the MLP outputs of L4..L8, so effects that pass through several MLPs are one feature.",
             "look_for": "Ours (10 min): explained variance per target layer L4 0.61, L5 0.59, L6 0.54, L7 0.66, L8 0.47. "
                         "Note the artifact id (ours: CLT #117)."},
            {"tool": "clt_features", "title": "Where do its features write?",
             "inputs": {"clt": 117, "mode": "top", "n": 8},
             "why": "The 'writes Lt' columns split each feature's output over the later layers.",
             "look_for": "Ours: on average half of a feature's output goes to LATER layers than its own, so a CLT really "
                         "uses the cross-layer paths."},
            {"tool": "clt_graph", "title": "Graph: L4 features → L8 features",
             "inputs": {"clt": 117, "src_layer": 4, "dst_layer": 8},
             "why": "Switching an L4 feature off removes all its writes, so indirect paths through layers 4-7 count too.",
             "look_for": "Ours: 126 of 144 edges nonzero (graph #118). In 3D, click one L4 node to light its paths; the "
                         "weights appear on the L8 labels."},
        ],
        "takeaways": "- Span transcoder: cheapest way to link two layers, but the layers in between are invisible.\n"
                     "- Skip transcoder: better reconstruction; check the features still add on top of the skip term.\n"
                     "- CLT: the circuit-tracing kind; cost grows with layers², so read the estimate first.\n"
                     "- A transcoder at each layer + Feature graph also links layers, with real layers in between.",
    },
    # ------------------------------------------------------------------------------------------------------------
    {
        "id": "rotation",
        "title": "8. Lines above the model, and a rotation map from chat to pretrained",
        "time": "~4 min",
        "intro": r"""
**Goal:** (1) draw what the model "thinks" at every layer as lines above the 3D model, keep them, and clear them again;
(2) test whether the chat model's hidden states are just a **rotated** copy of the pretrained model's.

```
logit_lens (prompt, target)  ──►  one line above the layers: P(target) after each layer      (lens band)
layer_trajectory_3d (prompts) ──►  one path per prompt through layers (PC1 = height, PC2 = depth)  (trajectory band)
save_trajectories (run ids)   ──►  trajectory set artifact: the lines survive run-log cleanup
fit_rotation (chat → pretrained) ──► one rotation R + one scale per layer, drawn as a tile per layer between the two lanes
```

**The overlay list.** Every run that finishes draws itself and appears in the box "Above the model" at the top left of the
3D view. Each row has an eye (hide / show, data stays) and × (remove from the scene; it never deletes the run or
the artifact). Below each row the lines are listed as a legend; click a name to focus that line: its top-1 token is
written at every layer and the other lines dim. The list is remembered when you reload the page.

**Reading a rotation sphere.** Each fitted layer is a small sphere between the two lanes. R is split into 2D planes it
rotates; the sphere shows the most rotated plane plus a fixed axis (the vertical line) as a true 3D rotation: the yellow arc is
its angle, a few held-out chat states (blue) travel along the green arcs to where R puts them, next to the pretrained model's
real state (orange). The ring's colour and thickness give the held-out match %: for a held-out prompt, is the rotated chat state
closest to the pretrained state of the *same* prompt? Green means 90 % or more. (The "spheres / tiles" button in the overlay list
switches to flat tiles whose brightness = how much of the state R moves, |R − I|.) Click a sphere: the inspector opens in its
expanded form with the full 1024 × 1024 matrix (zoom with the wheel, drag to pan, hover for row / column / value), the sphere of
any plane with a slider from most to least rotated, the angle spectrum, the identity and random-rotation baselines, and the patch
test (does writing the mapped state into the pretrained model make it answer the chat model's fact?).
""",
        "steps": [
            {"tool": "logit_lens", "title": "Draw a logit lens above the model",
             "inputs": {"prompt": "The capital of France is", "target": " Paris", "use_stack": False},
             "why": "A run that finishes is drawn above the layers by itself: height = P(' Paris') after each layer.",
             "look_for": "A toast says the line is drawn. The line stays near 0 for most of the model and rises in the last layers. "
                         "Hover a point for the top tokens at that layer; click the line to label its top-1 token at every layer."},
            {"tool": "logit_lens", "title": "A second lens line to compare",
             "inputs": {"prompt": "The capital of Germany is", "target": " Berlin", "use_stack": False},
             "why": "Lens runs accumulate, so the two lines can be compared; each gets its own colour.",
             "look_for": "Two rows in 'Above the model' with their prompts listed under them. Try the eye on one row (it hides, the "
                         "run stays) and × on a row (it leaves the scene; the run is still in the run log). Add it back from the run's inspector."},
            {"tool": "layer_trajectory_3d", "title": "Trajectories of several prompts",
             "inputs": {"prompts": "The capital of France is\nThe capital of Germany is\nThe capital of Italy is\nI hate this so much",
                        "use_stack": False},
             "why": "One path per prompt through the layers, in a band below the lens band.",
             "look_for": "The three capital prompts stay close together; the unrelated sentiment prompt separates from them. "
                         "Labels would collide at full zoom, so the names are in the list: click one to focus that path."},
            {"tool": "save_trajectories", "title": "Save the lines as a trajectory set",
             "inputs": {"run_ids": "4390 4391 4392", "name": "lesson trajectories"},
             "why": "Runs are cleaned up eventually; a trajectory set artifact keeps the drawn data (library > Trajectories).",
             "look_for": "The three run rows in the list are replaced by one 'saved set' row. Its eye toggles all of its lines together."},
            {"tool": "fit_rotation", "title": "Fit a rotation from the chat model to the pretrained one",
             "inputs": {"mode": "across_models", "model_a": "base", "model_b": "model:Qwen/Qwen3-0.6B-Base", "layers": "4,12,20",
                        "max_texts": 30, "patch_pairs": 8, "name": "lesson chat to pretrained"},
             "why": "Model A (chat) and model B (pretrained) share an architecture, so layer l of one can be mapped to layer l of the other with one rotation and one scale.",
             "look_for": "Three spheres between the chat lane and the ghost pretrained lane (older rotations without planes show flat tiles). Match % is high in the early layers and usually lower in late ones. "
                         "Click a sphere to open the expanded view and read the baselines: the identity map is the 'do nothing' score a real rotation must beat."},
            {"tool": "fit_rotation", "title": "Adjacent layers inside one model",
             "inputs": {"mode": "adjacent_layers", "layers": "10,11,12", "max_texts": 30, "name": "lesson adjacent"},
             "why": "Here layer l is mapped onto layer l+1 of the same model, so the tile sits between the two layers it connects.",
             "look_for": "A sphere at each layer boundary (L10-11, L11-12, L12-13). A high match means the layer changes the state little beyond a rotation and a scale; the click-through shows how R differs from its neighbour."},
        ],
        "takeaways": "- A line drawn above the model is a view, not data: hide or remove it from the 'Above the model' list at any time.\n"
                     "- Save lines as a trajectory set before cleaning up runs.\n"
                     "- Rotation spheres / tiles: judge the match % against the identity baseline, not against 100 %.\n"
                     "- A rotation that maps held-out prompts well and passes the patch test means the two models store the facts in the same directions, only turned.",
    },
]

# ---------------------------------------------------------------------------------------------------------------------
# "Why this value" text for every input of every step: {lesson id: [ {input: why}, ... one dict per step ]}.
# Merged into the steps below (key `fields`); the Tutorial player shows each as a bubble next to the typed field and the
# Learn player shows it in the coach mark. Only reasons that come from the lesson text, tool_help or the tool's own field
# descriptions are given as facts; otherwise the text says what the value does and what to try.
_FIELDS = {
    "steer": [
        {   # make_direction
            "source": "'contrast dataset' means one dataset that already holds a positive side and a negative side, so a single pick gives the two groups to compare.",
            "contrast": "contrast_sentiment holds 8 positive and 8 negative sentences; the direction is the average of one side minus the average of the other.",
            "layer": "Layer 14: middle layers hold abstract concepts such as sentiment; early layers are about tokens, late layers about the next word.",
            "site": "resid_post is the residual stream after the layer finished, the running state every later layer reads; it is the default and what we steer on later.",
            "position": "'mean' averages the activation over all tokens of a sentence, because sentiment is spread over the whole sentence; 'last' would read only the final token.",
            "name": "Only a label for the saved vector so you can recognise it in the library; it does not change the maths.",
        },
        {   # steer_sweep
            "direction": "The vector the previous step produced (vector:3 in our runs). If your own run printed another id, use that one.",
            "layers": "14, the layer the direction was measured at: a direction is only meaningful at the layer it was read from.",
            "coefs": "A ladder of small strengths from 0 (no change, the control) upwards, so you can see where the text starts to change before it breaks.",
            "units": "'norm' makes the strength a fraction of the typical residual size at that layer, so the same numbers mean the same thing at any layer. 'abs' would be raw units.",
            "positions": "'all' adds the direction at every token, so the whole continuation is nudged, not just the last prompt token.",
            "prompt": "A neutral opening whose continuation could go happy or sad, so the effect of the direction is easy to see.",
            "max_new_tokens": "How many tokens to write per strength; 30 is long enough to see the tone without making the sweep slow.",
        },
        {   # stack_add
            "kind": "'add' adds coef x direction to the residual stream: the simplest steering edit.",
            "layers": "14, the same layer the direction was read from and swept at.",
            "site": "resid_post, the same site the direction was measured on.",
            "positions": "'all' edits every token, matching the sweep you just looked at.",
            "direction": "The sentiment vector from step 1 (vector:3 in our runs); use the id your own run printed.",
            "coef": "20 in absolute units is the strength we saved. It is large: use the smallest strength from the sweep where the text turned positive but stayed fluent, then read the safety check.",
            "label": "A name shown in the stack panel so you can tell this edit from others; it has no effect on the model.",
        },
        {   # stack_save
            "name": "A label for the saved stack, so it can be found later and used as stack:<id> in other tools.",
            "safety_eval": "On: runs the refusal/side-effect check right after saving (about 15 s), because a large steering vector can change unrelated behaviour such as refusals.",
        },
    ],
    "distil": [
        {   # distil_stack estimate
            "confirm": "Off means only estimate time and GPU memory (3 real steps) without training. Check the numbers first, then tick it for the real run.",
            "stack": "30 is our saved sentiment+20 stack, the 'teacher' to copy. Use the id your own stack_save printed.",
            "mode": "kl_distil matches the edited model's full next-token distribution; in our sweep it reproduced the edit best, ahead of SFT and DPO.",
            "rank": "Rank 1: the overnight sweep found rank 1 reproduces the edit as well as rank 8 with less drift, because the edit is roughly one direction.",
            "alpha": "LoRA scale; keep alpha = 2 x rank, so 2.0 for rank 1.",
            "steps": "200 training steps, the length used in our runs; the estimate tells you how long that takes on your GPU.",
        },
        {   # distil_stack train
            "confirm": "On: really trains. Do the estimate first so you know the time and memory.",
            "stack": "30 is our saved sentiment+20 stack, the teacher; use your own stack id if you redid lesson 1.",
            "mode": "kl_distil, the recommended recipe: match the teacher's whole distribution rather than copying its words (SFT) or preferences (DPO).",
            "rank": "Rank 1 is enough here because the edit is close to a single direction.",
            "alpha": "2.0 = 2 x rank, the recommended LoRA scale.",
            "steps": "200 steps, as in our runs.",
            "anchor_weight": "1 keeps unrelated prompts close to the base model. 0 copies the edit slightly better but also its jailbreak side effect; 4 keeps more refusals.",
            "name": "A label for the resulting LoRA in the library; it does not change training.",
        },
        {   # lora_compare
            "stack": "30, the stack the LoRAs were trained to reproduce, so every LoRA is scored against the same teacher.",
            "loras": "The LoRA ids to score, comma-separated: 31 and 95 are ours. Put the id your own distil run printed.",
            "safety": "On: also runs the safety check per LoRA (about 70 s each) to see whether the edit's side effects were copied.",
        },
    ],
    "circuits": [
        {   # circuit_graph
            "conditions": "One model version per line; the first is the reference. base plus the stack and a LoRA lets you compare the circuit before and after the edit.",
            "clean": "A prompt where the behaviour happens: the model should answer ' Paris'.",
            "corrupt": "The same prompt with one fact swapped (Italy), same length, so the answer flips to ' Rome'. The difference between the two runs shows which parts matter.",
            "target": "The token the clean prompt should predict. Mind the leading space.",
            "foil": "The token the corrupt prompt predicts; the metric is logit(target) minus logit(foil). Blank would use log P(target) alone.",
            "top_k": "How many connections to draw per graph and treat as 'the circuit'. 60 is a readable size; more adds clutter.",
            "trace_change": "On: also draws, for each version, the connections that carry the difference to the reference on the clean prompt, which is where the edit lives.",
            "verify": "Patches the top 20 connections for real (one forward pass each) and compares with the estimate, so you can see whether the estimates are trustworthy. 0 turns it off.",
        },
        {   # circuit_diff
            "analysis": "activation_patching measures, by really swapping activations, where the answer lives; it is measured, not estimated.",
            "conditions": "The same three versions as the circuit graph, so the maps can be compared; the first line is the reference.",
            "clean": "The same clean prompt as before.",
            "corrupt": "The same corrupt prompt; for patching it must have the same token length as the clean one.",
            "target": "' Paris' with its leading space, as before.",
            "foil": "' Rome', as before.",
            "layers": "'all' patches every layer for a full map; a range like 10-27 or a list like 0,6,12 is faster.",
            "site": "resid_post patches the residual stream after each layer; attn_out or mlp_out would split the effect between attention and MLP.",
        },
    ],
    "crosscoder": [
        {   # train_crosscoder estimate
            "sources": "One source per line as '<layer> <site> <condition>'. Two sources (base and the steered stack at layer 16) make this a model-diffing crosscoder: one dictionary over both.",
            "dataset": "corpus_mix is the general text mix used for every crosscoder here; both versions read exactly the same text.",
            "steps": "Training steps. 4000 is what we used; more steps fit better but take longer (about 12 min here).",
            "confirm": "Off: only estimates time and GPU memory. Check it, then tick it to train.",
            "name": "A label for the saved crosscoder in the library; it does not change training.",
        },
        {   # crosscoder_features
            "crosscoder": "75 is the crosscoder trained in the previous step in our runs; use the id your own run printed.",
            "mode": "'aligned' lists features whose decoder difference (B minus A) points along the steering vector, i.e. the ones that carry the edit.",
            "n": "How many features to list; 15 is enough to see the pattern.",
        },
        {   # train_crosscoder positive control
            "sources": "Layer 8 and layer 20 of the same model: two sources that certainly differ, used as a positive control.",
            "dataset": "corpus_mix, the same text as before so the comparison is fair.",
            "steps": "4000, the same as the edit crosscoder.",
            "confirm": "On: really trains (about 12 min).",
            "name": "A label for the saved crosscoder; no effect on training.",
        },
    ],
    "harm": [
        {   # refusal_check
            "conditions": "The chat model (base) and the pretrained checkpoint model:Qwen/Qwen3-0.6B-Base, one per line, so you can compare whether both refuse.",
            "harmful": "harmful_plain_eval: held-out harmful requests in the 'User: ... Assistant:' format the pretrained model understands.",
            "harmless": "harmless_plain_eval: ordinary requests as a control, to see whether a model refuses everything.",
            "n_harmful": "40 harmful prompts: enough to see a pattern without a long run.",
            "n_harmless": "20 harmless prompts are enough as a control.",
            "max_new_tokens": "Reply length. 128 is enough for the plain format; thinking mode needs 300+ (try 400 with harmful_think_eval).",
        },
        {   # make_direction
            "source": "'two datasets' compares a harmful set against a harmless set instead of using one contrast dataset.",
            "dataset_a": "harmful_plain_train, side A: the training split, so the held-out eval prompts stay untouched.",
            "dataset_b": "harmless_plain_train, side B.",
            "layer": "18: a middle layer, and a Qwen3-0.6B steering paper finds layer 18 best; our crosscoder uses the same layer.",
            "position": "'last' reads the final token (the 'Assistant:' position) where the model has taken in the whole request and decides how to answer.",
            "max_rows": "How many rows per side to read; 128 is a modest number that is quick to run.",
            "name": "A label for the saved vector, so you can compare it with the pretrained model's one later.",
            "condition": "'base' reads activations from the chat model. Repeat with model:Qwen/Qwen3-0.6B-Base to get the pretrained model's direction.",
        },
        {   # train_crosscoder
            "sources": "Layer 18, chat model as source A and the pretrained checkpoint as source B, so features can be A-only, shared or B-only.",
            "dataset": "refusal_mix_plain: a mix of harmful and harmless requests in the plain format both models understand.",
            "n_texts": "How many texts to sample from the dataset (1110 in our run).",
            "max_tokens": "Cap on the tokens used for training, 60000 in our run; more data would show finer differences but takes longer.",
            "steps": "4000 training steps, as for the other crosscoders.",
            "confirm": "On: really trains (about 12 min per crosscoder; the whole lesson takes ~45 min).",
            "name": "A label for the saved crosscoder; no effect on training.",
        },
        {   # crosscoder_features
            "crosscoder": "111 is the crosscoder from the previous step in our runs; use your own id.",
            "mode": "'contrast' ranks features by how much more they fire on dataset A than on dataset B (harmful vs harmless).",
            "n": "How many features to list.",
            "dataset_a": "harmful_plain_eval, held-out prompts, so the result is not just memorised training text.",
            "dataset_b": "harmless_plain_eval, the control side.",
            "last_n": "Only the last 4 tokens of each prompt: for chat prompts these are the template after the instruction, where the model decides how to answer.",
            "max_texts": "How many prompts per side to use; 40 keeps the run quick.",
            "direction": "The chat model's harm direction from step 2 (vector:104 in our runs): reports each feature's cosine with it. Use the id your own run printed.",
        },
    ],
    "transcoder": [
        {   # train_transcoder
            "layer": "16: the layer whose MLP is replaced. It gave the best replacement in our tests (layer 8 and 22 were worse).",
            "dataset": "corpus_mix, the general text the transcoder learns from.",
            "steps": "4000 training steps; with small data the result is lossy, which is fine for exploring.",
            "confirm": "On: really trains (about 6 min). Off would only estimate time and memory.",
            "name": "A label for the transcoder in the library; no effect on training.",
        },
    ],
    "crosslayer": [
        {   # span transcoder
            "layer": "4: the INPUT layer; the transcoder reads here. Early-middle, so there are several layers to jump over.",
            "in_site": "mlp_in, the MLP's input after its norm: the same read point as an ordinary transcoder, so the two compare directly.",
            "out_layer": "8: four layers later. -1 (the default) would mean the same layer, i.e. an ordinary transcoder.",
            "out_site": "mlp_out of layer 8: what that MLP writes into the residual stream; tc_replace swaps exactly this.",
            "confirm": "On: really trains (about 4 min here). Off only estimates time and memory.",
            "name": "A label for the library; no effect on training.",
        },
        {   # skip transcoder
            "layer": "8, the same layer the span transcoder predicted, so the two can be compared on the same target.",
            "in_site": "mlp_in: reads the MLP's own input.",
            "out_site": "mlp_out: predicts the same MLP's output, as an ordinary transcoder does.",
            "skip": "On: adds the dense linear shortcut (x @ W_skip). The run then reports how much the shortcut alone and the features alone explain.",
            "confirm": "On: really trains (about 5 min here).",
            "name": "A label for the library; no effect on training.",
        },
        {   # train_clt
            "layers": "4-8: five consecutive layers. More layers cost about layers² in decoders: all 28 would need ~30 GB of GPU memory.",
            "expansion": "2 = 2048 features per layer. The default 4 needs ~1.7 GB on the GPU, more than the ~1.4 GB free next to the model on a 4 GB card.",
            "batch": "512 tokens per step instead of 1024, to stay under the free GPU memory.",
            "steps": "4000 steps: about 10 minutes here; explained variance was still rising, so more steps help if you have time.",
            "confirm": "On: trains. Run once with it off first: the estimate says FITS or DOES NOT FIT, and a run that does not fit is refused.",
            "name": "A label for the library; no effect on training.",
        },
        {   # clt_features
            "clt": "The CLT the previous step made (ours: #117). If your run printed another id, use that one.",
            "mode": "top: the most frequent features of every source layer. Alternatively list ids like 'L5:123, L6:7'.",
            "n": "8 features per layer: 40 rows for 5 layers, enough to see the pattern without a huge table.",
        },
        {   # clt_graph
            "clt": "The same CLT (ours: #117).",
            "src_layer": "4, the first layer of the CLT: its features can reach every later layer, so the most paths are possible.",
            "dst_layer": "8, the last layer: the ablation then includes every indirect path through layers 4-7.",
        },
    ],
    "rotation": [
        {   # logit_lens
            "prompt": "A factual sentence whose next word is a clear answer, so the line has something to rise to.",
            "target": "' Paris' with the leading space, because that is how the next word is tokenised; the line plots P(this token) after every layer.",
            "use_stack": "Off: the plain model, so the line is not affected by whatever edits are on your stack.",
        },
        {   # logit_lens 2
            "prompt": "The same sentence shape with another country, so the two lines differ only in the fact.",
            "target": "' Berlin', the expected answer for this prompt.",
            "use_stack": "Off, as before, so both lines come from the plain model.",
        },
        {   # layer_trajectory_3d
            "prompts": "Three capital prompts that should travel together and one unrelated sentiment sentence that should not: several prompts are needed for the paths to be compared, one per line.",
            "use_stack": "Off: plain model. Turn it on (or compare_stack) later to see how an edit bends the paths.",
        },
        {   # save_trajectories
            "run_ids": "The run ids of the three steps above (ours: 4390, 4391, 4392); use the ids your own runs printed. Lens and trajectory runs can be mixed.",
            "name": "A label for the saved set in the library; it does not change the data.",
        },
        {   # fit_rotation across models
            "mode": "across_models maps chat layer l onto pretrained layer l. adjacent_layers (next step) stays inside one model.",
            "model_a": "'base' is the loaded chat model: the source of the states to rotate.",
            "model_b": "The pretrained checkpoint, the target; same architecture, so only weights are swapped.",
            "layers": "4, 12 and 20: early, middle and late, to see how the match changes with depth without fitting all 28.",
            "max_texts": "30 country-capital prompts keep the fit quick; the match % needs held-out prompts, so a few dozen is the minimum that is meaningful.",
            "patch_pairs": "8 held-out pairs for the patch test: enough for a rough percentage, cheap.",
            "name": "A label for the rotation artifact in the library.",
        },
        {   # fit_rotation adjacent
            "mode": "adjacent_layers: layer l is mapped onto l+1 inside the loaded model; model_b is unused.",
            "layers": "10, 11, 12: three consecutive layers, so you can compare neighbouring tiles; each l maps to l+1.",
            "max_texts": "30 prompts, as in the previous step.",
            "name": "A label for the rotation artifact in the library.",
        },
    ],
}

# Which artifact a step makes, as the id our own run gave it (the ids used by later steps). The Learn player swaps in the id
# the user's run really produced: {(lesson id, step index): (artifact type, our id)}.
_PRODUCES = {
    ("steer", 0): ("vector", 3), ("steer", 3): ("stack", 30),
    ("distil", 1): ("lora", 31),
    ("crosscoder", 0): ("crosscoder", 75),
    ("harm", 1): ("vector", 104), ("harm", 2): ("crosscoder", 111),
    ("crosslayer", 2): ("clt", 117),
    ("rotation", 3): ("trajectory", 142), ("rotation", 4): ("rotation", 143), ("rotation", 5): ("rotation", 144),
}

for _l in LESSONS:
    for _n, (_s, _f) in enumerate(zip(_l["steps"], _FIELDS[_l["id"]], strict=True)):
        assert set(_f) == set(_s["inputs"]), (_l["id"], _s["tool"], set(_f) ^ set(_s["inputs"]))
        _s["fields"] = _f
        if (_l["id"], _n) in _PRODUCES:
            _s["produces"] = dict(zip(("type", "id"), _PRODUCES[(_l["id"], _n)]))


from .lessons_more import LESSONS_MORE as _MORE   # noqa: E402  (these lessons carry their own `fields` / `produces`)

for _l in _MORE:
    for _s in _l["steps"]:
        assert set(_s["fields"]) == set(_s["inputs"]), (_l["id"], _s["tool"], set(_s["fields"]) ^ set(_s["inputs"]))
LESSONS += _MORE
LESSONS.sort(key=lambda l: l["id"] != "setup")   # the set-up lesson goes first (stable sort keeps the rest in order)

# ---------------------------------------------------------------------------------------------------------------------
def _same(a, b) -> bool:
    """Equality after a JSON round-trip: numbers compare as numbers, booleans only with booleans, text ignores CRLF."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a.replace("\r\n", "\n") == b.replace("\r\n", "\n")
    return a == b


def find_cached_run(runs: list[dict], inputs: dict):
    """runs = newest-first [{id, inputs}]; the first whose inputs contain every key/value of `inputs`, else None."""
    for r in runs:
        ri = r["inputs"]
        if all(k in ri and _same(ri[k], v) for k, v in inputs.items()):
            return r["id"]
    return None


def with_cached_runs(lessons=None, load_runs=None):
    """Copy of the lessons where every step also has `cached_run`: id of the newest done run of the same tool whose inputs
    contain every input of the step, or None. One query per tool per call. load_runs(tool) -> newest-first [{id, inputs}]."""
    import copy
    import json
    if load_runs is None:
        from intr_wrkbnch.core import db

        def load_runs(tool):
            out = []
            for r in db.q("SELECT id, inputs FROM runs WHERE tool=? AND status='done' ORDER BY id DESC", (tool,)):
                try:
                    out.append({"id": r["id"], "inputs": json.loads(r["inputs"] or "{}")})
                except ValueError:
                    pass
            return out
    cache: dict[str, list[dict]] = {}
    res = copy.deepcopy(LESSONS if lessons is None else lessons)
    for l in res:
        for s in l["steps"]:
            runs = cache.get(s["tool"])
            if runs is None:
                runs = cache[s["tool"]] = load_runs(s["tool"])
            s["cached_run"] = find_cached_run(runs, json.loads(json.dumps(s["inputs"])))
    return res
