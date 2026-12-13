# Interpretability Workbench

A local, browser-based workbench for looking inside a transformer language model, editing it, and seeing what the edit did. The model is drawn as a 3D stack of layers. You click a part, inspect it, run a tool on it, and the result is drawn back on the model.

It runs on your machine (FastAPI backend + three.js/Plotly front end, no CDN, no account). The default model is `Qwen/Qwen3-0.6B`, which loads on CPU or GPU, so it works straight after install. Other Hugging Face causal LMs can be loaded with `WB_MODEL` (SmolLM3-3B has been used with it).

![Transcoders, a cross-layer transcoder and a feature graph drawn on the model](docs/img/00-hero.png)

*Layers 21–23 of a mixture-of-experts version of Qwen3-0.6B, converted in the workbench: one transcoder per layer, a cross-layer transcoder over all three, and the feature graph from layer 21 to layer 23.*

## Workflow

**1. Look at the model.** Layers, attention, MLPs and norms are boxes in 3D. Slide through layers, zoom, or drill from model to layer to component.

![Overview](docs/img/01-overview.png)

**2. Pick a tool and run it.** There are 77 tools (logit lens, attention maps, activation patching, head ablation, SAEs, transcoders, crosscoders, steering, LoRA, rotations, mixture-of-experts, and more). Tool runs can also be queued: queued transcoders with the same settings collect their activations in one pass, and queued MoE trainings train jointly. Each has a form with a short "how do I read the result" note. Long ones run as background jobs with progress and cancel.

**3. Read the result on the model.** Results render as tables and plots in the inspector and, where it makes sense, directly above the model. This is the logit lens: the top tokens at every layer for "The capital of France is", with the top-1 probability curve over the layers.

![Logit lens](docs/img/03-logit-lens.png)

**4. Open any weight matrix.** Click a layer's component and open a tensor. Zoom and pan the full matrix, split it by attention head, click a single weight to change it, or drag the threshold slider to see only large weights. "Confirm weight limit" turns the slider into an edit (zero everything below the threshold, or invert to keep only the small weights), for the whole tensor or for one head.

![Weight view](docs/img/04-weight-view.png)

**5. Edit the model without touching its weights, then compare.** Edits (weight edits, weight pruning, neuron zeroing, per-head scaling, steering vectors, skipping a whole block or its attention / MLP, MoE router and expert training results) go on a **Stack** in the left panel. In the 3D view the parts an edit touches are highlighted; queued work is outlined. They are applied as forward hooks, so stored weights stay unchanged and every edit can be toggled, paused or removed. Run `generate` with `compare_base` to see the output with and without the stack. "See through" shows neuron activity or weights inside each block, and "Residuals" shows the residual stream after every layer as a matrix, updating token by token while it generates.

![Stack, generate and residuals](docs/img/05-stack-generate-residuals.png)

The example above prunes `mlp.down_proj` of layer 5 (77% of its weights have |w| < 0.03) and generates with and without that edit. With this threshold the output for this prompt is unchanged.

**6. Check a judge before you trust it.** A direction (or a second model, or a column of answers) can be used to sort replies into two kinds. `judge_calibration` compares it with your own labels and shows agreement, a calibration and a reliability plot, and the results for each kind of example. With two or three directions from one layer they are fitted together and drawn in 2D or 3D, colour for your label and marker shape for the case, with the cut-off as a line or plane. `judge_pick_vector` compares directions from different layers on a validation file.

![Judge calibration](docs/img/06-judge-calibration.png)

Here two layer 14 directions are fitted together on made-up arithmetic replies. Diamonds are trick cases: prose that reasons properly, and numbered lines that lead nowhere. They sit much closer to the cut-off than the plain cases. These replies come from a few templates, so this shows how to use the tool, not how a judge does on real model output.

## More views

**Layer trajectories.** How the last token's residual moves through the layers, for several prompts at once. Height and depth are the first two components of a joint PCA. The two "capital of" prompts stay together, and so do "I hate this so much" and "I love this so much".

![Layer trajectories](docs/img/07-trajectories.png)

**Activation patching.** Run a clean and a corrupted prompt ("The Eiffel Tower is in the city of" / "The Colosseum is in the city of"), copy one clean activation into the corrupted run, and see how much of the answer comes back. Here patching the landmark's name recovers much of it up to about layer 19, and from about layer 20 the last token does.

![Activation patching](docs/img/08-activation-patching.png)

**Feature graph.** Features of a layer 21 transcoder on the left, features of a layer 23 transcoder on the right, each labelled with its top tokens. A line shows how much the target's activation changes when the source is set to zero, and its thickness is the size of that change.

![Feature graph](docs/img/09-feature-graph.png)

**Rotation between two models.** `fit_rotation` fits a rotation that maps one model's residual states onto another's, here Qwen3-0.6B to its pretrained base. Left: the full 1024 × 1024 matrix for layer 12. Right: its most rotated plane (106°) as a sphere, with held-out tokens moving from their state in one model to the mapped state. These two models are very close: leaving the states unchanged already matches 98.1% of held-out tokens, against 100% with the rotation, and this plane holds only about 2% of the state norm.

![Rotation](docs/img/10-rotation.png)

## More tools

| Tool | What it does |
|---|---|
| `edit_scan` | Tries many edits the same way (directions, attention heads or LoRA layers), scores each one, and tests the chosen edit on prompts the search did not see |
| `expert_report` | For each expert of a mixture-of-experts model: its share of tokens and routing weight, its top tokens, and what changes without it |
| `sae_feature_report`, `clt_feature_report` | For each feature: how strongly it fires, on which tokens and contexts, what it adds to the reconstruction and what removing it does |
| `distil_stack` | Trains LoRA weights that reproduce a Stack edit without hooks |

## Install

Python 3.10+ (developed on 3.11).

```bash
git clone https://github.com/Death-Raider/Interpretability-Workbench
cd Interpretability-Workbench
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt   # install torch from pytorch.org first if you want CUDA
python app.py
```

Open <http://localhost:8770> (the older interface is at `/classic`). The first start downloads the default model from the Hugging Face Hub, so it needs internet once.

## Quick start

After the install above, a fresh workbench has the model and one tiny dataset (`country_capitals`). Add the rest once (needs internet; the tool is **Data → Add built-in dataset**, `dataset_builtin`):

| Key | What it is | Needed for |
|---|---|---|
| `corpus_mix` | wikitext + gsm8k + commonsense_qa + alpaca + arithmetic | SAE, transcoder, crosscoder training (use 300+ samples per source for real work) |
| `probe_words` | next-word probes: knowledge, refusal, neutral, reasoning | snapshots, token probabilities, comparing models |
| `contrast_sentiment` | positive vs negative sentence pairs | steering vectors |

To try judge calibration, run **Data → Add judge demo data** (`judge_demo_data`, no internet needed) and follow lesson 17. Copies of the files it makes are in [`examples/judge_demo/`](examples/judge_demo/).

You can also import your own text (txt, csv, jsonl, json, parquet) with the other Data tools.

Then open the **Learning** tab. A sensible first 10 minutes: lesson 0 (set up datasets), lesson 9 (logit lens), lesson 10 (heads and neurons), lesson 13 (train an SAE). *Tutorial* replays a lesson without running anything; *Learn* walks you through it and you press Run yourself.

## Supported models

The workbench loads any Hugging Face **text causal language model** that has a tokenizer and whose decoder layers sit at one of these paths: `model.layers` (Llama, Qwen, Mistral, Gemma, SmolLM), `transformer.h` (GPT-2), `gpt_neox.layers` (Pythia) or `model.decoder.layers` (OPT). Load one with `WB_MODEL`, the `load_model` tool, or a local folder or zip.

Not supported: diffusion models, image/audio/vision models, plain MLPs or other networks with no tokenizer, encoder-only models, and models that need `trust_remote_code`. If you try one, the error says which requirement failed, and your current model stays loaded.

To experiment with a tiny network, make a small Llama or GPT-2 style config (a few layers, small `hidden_size`) with a small tokenizer and save both with `save_pretrained`. It loads like any other model.

## Mixture-of-experts

MoE blocks are drawn with the router and every expert. Open a router or a MoE block and its inspector shows the score of every expert for every token of a prompt you choose; the picked experts are highlighted in 3D, and clicking an expert opens its weights. Viewing was tested with `ibm-granite/granite-3.1-1b-a400m-base` (32 experts, top-8) among others.

| What you can do | Tool | Notes |
|---|---|---|
| Turn a dense model into a MoE | `dense_to_moe` | Qwen3, Llama and Mistral. `upcycle` copies the MLP into every expert; `split` divides its neurons between experts. The router starts at zero. Saves a new model and reports how far its output moved. |
| Add or remove experts | `moe_add_experts`, `moe_remove_experts` | Applies to every MoE layer (the expert count is one model-wide setting). A new expert can be all zeros or a noisy copy. |
| Train only the router and / or chosen experts | `train_moe` | Targets such as `router:3`, `experts:5/0,2` or `router:2; experts:2`. Everything else is frozen. The result is a Stack item, so the stored weights are not rewritten. |
| Save a trained result as a normal model | `moe_bake` | Writes a Hugging Face folder. |

A model you convert has either identical experts (`upcycle`) or a router that sends every token the same way (zero router) until you train it. With identical experts the router has nothing to learn from, so train the experts too, or start from `split`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `WB_MODEL` | `Qwen/Qwen3-0.6B` | Hugging Face model id to load at start |
| `WB_DEVICE` | `cuda` if available, else `cpu` | Device for the model |
| `WB_PORT` | `8770` | Server port |
| `WB_AUTOLOAD` | `1` | Set to `0` to start without loading a model |

## Data

Everything the app creates (run history database, saved artifacts such as SAEs/LoRAs/transcoders, datasets, uploads) lives in `data/`, which is created on first run and is not part of the repository. Artifacts you train show up in the Library on the right.

## Layout

- `app.py` – FastAPI server and API routes
- `wb/core/` – model session, hooks (the Stack), generation, datasets, database
- `wb/tools/` – the tools, one module per family
- `static/v2/` – the front end (3D scene, inspector, weight viewer)
- `tests/` – static checks and regression tests
- `examples/` – small made-up files for the judge lesson
- `docs/` – screenshots and the verification report

## Verification

The numbers from the core tools are compared with [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), which implements the model separately, on Qwen3-0.6B. Results and how to rerun them: [docs/VERIFICATION.md](docs/VERIFICATION.md). Tools not listed there have not been checked against an independent implementation.

## Limitations

- **Local, single user.** There is no login, and the server can run jobs and delete saved models. It listens on `127.0.0.1` only; do not expose it to a network.
- **The Stack is held in memory.** Restarting the server clears it. Save a stack first if you want it back; saved artifacts stay in `data/`.
- **Dictionary training needs data.** SAEs, transcoders and crosscoders need tens of thousands of tokens or more. Small runs go ahead with a warning, and their features should not be trusted. The default `corpus_mix` is not present on a fresh install: add it with `dataset_builtin` (it downloads from the Hugging Face Hub), or import your own text. `country_capitals` is a small probe set, too small to train a dictionary on.
- **Small hardware.** It is developed on a 4 GB GPU with models of about 1B parameters. Larger models work only if they fit.
- **MoE expert weights cannot be edited by hand** in the weight viewer; change them by training. MoE training needs experts stored as one stacked tensor, as in current `transformers` MoE models.
- **Research tool.** Interfaces and saved formats may change.

## License

See [LICENSE](LICENSE).
