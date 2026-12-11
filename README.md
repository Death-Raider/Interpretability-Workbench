# Interpretability Workbench

A local, browser-based workbench for looking inside a transformer language model, editing it, and seeing what the edit did. The model is drawn as a 3D stack of layers. You click a part, inspect it, run a tool on it, and the result is drawn back on the model.

It runs on your machine (FastAPI backend + three.js/Plotly front end, no CDN, no account). The default model is `Qwen/Qwen3-0.6B`, which loads on CPU or GPU, so it works straight after install. Other Hugging Face causal LMs can be loaded with `WB_MODEL` (SmolLM3-3B has been used with it).

## Workflow

**1. Look at the model.** Layers, attention, MLPs and norms are boxes in 3D. Slide through layers, zoom, or drill from model to layer to component.

![Overview](docs/img/01-overview.png)

**2. Pick a tool and run it.** There are 69 tools (logit lens, attention maps, activation patching, head ablation, SAEs, transcoders, crosscoders, steering, LoRA, rotations, mixture-of-experts, and more). Tool runs can also be queued: queued transcoders with the same settings collect their activations in one pass, and queued MoE trainings train jointly. Each has a form with a short "how do I read the result" note. Long ones run as background jobs with progress and cancel.

![Tool form](docs/img/02-tool-form.png)

**3. Read the result on the model.** Results render as tables and plots in the inspector and, where it makes sense, directly above the model. This is the logit lens: the top tokens at every layer for "The capital of France is", with the top-1 probability curve over the layers.

![Logit lens](docs/img/03-logit-lens.png)

**4. Open any weight matrix.** Click a layer's component and open a tensor. Zoom and pan the full matrix, split it by attention head, click a single weight to change it, or drag the threshold slider to see only large weights. "Confirm weight limit" turns the slider into an edit (zero everything below the threshold, or invert to keep only the small weights), for the whole tensor or for one head.

![Weight view](docs/img/04-weight-view.png)

**5. Edit the model without touching its weights, then compare.** Edits (weight edits, weight pruning, neuron zeroing, per-head scaling, steering vectors, skipping a whole block or its attention / MLP, MoE router and expert training results) go on a **Stack** in the left panel. In the 3D view the parts an edit touches are highlighted; queued work is outlined. They are applied as forward hooks, so stored weights stay unchanged and every edit can be toggled, paused or removed. Run `generate` with `compare_base` to see the output with and without the stack. "See through" shows neuron activity or weights inside each block, and "Residuals" shows the residual stream after every layer as a matrix, updating token by token while it generates.

![Stack, generate and residuals](docs/img/05-stack-generate-residuals.png)

The example above prunes `mlp.down_proj` of layer 5 (77% of its weights have |w| < 0.03) and generates with and without that edit. With this threshold the output for this prompt is unchanged.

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

Open <http://localhost:8770/v2>. The first start downloads the default model from the Hugging Face Hub, so it needs internet once.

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
