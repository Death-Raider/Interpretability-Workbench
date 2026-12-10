# Interpretability Workbench

A local, browser-based workbench for looking inside a transformer language model, editing it, and seeing what the edit did. The model is drawn as a 3D stack of layers. You click a part, inspect it, run a tool on it, and the result is drawn back on the model.

It runs on your machine (FastAPI backend + three.js/Plotly front end, no CDN, no account). The default model is `Qwen/Qwen3-0.6B`, which loads on CPU or GPU, so it works straight after install. Other Hugging Face causal LMs can be loaded with `WB_MODEL` (SmolLM3-3B has been used with it).

## Workflow

**1. Look at the model.** Layers, attention, MLPs and norms are boxes in 3D. Slide through layers, zoom, or drill from model to layer to component.

![Overview](docs/img/01-overview.png)

**2. Pick a tool and run it.** There are 62 tools (logit lens, attention maps, activation patching, head ablation, SAEs, transcoders, crosscoders, steering, LoRA, rotations, and more). Each has a form with a short "how do I read the result" note. Long ones run as background jobs with progress and cancel.

![Tool form](docs/img/02-tool-form.png)

**3. Read the result on the model.** Results render as tables and plots in the inspector and, where it makes sense, directly above the model. This is the logit lens: the top tokens at every layer for "The capital of France is", with the top-1 probability curve over the layers.

![Logit lens](docs/img/03-logit-lens.png)

**4. Open any weight matrix.** Click a layer's component and open a tensor. Zoom and pan the full matrix, split it by attention head, click a single weight to change it, or drag the threshold slider to see only large weights. "Confirm weight limit" turns the slider into an edit (zero everything below the threshold, or invert to keep only the small weights), for the whole tensor or for one head.

![Weight view](docs/img/04-weight-view.png)

**5. Edit the model without touching its weights, then compare.** Edits (weight edits, weight pruning, neuron zeroing, per-head scaling, steering vectors) go on a **Stack** in the left panel. They are applied as forward hooks, so stored weights stay unchanged and every edit can be toggled, paused or removed. Run `generate` with `compare_base` to see the output with and without the stack. "See through" shows neuron activity or weights inside each block, and "Residuals" shows the residual stream after every layer as a matrix, updating token by token while it generates.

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

**Mixture-of-experts models** (tested with `ibm-granite/granite-3.1-1b-a400m-base`, 32 experts, top-8) load too. Open a MoE block's component view and you see the router with every expert spread out above it and one connection per expert. For a prompt and token you choose, the experts the router actually picked are highlighted (thicker connection = larger router weight). Click an expert to open its weight matrix. Expert weights are read-only for now.

Not supported: diffusion models, image/audio/vision models, plain MLPs or other networks with no tokenizer, encoder-only models, and models that need `trust_remote_code`. If you try one, the error says which requirement failed, and your current model stays loaded.

To experiment with a tiny network, make a small Llama or GPT-2 style config (a few layers, small `hidden_size`) with a small tokenizer and save both with `save_pretrained`. It loads like any other model.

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

## License

See [LICENSE](LICENSE).
