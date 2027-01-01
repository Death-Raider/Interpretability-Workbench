# Model files (view only)

You can open a single `.safetensors` or `.gguf` file and look at it: which blocks it holds and what its weights are. Nothing runs. There is no forward
pass, no edit and no training, and the file is only ever read.

## Open a file

- In the app: "Model files" at the top of the library lists the files of your model folders. Click one.
- With the tool: `load_model` with `source` set to the path of the file. The model that was loaded is freed.
- From Python: `iwb.load("path/to/file.safetensors")`.

Opening a text model or a UNet afterwards works as usual.

## Model folders

A model folder is any folder with model files in it, at any depth. Add one in the app (or with the `model_folder` tool), or set `WB_MODEL_DIRS` before
starting the server (several folders are separated like entries of `PATH`). The list you build is saved in the workbench data folder.

## What you see

- **Parts.** A part is one list of repeated blocks. The longest is shown first; `model_file_part` (or the Part menu) shows another.
- **Blocks.** The tensors of a block are grouped by role: attention, cross-attention, MLP, modulation, norms, other. The grouping is read from the
  tensor names, so an unusual file can have more under "other".
- **VAEs** show the encoder blocks and the decoder blocks.
- **Weights.** "See through: weights" and the weight inspector show the real values, unpacked to float32. Long names from the file work too.
- **`file_report`** gives tensors, parameters, size and format per role, and a heatmap of weight RMS per block and role.

## Formats

Plain float and integer tensors, GGUF (including its quantised types), `int8_tensorwise` (also rotated), `float8_e4m3fn` and `nvfp4`. A tensor in any
other format is still listed, and its weight view says which format is not supported.

## What is not possible

Anything that needs the model to run answers "view only: <file> can be looked at but not run": generating, activations, the Stack, LoRAs, training. Image VAEs are the exception: **Run this VAE** loads one from its file ([IMAGE_VAE.md](IMAGE_VAE.md)).
To do those, load the model by its Hugging Face repo id or folder.
