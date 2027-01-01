This page lists every tool of the app: what it does, what you fill in, what it returns, and what it changes. Each tool can be run from the app or from Python. Both use the same tool code, so the same inputs give the same result.

## How a tool call works

**In the app:** in the right panel, open the section **Tools** and click a tool; they are listed by group (or type its name in the filter box at the top of the panel). Fill its form and press **Run**. Many parts of the model also offer fitting tools when you click them. The form is built from the tool's inputs. The result shows under the form.

**In code:** `iwb.run("tool_name", field=value, ...)` runs the tool with the same inputs and the same result. The run is logged in History, as a button press would be.

| Step | In the app | In code |
|---|---|---|
| Pick the tool | click it under Tools in the right panel | the tool's name as a string |
| Set inputs | type or pick in the form | keyword arguments; numbers, lists and arrays are fine (`layers=4`, `dims=[3, 9]`) |
| Run | press **Run** | `r = iwb.run(...)` |
| See the result | text, table and plots under the form; the model view draws it | `r.text`, `r.df()`, `r.figures()`, `r.data`, `r.artifacts` |

If a server is already running, code sends the call to that server, and its page shows the run as it happens. Otherwise the model loads in your Python process.

## What the result holds

A result has these keys. Every key is optional.

- `text`: a sentence or a block of text. The app shows it in the output box. Code: `r.text`.
- `table`: columns and rows. The app shows a table. Code: `r.df()` gives a pandas DataFrame, or `None`.
- `plots`: charts. The app draws them in the output. Code: `r.figures()` gives plotly figures (needs plotly).
- `data`: the raw values. Some tools use them to draw on the model view (for example, a patch grid). Code: `r.data`.
- `artifacts`: ids of saved results. The app lists them in its artifact list. Code: `r.artifacts`.
- `run_id` and `status`: the run's number in History and whether it is `done`, `error` or `cancelled`.

If a run fails, `iwb.run` raises `WorkbenchError`. The failed result is in `err.result`, with the error text and the traceback.

## Quick tools and background jobs

A quick tool returns when it finishes. A background job (marked "background job" on its page) shows a progress bar and a Cancel button in the app. In code, `iwb.run` waits for it by default. Pass `wait=False` to get `{"job", "run_id"}` back at once, then call `iwb.wait(job)` later. Ctrl+C in code cancels a job.

## The Stack

The Stack is a list of live edits to the loaded model: add a direction, scale units, zero heads, and so on. Each edit is applied as a forward hook while the model runs. The stored weights do not change, and each edit can be switched on, off or removed.

- The Stack stays on until you remove it or load another model. Loading a model clears it.
- Tools with a `use_stack` input run with the Stack when it is `yes`. Other tools read or change the Stack as their "Stack" line says.
- It survives a server restart when the server (or `iwb.start_server()`) is running. The app then says "Brought back ... from last time".
- Clear it with `iwb.stack.clear()`, or remove items one by one with `iwb.stack.remove(item)`.

How the other things differ:

- **An artifact** is a saved result (a vector, an SAE, a snapshot). It is a file in the data folder. It changes nothing in the model until a Stack edit or a tool uses it.
- **A LoRA** is an adapter attached to the model, with its own on/off switch and strength (`iwb.lora`). It is not a Stack item.
- **A changed model** has new weights written to disk. The Stack never writes weights; it only changes what the model computes while it runs.

## Layers, sites and positions

- **Layers:** `14` is layer 14. `20-27` is layers 20 to 27. `3,10` is two layers. `all` is every layer. A negative number counts from the end: `-1` is the last layer. Layer numbers start at 0.
- **Sites:** where in a layer to read or edit. Text models: `resid_post`, `resid_pre`, `attn_out`, `mlp_out`, `attn_heads`, `mlp_neurons`. Vision-language models add `vis_*` sites (the vision encoder) and `proj_out` (the projector). Image UNets have their own list (`block_in`, `block_out`, and so on). Each tool page says which sites it accepts.
- **Positions:** which tokens an edit touches. `all`, `last`, `prompt` (the prompt tokens), `gen` (the generated tokens), `image` and `text` (for vision-language models), or a list of indices such as `3,4,-1`.

## Why do code and app give different results?

The same tool code runs in both places. The differences come from what the form fills in for you, and from what the app does before it runs a tool. These are the ones found in the code:

1. **Dropdown pick.** When a field with a dropdown is empty, or holds an artifact id that does not exist (such as `0`), the app fills in the first item of the list, for example your newest SAE or first dataset. Code keeps the default, and a tool that needs the id then stops with an error. Fields that already have a value, such as `direction=random`, are left alone.
2. **Layer and strength from a vector.** In the app, picking a saved vector on `stack_add` sets the layer to the vector's layer and sets `coef` to half the typical size of the activations there. Code keeps the defaults `layers=14` and `coef=8`.
3. **Linked fields.** The app fills related fields for you: the SAE an activation set came from, the source and target SAEs of a feature graph, the layers of a CLT graph, and the layer pair of a direction transfer. Code fills none of them.
4. **Vision sites on picture datasets.** In the app, choosing a picture dataset moves the site fields to `vis_*` sites. Code uses the sites you pass.
5. **UNet and VAE forms.** On an image UNet or VAE, the app changes the `stack_add` defaults to `layers=0` and `site=block_out`, and shows only the kinds that apply. Code uses the text-model defaults, so pass these yourself.
6. **Hidden and model-only fields.** Fields marked hidden, or marked for another kind of model, are not in the app form. Code still takes them, with their defaults.
7. **Options of another model kind.** On a text model the app hides the `vis_*` sites and `proj_out` from the site dropdown. Code accepts them and fails later if the model cannot use them.
8. **Queue.** The app's queue merges some queued runs into one run: several `make_direction` layers, `train_transcoder` layers with the same settings, and `train_moe` trainings. Each `iwb.run` call is its own run.
9. **Unknown names.** Code stops with an error on a name the tool does not have. The app ignores such fields.
10. **Model loading.** If no model is loaded, the first run that needs one loads `WB_MODEL` (default `Qwen/Qwen3-0.6B`) without asking, unless `WB_AUTOLOAD=0`.
11. **Stack at start.** Calling `iwb.start_server()` or `iwb.serve()` brings back the last Stack into an empty session. A plain script that never starts a server does not.
12. **Server or in-process.** With a server running, code and page share one model, one Stack and one job list. Without one, the model lives in your process and the page cannot see your runs.

Checked and found the same: seeds, sampling (`do_sample`, `temperature`), and the `chat` flag. The app does not set any of them, so it uses the same defaults as code.
