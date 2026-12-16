"""A small pipeline: find the MLP neurons that fire hardest on a prompt, switch them off, and compare the output.

    python examples/pipeline.py

With a workbench server already running (python app.py), everything goes to it and its page shows each step as it
happens. Without one, the model loads here and the web app opens on this same process."""
import numpy as np

import interpretability_workbench as iwb

PROMPT = "The capital of France is"
LAYER = 4

iwb.load("Qwen/Qwen3-0.6B")          # does nothing if that model is already loaded
url = iwb.start_server()             # opens the web app (or the running server's page)

tokens, acts = iwb.read(PROMPT, layer=LAYER, site="mlp_neurons")     # (tokens x neurons) numpy array
top = np.argsort(-np.abs(acts[-1]))[:4]
print(f"strongest L{LAYER} neurons at {tokens[-1]!r}: {top.tolist()}")

iwb.stack.push("scale", layers=LAYER, site="mlp_neurons", dims=top, factor=0, label=f"top-4 L{LAYER} neurons off")
iwb.preview_stack(PROMPT, max_new_tokens=12)   # prints the Stack, then the output with it off and on

# Edits pushed inside a scoped block are removed again at its end:
with iwb.stack.scoped():
    iwb.stack.push("bypass", layers=6, part="attn")
    print(iwb.run("generate", prompt=PROMPT, max_new_tokens=12, compare_base=False).df())

print(iwb.stack)                     # the first edit is still there, and in the page
iwb.serve(block=True)                # keep the web app open until Ctrl+C (only needed when it runs in this process)
