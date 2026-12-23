"""Interpretability Workbench: look inside a language model, edit it with a Stack of interventions, watch it in a 3D web app.

    import interpretability_workbench as iwb
    iwb.load("Qwen/Qwen3-0.6B")
    iwb.start_server()                                    # the web app, on this same model and Stack
    iwb.stack.push("scale", layers=4, site="mlp_neurons", dims=[20, 274], factor=0)
    iwb.preview_stack("The capital of France is")         # output with the Stack off and on
    iwb.stack                                             # the Stack (push / toggle / remove / clear / scoped)
    iwb.run("logit_lens", prompt="...")                   # any tool of the web app; iwb.list_tools(), iwb.help(name)

If a workbench server is already running (WB_URL, default http://127.0.0.1:8770), every call goes to it instead, so its
page shows each change as it happens. The implementation lives in the internal `intr_wrkbnch` package (intr_wrkbnch/api.py).
"""
from intr_wrkbnch.api import (Loras, Result, Stack, WorkbenchError, backend, connect, help, list_tools, load, lora, preview_stack, read, set_image,
                              run, serve, session, stack, start_server, status, stop, stop_server, use_local, wait)

__version__ = "1.1.0.dev0"
__all__ = ["Loras", "Result", "Stack", "WorkbenchError", "backend", "lora", "connect", "help", "list_tools", "load", "preview_stack", "read", "set_image",
           "run", "serve", "session", "stack", "start_server", "status", "stop", "stop_server", "use_local", "wait"]
