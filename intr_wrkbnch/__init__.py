"""Interp Workbench.  `import intr_wrkbnch` gives the Python API (intr_wrkbnch/api.py): iwb.load, iwb.run, iwb.stack, iwb.read, iwb.serve, ...

Names are loaded on first use, so `import intr_wrkbnch.core...` (as the server does) stays as light as before."""
_API = ("stack", "run", "wait", "load", "read", "status", "list_tools", "help", "connect", "use_local", "backend",
        "serve", "stop", "start_server", "stop_server", "preview_stack", "set_image", "session", "Result", "WorkbenchError", "Stack", "lora", "Loras")


def __getattr__(name):
    if name in _API:
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module 'wb' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_API))
