"""Importing this package registers every tool module in this folder."""
import importlib
import pkgutil

LOAD_ERRORS: dict[str, str] = {}

for _m in pkgutil.iter_modules(__path__):
    try:
        importlib.import_module(f"{__name__}.{_m.name}")
    except Exception as e:  # one broken tool file must not take the server down
        LOAD_ERRORS[_m.name] = f"{type(e).__name__}: {e}"
