"""Interp Workbench server.  Run:  .venv\\Scripts\\python -u app.py   then open http://127.0.0.1:8770/ui

The app and its routes live in intr_wrkbnch/server.py; this file keeps `python app.py` and `uvicorn app:app` working."""
from intr_wrkbnch.server import app, main  # noqa: F401

if __name__ == "__main__":
    main()
