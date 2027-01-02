"""save_trajectories: copy the drawable data of layer_trajectory_3d / patch_trajectory / logit_lens runs into a `trajectory` artifact, so the
lines drawn above the model in the 3D scene survive run-log cleanup. The artifact is a folder with one set.json:
  {"items": [{"kind": "traj" | "patch" | "lens", "source_run": id, "name": str, "data": {...}}]}
The scene (static/ui/js/scene.js) draws every item of every shown trajectory artifact."""
from __future__ import annotations

import json
import re
import time

from pydantic import BaseModel, Field

from ..core import db
from ..core.picture_form import KINDS
from ..core.registry import get_run, tool
from ..core.session import SESSION

LENS_KEYS = ("prompt", "tokens", "last_top1_p", "last_top", "target", "target_prob", "target_rank", "stack")


def _ids(s: str) -> list[int]:
    out = [int(x) for x in re.split(r"[\s,;]+", str(s).replace("#", "")) if x]
    if not out:
        raise ValueError("run_ids is empty: give run ids of layer_trajectory_3d, patch_trajectory and/or logit_lens runs, e.g. 41, 42")
    return list(dict.fromkeys(out))


def pack_run(rid: int) -> dict:
    """The drawable part of one run as a set item. Raises a clear error for runs that cannot be drawn."""
    r = get_run(rid)
    res = r.get("result") or {}
    if r["status"] != "done" or res.get("error"):
        raise ValueError(f"run #{rid} did not finish ({r['status']}): nothing to save")
    data = res.get("data") or {}
    if r["tool"] == "layer_trajectory_3d":
        if not data.get("paths"):
            raise ValueError(f"run #{rid} was recorded before 3D paths existed: replay it, then save the new run")
        n = len(data["prompts"])
        return {"kind": "traj", "source_run": rid, "name": f"trajectories #{rid} ({n} prompt{'s' if n != 1 else ''})", "data": data}
    if r["tool"] == "patch_trajectory":
        n = len(data["paths"])
        return {"kind": "patch", "source_run": rid, "name": f"patch paths #{rid} ({n} path{'s' if n != 1 else ''})", "data": data}
    if r["tool"] == "logit_lens":
        if not data.get("last_top"):
            raise ValueError(f"run #{rid} was recorded before per-layer top tokens were saved: replay it, then save the new run")
        p = (data.get("prompt") or r["inputs"].get("prompt") or "").strip().replace("\n", " ")
        return {"kind": "lens", "source_run": rid, "name": f"logit lens #{rid} · {p[:40]}", "data": {k: data[k] for k in LENS_KEYS if k in data}}
    raise ValueError(f"run #{rid} is a {r['tool']} run: only layer_trajectory_3d, patch_trajectory and logit_lens runs can be saved here")


class SaveTrajIn(BaseModel):
    run_ids: str = Field("", description="ids of layer_trajectory_3d, patch_trajectory and/or logit_lens runs, comma or space separated (e.g. 41, 42)")
    name: str = Field("", description="name of the saved set (blank = a name built from the runs)")


@tool("save_trajectories", "Inspect", "Save trajectory set",
      "Copy the lines drawn above the model (trajectory, patch-trajectory and logit-lens runs) into a saved 'trajectory' artifact.", SaveTrajIn,
      kinds=KINDS)
def save_trajectories(inp: SaveTrajIn, ctx):
    ids = _ids(inp.run_ids)
    items = [pack_run(i) for i in ids]
    name = inp.name.strip() or f"trajectory set · runs {', '.join('#' + str(i) for i in ids)}"
    folder = db.artifact_dir("trajectory") / re.sub(r"[^\w.\-]", "_", f"{name}_{int(time.time())}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "set.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    meta = {"runs": ids, "n_items": len(items), "kinds": sorted({i["kind"] for i in items}), "items": [i["name"] for i in items],
            "layers": max((i["data"].get("layers") or len(i["data"].get("last_top") or i["data"].get("lm_layers") or i["data"].get("vis_levels") or [])) for i in items)}
    aid = db.add_artifact(name, "trajectory", SESSION.source, meta, str(folder))
    return {"text": f"saved trajectory set #{aid} '{name}': " + "; ".join(i["name"] for i in items) + ". Tick its eye in the library to draw it above the model.",
            "artifacts": [aid], "data": meta}
