"""Use a Hugging Face model that is already on disk instead of re-downloading it.

`from_pretrained("org/name")` asks the Hub for the newest revision of `main`. When the repo has moved on since the model was
downloaded (or the id is typed with different capitals), it downloads everything again even though a complete copy sits in the
cache. `resolve_local()` finds that copy -- matching the repo id case-insensitively -- and returns the snapshot folder, which
`from_pretrained` loads straight from disk. Set WB_UPDATE_MODELS=1 to skip this and always fetch the newest revision."""
from __future__ import annotations

import json
import os
from pathlib import Path


def _hub_cache() -> Path:
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except Exception:
        return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def _complete(snap: Path) -> bool:
    """A snapshot is usable when its config and tokenizer are there and every weight file it needs resolves to a real, finished file."""
    if not (snap / "config.json").exists():
        return False
    if not any((snap / n).exists() for n in ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json")):
        return False
    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx = snap / idx_name
        if idx.exists():
            try:
                shards = set(json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {}).values())
            except Exception:
                return False
            return bool(shards) and all((snap / s).exists() for s in shards)
    return any(snap.glob("*.safetensors")) or any(snap.glob("pytorch_model*.bin"))


def find_snapshot(repo_id: str) -> tuple[Path, str] | None:
    """(snapshot folder, repo id with the cache's own capitalisation) for a complete cached copy of `repo_id`, else None."""
    if "/" not in repo_id or repo_id.count("/") != 1:
        return None
    want = "models--" + repo_id.replace("/", "--")
    hub = _hub_cache()
    if not hub.is_dir():
        return None
    repo = next((d for d in hub.iterdir() if d.is_dir() and d.name.lower() == want.lower()), None)
    if repo is None or not (repo / "snapshots").is_dir():
        return None
    snaps = [s for s in (repo / "snapshots").iterdir() if s.is_dir() and _complete(s)]
    if not snaps:
        return None
    main_ref = repo / "refs" / "main"
    pref = main_ref.read_text().strip() if main_ref.exists() else ""
    snaps.sort(key=lambda s: (s.name == pref, s.stat().st_mtime), reverse=True)     # what `main` pointed to, else the newest
    name = repo.name[len("models--"):].replace("--", "/", 1)
    return snaps[0], name


def resolve_local(ref: str, log=print) -> tuple[str, str]:
    """(what to pass to from_pretrained, name to show / record). A folder or an uncached id comes back unchanged."""
    if os.environ.get("WB_UPDATE_MODELS") == "1" or Path(ref).exists():
        return ref, ref
    hit = find_snapshot(ref)
    if not hit:
        return ref, ref
    snap, name = hit
    log(f"{name}: using the copy already on disk ({snap.name[:8]}), no download")
    return str(snap), name
