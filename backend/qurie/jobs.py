import json
from pathlib import Path

from qurie.heat.fit import HEAT_FILE
from qurie.learn.gate import GATE_FILE
from qurie.live import RUN_FILE

SPEC_FILE = "spec.json"


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _passed(body: dict | None) -> bool | None:
    return None if body is None else bool(body.get("passed"))


def _describe(folder: Path, at: float) -> dict | None:
    task = _read(folder / SPEC_FILE)
    if task is None:
        return None
    spec = task.get("spec") or {}
    heat = _read(folder / HEAT_FILE)
    gate = _read(folder / GATE_FILE)
    run = _read(folder / RUN_FILE)
    return {
        "job": folder.name,
        "request": str(task.get("request", "")),
        "cube_g": round(spec["cube_kg"] * 1000) if "cube_kg" in spec else None,
        "minutes": spec.get("minutes"),
        "at": at,
        "heat": None if heat is None else _passed(heat.get("cert")),
        "sim": _passed(gate),
        "held": None if gate is None else gate.get("held"),
        "of": None if gate is None else gate.get("of"),
        "run": None if run is None else {"arm": run.get("arm", "sim"), "finished": (run.get("result") or {}).get("trip") is None},
    }


def recent(home: Path, skip: str = "", limit: int = 5) -> list[dict]:
    root = home / "jobs"
    if not root.is_dir():
        return []
    found = []
    for folder in root.iterdir():
        if folder.name.startswith(".") or folder.name == skip or not (folder / SPEC_FILE).is_file():
            continue
        found.append((max(path.stat().st_mtime for path in folder.iterdir()), folder))
    found.sort(key=lambda item: item[0], reverse=True)
    listed = []
    for at, folder in found:
        described = _describe(folder, at)
        if described is not None:
            listed.append(described)
        if len(listed) == limit:
            break
    return listed
