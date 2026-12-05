import json
import os
import time
from pathlib import Path

from qurie.settings import Settings

BODY_FILE = "body.json"
SECTIONS = ("fingerprint", "limits", "load", "orientation", "rest", "servo", "turns")
PER_JOINT = ("limits", "orientation")
FINGERPRINT_TICKS = 4


def path_for(settings: Settings) -> Path:
    return settings.path("robot", BODY_FILE)


def stamp(at: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if at is None else at))


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}


def section(path: Path, name: str) -> dict | None:
    entry = read(path).get(name)
    return None if entry is None else entry["data"]


def provenance(path: Path, name: str) -> dict | None:
    entry = read(path).get(name)
    return None if entry is None else {key: value for key, value in entry.items() if key != "data"}


def _save(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(draft, path)


def write(path: Path, name: str, data: dict, source: str, port: str | None = None, file: str | None = None, at: float | None = None) -> None:
    if name not in SECTIONS:
        raise ValueError(f"Unknown section {name}")
    record = read(path)
    entry = {"source": source, "port": port, "at": stamp(at), "data": data}
    if file is not None:
        entry["file"] = file
    record[name] = entry
    _save(path, record)


def write_joints(path: Path, name: str, rows: dict[str, dict], source: str, port: str | None = None, file: str | None = None, extra: dict | None = None, at: float | None = None) -> None:
    if name not in PER_JOINT:
        raise ValueError(f"{name} is not kept per joint")
    old = section(path, name) or {}
    joints = dict(old.get("joints", {}))
    for joint, row in rows.items():
        joints[joint] = {**row, "source": source, "port": port, "at": stamp(at), **({"file": file} if file is not None else {})}
    write(path, name, {**old, **(extra or {}), "joints": joints}, source, port, file, at)


def fingerprint(bus: str, motors: dict[int, int], registers: list[tuple[int, int]], ids: tuple[int, ...], firmware: dict[int, str] | None = None) -> dict:
    return {"bus": bus, "ids": list(ids), "models": [motors.get(m) for m in ids], "registers": [list(r) for r in registers], "firmware": {str(k): v for k, v in (firmware or {}).items()}}


def same_registers(stored: list, live: list, index: int, within: int = FINGERPRINT_TICKS) -> bool:
    if index >= len(stored) or index >= len(live):
        return False
    return all(abs(int(a) - int(b)) <= within for a, b in zip(stored[index], live[index], strict=True))


def turns(path: Path) -> dict:
    return section(path, "turns") or {"powered": False, "joints": {}}


def settle_turns(path: Path, names: list[str], ticks: dict[str, float], source: str = "go_to_pose") -> None:
    state = turns(path)
    joints = dict(state.get("joints", {}))
    for name in names:
        joints[name] = {"turns": 0, "ticks": round(ticks[name], 1), "known": True}
    write(path, "turns", {"powered": True, "joints": joints}, source)


def track_turns(path: Path, ticks: dict[str, float], ticks_per_turn: int, source: str = "live") -> dict:
    state = turns(path)
    joints = dict(state.get("joints", {}))
    for name, now in ticks.items():
        last = joints.get(name)
        if last is None:
            continue
        jump = now - last["ticks"]
        wraps = -1 if jump > ticks_per_turn / 2 else 1 if jump < -ticks_per_turn / 2 else 0
        joints[name] = {**last, "turns": last["turns"] + wraps, "ticks": round(now, 1)}
    write(path, "turns", {**state, "joints": joints}, source)
    return joints


def release_turns(path: Path, source: str = "release") -> None:
    state = turns(path)
    joints = {name: {**row, "known": False} for name, row in state.get("joints", {}).items()}
    write(path, "turns", {"powered": False, "joints": joints}, source)
