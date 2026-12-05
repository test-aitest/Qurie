import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from qurie.arm import body
from qurie.arm.families import FEETECH_STS, FamilyProfile
from qurie.arm.limits import JointSpec

SOURCE = "lerobot-calibration"
MATCH_TICKS = body.FINGERPRINT_TICKS


@dataclass(frozen=True)
class Imported:
    file: Path | None
    covered: tuple[str, ...]
    line: str


def calibration_root(env: Mapping[str, str] = os.environ) -> Path:
    if env.get("HF_LEROBOT_CALIBRATION"):
        return Path(env["HF_LEROBOT_CALIBRATION"]).expanduser()
    if env.get("HF_LEROBOT_HOME"):
        return Path(env["HF_LEROBOT_HOME"]).expanduser() / "calibration"
    return Path(env.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "lerobot" / "calibration"


def files(robot_type: str, env: Mapping[str, str] = os.environ) -> list[Path]:
    folder = calibration_root(env) / "robots" / robot_type
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def _number(value) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int | float):
        return round(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    return None


def rows(path: Path) -> dict[str, dict[str, int]]:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    found = {}
    for joint, row in data.items() if isinstance(data, dict) else ():
        if not isinstance(row, dict):
            continue
        low, high = _number(row.get("range_min")), _number(row.get("range_max"))
        if low is None or high is None:
            continue
        found[joint] = {"id": _number(row.get("id")), "drive_mode": _number(row.get("drive_mode")) or 0, "homing_offset": _number(row.get("homing_offset")) or 0, "range_min": low, "range_max": high}
    return found


def match(found: Mapping[str, dict], names: Sequence[str], ids: Sequence[int], registers: Sequence[tuple[int, int]]) -> tuple[tuple[str, ...], str]:
    for index, name in enumerate(names):
        row = found.get(name)
        if row is None:
            continue
        if row["id"] is not None and row["id"] != ids[index]:
            return (), f"it puts the {name.replace('_', ' ')} on motor {row['id']}, the arm has it on motor {ids[index]}"
        if not body.same_registers([[row["range_min"], row["range_max"]]], [list(registers[index])], 0, MATCH_TICKS):
            low, high = registers[index]
            return (), f"its {name.replace('_', ' ')} range {row['range_min']}–{row['range_max']} does not match the servo's {low}–{high}"
    return tuple(name for name in names if name in found), ""


def import_into(
    path: Path,
    robot_type: str,
    specs: Sequence[JointSpec],
    ids: Sequence[int],
    motors: Mapping[int, int],
    registers: Sequence[tuple[int, int]],
    profile: FamilyProfile = FEETECH_STS,
    port: str | None = None,
    env: Mapping[str, str] = os.environ,
) -> Imported:
    names = [spec.name for spec in specs]
    candidates = files(robot_type, env) if robot_type else []
    if not candidates:
        return Imported(None, (), f"No LeRobot calibration for {robot_type or 'this robot'}, so I will probe every joint")
    misses = []
    for file in candidates:
        found = rows(file)
        covered, why = match(found, names, ids, registers)
        if not covered:
            misses.append(f"Ignored the LeRobot calibration {file.name}: {why or 'it has no joints I know'}")
            continue
        limits, orientation = {}, {}
        for index, spec in enumerate(specs):
            if spec.name not in covered:
                continue
            row = found[spec.name]
            sign = -1 if row["drive_mode"] else 1
            middle = (row["range_min"] + row["range_max"]) / 2.0
            limits[spec.name] = {"kind": spec.kind, "low_ticks": row["range_min"], "high_ticks": row["range_max"], "ends": [SOURCE, SOURCE]}
            orientation[spec.name] = {
                "sign": sign,
                "offset": sign * (profile.center_tick - middle) * profile.rad_per_tick,
                "status": "ok",
                "reference": SOURCE,
                "sign_from": "drive_mode",
                "homing_offset": row["homing_offset"],
                "evidence": [f"LeRobot calibration: range {row['range_min']}–{row['range_max']}, drive mode {row['drive_mode']}"],
            }
        body.write(path, "fingerprint", body.fingerprint(profile.bus, dict(motors), list(registers), tuple(ids)), SOURCE, port, str(file))
        body.write_joints(path, "limits", limits, SOURCE, port, str(file))
        body.write_joints(path, "orientation", orientation, SOURCE, port, str(file))
        left = [name for name in names if name not in covered]
        rest = f", I will probe the {', '.join(n.replace('_', ' ') for n in left)}" if left else ""
        return Imported(file, covered, f"Imported the LeRobot calibration {file.name} for {len(covered)} joints{rest}")
    return Imported(None, (), misses[0])
