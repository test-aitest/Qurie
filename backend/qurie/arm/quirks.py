import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from qurie.arm import body

PROFILES = Path(__file__).parent / "profiles"
MAGNET_LOSS_PER_C = 0.002
TIMING = ("delay_s", "lag_s", "sag_rad")


@dataclass(frozen=True)
class Profile:
    name: str
    delay_s: float
    lag_s: float
    sag_rad_per_nm: tuple[float, ...]
    sag_max_rad: float
    moving_rad_s: float
    current_per_nm: tuple[float, ...]
    hold_share: float
    idle_rise_c: tuple[float, ...]
    idle_tau_s: float
    sensor_step_c: float
    current_step_a: float
    spike_chance: float
    spike_c: tuple[int, int]
    supply_v: float
    measured_from: tuple[str, ...] = ()
    cold_start: bool = False
    torque_loss_per_c: float = MAGNET_LOSS_PER_C


@dataclass(frozen=True)
class Timing:
    delay_s: float
    lag_s: float
    sag_rad: float
    measured: tuple[str, ...] = ()
    hold_share: float = 1.0


UNMEASURED = Timing(delay_s=0.0, lag_s=0.2, sag_rad=math.radians(2.0))


def load_profile(path: Path) -> Profile:
    data = json.loads(Path(path).read_text())
    return Profile(**{key: tuple(value) if isinstance(value, list) else value for key, value in data.items()})


def profile_file(name: str) -> Path:
    return PROFILES / f"{name}.json"


SO101_FILE = profile_file("so101")
SO101_REAL = load_profile(SO101_FILE)


def servo(record: Path | None) -> dict:
    return (body.section(Path(record), "servo") or {}) if record is not None else {}


def measured(record: Path | None, base: Profile = SO101_REAL) -> Profile:
    found = servo(record)
    taken = set(found.get("measured", []))
    changes = {key: float(found[key]) for key in ("delay_s", "lag_s", "torque_loss_per_c") if key in taken and key in found}
    if "sag_rad" in taken and "sag_rad" in found and base.sag_max_rad > 0:
        share = float(found["sag_rad"]) / base.sag_max_rad
        changes["sag_rad_per_nm"] = tuple(v * share for v in base.sag_rad_per_nm)
        changes["sag_max_rad"] = float(found["sag_rad"])
    return replace(base, **changes)


def timing(record: Path | None = None, base: Profile | None = None) -> Timing:
    start = UNMEASURED if base is None else Timing(delay_s=base.delay_s, lag_s=base.lag_s, sag_rad=base.sag_max_rad, hold_share=base.hold_share)
    found = servo(record)
    taken = tuple(key for key in TIMING if key in found and key in set(found.get("measured", [])))
    return replace(start, **{key: float(found[key]) for key in taken}, measured=taken)
