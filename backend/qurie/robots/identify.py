import math
from collections import Counter
from dataclasses import dataclass
from functools import cache

import mujoco_menagerie

from qurie.arm.families import FEETECH_STS, FamilyProfile, by_bus
from qurie.arm.limits import JointSpec, joint_specs, model_window
from qurie.robots import catalog

SCAN_IDS = tuple(range(1, 17))
EXACT_BASE = 0.7
RANGE_SHARE = 0.29
PARTIAL_SHARE = 0.6
RANGE_FIT_RAD = math.radians(30.0)


@dataclass(frozen=True)
class Seen:
    bus: str
    motors: dict[int, int]
    registers: dict[int, tuple[int, int]]


@dataclass(frozen=True)
class Candidate:
    robot: str
    name: str
    score: float
    why: str


@dataclass(frozen=True)
class Identification:
    status: str
    robot: str | None
    confidence: float
    description: str
    candidates: tuple[Candidate, ...]
    seen: Seen
    model: str | None = None
    docs: tuple[str, ...] = ()
    lerobot_type: str | None = None


def scan(bus, profile: FamilyProfile = FEETECH_STS, ids: tuple[int, ...] = SCAN_IDS) -> Seen:
    motors, registers = {}, {}
    for motor in ids:
        if not bus.ping(motor):
            continue
        motors[motor] = int.from_bytes(bus.read(motor, profile.model_address, 2), "little")
        low = int.from_bytes(bus.read(motor, profile.min_address, 2), "little")
        high = int.from_bytes(bus.read(motor, profile.max_address, 2), "little")
        registers[motor] = (low, high)
    return Seen(profile.bus, motors, registers)


@cache
def model_specs(menagerie: str, joints: tuple[str, ...]) -> tuple[JointSpec, ...] | None:
    meta = mujoco_menagerie.get(menagerie)
    store = mujoco_menagerie.Cache()
    if not store.is_cached(meta):
        return None
    return tuple(joint_specs(meta.model(meta.default_model, cache=store), joints))


def range_fit(entry: catalog.RobotEntry, seen: Seen, profile: FamilyProfile) -> float | None:
    specs = model_specs(entry.menagerie, entry.joints) if entry.joints else None
    if specs is None:
        return None
    marks = []
    for motor, spec in zip(entry.signature.ids, specs, strict=True):
        low, high = seen.registers.get(motor, (0, 0))
        if profile.unset(low, high) or spec.kind == "continuous" and not profile.unbounded(low, high):
            marks.append(0.5)
        elif profile.unbounded(low, high):
            marks.append(1.0 if spec.kind == "continuous" else 0.5)
        else:
            lo, hi = model_window(spec)
            marks.append(1.0 if abs((high - low) * profile.rad_per_tick - (hi - lo)) <= RANGE_FIT_RAD else 0.0)
    return sum(marks) / len(marks)


def _ids(numbers: list[int]) -> str:
    runs, start = [], None
    for index, number in enumerate(numbers):
        if start is None:
            start = number
        if index + 1 == len(numbers) or numbers[index + 1] != number + 1:
            runs.append(str(start) if start == number else f"{start}–{number}")
            start = None
    return ", ".join(runs)


def _motors(seen: Seen, profile: FamilyProfile | None) -> str:
    named = Counter(profile.motor_name(model) if profile else f"model {model}" for model in seen.motors.values())
    parts = [f"{count} {name} motor{'s' if count > 1 else ''}" for name, count in named.most_common()]
    return " and ".join(parts)


def _issues(signature: catalog.Signature, seen: Seen, profile: FamilyProfile | None) -> tuple[int, list[str]]:
    expected = dict(zip(signature.ids, signature.models, strict=True))
    missing = [m for m in expected if m not in seen.motors]
    extra = [m for m in sorted(seen.motors) if m not in expected]
    wrong = [m for m in expected if m in seen.motors and seen.motors[m] != expected[m]]
    name = (lambda model: profile.motor_name(model)) if profile else (lambda model: f"model {model}")
    issues = []
    if missing:
        issues.append(f"motor {_ids(missing)} did not answer")
    if extra:
        issues.append(f"motor {_ids(extra)} is not part of {signature.phrase}")
    issues.extend(f"motor {m} is {name(seen.motors[m])} where {signature.phrase} has {name(expected[m])}" for m in wrong)
    matched = len(expected) - len(missing) - len(wrong)
    return matched, issues


def identify(seen: Seen, robots: tuple[catalog.RobotEntry, ...] = catalog.ROBOTS) -> Identification:
    profile = by_bus(seen.bus)
    motors = _motors(seen, profile)
    exact, partial = [], []
    for entry in robots:
        signature = entry.signature
        if signature is None or signature.bus != seen.bus:
            continue
        matched, issues = _issues(signature, seen, profile)
        if not issues:
            fit = range_fit(entry, seen, profile) if profile else None
            score = EXACT_BASE + RANGE_SHARE * (0.5 if fit is None else fit)
            exact.append((entry, Candidate(entry.id, entry.display_name, round(score, 2), f"Found {signature.phrase} · {motors}")))
        elif matched:
            union = len(set(signature.ids) | set(seen.motors))
            why = "; ".join(issues)
            partial.append((entry, Candidate(entry.id, entry.display_name, round(PARTIAL_SHARE * matched / union, 2), why[0].upper() + why[1:])))
    if len(exact) == 1:
        entry, candidate = exact[0]
        return Identification("match", entry.id, candidate.score, candidate.why, (candidate,), seen, model=entry.menagerie, docs=entry.docs, lerobot_type=entry.signature.lerobot_type or None)
    if exact:
        phrases = " or ".join(entry.signature.phrase for entry, _ in exact)
        ranked = tuple(sorted((c for _, c in exact), key=lambda c: -c.score))
        return Identification("ambiguous", None, ranked[0].score, f"Found {motors} that could be {phrases}", ranked, seen)
    ranked = tuple(sorted((c for _, c in partial), key=lambda c: -c.score))
    others = tuple(Candidate(e.id, e.display_name, 0.0, "Pick it if this is the robot") for e in robots if e.connects and e.id not in {c.robot for c in ranked})
    if not seen.motors:
        return Identification("unknown", None, 0.0, "No motors answered on the bus", ranked + others, seen)
    return Identification("unknown", None, ranked[0].score if ranked else 0.0, f"Found {motors} on IDs {_ids(sorted(seen.motors))} · not a robot I know yet", ranked + others, seen)
