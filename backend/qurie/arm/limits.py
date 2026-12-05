import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from qurie.arm import body
from qurie.arm.calibration import RAD_PER_TICK, Calibration
from qurie.arm.families import FEETECH_STS, FamilyProfile

MARGIN_RAD = math.radians(3.0)
MAX_RELATIVE_TARGET_RAD = math.radians(3.0)
MAX_SPEED_RAD_S = 0.2
START_SLACK_RAD = math.radians(5.0)
CABLE_HALF_RAD = math.radians(160.0)
CONTINUOUS_SPAN_RAD = math.radians(300.0)
GRIPPER_WORDS = ("gripper", "finger", "jaw", "claw")
GUARDS = {"margin_rad": MARGIN_RAD, "max_relative_target_rad": MAX_RELATIVE_TARGET_RAD, "max_speed_rad_s": MAX_SPEED_RAD_S, "start_slack_rad": START_SLACK_RAD}
EPS = 1e-9


@dataclass(frozen=True)
class JointSpec:
    name: str
    kind: str
    low: float
    high: float

    @property
    def middle(self) -> float:
        return (self.low + self.high) / 2.0 if math.isfinite(self.low) and math.isfinite(self.high) else 0.0


def joint_kind(name: str, limited: bool, low: float, high: float) -> str:
    if any(word in name.lower() for word in GRIPPER_WORDS):
        return "gripper"
    if not limited or high - low >= CONTINUOUS_SPAN_RAD:
        return "continuous"
    return "revolute"


def joint_specs(model: mujoco.MjModel, names: Sequence[str]) -> list[JointSpec]:
    specs = []
    for name in names:
        joint = model.joint(name).id
        limited = bool(model.jnt_limited[joint])
        low, high = (float(model.jnt_range[joint][0]), float(model.jnt_range[joint][1])) if limited else (-math.inf, math.inf)
        specs.append(JointSpec(name, joint_kind(name, limited, low, high), low, high))
    return specs


def cable_window(spec: JointSpec) -> tuple[float, float]:
    half = min(CABLE_HALF_RAD, (spec.high - spec.low) / 2.0)
    return spec.middle - half, spec.middle + half


def model_window(spec: JointSpec) -> tuple[float, float]:
    return cable_window(spec) if spec.kind == "continuous" else (spec.low, spec.high)


def intersect(first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]:
    return max(first[0], second[0]), min(first[1], second[1])


def tick_radians(calibration: Calibration, index: int, ticks: float) -> float:
    vector = np.array(calibration.zero_ticks, float)
    vector[index] = ticks
    return float(calibration.to_radians(vector)[index])


def radian_ticks(calibration: Calibration, index: int, radians: float) -> float:
    vector = np.zeros(len(calibration.zero_ticks))
    vector[index] = radians
    return float(calibration.to_ticks(vector)[index])


def register_windows(registers: Sequence[tuple[int, int]], calibration: Calibration, profile: FamilyProfile = FEETECH_STS) -> list[tuple[float, float]]:
    windows = []
    for index, (low, high) in enumerate(registers):
        if profile.unbounded(low, high):
            windows.append((-math.inf, math.inf))
            continue
        ends = sorted((tick_radians(calibration, index, low), tick_radians(calibration, index, high)))
        windows.append((ends[0], ends[1]))
    return windows


def fallback_ranges(specs: Sequence[JointSpec], registers: Sequence[tuple[int, int]], calibration: Calibration, profile: FamilyProfile = FEETECH_STS) -> list[tuple[float, float]]:
    return [intersect(model_window(spec), window) for spec, window in zip(specs, register_windows(registers, calibration, profile), strict=True)]


def per_joint(value: float | Mapping[str, float] | Sequence[float], names: Sequence[str]) -> np.ndarray:
    if isinstance(value, Mapping):
        return np.array([float(value.get(name, MAX_RELATIVE_TARGET_RAD)) for name in names])
    if isinstance(value, int | float):
        return np.full(len(names), float(value))
    return np.array(value, float)


def words(name: str) -> str:
    return name.replace("_", " ")


def _listed(names: list[str]) -> str:
    spoken = [words(name) for name in names]
    return spoken[0] if len(spoken) == 1 else ", ".join(spoken[:-1]) + " and " + spoken[-1]


class Refused(ValueError):
    pass


@dataclass(frozen=True)
class Verdict:
    ok: bool
    target: np.ndarray | None
    reason: str
    clipped: tuple[str, ...] = ()


class SoftLimits:
    def __init__(
        self,
        specs: Sequence[JointSpec],
        ranges: Sequence[tuple[float, float]],
        margin: float = MARGIN_RAD,
        max_relative_target: float | Mapping[str, float] | Sequence[float] = MAX_RELATIVE_TARGET_RAD,
        max_speed: float = MAX_SPEED_RAD_S,
        start_slack: float = START_SLACK_RAD,
        sources: Sequence[str] | None = None,
    ):
        self.specs = list(specs)
        self.names = [spec.name for spec in self.specs]
        self.hard = np.array(ranges, float).reshape(len(self.specs), 2)
        self.margin = margin
        self.max_step = per_joint(max_relative_target, self.names)
        self.max_speed = max_speed
        self.start_slack = start_slack
        self.sources = list(sources or ["registers"] * len(self.specs))
        self.task_speed: float | None = None
        low, high = self.hard[:, 0] + margin, self.hard[:, 1] - margin
        narrow = low > high
        self.low = np.where(narrow, self.hard.mean(axis=1), low)
        self.high = np.where(narrow, self.hard.mean(axis=1), high)

    @classmethod
    def fallback(cls, specs: Sequence[JointSpec], registers: Sequence[tuple[int, int]], calibration: Calibration, profile: FamilyProfile = FEETECH_STS, **guards) -> "SoftLimits":
        return cls(specs, fallback_ranges(specs, registers, calibration, profile), **guards)

    @classmethod
    def from_body(cls, path: Path, specs: Sequence[JointSpec], registers: Sequence[tuple[int, int]], calibration: Calibration, profile: FamilyProfile = FEETECH_STS) -> "SoftLimits":
        saved = body.section(path, "limits") or {}
        stored = (body.section(path, "fingerprint") or {}).get("registers", [])
        guards = {**GUARDS, **saved.get("guards", {})}
        ranges = fallback_ranges(specs, registers, calibration, profile)
        sources = ["registers"] * len(specs)
        rows = saved.get("joints", {})
        for index, spec in enumerate(specs):
            row = rows.get(spec.name)
            if row is None or not body.same_registers(stored, list(registers), index):
                continue
            ends = sorted((tick_radians(calibration, index, row["low_ticks"]), tick_radians(calibration, index, row["high_ticks"])))
            ranges[index] = intersect((ends[0], ends[1]), model_window(spec))
            sources[index] = row.get("source", "probe")
        return cls(
            specs,
            ranges,
            margin=guards["margin_rad"],
            max_relative_target=guards["max_relative_target_rad"],
            max_speed=guards["max_speed_rad_s"],
            start_slack=guards["start_slack_rad"],
            sources=sources,
        )

    @property
    def window(self) -> tuple[np.ndarray, np.ndarray]:
        return self.low.copy(), self.high.copy()

    def describe(self) -> list[dict]:
        return [
            {
                "joint": name,
                "kind": spec.kind,
                "low_deg": round(float(np.degrees(lo)), 1),
                "high_deg": round(float(np.degrees(hi)), 1),
                "max_relative_target_deg": round(float(np.degrees(step)), 2),
                "source": source,
            }
            for name, spec, lo, hi, step, source in zip(self.names, self.specs, self.low, self.high, self.max_step, self.sources, strict=True)
        ]

    def start(self, pose: np.ndarray) -> Verdict:
        pose = np.asarray(pose, float)
        past = np.maximum(self.hard[:, 0] - pose, pose - self.hard[:, 1])
        worst = int(np.argmax(past))
        if past[worst] > self.start_slack + EPS:
            name = words(self.names[worst])
            return Verdict(False, None, f"The {name} reads {np.degrees(pose[worst]):.1f}°, {np.degrees(past[worst]):.1f}° past its range. Check the calibration before moving.")
        outside = [self.names[i] for i in range(len(pose)) if pose[i] < self.low[i] - EPS or pose[i] > self.high[i] + EPS]
        reason = f"The {_listed(outside)} {'starts' if len(outside) == 1 else 'start'} outside the safe range, so {'it' if len(outside) == 1 else 'they'} may only move inward." if outside else ""
        return Verdict(True, pose, reason, tuple(outside))

    def check(self, here: np.ndarray, target: np.ndarray, seconds: float | None, max_speed: float | None = None) -> Verdict:
        here = np.asarray(here, float)
        target = np.asarray(target, float)
        clipped = np.clip(target, np.minimum(self.low, here), np.maximum(self.high, here))
        kept = tuple(name for name, before, after in zip(self.names, target, clipped, strict=True) if abs(before - after) > EPS)
        step = np.abs(clipped - here)
        over = step - self.max_step
        worst = int(np.argmax(over))
        if over[worst] > EPS:
            name = words(self.names[worst])
            return Verdict(
                False, None, f"The {name} was asked to move {np.degrees(step[worst]):.1f}° in one step. The per-step cap (LeRobot's max_relative_target) is {np.degrees(self.max_step[worst]):.1f}°."
            )
        limit = self.max_speed if max_speed is None else max_speed
        speed = step / max(seconds, EPS) if seconds is not None else np.zeros_like(step)
        fastest = int(np.argmax(speed))
        if speed[fastest] > limit + EPS:
            name = words(self.names[fastest])
            scope = "outside a learned task" if max_speed is None else "for this task"
            return Verdict(False, None, f"The {name} was asked to move at {speed[fastest]:.2f} rad/s. The most {scope} is {limit:.2f} rad/s.")
        reason = f"Kept the {' and '.join(words(name) for name in kept)} inside the safe range." if kept else ""
        return Verdict(True, clipped, reason, kept)

    def _from(self, arm, here: np.ndarray, target: np.ndarray, speeds: np.ndarray) -> Verdict:
        moving = np.abs(arm.calibration.to_ticks(target) - arm.calibration.to_ticks(here))
        seconds = float(np.max(moving / np.where(speeds > 0, speeds, np.inf))) if speeds.all() else None
        return self.check(here, target, seconds, self.task_speed)

    def gate(self, arm, target: np.ndarray, speeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        speeds = np.asarray(speeds, float)
        last = arm._last_goal
        verdict = self._from(arm, last if last is not None else arm.read_radians(), target, speeds)
        if not verdict.ok and last is not None:
            verdict = self._from(arm, arm.read_radians(), target, speeds)
        if not verdict.ok:
            raise Refused(verdict.reason)
        limit = (self.max_speed if self.task_speed is None else self.task_speed) / RAD_PER_TICK
        return verdict.target, np.where(speeds > 0, np.minimum(speeds, limit), speeds)


def model_limits(model: mujoco.MjModel, joints: Sequence[str]) -> SoftLimits:
    specs = joint_specs(model, joints)
    return SoftLimits.fallback(specs, [(0, 0)] * len(specs), Calibration.centered())
