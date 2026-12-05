import functools
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from qurie.arm import body, sts
from qurie.arm.arm import STEADY_READINGS
from qurie.arm.bus import BusError
from qurie.arm.calibration import TICKS_PER_TURN
from qurie.arm.families import FEETECH_STS, FamilyProfile
from qurie.arm.guard import CUT_MARGIN_C, LOW_VOLTAGE_V
from qurie.arm.home import JOINT_WORDS, REST_RAD
from qurie.arm.motion import ArmModel, Reading, read, words
from qurie.arm.quirks import UNMEASURED, Timing
from qurie.arm.sts import PacketError
from qurie.heat import plan
from qurie.heat.plan import PEAK_PER_MEAN
from qurie.sim import reach, so101, task

WATCH_S = 10.0
WATCH_EVERY_S = 1.0
STEADY_RISE_C = 1.0
START_BELOW_STOP_C = 5.0
RANGE_MARGIN_RAD = float(np.radians(2.0))
SAME_START_C = 1.0
WARN_TORQUE_SHARE = 0.6
SAFE_TORQUE_SHARE = 0.8
SAFE_SPEED_SHARE = 0.6
WARN_SPEED_SHARE = 0.8
PITCHES = np.linspace(*task.PITCH_RANGE, 17)
CARRY_PITCHES = np.linspace(*getattr(task, "CARRY_PITCH", task.PITCH_RANGE), 9)
FORCE_SHARE = SAFE_TORQUE_SHARE - 0.05
MIN_WARM_C = 10.0
TASK_STEP_S = 0.02
LIGHTER_STEP_KG = 0.01
READ_ERRORS = (BusError, PacketError, OSError)
PASS, WARN, BLOCK = "pass", "warn", "block"
ARM, POSE, RUN, TASK = "arm", "pose", "run", "task"


@dataclass(frozen=True)
class Finding:
    joint: str
    state: str
    reason: str
    fix: str


@dataclass
class Facts:
    arm: Any
    stop_at_c: float = math.inf
    port: str | None = None
    calibration: Path | None = None
    rest: np.ndarray | None = None
    joint_ranges: list[tuple[float, float]] | None = None
    window_s: float | None = None
    thermal: Path | None = None
    wait: Callable[[float], None] | None = time.sleep
    seconds: float = WATCH_S
    readings: np.ndarray | None = field(default=None, repr=False)
    path: list[np.ndarray] | None = field(default=None, repr=False)
    load_kg: float = 0.0
    load_size_m: float | None = None
    path_s: float | None = None
    held_kg: float | None = None
    torque_loss_per_c: float = 0.0
    record: Path | None = None
    model: mujoco.MjModel | None = field(default=None, repr=False)
    limits: Any = field(default=None, repr=False)
    profile: FamilyProfile = FEETECH_STS
    timing: Timing = UNMEASURED
    at_rest: bool = True
    holding: bool = False
    may_move: bool = False
    clock: Callable[[], float] | None = None
    findings: list[Finding] = field(default_factory=list)
    reading: Reading | None = field(default=None, repr=False)
    body_model: ArmModel | None = field(default=None, repr=False)
    servo_found: dict | None = None
    carry: Any = None

    @property
    def names(self) -> list[str]:
        return self.limits.names if self.limits is not None else []

    @property
    def kinds(self) -> list[str]:
        return [spec.kind for spec in self.limits.specs] if self.limits is not None else []

    def now(self) -> Reading:
        if self.reading is None:
            self.reading = read(self.arm)
        return self.reading

    def shape(self) -> ArmModel:
        if self.body_model is None:
            self.body_model = ArmModel(self.model, self.names, self.carry)
        return self.body_model

    def saved(self, name: str) -> dict | None:
        return body.section(self.record, name) if self.record is not None else None

    def found(self, found: list[Finding]) -> list[Finding]:
        self.findings.extend(found)
        return found

    def temperatures(self) -> np.ndarray:
        if self.readings is None:
            count = round(self.seconds / WATCH_EVERY_S) + 1
            rows = []
            for index in range(count):
                if index:
                    self.wait(WATCH_EVERY_S)
                rows.append([float(p.temperature_c) for p in self.arm.read_present()])
            self.readings = np.array(rows)
        return self.readings

    def steadied(self) -> np.ndarray:
        raw = self.temperatures()
        width = min(STEADY_READINGS, len(raw))
        return np.array([np.median(raw[i : i + width], axis=0) for i in range(len(raw) - width + 1)])

    def start_c(self) -> list[float]:
        return self.steadied()[-1].tolist()


@dataclass(frozen=True)
class TaskFacts:
    spec: task.Spec
    family: FamilyProfile
    pick: np.ndarray = field(default_factory=lambda: task.CUBE_HOME.copy())
    place: np.ndarray = field(default_factory=lambda: np.array([task.REACH_X[1], task.CUBE_HOME[1], task.CUBE_HALF]))

    def points(self) -> list[tuple[str, np.ndarray]]:
        if isinstance(getattr(self.spec, "motion", None), task.Swing):
            return [("swing", task.tip_at(pose)) for pose in self.spec.motion.poses()]
        if getattr(self.spec, "carry", False):
            back = np.array([task.CARRY_X[1], task.CUBE_HOME[1], task.CARRY_Z[1]])
            ahead = back + np.array([task.CARRY_SPAN[1], 0.0, 0.0])
            return [("carry", back), ("carry", ahead), ("carry", back)]
        up = np.array([0.0, 0.0, task.PRE_M])
        lift = np.array([0.0, 0.0, self.spec.lift_m])
        pick, place = np.asarray(self.pick, float), np.asarray(self.place, float)
        return [("pick", pick + up), ("pick", pick), ("pick", pick + lift), ("place", place + lift), ("place", place), ("place", place + up)]

    def poses(self) -> list[np.ndarray | None]:
        if isinstance(getattr(self.spec, "motion", None), task.Swing):
            return list(self.spec.motion.poses())
        arm = _planar()
        poses = []
        pitches = CARRY_PITCHES if getattr(self.spec, "carry", False) else PITCHES
        for _, point in self.points():
            joints, ok = arm.solve(point[0], point[2], pitches)
            found = np.flatnonzero(ok)
            poses.append(np.array([0.0, *joints[found[0]], 0.0, task.GRIP_CLOSED]) if len(found) and point[2] >= task.CUBE_HALF else None)
        return poses


@functools.cache
def _planar() -> reach.PlanarArm:
    return reach.PlanarArm.from_model(so101.build(held_load_kg=0.0, scene=False))


@functools.cache
def _loaded(kg: float) -> mujoco.MjModel:
    return so101.build(held_load_kg=kg, scene=False)


@dataclass(frozen=True)
class Rule:
    name: str
    measure: Callable[[Any], Any]
    passes: Callable[[Any, Any], bool | str]
    says: Callable[[Any, Any, Any], str]
    stage: str = ARM
    also: tuple[str, ...] = ()

    def stage_in(self, stages: tuple[str, ...]) -> str | None:
        return next((stage for stage in (self.stage, *self.also) if stage in stages), None)


@dataclass(frozen=True)
class Check:
    name: str
    verdict: str
    reason: str
    stage: str = ARM

    @property
    def passed(self) -> bool:
        return self.verdict != BLOCK


@dataclass(frozen=True)
class Result:
    checks: list[Check]
    start_c: list[float] | None = None

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failed(self) -> Check | None:
        return next((check for check in self.checks if not check.passed), None)

    @property
    def warned(self) -> Check | None:
        return next((check for check in self.checks if check.verdict == WARN), None)


def _motors(numbers: list[int]) -> str:
    named = [str(n) for n in numbers]
    return f"Motor {named[0]} is" if len(named) == 1 else f"Motors {', '.join(named[:-1])} and {named[-1]} are"


def _port_says(found: bool, facts: Facts, ok: bool) -> str:
    if facts.port is None:
        return "The sim arm needs no port"
    return f"Found the arm on {facts.port}" if ok else f"The arm's port {facts.port} is gone. Plug the arm back in"


def _answered(found: dict[int, int], facts: Facts, ok: bool) -> str:
    missing = [m for m in facts.arm.ids if m not in found]
    if ok:
        return f"All {len(facts.arm.ids)} motors answered"
    return f"{_motors(missing)} not answering. Check the cables"


def _powered_says(on: list[bool], facts: Facts, ok: bool) -> str:
    powered = [m for m, live in zip(facts.arm.ids, on, strict=True) if live]
    return "The motors are off" if ok else f"{_motors(powered)} on. Fold the arm back and turn the motors off first"


def _volts(facts: Facts) -> float:
    return min(p.voltage_v for p in facts.arm.read_present())


def _volts_says(volts: float, facts: Facts, ok: bool) -> str:
    return f"Power is {volts:.1f} V" if ok else f"Power is {volts:.1f} V, under {LOW_VOLTAGE_V:g} V. Check the supply"


def _rise(facts: Facts) -> np.ndarray:
    steady = facts.steadied()
    return steady[-1] - steady[0]


def _rise_says(rise: np.ndarray, facts: Facts, ok: bool) -> str:
    if ok:
        return f"Temperatures held steady for {facts.seconds:g} s"
    worst = int(np.argmax(rise))
    return f"Motor {facts.arm.ids[worst]} warmed {rise[worst]:.0f} °C in {facts.seconds:g} s. Let it cool, then try again"


def _cool_says(start: list[float], facts: Facts, ok: bool) -> str:
    worst = int(np.argmax(start))
    if ok:
        return f"The warmest motor is {start[worst]:.0f} °C, well under the {facts.stop_at_c:.0f} °C stop"
    return f"Motor {facts.arm.ids[worst]} is already {start[worst]:.0f} °C, too close to the {facts.stop_at_c:.0f} °C stop. Let it cool first"


def _ranges(facts: Facts) -> list[tuple[int, int]] | None:
    if facts.calibration is None:
        return []
    if not facts.calibration.is_file():
        return None
    return facts.arm.read_ranges()


def _ranges_bad(ranges: list[tuple[int, int]], facts: Facts) -> int | None:
    zero = np.asarray(facts.arm.calibration.zero_ticks)
    for index, (low, high) in enumerate(ranges):
        if not 0 <= low < high < TICKS_PER_TURN or not low <= zero[index] <= high:
            return index
    return None


def _fingerprint(facts: Facts, registers: list[list[int]] | None) -> list[Finding]:
    stored = facts.saved("fingerprint")
    if not stored or not facts.names:
        return []
    motors = facts.arm.scan()
    registers = registers if registers is not None else [list(r) for r in facts.arm.read_ranges()]
    found = []
    for index, (motor, name) in enumerate(zip(facts.arm.ids, facts.names, strict=True)):
        then = stored["models"][index] if index < len(stored["models"]) else None
        if motor not in motors:
            found.append(Finding(name, "suspect", f"Motor {motor} for the {words(name)} did not answer", "probe"))
        elif then is not None and motors[motor] != then:
            found.append(Finding(name, "suspect", f"Motor {motor} for the {words(name)} is {facts.profile.motor_name(motors[motor])} now and was {facts.profile.motor_name(then)} before", "probe"))
        elif not body.same_registers(stored["registers"], registers, index):
            low, high = stored["registers"][index]
            now_low, now_high = registers[index]
            found.append(Finding(name, "suspect", f"The {words(name)} range registers changed from {low}–{high} to {now_low}–{now_high}, so the motor may have been swapped or recalibrated", "probe"))
    return facts.found(found)


@dataclass(frozen=True)
class Calibrated:
    ranges: list[tuple[int, int]] | None
    findings: list[Finding]


def _calibrated(facts: Facts) -> Calibrated:
    ranges = _ranges(facts)
    return Calibrated(ranges, _fingerprint(facts, [list(r) for r in ranges] if ranges else None))


def _calibration_ok(found: Calibrated, facts: Facts) -> bool:
    return found.ranges is not None and _ranges_bad(found.ranges, facts) is None and not found.findings


def _calibration_says(found: Calibrated, facts: Facts, ok: bool) -> str:
    ranges = found.ranges
    if found.findings:
        return found.findings[0].reason
    if ranges is None:
        return "No position calibration is saved. Bring the arm into the sim first"
    if not ranges:
        return "The motors and range registers match the arm record" if facts.saved("fingerprint") else "The sim arm is calibrated by design"
    if ok:
        return f"Calibration saved, all {len(ranges)} ranges look right"
    index = _ranges_bad(ranges, facts)
    low, high = ranges[index]
    return f"Motor {facts.arm.ids[index]} has a range of {low} to {high} ticks. Calibrate the arm again"


@dataclass(frozen=True)
class Rested:
    off: np.ndarray
    outside: np.ndarray | None
    findings: list[Finding]


def _rest_ticks(facts: Facts) -> np.ndarray | None:
    stored = facts.saved("rest") or {}
    return np.array(stored["ticks"], float) if "ticks" in stored else None


def _outside(rest: np.ndarray, facts: Facts) -> np.ndarray:
    low, high = np.array(facts.joint_ranges).T
    return np.maximum(low - RANGE_MARGIN_RAD - rest, rest - high - RANGE_MARGIN_RAD)


def _rest(facts: Facts) -> Rested | None:
    if not facts.at_rest:
        return Rested(np.zeros(0), None, [])
    if facts.rest is not None:
        rest = np.asarray(facts.rest, float)
        off = np.abs(np.asarray(facts.arm.read_radians(), float) - rest)
        outside = _outside(rest, facts) if facts.joint_ranges is not None else None
    else:
        ticks = _rest_ticks(facts)
        if ticks is None:
            return None
        off = np.abs(facts.now().ticks - ticks) * facts.profile.rad_per_tick
        outside = None
    return Rested(off, outside, facts.found(_rest_findings(facts, off)))


def _rest_findings(facts: Facts, off: np.ndarray) -> list[Finding]:
    found = []
    for name, kind, moved in zip(facts.names, facts.kinds, off, strict=False):
        if moved <= REST_RAD:
            continue
        if kind == "continuous":
            found.append(
                Finding(
                    name,
                    "unknown",
                    f"The {words(name)} is {np.degrees(moved):.0f}° from where it rested, so it was likely turned by hand. I will turn it back inside its cable-safe window",
                    "go_to_pose",
                )
            )
        else:
            found.append(Finding(name, "suspect", f"The {words(name)} is {np.degrees(moved):.0f}° from where it rested last time", "probe"))
    return found


def _at_rest(found: Rested | None, facts: Facts) -> bool:
    if found is None:
        return False
    if not found.off.size:
        return True
    return bool(np.max(found.off) <= REST_RAD and (found.outside is None or np.max(found.outside) <= 0))


def _rest_says(found: Rested | None, facts: Facts, ok: bool) -> str:
    if found is None:
        return "I don't know where the arm rests yet. Finish bringing the arm into the sim first"
    if not found.off.size:
        return "The arm is not expected at rest, so its rest pose was not compared"
    if ok:
        return "The arm is at its rest pose"
    if found.outside is not None and np.max(found.outside) > 0:
        worst = int(np.argmax(found.outside))
        return f"Joint {worst + 1} rests {np.degrees(found.outside[worst] + RANGE_MARGIN_RAD):.1f}° past the sim's range. Calibrate the arm again"
    if found.findings:
        return found.findings[0].reason
    worst = int(np.argmax(found.off))
    return f"Joint {worst + 1} is {np.degrees(found.off[worst]):.0f}° from where the arm rests. Set it down at rest first"


def _delay_says(window: float | None, facts: Facts, ok: bool) -> str:
    if ok:
        return f"The motors trail their goals by up to {window:.2f} s, measured on this arm"
    return "This arm's motor delay is not measured yet, so I won't run the task on it"


def _heat_source(facts: Facts) -> dict | None:
    if facts.thermal is None or not facts.thermal.is_file():
        return None
    return json.loads(facts.thermal.read_text())


def _heat_ours(saved: dict | None, facts: Facts) -> bool:
    return saved is None or (saved.get("source") == "real" and saved.get("port") == facts.port)


def _heat_says(saved: dict | None, facts: Facts, ok: bool) -> str:
    if saved is None:
        return "No heat values are saved yet, so the sim's own values are used"
    if ok:
        return f"The heat values were measured on this arm on {saved.get('port')}"
    if saved.get("source") != "real":
        return "The saved heat values came from the sim, not this arm. Run heat calibration on the arm first"
    return f"The saved heat values came from the arm on {saved.get('port')}, not {facts.port}. Run heat calibration on this arm first"


def _torque_share(facts: TaskFacts) -> tuple[float, int]:
    model = _loaded(round(float(facts.spec.cube_kg), 4))
    data = mujoco.MjData(model)
    worst, joint = 0.0, 0
    for pose in facts.poses():
        if pose is None:
            continue
        data.qpos[: len(pose)] = pose
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        shares = np.abs(data.qfrc_bias[: len(pose)]) / facts.family.rated_nm
        if shares.max() > worst:
            worst, joint = float(shares.max()), int(np.argmax(shares))
    return worst, joint


def _torque_verdict(found: tuple[float, int], facts: TaskFacts) -> str:
    share = found[0]
    return PASS if share <= WARN_TORQUE_SHARE else WARN if share <= SAFE_TORQUE_SHARE else BLOCK


def _torque_says(found: tuple[float, int], facts: TaskFacts, verdict: str) -> str:
    share, joint = found
    grams = facts.spec.cube_kg * 1000
    said = f"The {grams:.0f} g weight needs {share:.0%} of the {JOINT_WORDS[joint]}'s torque at the farthest reach"
    if verdict == PASS:
        return said
    if verdict == WARN:
        return f"{said}, close to the {SAFE_TORQUE_SHARE:.0%} limit"
    return f"{said}, over the {SAFE_TORQUE_SHARE:.0%} limit. Try a lighter weight"


def top_speed(family: FamilyProfile) -> float:
    return sts.MAX_SPEED_TICKS * family.rad_per_tick


def _speed(facts: TaskFacts) -> float:
    frames = [np.array(task.UPRIGHT, float), *[p for p in facts.poses() if p is not None], np.array(task.UPRIGHT, float)]
    path = sum(float(np.max(np.abs(b - a))) for a, b in pairwise(frames))
    return PEAK_PER_MEAN * path / facts.spec.cycle_s


def _speed_verdict(needed: float, facts: TaskFacts) -> str:
    safe = SAFE_SPEED_SHARE * top_speed(facts.family)
    return PASS if needed <= WARN_SPEED_SHARE * safe else WARN if needed <= safe else BLOCK


def _speed_says(needed: float, facts: TaskFacts, verdict: str) -> str:
    safe = SAFE_SPEED_SHARE * top_speed(facts.family)
    said = f"{60.0 / facts.spec.cycle_s:g} lifts a minute needs joints up to {needed:.1f} rad/s"
    if verdict == PASS:
        return f"{said}, under the {safe:.1f} rad/s limit"
    if verdict == WARN:
        return f"{said}, close to the {safe:.1f} rad/s limit"
    return f"{said}, over the {safe:.1f} rad/s limit. Try fewer lifts a minute"


def _unreachable(facts: TaskFacts) -> tuple[str, np.ndarray] | None:
    for (name, point), pose in zip(facts.points(), facts.poses(), strict=True):
        if pose is None:
            return name, point
    return None


def _reach_says(missed: tuple[str, np.ndarray] | None, facts: TaskFacts, ok: bool) -> str:
    if ok:
        return "The pick and place points are within reach and above the desk"
    name, point = missed
    if point[2] < task.CUBE_HALF:
        return f"The {name} point is below the desk"
    return f"The {name} point {np.hypot(point[0], point[1]) * 100:.0f} cm out and {point[2] * 100:.0f} cm up is beyond the arm's reach"


def _carry(facts: Facts) -> plan.Carry | None:
    if not facts.load_kg or not facts.path:
        return None
    return plan.carry_check(plan.carry_model(round(float(facts.load_kg), 4)), plan.dense(facts.path), facts.load_size_m)


def _carry_says(found: plan.Carry | None, facts: Facts, ok: bool) -> str:
    if found is None:
        return "Nothing is fixed to the gripper, so the motion may reach the desk"
    grams = f"the {facts.load_kg * 1000:.0f} g weight"
    if found.low:
        return f"With {grams} in the gripper, this motion takes the gripper to {found.lowest_m * 100:.1f} cm above the desk, under the {found.clearance_m * 100:g} cm clearance. Take the weight out of the gripper first"
    if found.tipped:
        return f"With {grams} in the gripper, this motion points the gripper {found.head_down_deg:.0f}° down, past the {found.limit_deg:g}° limit. Take the weight out of the gripper first"
    return f"With {grams} in the gripper, the motion stays {found.lowest_m * 100:.0f} cm above the desk and points the gripper at most {max(found.head_down_deg, 0.0):.0f}° down"


def _cutoffs(facts: Facts) -> dict[int, float] | None:
    if not math.isfinite(facts.stop_at_c):
        return None
    return {motor: float(found.max_temperature_c) for motor, found in facts.arm.read_settings().items()}


def _cutoff_ok(cuts: dict[int, float] | None, facts: Facts) -> bool:
    return cuts is None or min(cuts.values()) - facts.stop_at_c >= CUT_MARGIN_C - 1e-9


def _cutoff_says(cuts: dict[int, float] | None, facts: Facts, ok: bool) -> str:
    if cuts is None:
        return "No stop temperature is set yet"
    motor = min(cuts, key=cuts.get)
    if ok:
        return f"The {facts.stop_at_c:.0f} °C stop leaves {cuts[motor] - facts.stop_at_c:.0f} °C below the motors' own {cuts[motor]:.0f} °C cut-off"
    return (
        f"Motor {motor} cuts its own power at {cuts[motor]:.0f} °C, only {cuts[motor] - facts.stop_at_c:.0f} °C above the {facts.stop_at_c:.0f} °C stop. "
        f"Stop at {cuts[motor] - CUT_MARGIN_C:.0f} °C or lower so the motor never cuts out by itself"
    )


OVERLOAD_MARGIN_S = 0.5
ALPHA_PER_K = so101.ServoThermal().alpha_per_k
TREF_C = so101.ServoThermal().tref_c


def available_share(temp_c: float, loss_per_c: float) -> float:
    return float(so101.derating(np.array([temp_c]), loss_per_c, ALPHA_PER_K, TREF_C)[1][0])


@functools.cache
def _rigid(kg: float) -> mujoco.MjModel:
    model = so101.build(held_load_kg=kg, scene=False)
    model.dof_damping[:] = 0.0
    model.dof_frictionloss[:] = 0.0
    return model


def needed_torque(path: list[np.ndarray], path_s: float, load_kg: float) -> np.ndarray:
    model = _rigid(round(float(load_kg), 4))
    data = mujoco.MjData(model)
    poses = np.asarray(path, float)
    columns = [int(model.jnt_qposadr[model.joint(name).id]) for name in so101.JOINTS]
    speeds = np.gradient(poses, path_s, axis=0) if len(poses) > 2 else np.zeros_like(poses)
    pushes = np.gradient(speeds, path_s, axis=0) if len(poses) > 2 else np.zeros_like(poses)
    found = np.zeros_like(poses)
    for index, pose in enumerate(poses):
        data.qpos[:] = model.qpos0
        data.qpos[columns] = pose
        data.qvel[: len(pose)], data.qacc[: len(pose)] = speeds[index], pushes[index]
        mujoco.mj_inverse(model, data)
        found[index] = np.abs(data.qfrc_inverse[: len(pose)])
    return found


def predicted_load(path: list[np.ndarray], path_s: float, load_kg: float, stop_at_c: float, loss_per_c: float, rated_nm: float) -> np.ndarray:
    return needed_torque(path, path_s, load_kg) / (rated_nm * available_share(stop_at_c, loss_per_c)) * 100.0


def longest_over(load: np.ndarray, limit: float, path_s: float) -> float:
    longest = run = 0
    for over in load >= limit:
        run = run + 1 if over else 0
        longest = max(longest, run)
    return longest * path_s


@dataclass(frozen=True)
class Overload:
    joint: int
    seconds: float
    peak_pct: float
    limit_pct: float
    protection_s: float
    protective_pct: float


def protection(arm) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    read = getattr(arm, "read_protection", None)
    if read is None:
        return None
    found = read()
    rows = [found[motor] for motor in arm.ids]
    limits = np.array([row.get("overload_torque_pct", 0.0) for row in rows])
    times = np.array([row.get("protection_time_s", 0.0) for row in rows])
    if not limits.any() or not times.any():
        return None
    return limits, times, np.array([row.get("protective_torque_pct", 0.0) for row in rows])


def _overload(facts: Facts) -> Overload | None:
    if not facts.path or facts.path_s is None or not math.isfinite(facts.stop_at_c):
        return None
    guards = protection(facts.arm)
    if guards is None:
        return None
    limits, times, protective = guards
    held = facts.load_kg if facts.held_kg is None else facts.held_kg
    load = predicted_load(facts.path, facts.path_s, held, facts.stop_at_c, facts.torque_loss_per_c, facts.profile.rated_nm)
    spans = np.array([longest_over(load[:, j], limits[j], facts.path_s) for j in range(load.shape[1])])
    worst = int(np.argmax(spans / np.maximum(times, 1e-9)))
    return Overload(worst, float(spans[worst]), float(load[:, worst].max()), float(limits[worst]), float(times[worst]), float(protective[worst]))


def task_path(facts: TaskFacts) -> list[np.ndarray]:
    frames = [np.array(task.UPRIGHT, float), *[p for p in facts.poses() if p is not None], np.array(task.UPRIGHT, float)]
    return plan.timed_cycle(frames, _speed(facts), TASK_STEP_S)


def peak_shares(paths: list[tuple[list[np.ndarray], float]], load_kg: float, rated_nm: float) -> np.ndarray:
    return np.max([needed_torque(path, path_s, load_kg).max(axis=0) for path, path_s in paths if path], axis=0) / rated_nm


def force_limit_c(shares: np.ndarray, loss_per_c: float, ceiling_c: float) -> float | None:
    worst = float(np.max(shares))
    for temp_c in range(math.floor(ceiling_c), math.floor(TREF_C) - 1, -1):
        if worst / available_share(temp_c, loss_per_c) <= FORCE_SHARE + 1e-9:
            return float(temp_c)
    return None


@dataclass(frozen=True)
class Stop:
    stop_c: float
    joint: int
    share: float
    reason: str
    refused: str = ""


def _joint(index: int) -> str:
    return JOINT_WORDS[index] if index < len(JOINT_WORDS) else f"joint {index + 1}"


def choose_stop(
    paths: list[tuple[list[np.ndarray], float]],
    load_kg: float,
    cuts_at_c: float,
    loss_per_c: float,
    start_c: float,
    rated_nm: float,
    overload_ok: Callable[[float], bool] | None = None,
) -> Stop:
    ceiling = cuts_at_c - CUT_MARGIN_C
    shares = peak_shares(paths, load_kg, rated_nm)
    joint = int(np.argmax(shares))
    stop = force_limit_c(shares, loss_per_c, ceiling)
    while stop is not None and overload_ok is not None and not overload_ok(stop) and stop >= start_c + MIN_WARM_C:
        stop -= 1.0
    grams = load_kg * 1000
    if stop is None or stop < start_c + MIN_WARM_C:
        lighter = _lighter(paths, load_kg, ceiling, loss_per_c, start_c, rated_nm)
        reach = f"Try {lighter * 1000:.0f} g or a closer reach" if lighter else "Try a lighter weight or a closer reach"
        reached = "cannot warm at all" if stop is None else f"could only warm to {stop:.0f} °C, less than {MIN_WARM_C:g} °C above their {start_c:.0f} °C start"
        refused = f"The {grams:.0f} g weight needs {shares[joint]:.0%} of the {_joint(joint)}'s torque even when cool, so the motors {reached}. {reach}"
        return Stop(stop if stop is not None else start_c, joint, float(shares[joint]), "", refused)
    if stop >= ceiling:
        return Stop(ceiling, joint, float(shares[joint]), f"Stops at {ceiling:.0f} °C, {CUT_MARGIN_C:g} °C under the motors' own {cuts_at_c:.0f} °C cut-off")
    return Stop(stop, joint, float(shares[joint]), f"Stops at {stop:.0f} °C: above that the {_joint(joint)} gets too weak to carry {grams:.0f} g")


def _lighter(paths, load_kg: float, ceiling: float, loss_per_c: float, start_c: float, rated_nm: float) -> float | None:
    kg = round(load_kg - LIGHTER_STEP_KG, 3)
    while kg > 0:
        found = force_limit_c(peak_shares(paths, kg, rated_nm), loss_per_c, ceiling)
        if found is not None and found >= start_c + MIN_WARM_C:
            return kg
        kg = round(kg - LIGHTER_STEP_KG, 3)
    return None


def _overload_ok(found: Overload | None, facts: Facts) -> bool:
    return found is None or found.seconds < found.protection_s - OVERLOAD_MARGIN_S


def _overload_says(found: Overload | None, facts: Facts, ok: bool) -> str:
    if found is None:
        return "The motors do not report an overload limit, or there is no planned motion to check"
    joint = JOINT_WORDS[found.joint] if found.joint < len(JOINT_WORDS) else f"joint {found.joint + 1}"
    if ok:
        return f"Every joint stays inside its own {found.limit_pct:.0f}% overload limit at the {facts.stop_at_c:.0f} °C stop (the {joint} peaks at {found.peak_pct:.0f}%)"
    if found.seconds < found.protection_s:
        return (
            f"The {joint} would push past its own {found.limit_pct:.0f}% overload limit for {found.seconds:.1f} s at this reach, "
            f"within {OVERLOAD_MARGIN_S:g} s of its {found.protection_s:g} s protection time, so I'll keep the weight closer"
        )
    return (
        f"The {joint} would push past its own {found.limit_pct:.0f}% overload limit for {found.seconds:.1f} s at this reach, longer than its {found.protection_s:g} s protection time allows, "
        f"so I'll keep the weight closer"
    )


PORT = Rule("port", lambda f: f.port is None or Path(f.port).exists(), lambda found, f: bool(found), _port_says)
MOTORS = Rule("motors", lambda f: f.arm.scan(), lambda found, f: len(found) == len(f.arm.ids), _answered)
TORQUE = Rule("torque", lambda f: f.arm.read_torque(), lambda on, f: not any(on), _powered_says)
VOLTAGE = Rule("voltage", _volts, lambda volts, f: volts >= LOW_VOLTAGE_V, _volts_says)
STEADY = Rule("steady", _rise, lambda rise, f: float(np.max(rise)) <= STEADY_RISE_C, _rise_says)
COOL = Rule("cool", lambda f: f.start_c(), lambda start, f: max(start) <= f.stop_at_c - START_BELOW_STOP_C, _cool_says)
CALIBRATION = Rule("calibration", _calibrated, _calibration_ok, _calibration_says, ARM, (POSE,))
REST = Rule("rest", _rest, _at_rest, _rest_says, ARM, (POSE,))
DELAY = Rule("delay", lambda f: f.window_s, lambda window, f: window is not None, _delay_says, RUN)
HEAT_SOURCE = Rule("heat_source", _heat_source, _heat_ours, _heat_says, RUN)
CARRY = Rule("carry", _carry, lambda found, f: found is None or found.ok, _carry_says, RUN)
CUTOFF = Rule("cutoff", _cutoffs, _cutoff_ok, _cutoff_says, RUN)
OVERLOAD = Rule("overload", _overload, _overload_ok, _overload_says, RUN)
WEIGHT = Rule("weight", _torque_share, _torque_verdict, _torque_says, TASK)
SPEED = Rule("speed", _speed, _speed_verdict, _speed_says, TASK)
REACH = Rule("reach", _unreachable, lambda missed, f: missed is None, _reach_says, TASK)
RULES = (PORT, MOTORS, TORQUE, VOLTAGE, STEADY, COOL, CALIBRATION, REST, DELAY, HEAT_SOURCE, CARRY, CUTOFF, OVERLOAD, WEIGHT, SPEED, REACH)


def run(facts: Any, stages: tuple[str, ...] = (ARM,), rules: tuple[Rule, ...] = RULES) -> Result:
    checks = []
    for rule in rules:
        stage = rule.stage_in(stages)
        if stage is None:
            continue
        try:
            value = rule.measure(facts)
        except READ_ERRORS as error:
            checks.append(Check(rule.name, BLOCK, f"I could not read the arm ({error})", stage))
            continue
        judged = rule.passes(value, facts)
        verdict = judged if isinstance(judged, str) else PASS if judged else BLOCK
        checks.append(Check(rule.name, verdict, rule.says(value, facts, judged), stage))
    readings = getattr(facts, "readings", None)
    return Result(checks=checks, start_c=facts.start_c() if readings is not None else None)


def replaced(rules: tuple[Rule, ...], *changes: Rule) -> tuple[Rule, ...]:
    named = {rule.name: rule for rule in changes}
    kept = tuple(named.pop(rule.name, rule) for rule in rules)
    return kept + tuple(named.values())


def same_start(before_c: list[float], now_c: list[float], within_c: float = SAME_START_C) -> Check:
    gap = np.asarray(now_c, float) - np.asarray(before_c, float)
    worst = int(np.argmax(np.abs(gap)))
    if abs(gap[worst]) <= within_c:
        return Check("same_start", PASS, f"Every motor starts within {within_c:g} °C of the first run")
    return Check("same_start", BLOCK, f"Motor {worst + 1} starts at {now_c[worst]:.0f} °C, {gap[worst]:+.0f} °C from the first run. Wait until it is within {within_c:g} °C")
