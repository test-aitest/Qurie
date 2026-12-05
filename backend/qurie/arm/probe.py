import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from qurie.arm import body
from qurie.arm.calibration import Calibration
from qurie.arm.families import FEETECH_STS, FamilyProfile
from qurie.arm.limits import CABLE_HALF_RAD, GUARDS, JointSpec, joint_specs, model_window, radian_ticks, register_windows
from qurie.arm.motion import CHECK_STEP_RAD, GRAVITY_SHARE, NOISE_SIGMAS, ArmModel, Mover, Noise, Reading, Thresholds, measure_noise, read, waiter, words
from qurie.arm.quirks import UNMEASURED, Timing
from qurie.heat.plan import Carrying, approach

PROBE_SPEED_RAD_S = 0.1
PROBE_STEP_MAX_RAD = math.radians(1.0)
SIGN_TOLERANCE_RAD = math.radians(12.0)
SETTLE_READS = 5
TORQUE_HEADROOM = 0.25
TORQUE_FLOOR = 0.35
STOP_ENDS = ("stall", "register")
CARRY_END = "carry"
PARTIAL = "load attached"
QUIET = Noise(0.0, 0.0)


@dataclass(frozen=True)
class Step:
    key: str
    says: str


RECIPE = (
    Step("identify", "Match the motors on the bus to a robot I know by bus type, motor count, IDs, model numbers and range registers."),
    Step("lerobot", "Import a LeRobot calibration for this robot if its ranges match the servos' range registers, and skip the probe for the joints it covers."),
    Step("registers", "Read each motor's Min/Max range registers. A motor that spans the whole turn has no hard stop."),
    Step("kinds", "Take each joint's kind from the robot model: revolute, continuous or gripper."),
    Step("window", "Limit each sweep to the range registers and the model range plus {margin_deg:.1f}°. A continuous joint gets a ±{cable_deg:.0f}° cable-safe window."),
    Step("collisions", "Before each sweep, check its path in the model for the desk and for the arm hitting itself, and shorten it where it is not clear."),
    Step("torque", "Lower each motor's torque limit for the probe when the servo has a RAM register for it, then restore it and read it back."),
    Step("noise", "Hold still and read the arm {reads} times to measure position and load noise."),
    Step("sweep", "Move one joint at a time at {speed_deg_s:.0f}°/s in steps of {step_deg:.2f}° or less."),
    Step("stall", "Stop at a stall or contact: {lag_deg:.1f}° behind for {stall_s:.1f} s, called contact when it also pushes {load_pct:.0f}% more load than gravity explains."),
    Step("back_off", "Back off {back_deg:.1f}° from a stop and record the limit there."),
    Step("orientation", "Work out which way each joint turns from lopsided model ranges and from which way gravity pulls, and ask when it stays unclear."),
    Step("reference", "Take each joint's zero from its stops, or from the registered middle when it has none."),
    Step("return", "Return each joint to where it started along the same path."),
    Step("save", "Save the limits, orientation, servo registers and where they came from in the arm record."),
    Step(
        "gate",
        "From then on, keep every target {margin_guard_deg:.0f}° inside the limits and the cable window, at most {cap_deg:.0f}° per step (LeRobot's max_relative_target) and {speed_guard:.1f} rad/s outside a learned task.",
    ),
)


def recipe(profile: FamilyProfile = FEETECH_STS, noise: Noise = QUIET, timing: Timing = UNMEASURED) -> list[str]:
    th = Thresholds.scaled(profile, noise, PROBE_SPEED_RAD_S, PROBE_STEP_MAX_RAD, timing)
    values = {
        "margin_deg": math.degrees(th.lag + 2 * th.step),
        "cable_deg": math.degrees(CABLE_HALF_RAD),
        "reads": SETTLE_READS * 2,
        "speed_deg_s": math.degrees(th.speed),
        "step_deg": math.degrees(th.step),
        "lag_deg": math.degrees(th.lag),
        "stall_s": th.stall_s,
        "load_pct": th.contact_load,
        "back_deg": math.degrees(th.back_off),
        "margin_guard_deg": math.degrees(GUARDS["margin_rad"]),
        "cap_deg": math.degrees(GUARDS["max_relative_target_rad"]),
        "speed_guard": GUARDS["max_speed_rad_s"],
    }
    return [step.says.format(**values) for step in RECIPE]


class Halt(Exception):
    pass


@dataclass(frozen=True)
class Plan:
    target: float | None
    end: str
    limit: float


@dataclass(frozen=True)
class Side:
    end: str
    reached: float
    stop: float | None
    limit: float


@dataclass
class JointResult:
    name: str
    kind: str
    low: float
    high: float
    low_ticks: float
    high_ticks: float
    ends: tuple[str, str]
    reached: tuple[float, float]
    sign: int
    offset: float
    status: str
    reference: str
    sign_from: str
    evidence: list[str] = field(default_factory=list)

    def limits_row(self) -> dict:
        row = {"kind": self.kind, "low_ticks": round(self.low_ticks, 1), "high_ticks": round(self.high_ticks, 1), "ends": list(self.ends), "reached": [round(v, 5) for v in self.reached]}
        return {**row, "partial": PARTIAL} if CARRY_END in self.ends else row

    def orientation_row(self) -> dict:
        return {"sign": self.sign, "offset": round(self.offset, 6), "status": self.status, "reference": self.reference, "sign_from": self.sign_from, "evidence": self.evidence}


@dataclass
class ProbeResult:
    joints: list[JointResult]
    fingerprint: dict
    start_ticks: list[float]
    thresholds: dict
    torque: dict
    servo: dict
    source: str
    port: str | None
    halted: str | None = None
    carried_g: float = 0.0

    def joint(self, name: str) -> JointResult:
        return next(j for j in self.joints if j.name == name)

    @property
    def asks(self) -> list[str]:
        return [j.name for j in self.joints if j.status == "ask"]

    def save(self, path: Path) -> None:
        probed = [j for j in self.joints if j.status != "unprobed"]
        extra = {"guards": dict(GUARDS), "thresholds": self.thresholds, "torque": self.torque, "halted": self.halted}
        body.write(path, "fingerprint", self.fingerprint, self.source, self.port)
        body.write_joints(path, "limits", {j.name: j.limits_row() for j in probed}, self.source, self.port, extra=extra)
        body.write_joints(path, "orientation", {j.name: j.orientation_row() for j in probed}, self.source, self.port)
        body.write(path, "rest", {"names": [j.name for j in self.joints], "ticks": [round(t, 1) for t in self.start_ticks]}, self.source, self.port)
        kept = body.section(path, "servo") or {}
        measured = sorted({*kept.get("measured", []), *self.servo["measured"]})
        body.write(path, "servo", {**kept, **self.servo, "measured": measured}, self.source, self.port)

    def calibration(self, current: Calibration, profile: FamilyProfile = FEETECH_STS) -> Calibration:
        zero, sign = list(current.zero_ticks), list(current.sign)
        for index, joint in enumerate(self.joints):
            if joint.status in ("ok", "registers"):
                zero[index] = profile.center_tick - joint.sign * joint.offset / profile.rad_per_tick
                sign[index] = joint.sign
        return Calibration(zero_ticks=tuple(float(z) for z in zero), sign=tuple(int(s) for s in sign))

    @property
    def partial(self) -> list[str]:
        return [j.name for j in self.joints if CARRY_END in j.ends]

    def line(self) -> str:
        if self.halted:
            return f"I stopped the probe: {self.halted}"
        asks = [words(name) for name in self.asks]
        found = sum(1 for j in self.joints if j.status != "unprobed")
        if self.partial:
            said = f"Checked the joints where the {self.carried_g:.0f} g weight stays clear of the desk; the rest uses the motors' own limits for now, and the full check runs another time without the weight."
            return f"{said} I could not tell which way the {', '.join(asks)} turns, so I will show one picture and ask." if asks else said
        if asks:
            return f"Probed {found} joints. I could not tell which way the {', '.join(asks)} turns, so I will show one picture and ask."
        return f"Probed {found} joints and found their limits and directions."


class TorqueLimit:
    def __init__(self, bus, ids: Sequence[int], profile: FamilyProfile):
        self.bus = bus
        self.ids = list(ids)
        self.profile = profile
        self.saved: dict[int, int] = {}
        self.lowered: dict[int, int] = {}
        self.restored: bool | None = None
        self.note = ""

    def _address(self) -> int:
        address = self.profile.torque_limit_address
        if address is None or address < self.profile.sram_start:
            raise ValueError("Refusing to write a torque limit outside the servo's RAM")
        return address

    def _read(self, motor: int) -> int:
        return int.from_bytes(self.bus.read(motor, self._address(), 2), "little")

    def _write(self, motor: int, value: int) -> None:
        self.bus.write(motor, self._address(), int(value).to_bytes(2, "little"))

    def lower(self, shares: dict[int, float]) -> None:
        if self.profile.torque_limit_address is None:
            self.note = "This servo family has no RAM torque-limit register I can confirm, so the probe ran at the normal torque limit"
            return
        self.saved = {motor: self._read(motor) for motor in self.ids}
        for motor, share in shares.items():
            value = min(self.saved[motor], max(1, math.ceil(share * self.profile.torque_limit_full)))
            if value < self.saved[motor]:
                self._write(motor, value)
                self.lowered[motor] = value

    def restore(self) -> None:
        if not self.saved:
            return
        for motor, value in self.saved.items():
            self._write(motor, value)
        back = {motor: self._read(motor) for motor in self.saved}
        self.restored = back == self.saved
        if not self.restored:
            self.note = "The torque limit did not read back as restored. Turn the arm's power off and on to reset it"

    def summary(self) -> dict:
        return {
            "lowered": bool(self.lowered),
            "values": {str(m): v for m, v in self.lowered.items()},
            "saved": {str(m): v for m, v in self.saved.items()},
            "restored": self.restored,
            "note": self.note,
        }


def sweep_window(spec: JointSpec, register: tuple[float, float], margin: float) -> tuple[tuple[float, str], tuple[float, str]]:
    low, high = model_window(spec)
    soft = "cable" if spec.kind == "continuous" else "model"
    if spec.kind != "continuous":
        low, high = low - margin, high + margin
    lower = (register[0], "register") if register[0] > low else (low, soft)
    upper = (register[1], "register") if register[1] < high else (high, soft)
    return lower, upper


def registered_offset(spec: JointSpec, sign: int, register: tuple[float, float], profile: FamilyProfile) -> float:
    if profile.unset(*register):
        return 0.0
    return sign * (profile.center_tick - profile.middle(*register)) * profile.rad_per_tick + spec.middle


def edge_limit(spec: JointSpec, register: tuple[float, float], side: int) -> float:
    low, high = model_window(spec)
    return max(low, register[0]) if side < 0 else min(high, register[1])


def plan_side(shape: ArmModel, here: np.ndarray, index: int, side: int, edge: tuple[float, str], fallback: float, th: Thresholds) -> Plan:
    target, end = edge
    if side * (target - here[index]) <= th.step:
        return Plan(None, end, fallback)
    pose = here.copy()
    pose[index] = target
    path = approach(here, pose, step=CHECK_STEP_RAD)
    blocked = shape.first_blocked(here, path)
    if blocked is None:
        return Plan(target, end, fallback)
    why = CARRY_END if shape.carry_blocked(here, path[blocked]) else "blocked"
    shortened = path[blocked][index] - side * (CHECK_STEP_RAD + th.back_off)
    if side * (shortened - here[index]) <= th.step:
        return Plan(None, why, fallback)
    return Plan(shortened, why, fallback)


def torque_shares(shape: ArmModel, here: np.ndarray, plans: dict[int, tuple[Plan, Plan]], ids: Sequence[int], profile: FamilyProfile) -> dict[int, float]:
    peak = np.abs(shape.holding_torque(here))
    for index, sides in plans.items():
        for plan in sides:
            if plan.target is None:
                continue
            for pose in approach(here, np.where(np.arange(len(here)) == index, plan.target, here), step=math.radians(5.0)):
                peak = np.maximum(peak, np.abs(shape.holding_torque(pose)))
    return {motor: min(1.0, max(TORQUE_FLOOR, float(p) / profile.rated_nm + TORQUE_HEADROOM)) for motor, p in zip(ids, peak, strict=True)}


def sign_from_stops(spec: JointSpec, ends: list[tuple[float, bool]]) -> tuple[int | None, str]:
    if not ends or spec.kind == "continuous" or abs(spec.low + spec.high) < 2 * SIGN_TOLERANCE_RAD:
        return None, ""
    error = {}
    for sign in (1, -1):
        predicted = [(spec.high if upper else spec.low) if sign > 0 else (-spec.low if upper else -spec.high) for _, upper in ends]
        error[sign] = float(np.mean([abs(rel - p) for (rel, _), p in zip(ends, predicted, strict=True)]))
    best = min(error, key=error.get)
    if error[best] <= SIGN_TOLERANCE_RAD and error[-best] - error[best] >= SIGN_TOLERANCE_RAD:
        return best, f"its lopsided range fits the model {math.degrees(error[best]):.0f}° off one way and {math.degrees(error[-best]):.0f}° off the other"
    return None, ""


def sign_from_gravity(
    shape: ArmModel, spec: JointSpec, index: int, samples: list[tuple[np.ndarray, Reading]], cal_sign: int, th: Thresholds, noise: Noise, profile: FamilyProfile
) -> tuple[int | None, str]:
    votes = []
    need = GRAVITY_SHARE * profile.rated_nm
    heavy = max(NOISE_SIGMAS * noise.load, GRAVITY_SHARE * profile.full_load_pct / 2.0)
    for goal, reading in samples:
        pose = reading.pose.copy()
        plus = shape.holding_torque(pose)[index]
        pose[index] = (spec.low + spec.high) - pose[index] if math.isfinite(spec.low + spec.high) else -pose[index]
        minus = shape.holding_torque(pose)[index]
        if min(abs(plus), abs(minus)) < need or np.sign(plus) == -np.sign(minus):
            continue
        pushes = []
        if abs(reading.load[index]) >= heavy:
            pushes.append(profile.load_sign * np.sign(reading.load[index]) * cal_sign)
        sag = goal[index] - reading.pose[index]
        if abs(sag) >= th.still:
            pushes.append(np.sign(sag))
        votes.extend(int(cal_sign * (1 if push == np.sign(plus) else -1)) for push in pushes)
    if votes and len(set(votes)) == 1:
        return votes[0], f"gravity pulled the way the model expects in {len(votes)} readings"
    if votes:
        return None, "gravity readings disagreed"
    return None, ""


def orientation(
    shape: ArmModel,
    spec: JointSpec,
    index: int,
    sides: tuple[Side, Side],
    register: tuple[int, int],
    window: tuple[float, float],
    calibration: Calibration,
    samples,
    th: Thresholds,
    noise: Noise,
    profile: FamilyProfile,
    known: int | None = None,
) -> tuple[int, float, str, str, str, list[str]]:
    cal_sign = int(calibration.sign[index])
    ends = []
    for side, direction in zip(sides, (-1, 1), strict=True):
        if side.end in STOP_ENDS:
            point = side.stop if side.stop is not None else window[0 if direction < 0 else 1]
            ends.append(((radian_ticks(calibration, index, point) - profile.center_tick) * profile.rad_per_tick, direction * cal_sign > 0))
    by_stops, stop_note = sign_from_stops(spec, ends)
    by_gravity, gravity_note = sign_from_gravity(shape, spec, index, samples, cal_sign, th, noise, profile)
    found = {name: sign for name, sign in (("range", by_stops), ("gravity", by_gravity)) if sign is not None}
    evidence = [note for note in (stop_note, gravity_note) if note]
    decided = next(iter(found.values())) if found and len(set(found.values())) == 1 else None
    if len(set(found.values())) > 1:
        evidence.append("the range and gravity pointed different ways")
    if known is not None and decided in (None, known) and len(set(found.values())) <= 1:
        evidence.append("the robot's assembly convention gives this direction" + (" and the probe agrees" if decided is not None else ""))
        decided = known
        found = {**found, "convention": known}
    elif known is not None:
        evidence.append("the probe disagrees with the robot's assembly convention")
    sign = decided if decided is not None else cal_sign
    sign_from = "+".join(found) if decided is not None else "convention"
    registered = registered_offset(spec, sign, register, profile)
    if ends:
        offsets = [((spec.high if upper == (sign > 0) else spec.low) if spec.kind != "continuous" else spec.middle) - sign * rel for rel, upper in ends]
        offset = float(np.mean(offsets))
        spread = max(offsets) - min(offsets)
        apart = abs(offset - registered)
        if len(ends) > 1 or profile.unset(*register) or apart <= SIGN_TOLERANCE_RAD:
            if spread > SIGN_TOLERANCE_RAD:
                evidence.append(f"its stops sit {math.degrees(spread):.0f}° apart from the model's")
            status = "ok" if decided is not None and spread <= SIGN_TOLERANCE_RAD else "ask"
            return sign, offset, status, "stops", sign_from, evidence
        evidence.append(f"its one stop sits {math.degrees(apart):.0f}° from where the registered range puts it, so it is not taken as the end of the joint")
    middle = profile.middle(*register)
    offset = registered
    evidence.append(f"no stops, so the zero comes from the registered middle {middle:.0f}")
    status = "registers" if decided is not None or spec.kind == "continuous" else "ask"
    return sign, offset, status, "registers", sign_from, evidence


def probe(
    arm,
    model: mujoco.MjModel,
    joints: Sequence[str],
    profile: FamilyProfile = FEETECH_STS,
    source: str = "sim",
    port: str | None = None,
    only: Sequence[str] | None = None,
    wait: Callable[[float], None] | None = None,
    timing: Timing = UNMEASURED,
    convention: Sequence[int] | None = None,
    carry: Carrying | None = None,
) -> ProbeResult:
    wait = wait or waiter(arm)
    specs = joint_specs(model, joints)
    shape = ArmModel(model, joints, carry)
    registers = [(int(lo), int(hi)) for lo, hi in arm.read_ranges()]
    motors = arm.scan()
    calibration = arm.calibration
    reg_windows = register_windows(registers, calibration, profile)
    start = read(arm)
    arm.hold_pose(start.pose)
    wait(3 * timing.lag_s)
    noise, still = measure_noise(arm, wait, timing.lag_s / 2.0)
    th = Thresholds.scaled(profile, noise, PROBE_SPEED_RAD_S, PROBE_STEP_MAX_RAD, timing)
    margin = th.lag + 2 * th.step
    here = start.pose.copy()
    held = carry is not None and carry.load_kg > 0
    todo = [i for i, spec in enumerate(specs) if (only is None or spec.name in only) and not (held and spec.kind == "gripper")]
    windows = {i: sweep_window(specs[i], reg_windows[i], margin) for i in todo}
    plans = {i: tuple(plan_side(shape, here, i, side, windows[i][k], edge_limit(specs[i], reg_windows[i], side), th) for k, side in enumerate((-1, 1))) for i in todo}
    torque = TorqueLimit(arm.bus, arm.ids, profile)
    mover = Mover(arm, th, joints, profile, shape, still, wait)
    mover.goal = here.copy()
    samples: list[tuple[np.ndarray, Reading]] = [(here.copy(), still)]
    sides: dict[int, tuple[Side, Side]] = {}
    halted = None
    gate = getattr(arm, "gate", None)
    try:
        arm.gate = None
        torque.lower(torque_shares(shape, here, plans, arm.ids, profile))
        for index in todo:
            sides[index] = _sweep(mover, index, plans[index], specs[index], reg_windows[index], here, th, samples)
        mover.go([])
    except Halt as stop:
        halted = str(stop)
        mover.hold(read(arm).pose)
    finally:
        torque.restore()
        arm.gate = gate
    if torque.restored is False and halted is None:
        halted = torque.note
    results = []
    for index, spec in enumerate(specs):
        if index not in sides:
            low, high = (edge_limit(spec, reg_windows[index], side) for side in (-1, 1))
            results.append(
                _result(spec, index, (Side("unprobed", here[index], None, low), Side("unprobed", here[index], None, high)), calibration, int(calibration.sign[index]), 0.0, "unprobed", "", "", [])
            )
            continue
        known = int(convention[index]) if convention is not None else None
        sign, offset, status, reference, sign_from, evidence = orientation(shape, spec, index, sides[index], registers[index], reg_windows[index], calibration, samples, th, noise, profile, known)
        results.append(_result(spec, index, sides[index], calibration, sign, offset, status, reference, sign_from, evidence))
    statics = [abs(goal - reading.pose).max() for goal, reading in samples]
    servo = {
        "sag_rad": round(float(max(statics)), 6),
        "noise_rad": round(noise.position, 6),
        "noise_load_pct": round(noise.load, 3),
        "measured": ["sag_rad", "noise_rad", "noise_load_pct"],
    }
    return ProbeResult(
        joints=results,
        fingerprint=body.fingerprint(profile.bus, motors, registers, tuple(arm.ids)),
        start_ticks=[float(t) for t in start.ticks],
        thresholds=th.as_dict(),
        torque=torque.summary(),
        servo=servo,
        source=source,
        port=port,
        halted=halted,
        carried_g=carry.load_kg * 1000 if carry is not None else 0.0,
    )


def _result(spec: JointSpec, index: int, sides: tuple[Side, Side], calibration: Calibration, sign: int, offset: float, status: str, reference: str, sign_from: str, evidence: list[str]) -> JointResult:
    low, high = sides[0].limit, sides[1].limit
    return JointResult(
        name=spec.name,
        kind=spec.kind,
        low=low,
        high=high,
        low_ticks=radian_ticks(calibration, index, low),
        high_ticks=radian_ticks(calibration, index, high),
        ends=(sides[0].end, sides[1].end),
        reached=(sides[0].reached, sides[1].reached),
        sign=sign,
        offset=offset,
        status=status,
        reference=reference,
        sign_from=sign_from,
        evidence=evidence,
    )


def _sweep(mover: Mover, index: int, plans: tuple[Plan, Plan], spec: JointSpec, register: tuple[float, float], here: np.ndarray, th: Thresholds, samples: list) -> tuple[Side, Side]:
    found = []
    window = model_window(spec)
    for side, plan in zip((-1, 1), plans, strict=True):
        if plan.target is None:
            found.append(Side(plan.end, float(here[index]), None, plan.limit))
            continue
        target = mover.goal.copy()
        target[index] = plan.target
        stop = mover.go(approach(mover.goal, target, step=th.step))
        reached = float(mover.reading.pose[index])
        if stop is None:
            limit = plan.limit if plan.end in ("blocked", CARRY_END) else float(np.clip(plan.target, *window))
            found.append(Side(plan.end, reached, None, limit))
        else:
            back = mover.goal.copy()
            back[index] = reached - side * th.back_off
            mover.hold(np.where(np.arange(len(back)) == index, reached, mover.goal))
            again = mover.go(approach(mover.goal, back, step=th.step))
            if again is not None:
                raise Halt(f"{again} while backing off the {words(spec.name)}. I held the arm where it is")
            carried = mover.body is not None and mover.body.carry is not None and mover.body.carry.load_kg > 0
            found.append(Side(CARRY_END, reached, None, plan.limit) if carried else Side("stall", reached, reached, float(np.clip(back[index], *window))))
        samples.append((mover.goal.copy(), mover.sample(SETTLE_READS)))
        home = mover.goal.copy()
        home[index] = here[index]
        stop = mover.go(approach(mover.goal, home, step=th.step))
        if stop is not None:
            raise Halt(f"{stop} on the way back. I held the arm where it is")
    return found[0], found[1]
