import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from qurie.arm import body
from qurie.arm.families import FEETECH_STS, FamilyProfile
from qurie.arm.home import REST_RAD
from qurie.arm.limits import SoftLimits
from qurie.arm.motion import CHECK_STEP_RAD, GRAVITY_SHARE, ArmModel, Mover, Reading, Thresholds, measure_noise, read, waiter, words
from qurie.arm.preflight import BLOCK, CALIBRATION, PASS, POSE, REST, Facts, Finding, Result, Rule, run
from qurie.arm.quirks import UNMEASURED, Timing
from qurie.heat.plan import approach, clearance

IMPOSSIBLE_M = 0.01
NUDGE_RAD = math.radians(2.0)
NUDGE_SHARE = (0.5, 1.5)
NUDGE_DROP_M = 0.001
GRAVITY_RATIO = 3.0
SLOW_SPANS = 3.0
SAMPLE_READS = 3
TRY_RAD = tuple(math.radians(d) for d in (2.5, 5.0, 7.5, 10.0, 15.0, 20.0))
UNPROBED_RAD = math.radians(10.0)
ORDER = ("suspect", "unknown")
STEP_SAMPLE_S = 0.01
STEP_WATCH_S = 0.6
STEP_EARLY = 0.1
STEP_LATE = 1.0 - math.exp(-1.0)


def _range(f: Facts) -> list[Finding]:
    pose = f.now().pose
    found = []
    for index, (name, kind) in enumerate(zip(f.names, f.kinds, strict=True)):
        low, high = f.limits.hard[index]
        past = max(low - pose[index], pose[index] - high)
        if past <= f.limits.start_slack:
            continue
        if kind == "continuous":
            found.append(Finding(name, "unknown", f"The {words(name)} reads {np.degrees(pose[index]):.0f}°, outside its cable-safe window, so it may have been turned by hand", "go_to_pose"))
        else:
            found.append(Finding(name, "suspect", f"The {words(name)} reads {np.degrees(pose[index]):.1f}°, {np.degrees(past):.1f}° past its range", "probe"))
    return f.found(found)


def _depth(shape: ArmModel, pose: np.ndarray, pair: tuple[int, int] | None) -> float:
    if pair is None:
        return shape.gap(pose)
    return shape.touching(pose).get(pair, 0.0)


def _fits(shape: ArmModel, pose: np.ndarray, pair: tuple[int, int] | None, joints: list[int]) -> list[tuple[int, float]]:
    found = []
    for size in TRY_RAD:
        for index in joints:
            for delta in (size, -size):
                moved = pose.copy()
                moved[index] += delta
                if _depth(shape, moved, pair) >= -IMPOSSIBLE_M:
                    found.append((index, delta))
    return found


def _allowance(f: Facts, index: int) -> float:
    return UNPROBED_RAD if f.limits.sources[index] == "registers" else REST_RAD


def _blame(f: Facts, pose: np.ndarray, pair: tuple[int, int] | None, joints: list[int], what: str) -> list[Finding]:
    fits = _fits(f.shape(), pose, pair, joints)
    if any(abs(delta) <= _allowance(f, index) + 1e-9 for index, delta in fits):
        return []
    if not fits:
        return [Finding(f.names[i], "suspect", f"{what}, so an angle reading is wrong", "probe") for i in joints]
    index, delta = fits[0]
    way = "smaller" if delta < 0 else "larger"
    return [Finding(f.names[index], "suspect", f"{what}. It fits if the {words(f.names[index])} reads about {np.degrees(abs(delta)):.0f}° {way}", "probe")]


def _model(f: Facts) -> list[Finding]:
    shape = f.shape()
    pose = f.now().pose
    found = []
    deepest, gap = shape.deepest_desk_body(pose)
    if gap < -IMPOSSIBLE_M:
        found.extend(_blame(f, pose, None, shape.joints_moving(deepest), f"In the model this pose puts the {words(f.model.body(deepest).name)} {-gap * 100:.1f} cm into the desk"))
    for pair, depth in shape.touching(pose).items():
        if depth < -IMPOSSIBLE_M:
            a, b = (words(f.model.body(part).name) for part in pair)
            found.extend(_blame(f, pose, pair, shape.joints_between(*pair), f"In the model this pose pushes the {b} {-depth * 100:.1f} cm into the {a}"))
    return f.found(found)


def _turns(f: Facts) -> list[Finding]:
    state = body.turns(f.record) if f.record is not None else {"powered": False, "joints": {}}
    found = []
    for name, kind in zip(f.names, f.kinds, strict=True):
        if kind != "continuous":
            continue
        row = state["joints"].get(name)
        if not (row and row.get("known") and state.get("powered") and getattr(f.arm, "powered", False)):
            found.append(
                Finding(name, "unknown", f"I do not know how many turns the {words(name)} made while the power was off, so I will bring it back inside its cable-safe window first", "go_to_pose")
            )
    return f.found(found)


def _gravity(f: Facts) -> list[Finding]:
    if not f.holding:
        return []
    wait = f.wait or waiter(f.arm)
    samples = []
    for _ in range(SAMPLE_READS):
        wait(f.timing.lag_s / 2.0)
        samples.append(read(f.arm))
    pose = np.mean([s.pose for s in samples], axis=0)
    load = np.mean([s.load for s in samples], axis=0)
    torque = f.shape().holding_torque(pose)
    signs = f.arm.calibration.sign
    found = []
    for index, name in enumerate(f.names):
        if abs(torque[index]) < GRAVITY_SHARE * f.profile.rated_nm:
            continue
        push = f.profile.load_sign * np.sign(load[index]) * signs[index]
        expected = abs(torque[index]) / f.profile.rated_nm * f.profile.full_load_pct * f.timing.hold_share
        ratio = abs(load[index]) / expected
        if push != np.sign(torque[index]):
            found.append(Finding(name, "suspect", f"The {words(name)} holds against gravity the other way from the model, so its direction may be flipped", "probe"))
        elif not 1.0 / GRAVITY_RATIO <= ratio <= GRAVITY_RATIO:
            found.append(Finding(name, "suspect", f"The {words(name)} carries {abs(load[index]):.0f}% load where the model expects {expected:.0f}%", "probe"))
    return f.found(found)


def _nudge_target(f: Facts, shape: ArmModel, goal: np.ndarray, index: int) -> np.ndarray | None:
    low, high = f.limits.window
    held = shape.carry is not None and shape.carry.load_kg > 0
    if held and f.limits.specs[index].kind == "gripper":
        return None
    height = clearance(round(shape.carry.load_kg, 4)).measure if held else None
    for delta in (NUDGE_RAD, -NUDGE_RAD):
        target = goal.copy()
        target[index] += delta
        if height is not None and height(target)[0] < height(goal)[0] - NUDGE_DROP_M:
            continue
        if low[index] <= target[index] <= high[index] and shape.first_blocked(goal, approach(goal, target, step=CHECK_STEP_RAD)) is None:
            return target
    return None


def _answered(trace: list[tuple[float, Reading]], began: float, index: int, before: Reading, delta: float) -> float | None:
    return next((at - began for at, r in trace if abs(r.pose[index] - before.pose[index]) >= abs(delta) / 2.0), None)


def _motion(f: Facts) -> list[Finding]:
    if not f.may_move:
        return []
    arm, profile, shape = f.arm, f.profile, f.shape()
    wait = f.wait or waiter(arm)
    start = read(arm)
    if not getattr(arm, "powered", False):
        arm.hold_pose(start.pose)
        wait(3 * f.timing.lag_s)
    noise, still = measure_noise(arm, wait, f.timing.lag_s / 2.0)
    th = Thresholds.scaled(profile, noise, f.limits.max_speed, float(np.min(f.limits.max_step)), f.timing)
    mover = Mover(arm, th, f.names, profile, shape, still, wait)
    mover.goal = np.array(getattr(arm, "_last_goal", None) if getattr(arm, "_last_goal", None) is not None else start.pose, float)
    lag_s = f.timing.lag_s
    found = []
    first: tuple[int, np.ndarray, np.ndarray] | None = None
    for index, name in enumerate(f.names):
        home = mover.goal.copy()
        target = _nudge_target(f, shape, home, index)
        if target is None:
            continue
        delta = target[index] - home[index]
        before = mover.sample(SAMPLE_READS)
        mover.trace = []
        began = mover.clock
        allowed_s = abs(delta) / 2.0 / th.speed + SLOW_SPANS * (f.timing.delay_s + lag_s)
        stop = mover.go(approach(home, target, step=th.step))
        while stop is None and _answered(mover.trace, began, index, before, delta) is None and mover.clock - began <= allowed_s:
            stop = mover.tick()
        moved = _answered(mover.trace, began, index, before, delta)
        mover.trace = None
        after = mover.sample(SAMPLE_READS)
        change = after.pose - before.pose
        others = np.abs(np.delete(change, index))
        if abs(change[index]) >= abs(delta) / 2.0 and np.sign(change[index]) != np.sign(delta):
            found.append(Finding(name, "suspect", f"The {words(name)} moved the wrong way when nudged {np.degrees(delta):+.0f}°", "probe"))
        elif others.size and others.max() > th.lag:
            other = f.names[[i for i in range(len(f.names)) if i != index][int(np.argmax(others))]]
            found.append(Finding(name, "suspect", f"Nudging the {words(name)} moved the {words(other)}, so motor IDs or wires may be swapped", "probe"))
        elif stop is not None:
            found.append(Finding(name, "suspect", f"{stop} while nudging the {words(name)}", "probe"))
        elif not NUDGE_SHARE[0] <= abs(change[index]) / abs(delta) <= NUDGE_SHARE[1]:
            found.append(Finding(name, "suspect", f"The {words(name)} moved {np.degrees(change[index]):+.1f}° when nudged {np.degrees(delta):+.0f}°", "probe"))
        elif moved is None or moved > allowed_s:
            found.append(Finding(name, "suspect", f"The {words(name)} took longer than {allowed_s:.2f} s to answer a nudge", "probe"))
        else:
            back = mover.go(approach(mover.goal, home, step=th.step))
            if back is None:
                first = first or (index, home, target)
                continue
            found.append(Finding(name, "suspect", f"{back} while bringing the {words(name)} back", "probe"))
        mover.hold(mover.reading.pose)
        break
    if first is not None:
        _time_servo(f, mover, wait, *first)
    return f.found(found)


def fit_step(samples: list[tuple[float, float]], start: float, goal: float) -> tuple[float, float] | None:
    times = np.array([t for t, _ in samples])
    share = (np.array([v for _, v in samples]) - start) / (goal - start)

    def crossing(level: float) -> float | None:
        above = np.flatnonzero(share >= level)
        if not above.size:
            return None
        at = int(above[0])
        if at == 0:
            return float(times[0] * level / max(share[0], level))
        before, after = share[at - 1], share[at]
        return float(times[at - 1] + (times[at] - times[at - 1]) * (level - before) / (after - before))

    early, late = crossing(STEP_EARLY), crossing(STEP_LATE)
    if early is None or late is None:
        return None
    lag = max(0.0, (late - early) / (math.log(1.0 - STEP_EARLY) - math.log(1.0 - STEP_LATE)))
    return max(0.0, late + lag * math.log(1.0 - STEP_LATE)), lag


def _time_servo(f: Facts, mover: Mover, wait: Callable[[float], None], index: int, home: np.ndarray, target: np.ndarray) -> None:
    virtual = [0.0]

    def tick(seconds: float) -> None:
        wait(seconds)
        virtual[0] += seconds

    clock = f.clock or (lambda: virtual[0])
    fits = []
    for start, goal in ((home, target), (target, home)):
        f.arm.hold_pose(goal)
        began = clock()
        samples = []
        while clock() - began < STEP_WATCH_S:
            tick(STEP_SAMPLE_S)
            samples.append((clock() - began, float(f.arm.read_radians()[index])))
        found = fit_step(samples, float(start[index]), float(goal[index]))
        if found is not None:
            fits.append(found)
    mover.hold(home)
    if len(fits) < 2:
        return
    delay, lag = (float(np.mean(values)) for values in zip(*fits, strict=True))
    f.servo_found = {"delay_s": round(delay, 4), "lag_s": round(lag, 4)}
    if f.record is not None:
        kept = f.saved("servo") or {}
        measured = sorted({*kept.get("measured", []), "delay_s", "lag_s"})
        body.write(f.record, "servo", {**kept, **f.servo_found, "measured": measured}, "pose_check")


def _motion_says(found: list[Finding], f: Facts, verdict: str) -> str:
    if found:
        return found[0].reason
    if not f.may_move:
        return "Not moved, so the small nudge was not tried"
    if f.servo_found:
        return f"Each joint answered a small nudge the right way. The motors trail their goals by {f.servo_found['delay_s'] + f.servo_found['lag_s']:.2f} s"
    return "Each joint answered a small nudge the right way"


def _passes(found: list[Finding], f: Facts) -> str:
    return BLOCK if found else PASS


def _says(label: str) -> Callable[[list[Finding], Facts, str], str]:
    def says(found: list[Finding], f: Facts, verdict: str) -> str:
        return found[0].reason if found else label

    return says


RANGE = Rule("inside_range", _range, _passes, _says("Every joint reads inside its range"), POSE)
MODEL = Rule("possible_in_model", _model, _passes, _says("The pose fits in the model without touching the desk or itself"), POSE)
TURNS = Rule("turns", _turns, _passes, _says("The turn count of every continuous joint is known"), POSE)
GRAVITY = Rule("gravity", _gravity, _passes, _says("Gravity pulls each loaded joint the way the model expects"), POSE)
MOTION = Rule("small_motion", _motion, _passes, _motion_says, POSE)
POSE_RULES = (CALIBRATION, RANGE, MODEL, REST, TURNS, GRAVITY, MOTION)


@dataclass(frozen=True)
class JointVerdict:
    joint: str
    state: str
    reasons: tuple[str, ...]
    fix: str | None


@dataclass(frozen=True)
class PoseReport:
    joints: tuple[JointVerdict, ...]
    result: Result

    def joint(self, name: str) -> JointVerdict:
        return next(j for j in self.joints if j.joint == name)

    @property
    def blocked(self) -> list[str]:
        return [j.joint for j in self.joints if j.state != "trusted"]

    @property
    def ok(self) -> bool:
        return not self.blocked

    def line(self) -> str:
        if self.ok:
            return f"All {len(self.joints)} joints read as expected."
        first = next(j for j in self.joints if j.state != "trusted")
        fix = "probe it again" if first.fix == "probe" else "move it to a known pose"
        more = len(self.blocked) - 1
        tail = f" {more} more joint{'s' if more > 1 else ''} also need a look." if more else ""
        return f"{first.reasons[0]}. I will {fix} before moving.{tail}"


def verdicts(f: Facts) -> tuple[JointVerdict, ...]:
    out = []
    for name in f.names:
        mine = [finding for finding in f.findings if finding.joint == name]
        state = next((s for s in ORDER if any(m.state == s for m in mine)), "trusted")
        ranked = sorted(mine, key=lambda m: ORDER.index(m.state))
        out.append(JointVerdict(name, state, tuple(m.reason for m in ranked), ranked[0].fix if ranked else None))
    return tuple(out)


def check_pose(
    arm,
    model: mujoco.MjModel,
    limits: SoftLimits,
    record: Path | None = None,
    profile: FamilyProfile = FEETECH_STS,
    at_rest: bool = False,
    holding: bool = False,
    may_move: bool = False,
    wait: Callable[[float], None] | None = None,
    rules: tuple[Rule, ...] = POSE_RULES,
    timing: Timing = UNMEASURED,
    clock: Callable[[], float] | None = None,
    carry=None,
) -> PoseReport:
    facts = Facts(arm=arm, model=model, limits=limits, record=record, profile=profile, at_rest=at_rest, holding=holding, may_move=may_move, wait=wait, timing=timing, clock=clock, carry=carry)
    result = run(facts, (POSE,), rules)
    return PoseReport(verdicts(facts), result)
