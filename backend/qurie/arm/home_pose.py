import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from qurie.arm import body, home, quirks
from qurie.arm.families import FEETECH_STS, FamilyProfile
from qurie.arm.limits import SoftLimits
from qurie.arm.motion import ArmModel, Mover, Thresholds, measure_noise, read, waiter, words
from qurie.arm.quirks import UNMEASURED, Timing
from qurie.heat.plan import Carrying, approach, carry_model

REACH_RAD = math.radians(2.0)
STILL_S = 1.0
SETTLE_LIMIT_S = 5.0
POSE_NAMES = ("start", "rest", "upright")
EPS_RAD = 1e-6
LIFT_SAG_SPANS = 2.0


@dataclass(frozen=True)
class Arrival:
    reached: bool
    target: tuple[float, ...]
    route: tuple[str, ...]
    waypoints: tuple[tuple[float, ...], ...]
    reason: str
    pose: tuple[float, ...]
    off_deg: float
    released: bool = False


def named(target: str | Sequence[float], model: mujoco.MjModel, joints: Sequence[str], poses: Mapping[str, Sequence[float]] | None = None) -> np.ndarray:
    if not isinstance(target, str):
        return np.array(target, float)
    if poses and target in poses:
        return np.array(poses[target], float)
    for key in range(model.nkey):
        if model.key(key).name == target:
            return np.array([model.key_qpos[key][model.jnt_qposadr[model.joint(name).id]] for name in joints], float)
    raise ValueError(f"There is no pose named {target} for this robot")


def unwrap(target: np.ndarray, here: np.ndarray, low: np.ndarray, high: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    target = np.array(target, float)
    for index, kind in enumerate(kinds):
        if kind != "continuous":
            continue
        choices = [target[index] + turn * math.tau for turn in (-1, 0, 1)]
        inside = [c for c in choices if low[index] <= c <= high[index]]
        target[index] = min(inside, key=lambda c: abs(c - here[index])) if inside else float(np.clip(target[index], low[index], high[index]))
    return target


def routes(shape: ArmModel, here: np.ndarray, target: np.ndarray, kinds: Sequence[str], tucks: Sequence[np.ndarray]) -> list[tuple[tuple[str, ...], list[np.ndarray]]]:
    turn = np.array([v or k == "continuous" for v, k in zip(shape.vertical(here), kinds, strict=True)])
    grip = np.array([k == "gripper" for k in kinds])
    lift = ~turn & ~grip
    found = [(("direct",), [target])]
    shapes = []
    for tuck in [target, *tucks, here]:
        raised = np.where(lift, tuck, here)
        if not any(np.allclose(raised, seen) for seen in shapes):
            shapes.append(raised)
    ranked = sorted(shapes, key=lambda pose: -shape.gap(pose))
    for raised in ranked:
        turned = np.where(turn, target, raised)
        if np.allclose(raised, here):
            found.append((("turn", "lift"), [turned, target]))
        elif np.allclose(turned, np.where(grip, raised, target)):
            found.append((("lift", "turn"), [raised, target]))
        else:
            found.append((("raise", "turn", "lower"), [raised, turned, target]))
    return found


def plan_route(shape: ArmModel, here: np.ndarray, target: np.ndarray, kinds: Sequence[str], tucks: Sequence[np.ndarray]) -> tuple[tuple[str, ...], list[np.ndarray]] | None:
    for name, waypoints in routes(shape, here, target, kinds, tucks):
        if not shape.route_blocked(here, waypoints):
            return name, waypoints
    return None


@dataclass(frozen=True)
class Planned:
    wanted: np.ndarray
    goal: np.ndarray | None
    route: tuple[str, ...]
    waypoints: tuple[np.ndarray, ...]
    reason: str = ""


def plan_to(
    here: np.ndarray,
    target: str | Sequence[float],
    model: mujoco.MjModel,
    limits: SoftLimits,
    poses: Mapping[str, Sequence[float]] | None = None,
    shape: ArmModel | None = None,
    carry: Carrying | None = None,
) -> Planned:
    joints = limits.names
    kinds = [spec.kind for spec in limits.specs]
    shape = shape or ArmModel(model, joints, carry)
    wanted = named(target, model, joints, poses)
    low, high = limits.window
    began = limits.start(here)
    if not began.ok:
        return Planned(wanted, None, (), (), began.reason)
    goal = unwrap(np.clip(wanted, low, high), here, low, high, kinds)
    if isinstance(target, str) and target == "rest" and poses and "rest" in poses and shape.carry is not None:
        shape = ArmModel(model, joints, replace(shape.carry, rested=tuple(float(v) for v in goal)))
    if shape.first_blocked(here, [goal]) is not None:
        if shape.carry_blocked(here, goal):
            return Planned(wanted, None, (), (), f"{shape.carry.said('the target pose')}, so I did not move")
        return Planned(wanted, None, (), (), "The target pose would touch the desk or the arm itself in the model, so I did not move")
    tucks = [named(name, model, joints, poses) for name in (poses or {})]
    planned = plan_route(shape, here, goal, kinds, tucks)
    if planned is None:
        if shape.carry is not None:
            return Planned(wanted, None, (), (), f"{shape.carry.said('every route I tried from here')}, or touch the desk, so I did not move")
        return Planned(wanted, None, (), (), "Every route I tried from here would touch the desk or the arm itself in the model, so I did not move")
    return Planned(wanted, goal, planned[0], tuple(planned[1]))


def path_to(here: np.ndarray, planned: Planned, step: float) -> list[np.ndarray]:
    if planned.goal is None or np.max(np.abs(planned.goal - here)) < EPS_RAD:
        return []
    return approach(here, *planned.waypoints, step=step)


def allowance_for(arm, load_kg: float, joints: Sequence[str], record: Path | None = None) -> Callable[[np.ndarray], np.ndarray]:
    base = getattr(arm, "profile", None) or quirks.SO101_REAL
    profile = quirks.measured(record, base)
    return lift_allowance(carry_model(round(float(load_kg), 4)), joints, profile.sag_rad_per_nm, quirks.timing(record, profile))


def load_allowance(arm, load_kg: float, joints: Sequence[str], record: Path | None = None) -> Callable[[np.ndarray], np.ndarray] | None:
    if load_kg <= 0:
        return None
    loaded = allowance_for(arm, load_kg, joints, record)
    bare = allowance_for(arm, 0.0, joints, record)
    return lambda pose: np.maximum(0.0, loaded(pose) - bare(pose))


def lift_allowance(
    model: mujoco.MjModel, joints: Sequence[str], sag_rad_per_nm: Sequence[float], timing: Timing = UNMEASURED, speed_rad_s: float = home.STEP_RAD / home.STEP_S
) -> Callable[[np.ndarray], np.ndarray]:
    shape = ArmModel(model, joints)
    sag = np.asarray(sag_rad_per_nm, float)
    trail_rad = speed_rad_s * (timing.delay_s + timing.lag_s)

    def allow(pose: np.ndarray) -> np.ndarray:
        return np.degrees(LIFT_SAG_SPANS * sag * np.abs(shape.holding_torque(np.asarray(pose, float))) + trail_rad)

    return allow


def anchored(model: mujoco.MjModel, limits: SoftLimits, carry: Carrying | None = None, step: float = home.STEP_RAD, shape: ArmModel | None = None) -> home.Approach:
    shape = shape or ArmModel(model, limits.names, carry)

    def to_anchor(here: np.ndarray, anchor: np.ndarray) -> tuple[list[np.ndarray] | None, str]:
        planned = plan_to(here, anchor, model, limits, shape=shape)
        if planned.goal is None:
            return None, planned.reason
        return path_to(here, planned, step), ""

    return to_anchor


def glide(
    arm,
    target: str | Sequence[float],
    model: mujoco.MjModel,
    limits: SoftLimits,
    poses: Mapping[str, Sequence[float]] | None = None,
    release: bool = False,
    record: Path | None = None,
    step: float = home.STEP_RAD,
    window_s: float = 0.0,
    drives: bool = True,
    shape: ArmModel | None = None,
    carry: Carrying | None = None,
    allowance: Callable[[np.ndarray], np.ndarray] | None = None,
) -> home.FoldBack:
    here = np.asarray(arm.read_radians(), float)
    planned = plan_to(here, target, model, limits, poses, shape, carry)
    names = tuple(limits.names)
    if planned.goal is None:
        return home.FoldBack(arm, [], here, state="stuck", detail=planned.reason, release=False, names=names, drives=drives)
    return home.FoldBack(arm, path_to(here, planned, step), planned.goal, window_s=window_s, release=release and target == "rest", record=record, names=names, drives=drives, allowance=allowance)


def go_to_pose(
    arm,
    target: str | Sequence[float],
    model: mujoco.MjModel,
    limits: SoftLimits,
    profile: FamilyProfile = FEETECH_STS,
    poses: Mapping[str, Sequence[float]] | None = None,
    release: bool = False,
    record: Path | None = None,
    wait: Callable[[float], None] | None = None,
    timing: Timing = UNMEASURED,
    carry: Carrying | None = None,
) -> Arrival:
    wait = wait or waiter(arm)
    joints = limits.names
    shape = ArmModel(model, joints, carry)
    start = read(arm)
    here = start.pose
    planned = plan_to(here, target, model, limits, poses, shape)
    wanted = planned.wanted

    def refuse(reason: str, route: tuple[str, ...] = (), waypoints: Sequence[np.ndarray] = ()) -> Arrival:
        pose = read(arm).pose
        return Arrival(False, tuple(map(float, wanted)), route, tuple(tuple(map(float, w)) for w in waypoints), reason, tuple(map(float, pose)), float(np.degrees(np.max(np.abs(pose - wanted)))))

    if planned.goal is None:
        return refuse(planned.reason)
    goal, route, waypoints = planned.goal, planned.route, planned.waypoints
    arm.hold_pose(here)
    wait(3 * timing.lag_s)
    noise, still = measure_noise(arm, wait, timing.lag_s / 2.0)
    th = Thresholds.scaled(profile, noise, limits.max_speed, float(np.min(limits.max_step)), timing)
    extra = load_allowance(arm, carry.load_kg if carry is not None else 0.0, joints, record)
    mover = Mover(arm, th, joints, profile, shape, still, wait, extra)
    mover.goal = here.copy()
    reach = REACH_RAD + timing.sag_rad + (np.radians(extra(goal)) if extra is not None else np.zeros(len(goal)))

    def guard(previous: np.ndarray, pose: np.ndarray) -> np.ndarray | str:
        verdict = limits.check(previous, pose, th.tick_s)
        return verdict.target if verdict.ok else verdict.reason

    for waypoint in waypoints:
        stop = mover.go(approach(mover.goal, waypoint, step=th.step), guard)
        if stop is not None:
            mover.hold(read(arm).pose)
            return refuse(f"{stop}. I held the arm where it is", route, waypoints)
    window = max(1, round(STILL_S / th.tick_s))
    seen: list[np.ndarray] = []
    for _ in range(round(SETTLE_LIMIT_S / th.tick_s)):
        mover.tick()
        seen = [*seen[-(window - 1) :], mover.reading.pose]
        steady = len(seen) == window and float(np.max(np.ptp(np.array(seen), axis=0))) <= th.still
        if steady and bool(np.all(np.abs(np.array(seen) - goal) <= reach)):
            break
    pose = mover.reading.pose
    off = np.abs(pose - goal)
    if len(seen) < window or float(np.max(np.ptp(np.array(seen), axis=0))) > th.still or bool(np.any(off > reach)):
        worst = int(np.argmax(off - reach))
        return Arrival(
            False,
            tuple(map(float, goal)),
            route,
            tuple(tuple(map(float, w)) for w in waypoints),
            f"The {words(joints[worst])} settled {np.degrees(off[worst]):.1f}° from the target",
            tuple(map(float, pose)),
            float(np.degrees(off.max())),
        )
    if record is not None:
        body.settle_turns(record, [spec.name for spec in limits.specs if spec.kind == "continuous"], {spec.name: float(t) for spec, t in zip(limits.specs, read(arm).ticks, strict=True)})
    released = release and target == "rest"
    if released:
        home.release_at_rest(arm, record, joints)
    return Arrival(True, tuple(map(float, goal)), route, tuple(tuple(map(float, w)) for w in waypoints), "", tuple(map(float, pose)), float(np.degrees(off.max())), released)
