import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import mujoco
import numpy as np

from qurie.arm.guard import stop_at
from qurie.sim import reach, so101, task

COOL_S = 20 * 60
TARGET_SHARE = 0.5
SHARE_TOLERANCE = 0.02
HOLD_Z = 0.08
LOWEST_HOLD_Z = 0.07
HANGING_PITCH = 0.6
STEP_RAD = 0.25
DESK_CLEARANCE_M = 0.01
MOVE_RAD_S = 1.0
PEAK_PER_MEAN = 1.875
LOW_STEP_M = 0.005
LOW_LIMIT_M = 0.12
CARRY_FROM = 3
CARRY_CLEARANCE_M = 0.12
CARRY_MARGIN_M = 0.05
HEAD_DOWN_LIMIT_DEG = 45.0
CARRY_SAMPLE_RAD = float(np.radians(2.0))
CARRY_PITCHES = tuple(np.linspace(np.pi / 2, np.radians(90.0 - HEAD_DOWN_LIMIT_DEG), 10))
CARRY_LEG = 2
CARRY_SLACK_M = 1e-4
TIMED_STEP_S = 0.02
CARRY_SLACK_DEG = 0.1
CARRY_SPAN_M = 0.04
CARRY_REACH_STEP_M = 0.02
NEUTRAL = np.zeros(len(task.ACTION_NAMES))


@dataclass(frozen=True)
class Carry:
    lowest_m: float
    lowest_at: int
    head_down_deg: float
    head_at: int
    clearance_m: float
    limit_deg: float = HEAD_DOWN_LIMIT_DEG

    @property
    def low(self) -> bool:
        return self.lowest_m < self.clearance_m

    @property
    def tipped(self) -> bool:
        return self.head_down_deg > self.limit_deg

    @property
    def ok(self) -> bool:
        return not self.low and not self.tipped


def clearance_for(load_size_m: float | None = None) -> float:
    return CARRY_CLEARANCE_M if load_size_m is None else load_size_m + CARRY_MARGIN_M


@functools.cache
def carry_model(load_kg: float) -> mujoco.MjModel:
    return so101.build(held_load_kg=load_kg, scene=True)


def head_geoms(model: mujoco.MjModel, site: str = so101.GRIP_SITE) -> tuple[int, list[int]]:
    head = int(model.site_bodyid[model.site(site).id])
    below = set()
    for body in range(model.nbody):
        walk = body
        while walk > 0 and walk != head:
            walk = int(model.body_parentid[walk])
        if walk == head:
            below.add(body)
    return head, [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in below]


def dense(poses: Sequence[np.ndarray], step: float = CARRY_SAMPLE_RAD) -> list[np.ndarray]:
    poses = [np.asarray(p, float) for p in poses]
    return poses[:1] + approach(poses[0], *poses[1:], step=step) if len(poses) > 1 else poses


class Clearance:
    def __init__(self, model: mujoco.MjModel, joints: Sequence[str] = so101.JOINTS, site: str = so101.GRIP_SITE):
        self.model = model
        self.data = mujoco.MjData(model)
        self.head, geoms = head_geoms(model, site)
        self.geoms = np.array(geoms, int)
        self.tip = model.site(site).id
        self.columns = [int(model.jnt_qposadr[model.joint(name).id]) for name in joints]

    def measure(self, pose: np.ndarray) -> tuple[float, float]:
        data = self.data
        data.qpos[:] = self.model.qpos0
        data.qpos[self.columns] = pose
        mujoco.mj_kinematics(self.model, data)
        pointing = data.site_xpos[self.tip] - data.xpos[self.head]
        return float(np.min(data.geom_xpos[self.geoms, 2])), float(np.degrees(np.arcsin(np.clip(-pointing[2] / np.linalg.norm(pointing), -1.0, 1.0))))


@functools.cache
def clearance(load_kg: float) -> Clearance:
    return Clearance(carry_model(load_kg))


def carry_check(model: mujoco.MjModel, poses: Sequence[np.ndarray], load_size_m: float | None = None, joints: Sequence[str] = so101.JOINTS, site: str = so101.GRIP_SITE) -> Carry:
    found = Clearance(model, joints, site)
    lows, downs = zip(*(found.measure(pose) for pose in poses), strict=True)
    low, down = int(np.argmin(lows)), int(np.argmax(downs))
    return Carry(lowest_m=lows[low], lowest_at=low, head_down_deg=downs[down], head_at=down, clearance_m=clearance_for(load_size_m))


@dataclass(frozen=True)
class Carrying:
    load_kg: float
    load_size_m: float | None = None
    rested: tuple[float, ...] | None = None

    @property
    def clearance_m(self) -> float:
        return clearance_for(self.load_size_m)

    def floor(self, start: np.ndarray) -> tuple[float, float]:
        measure = clearance(round(self.load_kg, 4)).measure
        low, down = measure(start)
        if self.rested is not None:
            rest_low, rest_down = measure(np.asarray(self.rested, float))
            low, down = min(low, rest_low), max(down, rest_down)
        return min(self.clearance_m, low) - CARRY_SLACK_M, max(HEAD_DOWN_LIMIT_DEG, down) + CARRY_SLACK_DEG

    def breaks(self, pose: np.ndarray, floor: tuple[float, float]) -> bool:
        low, down = clearance(round(self.load_kg, 4)).measure(pose)
        return low < floor[0] or down > floor[1]

    def said(self, what: str) -> str:
        return f"With the {self.load_kg * 1000:.0f} g weight in the gripper, {what} would take the gripper under {self.clearance_m * 100:g} cm above the desk or point it more than {HEAD_DOWN_LIMIT_DEG:g}° down"


@dataclass(frozen=True)
class HeatPlan:
    cube_kg: float
    stop_at_c: float
    cuts_at_c: float
    cool_s: int
    max_warm_s: int
    rest: tuple[float, ...]
    folded: tuple[float, ...]
    pose: tuple[float, ...] = ()
    shoulder_share: float = 0.0
    cycle: tuple[tuple[float, ...], ...] = ()
    cycle_at_s: tuple[float, ...] = ()
    cycle_s: float = 0.0
    speed_rad_s: float = 0.0
    weight_joint: int = -1
    carry_s: tuple[float, float] = (0.0, 0.0)
    raised_m: float = 0.0
    agreed: bool = False

    @property
    def per_minute(self) -> float:
        return 60.0 / self.cycle_s if self.cycle_s else 0.0


def shoulder_share(model: mujoco.MjModel, data: mujoco.MjData, pose: np.ndarray) -> float:
    data.qpos[: len(pose)] = pose
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    dof = int(model.jnt_dofadr[model.joint("shoulder_lift").id])
    return abs(float(data.qfrc_bias[dof])) / so101.TORQUE_LIMIT_NM


def approach(start: np.ndarray, *waypoints: np.ndarray, step: float = STEP_RAD) -> list[np.ndarray]:
    path = []
    here = np.array(start, float)
    for target in waypoints:
        target = np.array(target, float)
        count = max(1, int(np.ceil(np.max(np.abs(target - here)) / step)))
        path.extend(here + (target - here) * (i / count) for i in range(1, count + 1))
        here = target
    return path


def desk_gap(model: mujoco.MjModel, data: mujoco.MjData, pose: np.ndarray, floor: int, arm_geoms: list[int]) -> float:
    data.qpos[: len(pose)] = pose
    mujoco.mj_kinematics(model, data)
    fromto = np.zeros(6)
    return min(mujoco.mj_geomDistance(model, data, floor, geom, 0.05, fromto) for geom in arm_geoms)


def clear_path(model: mujoco.MjModel, data: mujoco.MjData, path: list[np.ndarray], carried: tuple[int, ...] = ()) -> bool:
    floor = model.geom("floor").id
    arm_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] > 0 and model.geom_contype[g] | model.geom_conaffinity[g]]
    return all(desk_gap(model, data, pose, floor, [*arm_geoms, *carried]) >= DESK_CLEARANCE_M for pose in path)


def inside(model: mujoco.MjModel, pose: np.ndarray) -> bool:
    joints = model.jnt_range[: len(pose)]
    return bool(np.all((pose >= joints[:, 0]) & (pose <= joints[:, 1])))


def warm_pose(plan: HeatPlan, seconds: float) -> np.ndarray:
    if not plan.cycle:
        return np.array(plan.pose, float)
    at = np.array(plan.cycle_at_s)
    t = seconds % plan.cycle_s
    leg = int(np.searchsorted(at, t, side="right")) - 1
    if leg >= len(plan.cycle) - 1:
        return np.array(plan.cycle[-1], float)
    share = (t - at[leg]) / (at[leg + 1] - at[leg])
    blend = 10 * share**3 - 15 * share**4 + 6 * share**5
    start, end = np.array(plan.cycle[leg], float), np.array(plan.cycle[leg + 1], float)
    return start + (end - start) * blend


def weight_joint(spec: task.Spec, poses: list[np.ndarray]) -> int:
    if spec.cube_kg <= 0:
        return -1
    extra = np.zeros(len(poses[0]))
    for pose in poses:
        held = []
        for model in (carry_model(float(spec.cube_kg)), carry_model(0.0)):
            data = mujoco.MjData(model)
            data.qpos[: len(pose)] = pose
            mujoco.mj_forward(model, data)
            held.append(data.qfrc_bias[: len(pose)].copy())
        extra += np.abs(held[0] - held[1])
    return int(np.argmax(extra))


def carry_keyframes(arm: reach.PlanarArm, spec: task.Spec, near_x: float, z: float, rest: np.ndarray, pitch: float) -> list[np.ndarray] | None:
    near = np.array([near_x, task.CUBE_HOME[1], z])
    far = np.array([max(task.REACH_X[1], near_x + CARRY_SPAN_M), task.CUBE_HOME[1], z])
    lift = np.array([0.0, 0.0, spec.lift_m])
    points = (near, near + lift, far + lift, far)
    if not all(bool(arm.solve(point[0], point[2], pitch)[1]) for point in points):
        return None
    return [rest, *(task.pose_at(arm, point, pitch, float(rest[-1])) for point in points), rest]


def cycle_times(frames: list[np.ndarray], speed: float) -> np.ndarray:
    seconds = [PEAK_PER_MEAN * float(np.max(np.abs(b - a))) / speed for a, b in pairwise(frames)]
    return np.concatenate([[0.0], np.cumsum(seconds)])


def timed_cycle(frames: list[np.ndarray], speed: float, every_s: float = TIMED_STEP_S) -> list[np.ndarray]:
    at = cycle_times(frames, speed)
    shaped = HeatPlan(
        cube_kg=0.0,
        stop_at_c=0.0,
        cuts_at_c=0.0,
        cool_s=0,
        max_warm_s=0,
        rest=(),
        folded=(),
        cycle=tuple(tuple(map(float, f)) for f in frames),
        cycle_at_s=tuple(map(float, at)),
        cycle_s=float(at[-1]),
    )
    return [warm_pose(shaped, t) for t in np.arange(0.0, float(at[-1]), every_s)]


Overloaded = Callable[[list[np.ndarray], float], bool]


def carry_frames(
    scene: mujoco.MjModel, data: mujoco.MjData, arm: reach.PlanarArm, spec: task.Spec, rest: np.ndarray, carried: tuple[int, ...], joint: int, fits: Overloaded | None = None, speed: float = MOVE_RAD_S
) -> list[np.ndarray]:
    floor = clearance_for()
    for z in np.arange(floor, floor + LOW_LIMIT_M, LOW_STEP_M):
        for near_x in np.arange(task.CUBE_HOME[0], task.REACH_X[1], CARRY_REACH_STEP_M):
            for pitch in CARRY_PITCHES:
                frames = carry_keyframes(arm, spec, float(near_x), float(z), rest, float(pitch))
                if frames is None or not all(inside(scene, pose) for pose in frames) or not carry_check(scene, dense(frames)).ok:
                    continue
                if weight_joint(spec, frames) != joint:
                    continue
                if fits is not None and not fits(timed_cycle(frames, speed), TIMED_STEP_S):
                    continue
                if all(clear_path(scene, data, approach(a, b, step=STEP_RAD / 2), carried) for a, b in pairwise(frames)):
                    return frames
    raise ValueError("No heat calibration motion keeps the weight in the air, clear of the desk, with the gripper level and inside the motors' own overload limits")


def task_keyframes(arm: reach.PlanarArm, spec: task.Spec, low_z: float, rest: np.ndarray) -> list[np.ndarray]:
    choice = task.Choice.from_action(NEUTRAL)
    grip = float(rest[-1])
    pick = np.array([task.CUBE_HOME[0], task.CUBE_HOME[1], low_z])
    place = np.array([task.REACH_X[1], task.CUBE_HOME[1], low_z])
    up = np.array([0.0, 0.0, task.PRE_M])
    lift = np.array([0.0, 0.0, spec.lift_m])
    points = [pick + up, pick, pick + lift, place + lift, place, place + up]
    return [rest, *(task.pose_at(arm, point, choice.pitch, grip) for point in points), rest]


def motion_keyframes(spec: task.Spec, rest: np.ndarray, raise_m: float = 0.0) -> list[np.ndarray]:
    motion = spec.motion
    if isinstance(motion, task.Swing):
        start, end = motion.poses()
    else:
        pitch = float(np.radians(motion.wrist_deg))
        lifted = np.array([0.0, 0.0, raise_m])
        start, end = (task.pose_at(task.planar(), point + lifted, pitch, float(rest[-1])) for point in motion.ends(spec.carry))
    frames = [rest, start, end, start, rest]
    return [frame for index, frame in enumerate(frames) if index == 0 or not np.allclose(frame, frames[index - 1])]


def paced(frames: list[np.ndarray], cycle_s: float) -> float:
    needed = PEAK_PER_MEAN * sum(float(np.max(np.abs(b - a))) for a, b in pairwise(frames)) / cycle_s
    return max(min(task.Choice.from_action(NEUTRAL).speed_rad_s, MOVE_RAD_S), needed)


def for_motion(spec: task.Spec, cuts_at_c: float, max_warm_s: int = 60 * 60, fits: Overloaded | None = None) -> HeatPlan:
    scene = so101.build(held_load_kg=spec.cube_kg, scene=True)
    data = mujoco.MjData(scene)
    rest = np.array(task.UPRIGHT, float)
    carried = (scene.geom("held_load").id,) if spec.cube_kg > 0 else ()
    raises = [0.0] if isinstance(spec.motion, task.Swing) else np.arange(0.0, LOW_LIMIT_M, LOW_STEP_M)
    for raise_m in raises:
        frames = motion_keyframes(spec, rest, float(raise_m))
        speed = min(paced(frames, spec.cycle_s), task.SPEED_RANGE[1])
        if not all(inside(scene, pose) for pose in frames):
            continue
        if spec.cube_kg > 0 and not carry_check(scene, dense(frames)).ok:
            continue
        if fits is not None and not fits(timed_cycle(frames, speed), TIMED_STEP_S):
            continue
        if all(clear_path(scene, data, approach(a, b, step=STEP_RAD / 2), carried) for a, b in pairwise(frames)):
            break
    else:
        raise ValueError("The agreed motion does not keep the weight clear of the desk, with the gripper level and inside the motors' own overload limits")
    at = cycle_times(frames, speed)
    moving = [index for index, frame in enumerate(frames) if not np.allclose(frame, rest)]
    first, last = (moving[0] - 1, moving[0] + 1) if len(moving) == 1 else (moving[0], moving[-1])
    return HeatPlan(
        cube_kg=spec.cube_kg,
        stop_at_c=min(stop_at(cuts_at_c), spec.stop_at_c),
        cuts_at_c=cuts_at_c,
        cool_s=COOL_S,
        max_warm_s=max_warm_s,
        rest=tuple(float(v) for v in rest),
        folded=tuple(float(v) for v in so101.FOLDED),
        cycle=tuple(tuple(float(v) for v in pose) for pose in frames),
        cycle_at_s=tuple(float(v) for v in at),
        cycle_s=max(spec.cycle_s, float(at[-1])),
        speed_rad_s=speed,
        weight_joint=weight_joint(spec, frames),
        carry_s=(float(at[first]), float(at[last])),
        raised_m=float(raise_m),
        agreed=True,
    )


def for_task(spec: task.Spec, cuts_at_c: float, max_warm_s: int = 60 * 60, fits: Overloaded | None = None) -> HeatPlan:
    if spec.motion is not None:
        try:
            return for_motion(spec, cuts_at_c, max_warm_s, fits)
        except ValueError:
            if isinstance(spec.motion, task.Swing) or spec.carry:
                raise
    scene = so101.build(held_load_kg=spec.cube_kg, scene=True)
    data = mujoco.MjData(scene)
    arm = reach.PlanarArm.from_model(scene)
    rest = np.array(task.UPRIGHT, float)
    carried = (scene.geom("held_load").id,) if spec.cube_kg > 0 else ()
    speed = min(task.Choice.from_action(NEUTRAL).speed_rad_s, MOVE_RAD_S)
    desk = desk_frames(scene, data, arm, spec, rest)
    frames = carry_frames(scene, data, arm, spec, rest, carried, weight_joint(spec, desk), fits, speed) if spec.cube_kg > 0 else desk
    carry = CARRY_LEG if spec.cube_kg > 0 else CARRY_FROM
    at = cycle_times(frames, speed)
    return HeatPlan(
        cube_kg=spec.cube_kg,
        stop_at_c=min(stop_at(cuts_at_c), spec.stop_at_c),
        cuts_at_c=cuts_at_c,
        cool_s=COOL_S,
        max_warm_s=max_warm_s,
        rest=tuple(float(v) for v in rest),
        folded=tuple(float(v) for v in so101.FOLDED),
        cycle=tuple(tuple(float(v) for v in pose) for pose in frames),
        cycle_at_s=tuple(float(v) for v in at),
        cycle_s=max(spec.cycle_s, float(at[-1])),
        speed_rad_s=speed,
        weight_joint=weight_joint(spec, frames),
        carry_s=(float(at[carry]), float(at[carry + 1])),
    )


def desk_frames(scene: mujoco.MjModel, data: mujoco.MjData, arm: reach.PlanarArm, spec: task.Spec, rest: np.ndarray) -> list[np.ndarray]:
    for low_z in np.arange(task.CUBE_HOME[2], task.CUBE_HOME[2] + LOW_LIMIT_M, LOW_STEP_M):
        frames = task_keyframes(arm, spec, float(low_z), rest)
        legs = list(pairwise(frames))
        if all(inside(scene, pose) for pose in frames) and all(clear_path(scene, data, approach(a, b, step=STEP_RAD / 2)) for a, b in legs):
            return frames
    raise ValueError("No task motion keeps the arm off the desk")


def make(cube_kg: float, cuts_at_c: float, max_warm_s: int = 60 * 60) -> HeatPlan:
    model = so101.build(held_load_kg=cube_kg, scene=False)
    data = mujoco.MjData(model)
    scene = so101.build(held_load_kg=cube_kg, scene=True)
    scene_data = mujoco.MjData(scene)
    rest = np.array(task.UPRIGHT)
    arm = reach.PlanarArm.from_model(model)
    best = None
    for pitch in np.linspace(0.1, 1.5, 29):
        for z in np.arange(LOWEST_HOLD_Z, 0.13, 0.01):
            for x in np.arange(0.18, 0.50, 0.005):
                joints, ok = arm.solve(x, z, pitch)
                if not ok:
                    continue
                pose = np.array([0.0, *joints, 0.0, task.GRIP_CLOSED])
                share = shoulder_share(model, data, pose)
                miss = abs(share - TARGET_SHARE)
                score = (max(0.0, miss - SHARE_TOLERANCE), abs(pitch - HANGING_PITCH), abs(z - HOLD_Z), miss)
                if best is not None and score >= best[2]:
                    continue
                if not clear_path(scene, scene_data, approach(rest, pose, step=STEP_RAD / 2)):
                    continue
                best = (pose, share, score)
    pose, share, _ = best
    return HeatPlan(
        cube_kg=cube_kg,
        pose=tuple(float(v) for v in pose),
        stop_at_c=stop_at(cuts_at_c),
        cuts_at_c=cuts_at_c,
        shoulder_share=round(share, 3),
        cool_s=COOL_S,
        max_warm_s=max_warm_s,
        rest=tuple(float(v) for v in rest),
        folded=tuple(float(v) for v in so101.FOLDED),
    )
