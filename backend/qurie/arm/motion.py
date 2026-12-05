import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from qurie.arm import guard
from qurie.arm.families import FamilyProfile
from qurie.arm.quirks import UNMEASURED, Timing
from qurie.heat.plan import DESK_CLEARANCE_M, Carrying, approach, clear_path, desk_gap

NOISE_SIGMAS = 4.0
NOISE_READS = 10
CHECK_STEP_RAD = float(np.radians(1.0))
GRAVITY_SHARE = 0.08
DESK_SLACK_M = 1e-4
SETTLE_SPANS = 10
OFF_SPANS = 2.0


@dataclass(frozen=True)
class Reading:
    ticks: np.ndarray
    pose: np.ndarray
    load: np.ndarray


def read(arm) -> Reading:
    present = arm.read_present()
    ticks = np.array([p.position for p in present], float)
    return Reading(ticks=ticks, pose=np.asarray(arm.calibration.to_radians(ticks), float), load=np.array([p.load_pct for p in present], float))


def waiter(arm) -> Callable[[float], None]:
    return getattr(arm, "advance", None) or time.sleep


def words(name: str) -> str:
    return name.replace("_", " ")


@dataclass(frozen=True)
class Noise:
    position: float
    load: float


def measure_noise(arm, wait: Callable[[float], None], tick_s: float, reads: int = NOISE_READS) -> tuple[Noise, Reading]:
    samples = []
    for _ in range(reads):
        wait(tick_s)
        samples.append(read(arm))
    ticks, poses, loads = (np.array([getattr(s, part) for s in samples]) for part in ("ticks", "pose", "load"))
    noise = Noise(position=float(poses.std(axis=0).max()), load=float(loads.std(axis=0).max()))
    return noise, Reading(ticks=ticks.mean(axis=0), pose=poses.mean(axis=0), load=loads.mean(axis=0))


@dataclass(frozen=True)
class Thresholds:
    speed: float
    tick_s: float
    step: float
    lag: float
    stall_s: float
    back_off: float
    contact_load: float
    still: float

    @classmethod
    def scaled(cls, profile: FamilyProfile, noise: Noise, speed: float, max_step: float, timing: Timing = UNMEASURED) -> "Thresholds":
        tick_s = timing.lag_s / 2.0
        spread = NOISE_SIGMAS * noise.position
        return cls(
            speed=speed,
            tick_s=tick_s,
            step=min(max_step, speed * tick_s),
            lag=timing.sag_rad + speed * (timing.delay_s + timing.lag_s) + spread + profile.rad_per_tick,
            stall_s=1.5 * (timing.delay_s + timing.lag_s),
            back_off=timing.sag_rad + spread,
            contact_load=profile.contact_share * profile.full_load_pct + NOISE_SIGMAS * noise.load,
            still=2.0 * profile.rad_per_tick + spread,
        )

    def as_dict(self) -> dict:
        return {key: round(value, 6) for key, value in asdict(self).items()}


class ArmModel:
    def __init__(self, model: mujoco.MjModel, joints: Sequence[str], carry: Carrying | None = None):
        self.carry = carry
        self.model = model
        self.data = mujoco.MjData(model)
        ids = [model.joint(name).id for name in joints]
        self.joint_ids = ids
        self.qpos_adr = [int(model.jnt_qposadr[j]) for j in ids]
        self.dof_adr = [int(model.jnt_dofadr[j]) for j in ids]
        self.floor = model.geom("floor").id
        self.arm_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] > 0 and model.geom_contype[g] | model.geom_conaffinity[g]]

    def qpos(self, pose: np.ndarray) -> np.ndarray:
        q = self.model.qpos0.copy()
        q[self.qpos_adr] = pose
        return q

    def gap(self, pose: np.ndarray) -> float:
        return desk_gap(self.model, self.data, self.qpos(pose), self.floor, self.arm_geoms)

    def deepest_desk_body(self, pose: np.ndarray) -> tuple[int, float]:
        self.data.qpos[:] = self.qpos(pose)
        mujoco.mj_kinematics(self.model, self.data)
        fromto = np.zeros(6)
        gaps = [(mujoco.mj_geomDistance(self.model, self.data, self.floor, geom, 0.05, fromto), int(self.model.geom_bodyid[geom])) for geom in self.arm_geoms]
        gap, body = min(gaps)
        return body, float(gap)

    def touching(self, pose: np.ndarray) -> dict[tuple[int, int], float]:
        self.data.qpos[:] = self.qpos(pose)
        mujoco.mj_fwdPosition(self.model, self.data)
        pairs: dict[tuple[int, int], float] = {}
        for contact in self.data.contact[: self.data.ncon]:
            first, second = int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2])
            if first == 0 or second == 0:
                continue
            key = (min(first, second), max(first, second))
            pairs[key] = min(pairs.get(key, 0.0), float(contact.dist))
        return pairs

    def holding_torque(self, pose: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = self.qpos(pose)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.data.qfrc_bias[self.dof_adr].copy()

    def joints_moving(self, body: int) -> list[int]:
        moving = []
        while body > 0:
            for at in range(int(self.model.body_jntadr[body]), int(self.model.body_jntadr[body]) + int(self.model.body_jntnum[body])):
                if at in self.joint_ids:
                    moving.append(self.joint_ids.index(at))
            body = int(self.model.body_parentid[body])
        return moving

    def joints_between(self, first: int, second: int) -> list[int]:
        a, b = set(self.joints_moving(first)), set(self.joints_moving(second))
        return sorted(a ^ b)

    def vertical(self, pose: np.ndarray) -> list[bool]:
        self.data.qpos[:] = self.qpos(pose)
        mujoco.mj_kinematics(self.model, self.data)
        return [abs(float(self.data.xaxis[j][2])) >= 0.9 for j in self.joint_ids]

    def first_blocked(self, start: np.ndarray, path: Sequence[np.ndarray]) -> int | None:
        if not path:
            return None
        start_gap = self.gap(start)
        allowed = set(self.touching(start))
        desk_ok = start_gap >= DESK_CLEARANCE_M and clear_path(self.model, self.data, [self.qpos(p) for p in path])
        floor = min(DESK_CLEARANCE_M, start_gap) - DESK_SLACK_M
        held = self.carry.floor(start) if self.carry is not None else None
        for index, pose in enumerate(path):
            if not desk_ok and self.gap(pose) < floor:
                return index
            if set(self.touching(pose)) - allowed:
                return index
            if held is not None and self.carry.breaks(pose, held):
                return index
        return None

    def carry_blocked(self, start: np.ndarray, pose: np.ndarray) -> bool:
        return self.carry is not None and self.carry.breaks(pose, self.carry.floor(start))

    def route_blocked(self, start: np.ndarray, waypoints: Sequence[np.ndarray], step: float = CHECK_STEP_RAD) -> bool:
        return self.first_blocked(start, approach(start, *waypoints, step=step)) is not None


class Mover:
    def __init__(
        self,
        arm,
        thresholds: Thresholds,
        names: Sequence[str],
        profile: FamilyProfile,
        body: ArmModel | None,
        start: Reading,
        wait: Callable[[float], None],
        allowance: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.arm = arm
        self.allowance = allowance
        self.thresholds = thresholds
        self.profile = profile
        self.body = body
        self.wait = wait
        self.clock = 0.0
        self.names = list(names)
        self.follow = self.fresh_follow()
        self.offset = np.maximum(0.0, np.abs(start.load) - self.expected(start.pose))
        self.goal = np.array(start.pose, float)
        self.follow.sent(self.clock, self.goal)
        self.reading = start
        self.trace: list[tuple[float, Reading]] | None = None

    def fresh_follow(self) -> guard.Follow:
        th = self.thresholds
        stall_deg = math.degrees(th.lag)
        context = guard.Context(off_deg=OFF_SPANS * stall_deg, off_s=th.stall_s, stall_deg=stall_deg, stall_s=th.stall_s)
        return guard.Follow(context, push_share=th.contact_load / self.profile.full_load_pct, full_load=self.profile.full_load_pct)

    def said(self, lapse: guard.Lapse) -> str:
        name = words(self.names[lapse.joint])
        if lapse.kind == "push":
            return f"The {name} pushed against something at {lapse.load_share * self.profile.full_load_pct:.0f}% more load than gravity explains"
        return f"The {name} stopped {lapse.degrees:.0f}° short of where it was sent"

    def expected(self, pose: np.ndarray) -> np.ndarray:
        if self.body is None:
            return np.zeros(len(pose))
        return np.abs(self.body.holding_torque(pose)) / self.profile.rated_nm * self.profile.full_load_pct

    def hold(self, pose: np.ndarray) -> None:
        self.arm.hold_pose(np.asarray(pose, float))
        self.goal = np.array(pose, float)
        self.follow = self.fresh_follow()
        self.follow.sent(self.clock, self.goal)

    def tick(self) -> str | None:
        self.wait(self.thresholds.tick_s)
        self.clock += self.thresholds.tick_s
        self.reading = read(self.arm)
        if self.trace is not None:
            self.trace.append((self.clock, self.reading))
        excess = np.maximum(0.0, np.abs(self.reading.load) - self.expected(self.reading.pose) - self.offset)
        extra = self.allowance(self.reading.pose) if self.allowance is not None else None
        lapse = self.follow.check(self.clock, self.reading.pose, excess, extra)
        return None if lapse is None else self.said(lapse)

    def go(self, path: Sequence[np.ndarray], guard: Callable[[np.ndarray, np.ndarray], np.ndarray | str] | None = None) -> str | None:
        for pose in path:
            target = np.array(pose, float)
            if guard is not None:
                allowed = guard(self.goal, target)
                if isinstance(allowed, str):
                    return allowed
                target = allowed
            self.arm.move(target, self.thresholds.tick_s)
            self.follow.sent(self.clock, target, self.thresholds.tick_s, start=self.goal)
            self.goal = target
            stop = self.tick()
            if stop is not None:
                return stop
        for _ in range(SETTLE_SPANS * max(1, round(self.thresholds.stall_s / self.thresholds.tick_s))):
            if np.max(np.abs(self.goal - self.reading.pose)) <= self.thresholds.lag:
                return None
            stop = self.tick()
            if stop is not None:
                return stop
        return None

    def sample(self, reads: int) -> Reading:
        samples = []
        for _ in range(reads):
            self.tick()
            samples.append(self.reading)
        return Reading(*(np.mean([getattr(s, part) for s in samples], axis=0) for part in ("ticks", "pose", "load")))
