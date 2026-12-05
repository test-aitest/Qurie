import functools
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from qurie.sim import ik, reach, so101

CUBE_HALF = 0.016
CUBE_HOME = np.array([0.24, 0.0, CUBE_HALF])
LIFT_M = 0.10
PRE_M = 0.05
GRIP_OPEN = 0.9
GRIP_CLOSED = 0.286
UPRIGHT = np.array([0.0, -0.25, -1.21, 0.0, 0.0, GRIP_CLOSED])
PITCH_RANGE = (0.1, 0.9)
SPEED_RANGE = (0.8, 2.2)
REACH_X = (0.16, 0.36)
REACH_Z = (0.0, 0.08)
LIFT_RANGE = (0.02, 0.14)
DWELL_S = 0.5
GRIP_S = 0.6
GRASP_TOLERANCE_M = 0.015
PLACE_TOLERANCE_M = 0.02
ACTION_NAMES = ("reach_x", "reach_z", "lift", "speed", "rest", "wrist")
FIXED_ACTIONS = ("reach_x", "reach_z", "lift", "wrist")
FIXED_SLOTS = [ACTION_NAMES.index(name) for name in FIXED_ACTIONS]
CARRY_X = (0.22, 0.26)
CARRY_Z = (0.16, 0.20)
CARRY_SPAN = (0.06, 0.12)
CARRY_PITCH = (1.0, 1.3)
FASTEST_CYCLE_S = 5.0
MOTION_WORDS = {"reach_cm": "reach", "height_cm": "grab height", "lift_cm": "lift", "wrist_deg": "wrist angle"}
MOTION_UNITS = {"reach_cm": " cm", "height_cm": " cm", "lift_cm": " cm", "wrist_deg": "°"}
MOTION_SLACK = 1e-6
SWING_WORDS = {"shoulder_deg": "shoulder swing", "elbow_deg": "elbow bend", "wrist_deg": "wrist turn", "every_s": "time per lift"}
SWING_UNITS = {"shoulder_deg": "°", "elbow_deg": "°", "wrist_deg": "°", "every_s": " s"}
SWING_RANGES = {"shoulder_deg": (10.0, 70.0), "elbow_deg": (0.0, 60.0), "wrist_deg": (-90.0, 90.0), "every_s": (1.0, 600.0)}
SWING_JOINTS = {"shoulder_deg": 1, "elbow_deg": 2, "wrist_deg": 3}
CYCLE_MARGIN_S = 0.2
LEAD_RAD = 1e-3


class MotionRefused(ValueError):
    pass


def _numbers(motion, ranges: dict[str, tuple[float, float]], words: dict[str, str], units: dict[str, str]) -> None:
    for key, (low, high) in ranges.items():
        value = getattr(motion, key)
        if isinstance(value, bool) or not isinstance(value, int | float) or not np.isfinite(value):
            raise MotionRefused(f"The {words[key]} is not a number")
        if not low - MOTION_SLACK <= value <= high + MOTION_SLACK:
            raise MotionRefused(f"The {words[key]} is {value:g}{units[key]}, outside {low:.1f}{units[key]} to {high:.1f}{units[key]}")


def motion_bounds(carry: bool) -> dict[str, tuple[float, float]]:
    reach_x, reach_z, lift, pitch = (CARRY_X, CARRY_Z, CARRY_SPAN, CARRY_PITCH) if carry else (REACH_X, REACH_Z, LIFT_RANGE, PITCH_RANGE)
    return {
        "reach_cm": (reach_x[0] * 100, reach_x[1] * 100),
        "height_cm": (reach_z[0] * 100, reach_z[1] * 100),
        "lift_cm": (lift[0] * 100, lift[1] * 100),
        "wrist_deg": (float(np.degrees(pitch[0])), float(np.degrees(pitch[1]))),
    }


@functools.cache
def bare() -> mujoco.MjModel:
    return so101.build(held_load_kg=0.0, scene=False)


@functools.cache
def planar() -> reach.PlanarArm:
    return reach.PlanarArm.from_model(bare())


def tip_at(pose: np.ndarray) -> np.ndarray:
    model = bare()
    data = mujoco.MjData(model)
    data.qpos[[int(model.jnt_qposadr[model.joint(name).id]) for name in so101.JOINTS]] = pose
    mujoco.mj_kinematics(model, data)
    return data.site_xpos[model.site(ik.SITE).id].copy()


@dataclass(frozen=True)
class Motion:
    reach_cm: float
    height_cm: float
    lift_cm: float
    wrist_deg: float
    kind: str = "lift"

    def units(self, carry: bool) -> np.ndarray:
        return np.array([(getattr(self, key) - low) / (high - low) for key, (low, high) in motion_bounds(carry).items()])

    def view(self) -> dict:
        return {"kind": self.kind, **{key: round(float(getattr(self, key)), 1) for key in MOTION_WORDS}}

    def ends(self, carry: bool) -> tuple[np.ndarray, np.ndarray]:
        start = np.array([self.reach_cm, 0.0, self.height_cm]) / 100.0
        return start, start + (np.array([self.lift_cm / 100.0, 0.0, 0.0]) if carry else np.array([0.0, 0.0, self.lift_cm / 100.0]))

    def poses(self, carry: bool) -> tuple[np.ndarray, np.ndarray]:
        pitch = float(np.radians(self.wrist_deg))
        return tuple(pose_at(planar(), point, pitch, GRIP_CLOSED) for point in self.ends(carry))

    def check(self, spec: "Spec") -> "Motion":
        _numbers(self, motion_bounds(spec.carry), MOTION_WORDS, MOTION_UNITS)
        if self.lift_cm < spec.lift_m * 100 - MOTION_SLACK:
            raise MotionRefused(f"The lift is {self.lift_cm:g} cm, less than the {spec.lift_m * 100:g} cm the task asks for")
        start, end = self.ends(spec.carry)
        points = [start, end] if spec.carry else [start + np.array([0.0, 0.0, PRE_M]), start, end]
        pitch = float(np.radians(self.wrist_deg))
        for point in points:
            if not bool(planar().solve(point[0], point[2], pitch)[1]):
                raise MotionRefused(f"The arm cannot reach {point[0] * 100:.1f} cm forward at {point[2] * 100:.1f} cm high with the wrist at {self.wrist_deg:g}°")
        return self


@dataclass(frozen=True)
class Swing:
    shoulder_deg: float
    elbow_deg: float
    wrist_deg: float
    every_s: float
    kind: str = "swing"

    def units(self, carry: bool) -> np.ndarray:
        return np.full(len(FIXED_SLOTS), 0.5)

    def view(self) -> dict:
        return {"kind": self.kind, **{key: round(float(getattr(self, key)), 1) for key in SWING_WORDS}}

    def poses(self, carry: bool = True) -> tuple[np.ndarray, np.ndarray]:
        start = np.array(UPRIGHT, float)
        end = start.copy()
        for key, joint in SWING_JOINTS.items():
            end[joint] += np.radians(getattr(self, key))
        return start, end

    def fastest_s(self) -> float:
        start, end = self.poses()
        return float(np.max(np.abs(end - start)[:5])) * np.pi / SPEED_RANGE[1] + CYCLE_MARGIN_S

    def rise_m(self) -> float:
        start, end = self.poses()
        return float(tip_at(start)[2] - tip_at(end)[2])

    def check(self, spec: "Spec") -> "Swing":
        _numbers(self, SWING_RANGES, SWING_WORDS, SWING_UNITS)
        _, end = self.poses()
        for index, (low, high) in enumerate(so101.joint_ranges()):
            if not low <= end[index] <= high:
                raise MotionRefused(f"The swing takes the {so101.JOINTS[index].replace('_', ' ')} past its limit")
        fastest = self.fastest_s()
        if self.every_s < fastest - MOTION_SLACK:
            raise MotionRefused(f"This swing needs at least {fastest:.1f} s per lift")
        rise = self.rise_m()
        if rise < spec.lift_m - MOTION_SLACK:
            raise MotionRefused(f"The swing lifts the weight {rise * 100:.0f} cm, less than the {spec.lift_m * 100:g} cm the task asks for")
        return self


MOTIONS = {"lift": Motion, "swing": Swing}


def motion_from(values: dict) -> Motion | Swing:
    kind = values.get("kind", "lift")
    if kind not in MOTIONS:
        raise MotionRefused(f"There is no {kind!r} motion")
    words = MOTION_WORDS if kind == "lift" else SWING_WORDS
    missing = [words[key] for key in words if key not in values]
    if missing:
        raise MotionRefused("The motion has no " + ", ".join(missing))
    return MOTIONS[kind](**{key: values[key] for key in words})


@dataclass(frozen=True)
class Spec:
    cube_kg: float = 0.2
    lift_m: float = LIFT_M
    cycle_s: float = 10.0
    minutes: float = 60.0
    stop_at_c: float = 60.0
    carry: bool = False
    motion: Motion | Swing | None = None

    def __post_init__(self) -> None:
        if isinstance(self.motion, dict):
            object.__setattr__(self, "motion", motion_from(self.motion))
        if isinstance(self.motion, Swing) and not self.carry:
            object.__setattr__(self, "carry", True)

    @property
    def cycles(self) -> int:
        return round(self.minutes * 60.0 / self.cycle_s)


def fixed(spec: Spec, motion: Motion | Swing) -> Spec:
    if isinstance(motion, Swing):
        return replace(spec, motion=motion, carry=True, cycle_s=float(motion.every_s))
    return replace(spec, motion=motion)


@dataclass(frozen=True)
class World:
    room_c: float = 25.0
    rth_scale: tuple[float, ...] = (1.0,) * 6
    cth_scale: tuple[float, ...] = (1.0,) * 6
    cube_kg: float = 0.2
    supply_v: float = 12.0
    delay_s: float = 0.0
    sag_rad_per_nm: tuple[float, ...] = (0.0,) * 6
    warm_c: tuple[float, ...] = (0.0,) * 6
    ambient_c: float = 0.0
    torque_loss_per_c: float = 0.0


def _lerp(bounds: tuple[float, float], unit: float) -> float:
    return bounds[0] + (bounds[1] - bounds[0]) * unit


def units_of(actions: np.ndarray, motion: Motion | None = None, carry: bool = False) -> np.ndarray:
    unit = (np.clip(np.asarray(actions, float), -1.0, 1.0) + 1.0) / 2.0
    if motion is not None:
        unit[..., FIXED_SLOTS] = motion.units(carry)
    return unit


@dataclass(frozen=True)
class Choice:
    reach_x: float
    reach_z: float
    lift: float
    speed: float
    rest: float
    wrist: float
    carry: bool = False

    @classmethod
    def from_action(cls, action: np.ndarray, carry: bool = False, motion: Motion | None = None) -> "Choice":
        return cls(*(float(v) for v in units_of(action, motion, carry)), carry=carry)

    @property
    def grasp_point(self) -> np.ndarray:
        if self.carry:
            return np.array([_lerp(CARRY_X, self.reach_x), 0.0, _lerp(CARRY_Z, self.reach_z)])
        return np.array([_lerp(REACH_X, self.reach_x), 0.0, _lerp(REACH_Z, self.reach_z)])

    @property
    def lift_m(self) -> float:
        return _lerp(CARRY_SPAN if self.carry else LIFT_RANGE, self.lift)

    @property
    def speed_rad_s(self) -> float:
        return _lerp(SPEED_RANGE, self.speed)

    @property
    def pitch(self) -> float:
        return _lerp(CARRY_PITCH if self.carry else PITCH_RANGE, self.wrist)

    def describe(self) -> dict:
        point = self.grasp_point
        return {
            "reach_mm": [round(float(point[0]) * 1000, 1), round(float(point[2]) * 1000, 1)],
            "lift_cm": round(self.lift_m * 100, 1),
            "speed_rad_s": round(self.speed_rad_s, 2),
            "rest": round(self.rest, 2),
            "wrist_deg": round(float(np.degrees(self.pitch)), 1),
        }


@dataclass
class Layout:
    model: mujoco.MjModel
    qpos: list[int]
    qvel: list[int]
    act: list[int]
    cube_qpos: int
    cube_qvel: int
    weld: int
    nstate: int
    site_sensor: int
    cube_sensor: int
    arm: reach.PlanarArm


def load_body(carry: bool) -> str:
    return "held_load" if carry else "cube"


def build_spec(servos: tuple[so101.ServoThermal, ...], world: World, carry: bool = False) -> mujoco.MjSpec:
    spec = so101.base_spec(scene=True)
    if carry:
        so101.add_held_load(spec, world.cube_kg)
    so101.add_thermal_motors(spec, servos, world.room_c)
    for servo, name in zip(servos, so101.JOINTS):
        spec.actuator(name).gainprm[7] = world.supply_v
    floor = spec.geom("floor")
    floor.conaffinity = 3
    cube = spec.worldbody.add_body(name="cube", pos=list(CUBE_HOME))
    cube.add_freejoint(name="cube")
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=world.cube_kg, contype=2, conaffinity=0, friction=[1.0, 0.01, 0.001], rgba=[0.36, 0.36, 0.38, 1.0])
    spec.add_sensor(name="tip", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=ik.SITE)
    spec.add_sensor(name="cube", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_BODY, objname=load_body(carry))
    return spec


def build(servos: tuple[so101.ServoThermal, ...] = so101.DEFAULT_SERVOS, world: World = World(), carry: bool = False) -> Layout:
    spec = build_spec(servos, world, carry)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="grip", objtype=mujoco.mjtObj.mjOBJ_BODY, name1="gripper", name2="cube", active=False, data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.0, 1.0])
    model = spec.compile()
    arm = reach.PlanarArm.from_model(model)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    gripper = model.body("gripper").id
    tip_local = data.xmat[gripper].reshape(3, 3).T @ (data.site_xpos[model.site(ik.SITE).id] - data.xpos[gripper])
    weld = model.equality("grip").id
    model.eq_data[weld, 3:6] = tip_local
    model.eq_data[weld, 6:10] = so101.GRIP_QUAT
    nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return Layout(
        model=model,
        qpos=[int(model.jnt_qposadr[model.joint(n).id]) for n in so101.JOINTS],
        qvel=[int(model.jnt_dofadr[model.joint(n).id]) for n in so101.JOINTS],
        act=[int(model.actuator_actadr[model.actuator(n).id]) for n in so101.JOINTS],
        cube_qpos=int(model.jnt_qposadr[model.joint("cube").id]),
        cube_qvel=int(model.jnt_dofadr[model.joint("cube").id]),
        weld=weld,
        nstate=nstate,
        site_sensor=int(model.sensor_adr[model.sensor("tip").id]),
        cube_sensor=int(model.sensor_adr[model.sensor("cube").id]),
        arm=arm,
    )


def pose_at(arm: reach.PlanarArm, point: np.ndarray, pitch: float, grip: float) -> np.ndarray:
    joints, _ = arm.solve(point[0], point[2], pitch)
    joints = np.clip(joints, arm.lower, arm.upper)
    return np.array([0.0, joints[0], joints[1], joints[2], 0.0, grip])


def _min_jerk(start: np.ndarray, end: np.ndarray, steps: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, max(steps, 1))[:, None]
    blend = 10 * s**3 - 15 * s**4 + 6 * s**5
    return start + (end - start) * blend


def plan_cycle(layout: Layout, choice: Choice, spec: Spec, start: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    if isinstance(spec.motion, Swing):
        return swing_cycle(layout, choice, spec, start)
    dt = layout.model.opt.timestep
    if spec.carry:
        unit = np.array([[choice.reach_x, choice.reach_z, choice.lift, choice.speed, choice.rest, choice.wrist]])
        begin, end, seconds, rest = (part[0] for part in _carry_legs(layout.arm, unit, np.asarray(start, float)[None, :]))
        legs = [(begin[leg], end[leg], seconds[leg], 0) for leg in range(len(HELD))]
    else:
        pitch = choice.pitch
        speed = choice.speed_rad_s
        grasp_point = choice.grasp_point
        pre = pose_at(layout.arm, grasp_point + np.array([0.0, 0.0, PRE_M]), pitch, GRIP_OPEN)
        grasp_open = pose_at(layout.arm, grasp_point, pitch, GRIP_OPEN)
        grasp = grasp_open.copy()
        grasp[5] = GRIP_CLOSED
        lift = pose_at(layout.arm, grasp_point + np.array([0.0, 0.0, choice.lift_m]), pitch, GRIP_CLOSED)
        rest = (1.0 - choice.rest) * pre + choice.rest * UPRIGHT
        rest[5] = GRIP_CLOSED

        def move_s(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.max(np.abs(b[:5] - a[:5]))) / speed + 0.15

        legs = [
            (start, pre, move_s(start, pre), 0),
            (pre, grasp_open, DWELL_S, 0),
            (grasp_open, grasp, GRIP_S, 0),
            (grasp, lift, move_s(grasp, lift), 1),
            (lift, lift, DWELL_S, 1),
            (lift, grasp, move_s(lift, grasp), 1),
            (grasp, grasp_open, GRIP_S, 0),
            (grasp_open, pre, DWELL_S, 0),
            (pre, rest, move_s(pre, rest), 0),
        ]
    busy = sum(leg[2] for leg in legs)
    squeeze = min(1.0, (spec.cycle_s - 0.2) / busy)
    total = round(spec.cycle_s / dt)
    ctrl = np.empty((total, 6))
    weld = np.zeros(total)
    marks = {}
    at = 0
    for index, (a, b, seconds, held) in enumerate(legs):
        steps = min(max(1, round(seconds * squeeze / dt)), total - at)
        if steps <= 0:
            break
        ctrl[at : at + steps] = _min_jerk(a, b, steps)
        weld[at : at + steps] = held
        if index == 3:
            marks["grasp"] = at
        if index == 4:
            marks["top"] = at + steps - 1
        at += steps
    ctrl[at:] = rest
    marks["end"] = total - 1
    marks["busy_s"] = busy * squeeze
    return ctrl, weld, marks


HELD = np.array([False, False, False, True, True, True, False, False, False])
CARRIED = np.zeros(len(HELD), bool)
STILL = np.zeros(len(HELD), bool)
SWUNG = np.array([False, False, False, True, True, False, False, False, False])
GRASP_LEG = 3
TOP_LEG = 4


def held(spec: Spec) -> np.ndarray:
    return CARRIED if spec.carry else HELD


def waved(spec: Spec) -> np.ndarray:
    return SWUNG if isinstance(spec.motion, Swing) else STILL


def top_axis(spec: Spec) -> int:
    if isinstance(spec.motion, Swing):
        return 2
    return 0 if spec.carry else 2


def swing_floor(swing: Swing, lift_m: float) -> float:
    return float(tip_at(swing.poses()[0])[2]) - lift_m - (PLACE_TOLERANCE_M - 0.005)


def baseline(spec: Spec, actions: np.ndarray) -> np.ndarray:
    count = len(actions)
    if isinstance(spec.motion, Swing):
        return np.full(count, swing_floor(spec.motion, spec.lift_m))
    if not spec.carry:
        return np.full(count, CUBE_HALF)
    unit = units_of(actions, spec.motion, spec.carry)
    return CARRY_X[0] + (CARRY_X[1] - CARRY_X[0]) * unit[:, 0]


@dataclass
class Legs:
    begin: np.ndarray
    end: np.ndarray
    first: np.ndarray
    count: np.ndarray
    rest: np.ndarray
    start: np.ndarray
    held: np.ndarray = field(default_factory=lambda: HELD)
    wave: np.ndarray = field(default_factory=lambda: STILL)

    @property
    def grasp_at(self) -> np.ndarray:
        return self.first[:, GRASP_LEG]

    @property
    def top_at(self) -> np.ndarray:
        return self.first[:, TOP_LEG] + self.count[:, TOP_LEG] - 1


def _poses_at(arm: reach.PlanarArm, x: np.ndarray, z: np.ndarray, pitch: np.ndarray, grip: float) -> np.ndarray:
    joints, _ = arm.solve(x, z, pitch)
    joints = np.clip(joints, arm.lower, arm.upper)
    poses = np.zeros((len(x), 6))
    poses[:, 1:4] = joints
    poses[:, 5] = grip
    return poses


def _carry_legs(arm: reach.PlanarArm, unit: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = CARRY_X[0] + (CARRY_X[1] - CARRY_X[0]) * unit[:, 0]
    z = CARRY_Z[0] + (CARRY_Z[1] - CARRY_Z[0]) * unit[:, 1]
    span = CARRY_SPAN[0] + (CARRY_SPAN[1] - CARRY_SPAN[0]) * unit[:, 2]
    speed = SPEED_RANGE[0] + (SPEED_RANGE[1] - SPEED_RANGE[0]) * unit[:, 3]
    rest_share = unit[:, 4][:, None]
    pitch = CARRY_PITCH[0] + (CARRY_PITCH[1] - CARRY_PITCH[0]) * unit[:, 5]
    back = _poses_at(arm, x, z, pitch, GRIP_CLOSED)
    front = _poses_at(arm, x + span, z, pitch, GRIP_CLOSED)
    rest = (1.0 - rest_share) * back + rest_share * UPRIGHT
    rest[:, 5] = GRIP_CLOSED

    def move_s(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.max(np.abs(b[:, :5] - a[:, :5]), axis=1) / speed + 0.15

    dwell = np.full(len(unit), DWELL_S)
    none = np.zeros(len(unit))
    begin = np.stack([starts, back, back, back, front, front, back, back, back], axis=1)
    end = np.stack([back, back, back, front, front, back, back, back, rest], axis=1)
    seconds = np.stack([move_s(starts, back), dwell, none, move_s(back, front), dwell, move_s(front, back), none, none, move_s(back, rest)], axis=1)
    return begin, end, seconds, rest


def swing_legs(layout: Layout, unit: np.ndarray, spec: Spec, starts: np.ndarray) -> Legs:
    count = len(unit)
    home, far = (np.tile(pose, (count, 1)) for pose in spec.motion.poses())
    speed = SPEED_RANGE[0] + (SPEED_RANGE[1] - SPEED_RANGE[0]) * unit[:, 3]
    lead = np.max(np.abs(home - starts)[:, :5], axis=1)
    lead_s = np.where(lead > LEAD_RAD, lead / speed + 0.15, 0.0)
    room = np.maximum(0.0, spec.cycle_s - CYCLE_MARGIN_S - lead_s)
    move = np.minimum(np.max(np.abs(far - home)[:, :5], axis=1) * np.pi / speed, room)
    half = (move + (1.0 - unit[:, 4]) * (room - move)) / 2.0
    none = np.zeros(count)
    begin = np.stack([starts, home, home, home, far, home, home, home, home], axis=1)
    end = np.stack([home, home, home, far, home, home, home, home, home], axis=1)
    seconds = np.stack([lead_s, none, none, half, half, none, none, none, none], axis=1)
    legs = _timed(layout, spec, begin, end, seconds, home, starts, CARRIED)
    legs.wave = SWUNG
    return legs


def swing_cycle(layout: Layout, choice: Choice, spec: Spec, start: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    unit = np.array([[choice.reach_x, choice.reach_z, choice.lift, choice.speed, choice.rest, choice.wrist]])
    legs = swing_legs(layout, unit, spec, np.asarray(start, float)[None, :])
    total = round(spec.cycle_s / layout.model.opt.timestep)
    ctrl, weld = legs_control(legs, total)
    busy = int(legs.first[0, -1] + legs.count[0, -1])
    return ctrl[0], weld[0], {"grasp": int(legs.grasp_at[0]), "top": int(legs.top_at[0]), "end": total - 1, "busy_s": busy * layout.model.opt.timestep}


def plan_legs(layout: Layout, actions: np.ndarray, spec: Spec, starts: np.ndarray) -> Legs:
    unit = units_of(actions, spec.motion, spec.carry)
    if isinstance(spec.motion, Swing):
        return swing_legs(layout, unit, spec, np.asarray(starts, float))
    if spec.carry:
        begin, end, seconds, rest = _carry_legs(layout.arm, unit, np.asarray(starts, float))
        return _timed(layout, spec, begin, end, seconds, rest, np.asarray(starts, float), CARRIED)
    x = REACH_X[0] + (REACH_X[1] - REACH_X[0]) * unit[:, 0]
    z = REACH_Z[0] + (REACH_Z[1] - REACH_Z[0]) * unit[:, 1]
    lift_m = LIFT_RANGE[0] + (LIFT_RANGE[1] - LIFT_RANGE[0]) * unit[:, 2]
    speed = SPEED_RANGE[0] + (SPEED_RANGE[1] - SPEED_RANGE[0]) * unit[:, 3]
    rest_share = unit[:, 4][:, None]
    pitch = PITCH_RANGE[0] + (PITCH_RANGE[1] - PITCH_RANGE[0]) * unit[:, 5]
    starts = np.asarray(starts, float)
    pre = _poses_at(layout.arm, x, z + PRE_M, pitch, GRIP_OPEN)
    grasp_open = _poses_at(layout.arm, x, z, pitch, GRIP_OPEN)
    grasp = grasp_open.copy()
    grasp[:, 5] = GRIP_CLOSED
    lift = _poses_at(layout.arm, x, z + lift_m, pitch, GRIP_CLOSED)
    rest = (1.0 - rest_share) * pre + rest_share * UPRIGHT
    rest[:, 5] = GRIP_CLOSED

    def move_s(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.max(np.abs(b[:, :5] - a[:, :5]), axis=1) / speed + 0.15

    count = len(unit)
    dwell = np.full(count, DWELL_S)
    grip = np.full(count, GRIP_S)
    begin = np.stack([starts, pre, grasp_open, grasp, lift, lift, grasp, grasp_open, pre], axis=1)
    end = np.stack([pre, grasp_open, grasp, lift, lift, grasp, grasp_open, pre, rest], axis=1)
    seconds = np.stack([move_s(starts, pre), dwell, grip, move_s(grasp, lift), dwell, move_s(lift, grasp), grip, dwell, move_s(pre, rest)], axis=1)
    return _timed(layout, spec, begin, end, seconds, rest, starts, HELD)


def _timed(layout: Layout, spec: Spec, begin: np.ndarray, end: np.ndarray, seconds: np.ndarray, rest: np.ndarray, starts: np.ndarray, held_legs: np.ndarray) -> Legs:
    count = len(begin)
    squeeze = np.minimum(1.0, (spec.cycle_s - 0.2) / seconds.sum(axis=1))
    total = round(spec.cycle_s / layout.model.opt.timestep)
    wanted = np.maximum(1, np.rint(seconds * squeeze[:, None] / layout.model.opt.timestep).astype(int))
    first = np.zeros_like(wanted)
    steps = np.zeros_like(wanted)
    at = np.zeros(count, int)
    for leg in range(len(HELD)):
        steps[:, leg] = np.maximum(0, np.minimum(wanted[:, leg], total - at))
        first[:, leg] = at
        at = at + steps[:, leg]
    return Legs(begin=begin, end=end, first=first, count=steps, rest=rest, start=starts.copy(), held=held_legs)


def legs_control(legs: Legs, total: int, delays: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    return _control_at(legs, np.arange(total)[None, :], delays)


def legs_at(legs: Legs, step: int, delays: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    ctrl, weld = _control_at(legs, np.array([[step]]), delays)
    return ctrl[:, 0], weld[:, 0]


def _control_at(legs: Legs, steps: np.ndarray, delays: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    count = len(legs.rest)
    delays = np.zeros(count, int) if delays is None else np.asarray(delays, int)
    at = steps - delays[:, None]
    ctrl = np.repeat(legs.rest[:, None, :], at.shape[1], axis=1)
    weld = np.zeros(at.shape)
    for leg in range(len(HELD)):
        first = legs.first[:, leg][:, None]
        steps = legs.count[:, leg][:, None]
        inside = (at >= first) & (at < first + steps)
        share = np.where(steps > 1, (at - first) / np.maximum(steps - 1, 1), 0.0)
        blend = (1.0 - np.cos(np.pi * share)) / 2.0 if legs.wave[leg] else 10 * share**3 - 15 * share**4 + 6 * share**5
        moving = legs.begin[:, leg][:, None, :] + (legs.end[:, leg] - legs.begin[:, leg])[:, None, :] * blend[..., None]
        ctrl = np.where(inside[..., None], moving, ctrl)
        weld = np.where(inside, float(legs.held[leg]), weld)
    early = at < 0
    ctrl = np.where(early[..., None], legs.start[:, None, :], ctrl)
    return ctrl, weld
