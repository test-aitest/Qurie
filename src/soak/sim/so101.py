from dataclasses import dataclass, replace

import mujoco
import mujoco_menagerie
import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
KP_SLOT = 4
KD_SLOT = 6
RTH_SLOT = 2
CTH_SLOT = 3
ROOM_SLOT = 4
ALPHA_SLOT = 2
TREF_SLOT = 3
SUPPLY_SLOT = 7
TORQUE_LIMIT_NM = 2.94
STALL_CURRENT_A = 2.7


@dataclass(frozen=True)
class ServoThermal:
    rth_k_per_w: float = 12.0
    cth_j_per_k: float = 60.0
    resistance_ohm: float = 4.4
    kt_nm_per_a: float = 1.09
    ke_v_s_per_rad: float = 1.09
    kp_nm_per_rad: float = 998.22
    kd_nm_s_per_rad: float = 2.731
    supply_v: float = 12.0
    alpha_per_k: float = 0.00393
    tref_c: float = 25.0
    torque_loss_per_c: float = 0.0

    @property
    def tau_s(self) -> float:
        return self.rth_k_per_w * self.cth_j_per_k


DEFAULT_SERVOS = tuple(ServoThermal() for _ in JOINTS)


def derating(temps_c: np.ndarray, loss_per_c, alpha_per_k, tref_c) -> tuple[np.ndarray, np.ndarray]:
    above = np.asarray(temps_c, float) - tref_c
    drive = np.maximum(0.0, 1.0 - np.asarray(loss_per_c, float) * above)
    return drive, drive / (1.0 + alpha_per_k * above)


def derate(model: mujoco.MjModel, nominal: mujoco.MjModel, temps_c, loss_per_c) -> None:
    actuators = [model.actuator(name).id for name in JOINTS]
    params = nominal.actuator_gainprm[actuators]
    drive, force = derating(temps_c, loss_per_c, params[:, ALPHA_SLOT], params[:, TREF_SLOT])
    model.actuator_gainprm[actuators, SUPPLY_SLOT] = params[:, SUPPLY_SLOT] * drive
    model.actuator_forcerange[actuators] = nominal.actuator_forcerange[actuators] * force[:, None]


def scaled(servos: tuple[ServoThermal, ...], rth: list[float], cth: list[float]) -> tuple[ServoThermal, ...]:
    return tuple(replace(s, rth_k_per_w=r, cth_j_per_k=c) for s, r, c in zip(servos, rth, cth))


FOLDED = (0.0, -1.57, 1.57, 0.75, 0.0, 0.0)
GRIP_SITE = "grip"
GRIP_POINT = (0.00944, -0.00011, -0.08774)
GRIP_QUAT = (0.99892, 0.0, -0.04652, 0.0)


def base_spec(scene: bool = True) -> mujoco.MjSpec:
    robot = mujoco_menagerie.get("robotstudio_so101")
    spec = robot.spec("scene" if scene else robot.default_model)
    spec.body("gripper").add_site(name=GRIP_SITE, pos=list(GRIP_POINT), quat=list(GRIP_QUAT))
    return spec


def add_thermal_motors(spec: mujoco.MjSpec, servos: tuple[ServoThermal, ...], room_c: float) -> None:
    for name, servo in zip(JOINTS, servos):
        actuator = spec.actuator(name)
        actuator.set_to_dcmotor(
            motorconst=[servo.kt_nm_per_a, servo.ke_v_s_per_rad],
            resistance=servo.resistance_ohm,
            controller=[servo.kp_nm_per_rad, 0.0, servo.kd_nm_s_per_rad, 0.0, 0.0, servo.supply_v],
            thermal=[servo.rth_k_per_w, servo.cth_j_per_k, 0.0, servo.alpha_per_k, servo.tref_c, room_c],
            ctrlspec=int(mujoco.mjtCtrlInput.mjINPUT_POS),
        )
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = [-TORQUE_LIMIT_NM, TORQUE_LIMIT_NM]


def add_held_load(spec: mujoco.MjSpec, mass_kg: float) -> None:
    load = spec.body("gripper").add_body(name="held_load", pos=list(GRIP_POINT), quat=list(GRIP_QUAT))
    load.add_geom(name="held_load", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.016, 0.016, 0.016], mass=max(mass_kg, 1e-6), contype=0, conaffinity=0, group=2, rgba=[0.55, 0.53, 0.5, 1.0])


def build(servos: tuple[ServoThermal, ...] = DEFAULT_SERVOS, room_c: float = 25.0, held_load_kg: float = 0.0, scene: bool = True) -> mujoco.MjModel:
    spec = base_spec(scene)
    add_thermal_motors(spec, servos, room_c)
    add_held_load(spec, held_load_kg)
    return spec.compile()


def joint_ranges() -> list[tuple[float, float]]:
    model = base_spec(scene=False).compile()
    return [tuple(float(v) for v in model.jnt_range[model.joint(name).id]) for name in JOINTS]


class Handles:
    def __init__(self, model: mujoco.MjModel):
        self.actuators = [model.actuator(name).id for name in JOINTS]
        self.qpos = [int(model.jnt_qposadr[model.joint(name).id]) for name in JOINTS]
        self.qvel = [int(model.jnt_dofadr[model.joint(name).id]) for name in JOINTS]
        self.temp = [int(model.actuator_actadr[a]) for a in self.actuators]
        self.room_c = [float(model.actuator_dynprm[a, ROOM_SLOT]) for a in self.actuators]
        self.load_body = model.body("held_load").id
        self.nominal_gains = [model.actuator_gainprm[a, [KP_SLOT, KD_SLOT]].copy() for a in self.actuators]

    def winding_c(self, data: mujoco.MjData) -> list[float]:
        return [room + float(data.act[adr]) for room, adr in zip(self.room_c, self.temp)]
