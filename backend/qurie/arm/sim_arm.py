import threading
from collections import deque

import mujoco
import numpy as np

from qurie.arm import body
from qurie.arm.arm import Arm
from qurie.arm.bus import StsBus
from qurie.arm.calibration import RAD_PER_TICK, Calibration
from qurie.arm.quirks import PROFILES, SO101_FILE, SO101_REAL, Profile, load_profile, measured
from qurie.arm.sim_servos import SimServos
from qurie.arm.types import MOTOR_IDS
from qurie.heat import fit
from qurie.settings import Settings, env
from qurie.sim import so101

SUPPLY_V = 12.0
SAG_V_PER_A = 0.08
FOLDED = np.array(so101.FOLDED)
REAL_MODE = "sim-real"
__all__ = ["PROFILES", "REAL_MODE", "SO101_FILE", "SO101_REAL", "Profile", "SimArm", "load_profile", "profile_from_env", "servos_from_env"]


def profile_from_env() -> Profile | None:
    if env("ARM") != REAL_MODE:
        return None
    return measured(body.path_for(Settings.from_env()), SO101_REAL)


def servos_from_env() -> tuple[so101.ServoThermal, ...] | None:
    if env("ARM") != REAL_MODE:
        return None
    thermal = Settings.from_env().path("robot", fit.THERMAL_FILE)
    return fit.load_servos(thermal, so101.DEFAULT_SERVOS) if thermal.is_file() else None


def drift(rng: np.random.Generator, spread: float = 0.1) -> tuple[so101.ServoThermal, ...]:
    servos = []
    for base in so101.DEFAULT_SERVOS:
        rth = base.rth_k_per_w * float(rng.uniform(1 - spread, 1 + spread))
        cth = base.cth_j_per_k * float(rng.uniform(1 - spread, 1 + spread))
        servos.append(so101.ServoThermal(rth_k_per_w=rth, cth_j_per_k=cth))
    return tuple(servos)


class SimArm(Arm):
    def __init__(self, seed: int = 0, room_c: float = 25.0, servos: tuple[so101.ServoThermal, ...] | None = None, start_pose: np.ndarray = FOLDED, profile: Profile | None = None):
        self.rng = np.random.default_rng(seed)
        self.profile = profile or profile_from_env()
        self.servos = servos or servos_from_env() or drift(self.rng)
        self.room_c = room_c
        self.lock = threading.RLock()
        self.spec = so101.base_spec(scene=True)
        so101.add_thermal_motors(self.spec, self.servos, room_c)
        so101.add_held_load(self.spec, 0.0)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.handles = so101.Handles(self.model)
        self.nominal_gains = [g.copy() for g in self.handles.nominal_gains]
        self.data.qpos[self.handles.qpos] = start_pose
        self.data.ctrl[:] = start_pose
        mujoco.mj_forward(self.model, self.data)
        self.torque_on = [False] * len(MOTOR_IDS)
        self.goal = np.array(start_pose, float)
        self.rate = np.zeros(len(MOTOR_IDS))
        self.sim_time = 0.0
        self.pending: deque[tuple[float, int, float, float]] = deque()
        self.target = np.array(start_pose, float)
        self.lagged = np.array(start_pose, float)
        self.effort = np.zeros(len(MOTOR_IDS))
        self.amps = np.zeros(len(MOTOR_IDS))
        self.winding = np.full(len(MOTOR_IDS), room_c)
        warm = self.profile is not None and not self.profile.cold_start
        self.idle = np.array(self.profile.idle_rise_c, float) if warm else np.zeros(len(MOTOR_IDS))
        self.calibration_truth = Calibration.centered()
        self.servo_bus = SimServos(MOTOR_IDS, self._state, self._apply_goal, self._apply_torque)
        for index in range(len(MOTOR_IDS)):
            self._apply_torque(index, False)
        super().__init__(StsBus(self.servo_bus), Calibration.centered())

    def _state(self) -> dict:
        with self.lock:
            qpos = self.data.qpos[self.handles.qpos]
            qvel = self.data.qvel[self.handles.qvel]
            force = self.data.actuator_force[self.handles.actuators]
            current = np.abs(force) / np.array([s.kt_nm_per_a for s in self.servos])
            load = -force / so101.TORQUE_LIMIT_NM * 100.0
            temperature = self.handles.winding_c(self.data)
            supply = SUPPLY_V
            if self.profile is not None:
                step = self.profile.current_step_a
                current = np.round(self.amps / step) * step
                load = load * self.effort
                temperature = self._sensed()
                supply = self.profile.supply_v
            return {
                "ticks": self.calibration_truth.to_ticks(qpos),
                "speed_ticks": qvel / RAD_PER_TICK,
                "load_pct": load,
                "voltage_v": supply - SAG_V_PER_A * float(current.sum()),
                "temperature_c": temperature,
                "current_a": current,
            }

    def _sensed(self) -> list[float]:
        profile = self.profile
        low, high = profile.spike_c
        spiked = self.rng.random(len(MOTOR_IDS)) < profile.spike_chance
        jumps = self.rng.integers(low, high + 1, len(MOTOR_IDS))
        read = np.round((self.winding + self.idle) / profile.sensor_step_c) * profile.sensor_step_c
        return (read + np.where(spiked, jumps, 0)).tolist()

    def _apply_goal(self, index: int, ticks: int, speed_ticks: int = 0) -> None:
        with self.lock:
            truth = self.calibration_truth
            goal = (ticks - truth.zero_ticks[index]) * RAD_PER_TICK * truth.sign[index]
            if self.profile is not None:
                self.pending.append((self.sim_time + self.profile.delay_s, index, goal, speed_ticks * RAD_PER_TICK))
                return
            self.goal[index] = goal
            self.rate[index] = speed_ticks * RAD_PER_TICK
            if self.torque_on[index] and not speed_ticks:
                self.data.ctrl[self.handles.actuators[index]] = self.goal[index]

    def _apply_torque(self, index: int, on: bool) -> None:
        with self.lock:
            if on and self.profile is not None:
                self._settle(index)
            if on and self.torque_on[index]:
                here = float(self.data.qpos[self.handles.qpos[index]])
                self.goal[index] = here
                self.data.ctrl[self.handles.actuators[index]] = here
                return
            self.torque_on[index] = on
            actuator = self.handles.actuators[index]
            gains = self.nominal_gains[index] if on else np.zeros(2)
            self.model.actuator_gainprm[actuator, [so101.KP_SLOT, so101.KD_SLOT]] = gains
            if on:
                self.data.ctrl[actuator] = self.goal[index]

    def _settle(self, index: int) -> None:
        here = float(self.data.qpos[self.handles.qpos[index]])
        self.goal[index] = self.target[index] = self.lagged[index] = here
        self.rate[index] = 0.0

    def attach_load(self, mass_kg: float) -> None:
        with self.lock:
            self.spec.geom("held_load").mass = max(mass_kg, 1e-6)
            gains = self.model.actuator_gainprm.copy()
            self.model, self.data = self.spec.recompile(self.model, self.data)
            self.model.actuator_gainprm[:] = gains
            self.handles = so101.Handles(self.model)

    def advance(self, seconds: float) -> None:
        with self.lock:
            dt = self.model.opt.timestep
            steps = round(seconds / dt)
            if self.profile is not None:
                self._advance_real(steps, dt)
                return
            actuators = self.handles.actuators
            ramping = np.array(self.torque_on) & (self.rate > 0)
            for _ in range(steps):
                if ramping.any():
                    setpoint = self.data.ctrl[actuators]
                    step = np.clip(self.goal - setpoint, -self.rate * dt, self.rate * dt)
                    self.data.ctrl[actuators] = np.where(ramping, setpoint + step, setpoint)
                mujoco.mj_step(self.model, self.data)
            self.sim_time += steps * self.model.opt.timestep

    def _advance_real(self, steps: int, dt: float) -> None:
        profile = self.profile
        actuators = self.handles.actuators
        dofs = self.handles.qvel
        on = np.array(self.torque_on)
        follow = 1.0 - np.exp(-dt / profile.lag_s)
        sag = np.array(profile.sag_rad_per_nm)
        per_nm = np.array(profile.current_per_nm)
        kt = np.array([s.kt_nm_per_a for s in self.servos])
        ohm = np.array([s.resistance_ohm for s in self.servos])
        alpha = np.array([s.alpha_per_k for s in self.servos])
        tref = np.array([s.tref_c for s in self.servos])
        rth = np.array([s.rth_k_per_w for s in self.servos])
        cth = np.array([s.cth_j_per_k for s in self.servos])
        for step in range(steps):
            now = self.sim_time + step * dt
            while self.pending and self.pending[0][0] <= now:
                _, index, goal, rate = self.pending.popleft()
                self.goal[index], self.rate[index] = goal, rate
            reach = self.rate * dt
            self.target = np.where(self.rate > 0, self.target + np.clip(self.goal - self.target, -reach, reach), self.goal)
            self.lagged += (self.target - self.lagged) * follow
            droop = np.clip(sag * self.data.qfrc_bias[dofs], -profile.sag_max_rad, profile.sag_max_rad)
            self.data.ctrl[actuators] = np.where(on, self.lagged - droop, self.data.ctrl[actuators])
            mujoco.mj_step(self.model, self.data)
            moving = np.clip(np.abs(self.data.qvel[dofs]) / profile.moving_rad_s, 0.0, 1.0)
            self.effort = profile.hold_share + (1.0 - profile.hold_share) * moving
            torque = self.effort * np.abs(self.data.actuator_force[actuators])
            self.amps = torque * per_nm
            heat = (torque / kt) ** 2 * ohm * (1.0 + alpha * (self.winding - tref)) - (self.winding - self.room_c) / rth
            self.winding = self.winding + dt * heat / cth
        rise = np.array(profile.idle_rise_c)
        self.idle = rise + (self.idle - rise) * np.exp(-steps * dt / profile.idle_tau_s)
        self.sim_time += steps * dt

    def body_poses(self) -> np.ndarray:
        with self.lock:
            return np.concatenate([self.data.xpos, self.data.xquat], axis=1).copy()

    def cool(self, seconds: float) -> None:
        if any(self.torque_on):
            self.advance(seconds)
            return
        with self.lock:
            if self.profile is not None:
                tau = np.array([s.rth_k_per_w * s.cth_j_per_k for s in self.servos])
                self.winding = self.room_c + (self.winding - self.room_c) * np.exp(-seconds / tau)
                rise = np.array(self.profile.idle_rise_c)
                self.idle = rise + (self.idle - rise) * np.exp(-seconds / self.profile.idle_tau_s)
            else:
                actuators = self.handles.actuators
                tau = self.model.actuator_dynprm[actuators, so101.RTH_SLOT] * self.model.actuator_dynprm[actuators, so101.CTH_SLOT]
                self.data.act[self.handles.temp] *= np.exp(-seconds / tau)
            self.sim_time += seconds

    def winding_c(self) -> list[float]:
        with self.lock:
            if self.profile is not None:
                return (self.winding + self.idle).tolist()
            return self.handles.winding_c(self.data)
