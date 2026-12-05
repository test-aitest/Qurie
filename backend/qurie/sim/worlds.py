import copy
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout

from qurie.arm.sim_arm import SO101_REAL
from qurie.sim import so101, task

CONTROL_SPEC = mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_EQ_ACTIVE
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
OBS_SIZE = 11
ACTION_SIZE = len(task.ACTION_NAMES)
STOP_PENALTY = 20.0
WARN_BAND_C = 8.0
HOLD_SHARE = 0.98
NEAR_SCALE_M = 0.02
NEAR_WEIGHT = 0.5
RISE_WEIGHT = 0.3


@dataclass(frozen=True)
class Ranges:
    room_c: tuple[float, float] = (20.0, 32.0)
    thermal: tuple[float, float] = (0.9, 1.1)
    cube_share: tuple[float, float] = (0.95, 1.075)
    supply_v: tuple[float, float] = (11.4, 12.2)
    delay_s: tuple[float, float] = (SO101_REAL.delay_s, SO101_REAL.delay_s + SO101_REAL.lag_s)
    sag_rad_per_nm: tuple[float, ...] = SO101_REAL.sag_rad_per_nm
    sag_share: tuple[float, float] = (0.75, 1.25)
    warm_c: tuple[float, float] = (0.0, 15.0)
    ambient_c: tuple[float, float] = (0.0, 0.0)
    torque_loss_per_c: float = 0.0


def _world(rng: np.random.Generator, ranges: Ranges, spec: task.Spec) -> task.World:
    room = float(rng.uniform(*ranges.room_c))
    rth = tuple(float(v) for v in rng.uniform(*ranges.thermal, 6))
    cth = tuple(float(v) for v in rng.uniform(*ranges.thermal, 6))
    cube = float(rng.uniform(*ranges.cube_share)) * spec.cube_kg
    supply = float(rng.uniform(*ranges.supply_v))
    delay = float(rng.uniform(*ranges.delay_s))
    share = float(rng.uniform(*ranges.sag_share))
    warm = tuple(float(v) for v in rng.uniform(*ranges.warm_c, 6))
    ambient = float(rng.uniform(*ranges.ambient_c))
    sag = tuple(float(v) * share for v in ranges.sag_rad_per_nm)
    return task.World(
        room_c=room, rth_scale=rth, cth_scale=cth, cube_kg=cube, supply_v=supply, delay_s=delay, sag_rad_per_nm=sag, warm_c=warm, ambient_c=ambient, torque_loss_per_c=ranges.torque_loss_per_c
    )


def sample_worlds(rng: np.random.Generator, count: int, ranges: Ranges, spec: task.Spec) -> list[task.World]:
    return [_world(rng, ranges, spec) for _ in range(count)]


@dataclass
class CycleResult:
    obs: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    lifted: np.ndarray
    temps_c: np.ndarray


@dataclass
class WorldArrays:
    actuator_dynprm: np.ndarray
    actuator_gainprm: np.ndarray
    body_mass: np.ndarray
    body_inertia: np.ndarray
    actuator_forcerange: np.ndarray


def stiffness(servo: so101.ServoThermal, sag_rad_per_nm: float) -> float:
    return 1.0 if sag_rad_per_nm <= 0.0 else 1.0 / (servo.kp_nm_per_rad * sag_rad_per_nm)


def world_arrays(model: mujoco.MjModel, servos: tuple[so101.ServoThermal, ...], worlds: list[task.World], load: str = "cube") -> WorldArrays:
    count = len(worlds)
    arrays = WorldArrays(
        actuator_dynprm=np.tile(model.actuator_dynprm, (count, 1, 1)),
        actuator_gainprm=np.tile(model.actuator_gainprm, (count, 1, 1)),
        body_mass=np.tile(model.body_mass, (count, 1)),
        body_inertia=np.tile(model.body_inertia, (count, 1, 1)),
        actuator_forcerange=np.tile(model.actuator_forcerange, (count, 1, 1)),
    )
    cube = model.body(load).id
    for row, world in enumerate(worlds):
        for index, name in enumerate(so101.JOINTS):
            actuator = model.actuator(name).id
            arrays.actuator_dynprm[row, actuator, so101.RTH_SLOT] = servos[index].rth_k_per_w * world.rth_scale[index]
            arrays.actuator_dynprm[row, actuator, so101.CTH_SLOT] = servos[index].cth_j_per_k * world.cth_scale[index]
            arrays.actuator_dynprm[row, actuator, so101.ROOM_SLOT] = world.room_c + world.ambient_c
            arrays.actuator_gainprm[row, actuator, 7] = world.supply_v
            arrays.actuator_gainprm[row, actuator, [so101.KP_SLOT, so101.KD_SLOT]] *= stiffness(servos[index], world.sag_rad_per_nm[index])
        arrays.body_inertia[row, cube] *= world.cube_kg / float(model.body_mass[cube])
        arrays.body_mass[row, cube] = world.cube_kg
    return arrays


class Lane:
    def __init__(self, model: mujoco.MjModel):
        self.model = copy.copy(model)
        self.data = mujoco.MjData(model)
        self.runner = rollout.Rollout(nthread=0)

    def wear(self, arrays: WorldArrays, row: int) -> None:
        self.model.actuator_dynprm[:] = arrays.actuator_dynprm[row]
        self.model.actuator_gainprm[:] = arrays.actuator_gainprm[row]
        self.model.body_mass[:] = arrays.body_mass[row]
        self.model.body_inertia[:] = arrays.body_inertia[row]
        self.model.actuator_forcerange[:] = arrays.actuator_forcerange[row]


class Worlds:
    def __init__(self, worlds: list[task.World], spec: task.Spec, servos: tuple[so101.ServoThermal, ...] = so101.DEFAULT_SERVOS, threads: int = 0):
        self._setup(worlds, spec, servos)
        self.arrays = world_arrays(self.layout.model, servos, worlds, task.load_body(spec.carry))
        self.threads = threads or max(1, min(int(os.environ.get("OMP_NUM_THREADS") or 11), os.cpu_count() or 4, self.count))
        self.lanes = [Lane(self.layout.model) for _ in range(self.threads)]
        self.pool = ThreadPoolExecutor(self.threads)
        self.state_out = np.empty((self.count, self.steps, self.layout.nstate))
        self.sensor_out = np.empty((self.count, self.steps, self.layout.model.nsensordata))
        self.control = np.empty((self.count, self.steps, 7))
        self.reset()

    def _setup(self, worlds: list[task.World], spec: task.Spec, servos: tuple[so101.ServoThermal, ...]) -> None:
        self.spec = spec
        self.worlds = worlds
        self.count = len(worlds)
        self.layout = task.build(servos, task.World(cube_kg=spec.cube_kg), spec.carry)
        self.dt = self.layout.model.opt.timestep
        self.steps = round(spec.cycle_s / self.dt)
        self.delays = np.array([round(w.delay_s / self.dt) for w in worlds])
        self.room_seen = np.array([w.room_c for w in worlds])
        self.room = self.room_seen + np.array([w.ambient_c for w in worlds])
        self.warm = np.array([np.asarray(w.warm_c, float) - w.ambient_c for w in worlds]).reshape(self.count, -1)
        self.losses = np.array([[w.torque_loss_per_c or servo.torque_loss_per_c for servo in servos] for w in worlds])
        self.supply = np.array([w.supply_v for w in worlds])
        self.act0 = 1 + self.layout.model.nq + self.layout.model.nv
        self.choices: list[task.Choice] = []

    def close(self) -> None:
        self.pool.shutdown()
        for lane in self.lanes:
            lane.runner.close()

    def _run_lane(self, index: int) -> None:
        lane = self.lanes[index]
        for row in range(index, self.count, self.threads):
            lane.wear(self.arrays, row)
            rows = slice(row, row + 1)
            lane.runner.rollout(lane.model, lane.data, self.state[rows], self.control[rows], control_spec=CONTROL_SPEC, state=self.state_out[rows], sensordata=self.sensor_out[rows])

    def _simulate(self) -> None:
        list(self.pool.map(self._run_lane, range(self.threads)))

    def reset(self, start_cycle: np.ndarray | None = None, warm_k: np.ndarray | None = None) -> np.ndarray:
        model = self.layout.model
        data = mujoco.MjData(model)
        data.qpos[self.layout.qpos] = task.UPRIGHT
        data.ctrl[:] = task.UPRIGHT
        mujoco.mj_forward(model, data)
        state = np.empty(self.layout.nstate)
        mujoco.mj_getState(model, data, state, FULL)
        self.state = np.tile(state, (self.count, 1))
        start = self.warm
        self.state[:, [self.act0 + a for a in self.layout.act]] = start if warm_k is None else np.maximum(warm_k, start)
        self.pose = np.tile(task.UPRIGHT, (self.count, 1))
        self.start_cycle = np.zeros(self.count, int) if start_cycle is None else np.asarray(start_cycle, int)
        self.cycle = self.start_cycle.copy()
        self.alive = np.ones(self.count, bool)
        self.lifts = np.zeros(self.count, int)
        self.tries = np.zeros(self.count, int)
        self.stopped_at = np.full(self.count, -1)
        self.peak_c = self.temps().max(axis=1)
        return self.observe()

    def temps(self, states: np.ndarray | None = None) -> np.ndarray:
        states = self.state if states is None else states
        rise = states[..., [self.act0 + a for a in self.layout.act]]
        room = self.room[:, None] if states.ndim == 2 else self.room[:, None, None]
        return rise + room

    def observe(self) -> np.ndarray:
        temps = self.temps()
        progress = self.cycle / self.spec.cycles
        obs = np.empty((self.count, OBS_SIZE), np.float32)
        obs[:, :6] = (temps - 25.0) / 35.0
        obs[:, 6] = progress
        obs[:, 7] = (self.room_seen - 25.0) / 10.0
        obs[:, 8] = (self.spec.stop_at_c - temps.max(axis=1)) / 35.0
        obs[:, 9] = 1.0 - progress
        obs[:, 10] = self.lifts / np.maximum(1, self.tries)
        return obs

    def derate(self) -> None:
        model = self.layout.model
        actuators = [model.actuator(name).id for name in so101.JOINTS]
        params = model.actuator_gainprm[actuators]
        drive, force = so101.derating(self.temps(), self.losses, params[:, so101.ALPHA_SLOT], params[:, so101.TREF_SLOT])
        self.arrays.actuator_gainprm[:, actuators, so101.SUPPLY_SLOT] = self.supply[:, None] * drive
        self.arrays.actuator_forcerange[:, actuators] = model.actuator_forcerange[actuators] * force[..., None]

    def step(self, actions: np.ndarray) -> CycleResult:
        marks = []
        self.derate()
        self.choices = [task.Choice.from_action(a, self.spec.carry, self.spec.motion) for a in actions]
        for index, choice in enumerate(self.choices):
            ctrl, weld, mark = task.plan_cycle(self.layout, choice, self.spec, self.pose[index])
            delay = self.delays[index]
            if delay:
                ctrl = np.concatenate([np.tile(self.pose[index], (delay, 1)), ctrl[:-delay]])
                weld = np.concatenate([np.zeros(delay), weld[:-delay]])
            self.control[index, :, :6] = ctrl
            self.control[index, :, 6] = weld
            marks.append((min(mark["grasp"] + delay, self.steps - 1), min(mark["top"] + delay, self.steps - 1)))
        self._simulate()
        tip, cube = self.layout.site_sensor, self.layout.cube_sensor
        rows = np.arange(self.count)
        grasp_at = np.array([m[0] for m in marks])
        top_at = np.array([m[1] for m in marks])
        gap = np.linalg.norm(self.sensor_out[rows, grasp_at, tip : tip + 3] - self.sensor_out[rows, grasp_at, cube : cube + 3], axis=1)
        top = self.sensor_out[rows, top_at, cube + task.top_axis(self.spec)]
        end = self.sensor_out[:, -1, cube : cube + 3].copy()
        path_peak = self.temps(self.state_out).max(axis=(1, 2))
        self.state = self.state_out[:, -1, :].copy()
        self._home_cube()
        self.pose = self.control[:, -1, :6].copy()
        return self._score(gap, top, end, path_peak, task.baseline(self.spec, actions))

    def _home_cube(self) -> None:
        cube_q = 1 + self.layout.cube_qpos
        cube_v = 1 + self.layout.model.nq + self.layout.cube_qvel
        self.state[:, cube_q : cube_q + 7] = [*task.CUBE_HOME, 1.0, 0.0, 0.0, 0.0]
        self.state[:, cube_v : cube_v + 6] = 0.0

    def _score(self, gap: np.ndarray, top: np.ndarray, end: np.ndarray, path_peak: np.ndarray, base: np.ndarray) -> CycleResult:
        raised = top >= base + self.spec.lift_m - 0.005
        placed = self.spec.carry | ((np.linalg.norm(end[:, :2] - task.CUBE_HOME[:2], axis=1) < task.PLACE_TOLERANCE_M) & (end[:, 2] < task.CUBE_HALF + 0.005))
        lifted = (gap < task.GRASP_TOLERANCE_M) & raised & placed
        gripped = gap < task.GRASP_TOLERANCE_M
        rise = np.clip((top - base) / self.spec.lift_m, 0.0, 1.0) * gripped
        near = np.exp(-gap / NEAR_SCALE_M)
        stopped = self.alive & (path_peak >= self.spec.stop_at_c)
        was_alive = self.alive.copy()
        self.cycle += 1
        temps = self.temps()
        self.peak_c = np.maximum(self.peak_c, np.where(was_alive, path_peak, self.peak_c))
        warn = np.clip((temps.max(axis=1) - (self.spec.stop_at_c - WARN_BAND_C)) / WARN_BAND_C, 0.0, 1.0)
        reward = lifted.astype(float) + NEAR_WEIGHT * near + RISE_WEIGHT * rise - 0.5 * warn
        reward[stopped] -= STOP_PENALTY
        reward[~was_alive] = 0.0
        self.lifts += (lifted & was_alive).astype(int)
        self.tries += was_alive.astype(int)
        self.stopped_at[stopped] = self.cycle[stopped]
        self.alive &= ~stopped
        terminated = stopped
        truncated = was_alive & ~stopped & (self.cycle >= self.spec.cycles)
        return CycleResult(obs=self.observe(), reward=reward, terminated=terminated, truncated=truncated, lifted=lifted, temps_c=temps)

    def held(self) -> np.ndarray:
        return (self.stopped_at < 0) & (self.lifts >= HOLD_SHARE * self.tries) & (self.tries > 0)

    def joint_paths(self, every: int) -> np.ndarray:
        return self.state_out[:, ::every, [1 + q for q in self.layout.qpos]]

    def cube_paths(self, every: int) -> np.ndarray:
        cube = self.layout.cube_sensor
        return self.sensor_out[:, ::every, cube : cube + 3]
