import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from qurie.sim import so101, task
from qurie.sim.worlds import CycleResult, Worlds, world_arrays

BATCHED = ("actuator_dynprm", "actuator_gainprm", "body_mass", "body_inertia", "actuator_forcerange")
LEGS = len(task.HELD)
NJMAX = 256
NCONMAX = 48


@wp.kernel
def _drive(
    clock: wp.array(dtype=int),
    first: wp.array2d(dtype=int),
    count: wp.array2d(dtype=int),
    begin: wp.array3d(dtype=float),
    end: wp.array3d(dtype=float),
    rest: wp.array2d(dtype=float),
    start: wp.array2d(dtype=float),
    delay: wp.array(dtype=int),
    held: wp.array(dtype=int),
    wave: wp.array(dtype=int),
    weld: int,
    ctrl: wp.array2d(dtype=float),
    eq_active: wp.array2d(dtype=bool),
):
    world = wp.tid()
    at = clock[0] - delay[world]
    leg = wp.int32(-1)
    for index in range(LEGS):
        if at >= first[world, index] and at < first[world, index] + count[world, index]:
            leg = index
    share = wp.float32(0.0)
    if leg >= 0 and count[world, leg] > 1:
        share = float(at - first[world, leg]) / float(count[world, leg] - 1)
    blend = 10.0 * share * share * share - 15.0 * share * share * share * share + 6.0 * share * share * share * share * share
    if leg >= 0 and wave[leg] == 1:
        blend = 0.5 - 0.5 * wp.cos(wp.pi * share)
    for joint in range(6):
        if at < 0:
            ctrl[world, joint] = start[world, joint]
        elif leg < 0:
            ctrl[world, joint] = rest[world, joint]
        else:
            ctrl[world, joint] = begin[world, leg, joint] + (end[world, leg, joint] - begin[world, leg, joint]) * blend
    eq_active[world, weld] = at >= 0 and leg >= 0 and held[leg] == 1


@wp.kernel
def _record(
    clock: wp.array(dtype=int),
    grasp_at: wp.array(dtype=int),
    top_at: wp.array(dtype=int),
    room: wp.array(dtype=float),
    act_at: wp.array(dtype=int),
    tip: int,
    cube: int,
    axis: int,
    sensordata: wp.array2d(dtype=float),
    act: wp.array2d(dtype=float),
    gap: wp.array(dtype=float),
    top_z: wp.array(dtype=float),
    peak: wp.array(dtype=float),
):
    world = wp.tid()
    now = clock[0]
    if now == grasp_at[world]:
        dx = sensordata[world, tip] - sensordata[world, cube]
        dy = sensordata[world, tip + 1] - sensordata[world, cube + 1]
        dz = sensordata[world, tip + 2] - sensordata[world, cube + 2]
        gap[world] = wp.sqrt(dx * dx + dy * dy + dz * dz)
    if now == top_at[world]:
        top_z[world] = sensordata[world, cube + axis]
    hottest = peak[world]
    for index in range(act_at.shape[0]):
        hottest = wp.max(hottest, act[world, act_at[index]] + room[world])
    peak[world] = hottest


@wp.kernel
def _tick(clock: wp.array(dtype=int)):
    clock[0] = clock[0] + 1


SOLVER_LIMITS = mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS


class GpuWorlds(Worlds):
    def __init__(self, worlds: list[task.World], spec: task.Spec, servos: tuple[so101.ServoThermal, ...] = so101.DEFAULT_SERVOS, device: str | None = None):
        self._setup(worlds, spec, servos)
        model = self.layout.model
        self.device = wp.get_device(device)
        self.arrays = arrays = world_arrays(model, servos, worlds, task.load_body(spec.carry))
        count = self.count
        with wp.ScopedDevice(self.device):
            self.m = mjw.put_model(model, batch_sizes=dict.fromkeys(BATCHED, count))
            self.m.opt.warn_overflow = int(self.m.opt.warn_overflow) & ~int(SOLVER_LIMITS)
            for name in BATCHED:
                setattr(self.m, name, wp.array(getattr(arrays, name), dtype=getattr(self.m, name).dtype))
            self.d = mjw.put_data(model, mujoco.MjData(model), nworld=count, nconmax=NCONMAX, njmax=NJMAX)
            self.clock = wp.zeros(1, dtype=int)
            self.first = wp.zeros((count, LEGS), dtype=int)
            self.count_steps = wp.zeros((count, LEGS), dtype=int)
            self.begin = wp.zeros((count, LEGS, 6), dtype=float)
            self.end = wp.zeros((count, LEGS, 6), dtype=float)
            self.rest = wp.zeros((count, 6), dtype=float)
            self.start = wp.zeros((count, 6), dtype=float)
            self.delay = wp.array(self.delays.astype(np.int32), dtype=int)
            self.held_legs = wp.array(task.held(spec).astype(np.int32), dtype=int)
            self.wave_legs = wp.array(task.waved(spec).astype(np.int32), dtype=int)
            self.grasp_at = wp.zeros(count, dtype=int)
            self.top_at = wp.zeros(count, dtype=int)
            self.room_c = wp.array(self.room.astype(np.float32), dtype=float)
            self.act_at = wp.array(np.array(self.layout.act, np.int32), dtype=int)
            self.gap = wp.zeros(count, dtype=float)
            self.top_z = wp.zeros(count, dtype=float)
            self.peak = wp.zeros(count, dtype=float)
            self.graph = None
            if self.device.is_cuda:
                with wp.ScopedCapture() as capture:
                    self._advance()
                self.graph = capture.graph
        self.reset()

    def close(self) -> None:
        pass

    def _advance(self) -> None:
        count = self.count
        wp.launch(
            _drive,
            dim=count,
            inputs=[self.clock, self.first, self.count_steps, self.begin, self.end, self.rest, self.start, self.delay, self.held_legs, self.wave_legs, self.layout.weld],
            outputs=[self.d.ctrl, self.d.eq_active],
        )
        mjw.step(self.m, self.d)
        wp.launch(
            _record,
            dim=count,
            inputs=[self.clock, self.grasp_at, self.top_at, self.room_c, self.act_at, self.layout.site_sensor, self.layout.cube_sensor, task.top_axis(self.spec), self.d.sensordata, self.d.act],
            outputs=[self.gap, self.top_z, self.peak],
        )
        wp.launch(_tick, dim=1, inputs=[self.clock])

    def _upload_state(self) -> None:
        model = self.layout.model
        nq, nv, na = model.nq, model.nv, model.na
        self.d.qpos.assign(self.state[:, 1 : 1 + nq].astype(np.float32))
        self.d.qvel.assign(self.state[:, 1 + nq : 1 + nq + nv].astype(np.float32))
        self.d.act.assign(self.state[:, self.act0 : self.act0 + na].astype(np.float32))

    def reset(self, start_cycle: np.ndarray | None = None, warm_k: np.ndarray | None = None) -> np.ndarray:
        obs = super().reset(start_cycle, warm_k)
        self._upload_state()
        return obs

    def derate(self) -> None:
        super().derate()
        self.m.actuator_gainprm.assign(self.arrays.actuator_gainprm)
        self.m.actuator_forcerange.assign(self.arrays.actuator_forcerange)

    def step(self, actions: np.ndarray) -> CycleResult:
        actions = np.asarray(actions, float)
        self.derate()
        self.choices = [task.Choice.from_action(actions[0], self.spec.carry, self.spec.motion)]
        legs = task.plan_legs(self.layout, actions, self.spec, self.pose)
        self.first.assign(legs.first.astype(np.int32))
        self.count_steps.assign(legs.count.astype(np.int32))
        self.begin.assign(legs.begin.astype(np.float32))
        self.end.assign(legs.end.astype(np.float32))
        self.rest.assign(legs.rest.astype(np.float32))
        self.start.assign(legs.start.astype(np.float32))
        self.grasp_at.assign(np.minimum(legs.grasp_at + self.delays, self.steps - 1).astype(np.int32))
        self.top_at.assign(np.minimum(legs.top_at + self.delays, self.steps - 1).astype(np.int32))
        self.peak.fill_(-1.0e9)
        self.clock.zero_()
        with wp.ScopedDevice(self.device):
            for _ in range(self.steps):
                if self.graph is None:
                    self._advance()
                else:
                    wp.capture_launch(self.graph)
        model = self.layout.model
        nq, nv, na = model.nq, model.nv, model.na
        self.state[:, 1 : 1 + nq] = self.d.qpos.numpy()
        self.state[:, 1 + nq : 1 + nq + nv] = self.d.qvel.numpy()
        self.state[:, self.act0 : self.act0 + na] = self.d.act.numpy()
        cube = self.layout.cube_sensor
        end = self.d.sensordata.numpy()[:, cube : cube + 3].astype(float)
        gap = self.gap.numpy().astype(float)
        top_z = self.top_z.numpy().astype(float)
        path_peak = self.peak.numpy().astype(float)
        self._home_cube()
        self._upload_state()
        self.pose = task.legs_at(legs, self.steps - 1, self.delays)[0]
        return self._score(gap, top_z, end, path_peak, task.baseline(self.spec, actions))
