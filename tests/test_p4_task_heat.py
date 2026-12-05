from dataclasses import replace

import mujoco
import numpy as np
import pytest

from qurie.arm import guard, home
from qurie.arm.arm import JUMP_RAD, SLOW_RAD_S
from qurie.arm.sim_arm import SO101_REAL, SimArm
from qurie.heat import fit, plan
from qurie.heat.run import CHECK_CYCLES, READ_S, STEP_S, WEIGHT, HeatTest
from qurie.sim import so101, task

SPEC = task.Spec(cube_kg=0.2)
CUTS_C = 70.0


class Recorded(SimArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sent: list[tuple[str, np.ndarray, float]] = []
        self.releases = 0

    def hold_pose(self, radians):
        self.sent.append(("hold", np.array(radians, float), 0.0))
        super().hold_pose(radians)

    def move(self, radians, seconds):
        self.sent.append(("move", np.array(radians, float), seconds))
        super().move(radians, seconds)

    def release(self):
        self.releases += 1
        self.released_at = self.read_radians()
        super().release()


class Bench:
    def __init__(self, sim: SimArm):
        self.sim = sim

    def __getattr__(self, name):
        if name == "attach_load":
            raise AttributeError(name)
        return getattr(self.sim, name)


@pytest.fixture(scope="module")
def heat() -> plan.HeatPlan:
    return plan.for_task(SPEC, CUTS_C)


@pytest.fixture(scope="module")
def finished(heat):
    arm = Recorded(seed=3, room_c=25.0)
    test = HeatTest(arm, heat)
    log = test.run_all(1.0)
    return arm, test, log


def test_the_task_motion_comes_from_the_spec_and_the_robot_model(heat):
    scene = so101.build(held_load_kg=SPEC.cube_kg, scene=True)
    data = mujoco.MjData(scene)
    poses = [np.array(pose) for pose in heat.cycle]
    assert all(plan.inside(scene, pose) for pose in poses)
    path = [p for a, b in zip(poses[:-1], poses[1:], strict=True) for p in plan.approach(a, b, step=0.05)]
    assert plan.clear_path(scene, data, path, (scene.geom("held_load").id,))
    assert np.allclose(heat.cycle[0], task.UPRIGHT) and np.allclose(heat.cycle[-1], task.UPRIGHT)
    assert heat.cycle_s >= SPEC.cycle_s and heat.per_minute <= 60.0 / SPEC.cycle_s
    assert heat.stop_at_c == guard.stop_at(CUTS_C)
    assert heat.weight_joint == 1
    assert heat.cycle_at_s[0] < heat.carry_s[0] < heat.carry_s[1] < heat.cycle_at_s[-1]


def test_the_motion_stays_under_its_safe_speed(heat):
    times = np.arange(0.0, heat.cycle_s, 0.005)
    poses = np.array([plan.warm_pose(heat, t) for t in times])
    speed = np.abs(np.diff(poses, axis=0)).max() / 0.005
    assert speed <= heat.speed_rad_s * 1.01
    assert heat.speed_rad_s <= plan.MOVE_RAD_S


def test_a_task_without_a_weight_still_plans_a_motion():
    light = plan.for_task(task.Spec(cube_kg=0.0), CUTS_C)
    assert light.cycle and light.cube_kg == 0.0 and light.weight_joint == -1
    arm = SimArm(seed=1)
    test = HeatTest(arm, light)
    for _ in range(60):
        test.tick(1.0)
    assert test.log.trip is None and test.step == "warm"
    assert arm.model.body_mass[arm.handles.load_body] < 1e-3


def test_heat_calibration_rises_repeats_the_motion_returns_and_cools(finished, heat):
    arm, test, log = finished
    assert test.phase == "done" and log.trip is None
    labels = [label for index, label in enumerate(log.phase) if index == 0 or label != log.phase[index - 1]]
    assert labels == ["move", "warm", "return", "cool"]
    assert log.times_s[log.phase.index("return") - 1] == log.stopped_s
    assert max(log.temps_c[log.phase.index("return") - 1]) >= heat.stop_at_c
    cool = [t for t, label in zip(log.times_s, log.phase, strict=True) if label == "cool"]
    assert cool[-1] - cool[0] >= heat.cool_s - 1.0
    assert arm.releases == 1 and not any(arm.torque_on)
    assert np.max(np.abs(arm.released_at - np.array(so101.FOLDED))) <= home.REST_RAD


def test_every_command_is_a_small_step(finished):
    arm, _, _ = finished
    kinds = {kind for kind, _, _ in arm.sent}
    assert kinds == {"hold", "move"}
    for (_, before, _), (kind, pose, seconds) in zip(arm.sent[:-1], arm.sent[1:], strict=True):
        step = np.abs(pose - before).max()
        if kind == "hold":
            assert step <= JUMP_RAD
        else:
            assert step <= home.STEP_RAD + 1e-9 and step / seconds <= SLOW_RAD_S


def test_the_log_has_all_six_motors_every_row(finished):
    _, _, log = finished
    for rows in (log.temps_c, log.current_a, log.load_pct, log.angles_rad, log.speed_rad_s):
        assert len(rows) == len(log.times_s) and all(len(row) == len(so101.JOINTS) for row in rows)
    warm = np.array(log.phase) == "warm"
    moving = np.abs(np.array(log.speed_rad_s)[warm]).max(axis=0)
    assert moving[1:4].min() > 0.2
    hot = np.array(log.temps_c).max(axis=0)
    assert (hot - np.array(log.temps_c[0]))[1:4].min() > 5.0


def test_the_heat_fit_still_passes_on_the_sim_arm(finished):
    _, _, log = finished
    cert = fit.certify(log, room_c=25.0)
    assert cert.passed


def test_a_short_tick_reads_ten_times_a_second(heat):
    test = HeatTest(SimArm(seed=2), heat)
    for _ in range(round(2.0 / STEP_S)):
        test.tick(STEP_S)
    gaps = np.diff(test.log.times_s)[1:]
    assert len(gaps) >= 15 and np.allclose(gaps, READ_S, atol=STEP_S / 2)


def test_on_the_realistic_arm_the_motion_reaches_the_stop_and_the_still_hold_does_not(heat):
    window = replace_max(heat, 20 * 60)
    moving = HeatTest(SimArm(seed=3, room_c=25.0, profile=SO101_REAL), window)
    moving.run_all(1.0)
    assert moving.log.stopped_s is not None and moving.log.stopped_s < window.max_warm_s
    assert max(moving.log.temps_c[moving.log.phase.index("return")]) >= heat.stop_at_c
    still = HeatTest(SimArm(seed=3, room_c=25.0, profile=SO101_REAL), replace_max(plan.make(SPEC.cube_kg, CUTS_C), 20 * 60))
    while still.step != "return" and not still.finished:
        still.tick(1.0)
    assert still.log.stopped_s == pytest.approx(20 * 60, abs=1.0)
    assert max(max(row) for row in still.log.temps_c) < heat.stop_at_c - 20.0


def replace_max(heat: plan.HeatPlan, seconds: int) -> plan.HeatPlan:
    return replace(heat, max_warm_s=seconds)


def run_until(test: HeatTest, done, limit_s: float = 600.0) -> None:
    while not done() and test.clock < limit_s:
        test.tick(READ_S)


def test_on_a_real_arm_it_asks_for_the_weight_then_checks_it_is_carried(heat):
    sim = SimArm(seed=4, profile=SO101_REAL)
    bench = Bench(sim)
    test = HeatTest(bench, heat)
    run_until(test, lambda: test.log.trip is not None)
    assert test.log.trip.reason == WEIGHT
    assert test.log.trip.detail == "Put the 200 g weight in the gripper, then press Resume"
    assert test.step == "unloaded" and any(sim.torque_on)
    unloaded = list(test.carried.unloaded)
    assert unloaded
    sim.attach_load(SPEC.cube_kg)
    test.resume()
    run_until(test, lambda: test.carried is None or test.log.trip is not None, test.clock + (CHECK_CYCLES + 1) * heat.cycle_s)
    assert test.log.trip is None and test.carried is None and test.step == "warm"


def test_without_the_weight_it_stops_and_says_why(heat):
    sim = SimArm(seed=4, profile=SO101_REAL)
    test = HeatTest(Bench(sim), heat)
    run_until(test, lambda: test.log.trip is not None)
    test.resume()
    run_until(test, lambda: test.log.trip is not None, test.clock + (CHECK_CYCLES + 1) * heat.cycle_s)
    assert test.log.trip.reason == WEIGHT
    assert test.log.trip.detail.startswith("The shoulder load did not change after lifting the 200 g weight")
    assert test.carried is not None
