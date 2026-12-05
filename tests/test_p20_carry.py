from dataclasses import replace

import numpy as np
import pytest
from conftest import TASK
from test_p19_tune import DAY, MEASURED, SPEC, Fakes

from qurie import live
from qurie.arm import body
from qurie.arm.motion import ArmModel
from qurie.brain.pages import Brain
from qurie.crew import reader
from qurie.heat import plan
from qurie.learn import tune
from qurie.learn.coach import Coach, LearnPlan
from qurie.learn.ppo import Policy, PPOConfig
from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE, Ranges, Worlds, sample_worlds

SENTENCE = "Move the 200 g weight forward and back for an hour, as many times as you can, without overheating"
CARRY = task.Spec(cube_kg=0.2, cycle_s=task.FASTEST_CYCLE_S, minutes=1.0, carry=True)


def blocked(path: list[np.ndarray], kg: float = 0.2) -> int | None:
    found = ArmModel(plan.carry_model(kg), so101.JOINTS, plan.Carrying(kg))
    return found.first_blocked(path[0], path[1:])


def carry_ok(path: list[np.ndarray], kg: float = 0.2) -> plan.Carry:
    return plan.carry_check(plan.carry_model(kg), plan.dense(path))


def test_the_carry_sentence_reads_as_the_carry_task_at_the_fastest_pace():
    spec = reader.read(SENTENCE, 70.0)
    assert (spec.cube_kg, spec.minutes, spec.carry) == (0.2, 60.0, True)
    assert spec.cycle_s == task.FASTEST_CYCLE_S == 5.0
    assert reader.read("Carry a 200 g weight 6 times a minute for 30 minutes.", 70.0).carry
    assert not reader.read(TASK, 70.0).carry


def test_a_weight_fixed_to_the_gripper_makes_any_task_the_carry_task(settings):
    chosen = replace(settings, agent="none")
    store.add(chosen, "so101")
    made = Session(chosen, Hub())
    try:
        body.write(made._record(), "load", {"kg": 0.2, "size_m": None}, "you")
        made.act("send", {"text": TASK})
        made.worker.join(timeout=60)
        state = made.snapshot()
        assert state["error"] == "" and state["crew"]["done"]
        assert made.attached_kg == 0.2 and made.spec.carry and made.spec.cycle_s == 10.0
    finally:
        made.close()


def test_carry_worlds_count_full_trips_and_heat_the_motors():
    spec = replace(CARRY, cycle_s=5.0)
    worlds = Worlds([task.World(room_c=25.0, cube_kg=0.2)] * 2, spec, threads=2)
    try:
        worlds.reset()
        before = worlds.temps().max()
        full, short = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
        for _ in range(3):
            result = worlds.step(np.stack([full, short]))
            assert result.lifted.tolist() == [True, False]
        assert worlds.lifts.tolist() == [3, 0] and worlds.tries.tolist() == [3, 3]
        assert (result.temps_c.max(axis=1) > 25.0).all() and worlds.peak_c.max() > before
        cube = worlds.layout.cube_sensor
        load = worlds.sensor_out[0, :, cube : cube + 3]
        tip = worlds.sensor_out[0, :, worlds.layout.site_sensor : worlds.layout.site_sensor + 3]
        assert np.abs(load - tip).max() < 0.005
        assert np.ptp(load[:, 0]) >= spec.lift_m - 0.005
    finally:
        worlds.close()


def test_carry_legs_match_the_per_world_plan():
    layout = task.build(world=task.World(cube_kg=0.2), carry=True)
    spec = replace(CARRY, cycle_s=5.0)
    rng = np.random.default_rng(3)
    count = 24
    actions = rng.uniform(-1.3, 1.3, (count, ACTION_SIZE))
    starts = np.tile(task.UPRIGHT, (count, 1)) + rng.normal(0, 0.05, (count, 6))
    delays = rng.integers(0, 9, count)
    legs = task.plan_legs(layout, actions, spec, starts)
    total = round(spec.cycle_s / layout.model.opt.timestep)
    ctrl, weld = task.legs_control(legs, total, delays)
    for row, (action, start, delay) in enumerate(zip(actions, starts, delays, strict=True)):
        want, want_weld, marks = task.plan_cycle(layout, task.Choice.from_action(action, True), spec, start)
        if delay:
            want = np.concatenate([np.tile(start, (delay, 1)), want[:-delay]])
            want_weld = np.concatenate([np.zeros(delay), want_weld[:-delay]])
        np.testing.assert_allclose(ctrl[row], want, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(weld[row], want_weld)
        assert min(legs.grasp_at[row] + delay, total - 1) == min(marks["grasp"] + delay, total - 1)
        assert min(legs.top_at[row] + delay, total - 1) == min(marks["top"] + delay, total - 1)
    assert not weld.any()


def test_carry_gpu_worlds_match_cpu_worlds():
    pytest.importorskip("mujoco_warp")
    from qurie.sim.gpu import GpuWorlds

    spec = replace(CARRY, cycle_s=5.0)
    worlds = sample_worlds(np.random.default_rng(11), 3, Ranges(), spec)
    cpu = Worlds(worlds, spec, threads=3)
    gpu = GpuWorlds(worlds, spec, device="cpu")
    try:
        np.testing.assert_allclose(gpu.reset(), cpu.reset(), atol=1e-6)
        rng = np.random.default_rng(5)
        for _ in range(2):
            actions = rng.uniform(-1.0, 1.0, (3, ACTION_SIZE))
            want = cpu.step(actions)
            got = gpu.step(actions)
            np.testing.assert_array_equal(got.lifted, want.lifted)
            np.testing.assert_allclose(got.temps_c, want.temps_c, atol=0.01)
            np.testing.assert_allclose(got.reward, want.reward, atol=2e-3)
            np.testing.assert_allclose(got.obs, want.obs, atol=1e-3)
        np.testing.assert_allclose(gpu.peak_c, cpu.peak_c, atol=0.01)
    finally:
        cpu.close()


def test_every_carry_choice_keeps_the_weight_above_the_clearance_and_level():
    layout = task.build(world=task.World(cube_kg=0.2), carry=True)
    spec = replace(CARRY, cycle_s=5.0)
    total = round(spec.cycle_s / layout.model.opt.timestep)
    corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * ACTION_SIZE)).reshape(ACTION_SIZE, -1).T
    actions = np.concatenate([corners, np.random.default_rng(8).uniform(-1.0, 1.0, (32, ACTION_SIZE))])
    start = np.tile(task.UPRIGHT, (len(actions), 1))
    for _ in range(2):
        legs = task.plan_legs(layout, actions, spec, start)
        ctrl, _ = task.legs_control(legs, total)
        for row in range(len(actions)):
            path = [np.array(pose) for pose in ctrl[row, ::10]]
            assert carry_ok(path).ok, (actions[row], carry_ok(path))
        start = ctrl[:, -1]
    for row in range(0, len(actions), 8):
        path = [np.array(pose) for pose in ctrl[row, ::25]]
        assert blocked(path) is None


def test_a_learned_carry_policy_plans_a_path_that_passes_the_carry_rule(tmp_path):
    spec = replace(CARRY, cycle_s=5.0)
    learned = LearnPlan(iterations=1, worlds=2, episode_cycles=1, test_worlds=1, tests=1)
    coach = Coach(spec, tmp_path, learned, ranges=Ranges(cube_share=(1.0, 1.0)))
    try:
        state = coach.run()
        assert state.finished
        path = live.planned_path(coach.trainer.policy, spec, so101.DEFAULT_SERVOS, 25.0)
    finally:
        coach.close()
    found = carry_ok(path)
    assert found.ok and found.lowest_m >= plan.CARRY_CLEARANCE_M and found.head_down_deg <= plan.HEAD_DOWN_LIMIT_DEG
    assert blocked(path[::25]) is None
    for policy in (Policy(OBS_SIZE, ACTION_SIZE, PPOConfig(init_log_std=0.0)),):
        assert carry_ok(live.planned_path(policy, spec, so101.DEFAULT_SERVOS, 25.0)).ok


def test_the_heat_calibration_motion_obeys_the_same_carry_rule():
    heat = plan.for_task(CARRY, 70.0)
    found = carry_ok([np.array(pose) for pose in heat.cycle])
    assert found.ok and found.clearance_m == plan.CARRY_CLEARANCE_M


def test_a_carry_task_never_starts_from_a_pick_task_prior(tmp_path):
    fakes = Fakes(tmp_path)
    brain = Brain(tmp_path / "brain")
    tune.Tuner(SPEC, tmp_path, MEASURED, MEASURED, tune.Budget(rounds=2), make_coach=fakes.coach, judge=fakes.judge, brain=brain, run="r1", day=DAY).run()
    assert tune.recall_prior(brain, MEASURED.robot, SPEC, "measured") is not None
    assert tune.recall_prior(brain, MEASURED.robot, replace(SPEC, carry=True), "measured") is None


def test_the_cloud_box_receives_the_carry_task_and_old_jobs_stay_as_they_were():
    from qurie.learn import cloud

    assert task.Spec(**cloud.wire_spec(CARRY)) == CARRY
    assert "carry" not in cloud.wire_spec(task.Spec())
