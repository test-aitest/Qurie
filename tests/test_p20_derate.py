import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from qurie.arm import body, quirks
from qurie.learn import derate, realistic, tune
from qurie.sim import so101, task
from qurie.sim.worlds import Ranges, Worlds, sample_worlds

RUN = Path(__file__).parent / "data" / "real_whole3_200g.json"
SERVO = so101.ServoThermal()


@pytest.fixture(scope="module")
def motion():
    return derate.Motion.from_json(json.loads(RUN.read_text()))


def stall_nm(temp_c: float, loss_per_c: float) -> float:
    nominal = so101.build(held_load_kg=0.0, scene=False)
    model = so101.build(held_load_kg=0.0, scene=False)
    temps = np.full(len(so101.JOINTS), temp_c)
    so101.derate(model, nominal, temps, loss_per_c)
    data = mujoco.MjData(model)
    shoulder = model.actuator("shoulder_lift").id
    data.act[int(model.actuator_actadr[shoulder])] = temp_c - 25.0
    data.ctrl[shoulder] = 1.5
    mujoco.mj_forward(model, data)
    return float(data.actuator_force[shoulder])


def test_available_torque_falls_as_the_winding_heats():
    temps = np.array([25.0, 40.0, 55.0, 70.0])
    motor, force = so101.derating(temps, quirks.SO101_REAL.torque_loss_per_c, SERVO.alpha_per_k, SERVO.tref_c)
    assert motor[0] == force[0] == 1.0
    assert (np.diff(motor) < 0).all() and (np.diff(force) < 0).all() and (force[1:] < motor[1:]).all()
    copper = so101.derating(temps, 0.0, SERVO.alpha_per_k, SERVO.tref_c)[1]
    np.testing.assert_allclose(copper, 1.0 / (1.0 + SERVO.alpha_per_k * (temps - 25.0)))
    cold, hot, copper_hot = stall_nm(25.0, 0.0116), stall_nm(55.0, 0.0116), stall_nm(55.0, 0.0)
    assert cold == pytest.approx(so101.TORQUE_LIMIT_NM)
    assert hot < copper_hot < cold
    assert hot == pytest.approx(cold * (1.0 - 0.0116 * 30.0) / (1.0 + SERVO.alpha_per_k * 30.0), rel=0.02)


def test_hot_worlds_learn_with_weaker_motors():
    spec = task.Spec(cycle_s=5.0, minutes=1.0)
    cold, hot = task.World(room_c=25.0), task.World(room_c=25.0, warm_c=(0.0, 30.0, 30.0, 0.0, 0.0, 0.0))
    worlds = Worlds([replace(w, torque_loss_per_c=0.0116) for w in (cold, hot)], spec, threads=1)
    try:
        worlds.derate()
        shoulder = worlds.layout.model.actuator("shoulder_lift").id
        limits = worlds.arrays.actuator_forcerange[:, shoulder, 1]
        motors = worlds.arrays.actuator_gainprm[:, shoulder, so101.SUPPLY_SLOT]
        assert limits[1] < limits[0] and motors[1] < motors[0]
        assert worlds.layout.model.actuator_forcerange[shoulder, 1] == so101.TORQUE_LIMIT_NM
    finally:
        worlds.close()


def test_hot_worlds_match_on_cpu_and_gpu():
    pytest.importorskip("mujoco_warp")
    from qurie.sim.gpu import GpuWorlds

    spec = task.Spec(cycle_s=5.0, minutes=1.0)
    worlds = sample_worlds(np.random.default_rng(4), 2, Ranges(warm_c=(25.0, 35.0), torque_loss_per_c=0.0116), spec)
    cpu = Worlds(worlds, spec, threads=2)
    gpu = GpuWorlds(worlds, spec, device="cpu")
    try:
        np.testing.assert_allclose(gpu.reset(), cpu.reset(), atol=1e-6)
        rng = np.random.default_rng(6)
        for _ in range(2):
            actions = rng.uniform(-0.6, 0.6, (2, 6))
            want, got = cpu.step(actions), gpu.step(actions)
            np.testing.assert_array_equal(got.lifted, want.lifted)
            np.testing.assert_allclose(got.temps_c, want.temps_c, atol=0.01)
            np.testing.assert_allclose(got.reward, want.reward, atol=2e-3)
        np.testing.assert_allclose(gpu.arrays.actuator_forcerange, cpu.arrays.actuator_forcerange, atol=1e-3)
    finally:
        cpu.close()


def test_the_learning_worlds_and_the_evaluator_read_the_same_loss(tmp_path):
    record = tmp_path / "body.json"
    body.write(record, "servo", {"torque_loss_per_c": 0.009, "measured": ["torque_loss_per_c"]}, "probe")
    profile = quirks.measured(record)
    arm = realistic.real_arm(profile)
    assert profile.torque_loss_per_c == arm.torque_loss_per_c == 0.009
    assert arm.learn_ranges(Ranges()).torque_loss_per_c == 0.009
    spec = task.Spec(minutes=1.0)
    assert {w.torque_loss_per_c for w in realistic.starts(arm, spec, realistic.RealCheck(worlds=3))} == {0.009}
    assert quirks.measured(None).torque_loss_per_c == quirks.SO101_REAL.torque_loss_per_c
    assert realistic.real_arm().torque_loss_per_c == quirks.SO101_REAL.torque_loss_per_c and Ranges().torque_loss_per_c == 0.0
    settings = tune.Settings().with_value("ranges.thermal", (0.8, 1.2))
    assert tune.Settings.from_json(json.loads(json.dumps(settings.to_json()))) == settings


def test_the_profile_loss_reproduces_the_real_lift_failing_near_54_c(motion):
    assert (motion.joint, motion.failed_c, motion.load_kg) == (1, 54.0, 0.2)
    found = derate.failure_c(motion, quirks.SO101_REAL.torque_loss_per_c, scan=(46.0, 62.0))
    assert found is not None and abs(found - motion.failed_c) <= 2.0
    assert derate.worst_lag_deg(motion, 40.0, quirks.SO101_REAL.torque_loss_per_c) < 5.0
    assert derate.failure_c(motion, quirks.MAGNET_LOSS_PER_C, scan=(46.0, 62.0)) is None


def test_the_drive_trend_in_the_run_also_shows_torque_lost_beyond_copper(motion):
    loss = derate.trend_loss(motion)
    assert 0.003 < loss < quirks.SO101_REAL.torque_loss_per_c
    temps, loads = np.array(motion.loads).T
    assert loads[-1] / loads[0] > 1.25 and temps[0] <= 31.0 and temps[-1] >= 53.0
