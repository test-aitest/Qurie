import json
import os
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from qurie.arm import body
from qurie.arm.sim_arm import SO101_REAL
from qurie.heat import fit
from qurie.learn import realistic
from qurie.learn.ppo import Policy, PPOConfig
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE, Ranges, Worlds, sample_worlds, stiffness, world_arrays

ONE_WORLD = task.Spec(minutes=1.0)


def soft_layout(sag_rad_per_nm) -> task.Layout:
    layout = task.build()
    arrays = world_arrays(layout.model, so101.DEFAULT_SERVOS, [task.World(sag_rad_per_nm=tuple(sag_rad_per_nm))])
    layout.model.actuator_gainprm[:] = arrays.actuator_gainprm[0]
    return layout


def held_sag(sag_rad_per_nm, point=(0.24, 0.0, 0.116)) -> tuple[np.ndarray, np.ndarray]:
    layout = soft_layout(sag_rad_per_nm)
    model, data = layout.model, mujoco.MjData(layout.model)
    pose = task.pose_at(layout.arm, np.array(point), 0.5, task.GRIP_CLOSED)
    data.qpos[layout.qpos] = pose
    data.ctrl[:] = pose
    for _ in range(800):
        mujoco.mj_step(model, data)
    return data.qpos[layout.qpos] - pose, data.qfrc_bias[layout.qvel]


def step_timing(delay_s: float, size_deg: float = 10.0) -> tuple[float, float]:
    layout = soft_layout(SO101_REAL.sag_rad_per_nm)
    model, data = layout.model, mujoco.MjData(layout.model)
    dt = model.opt.timestep
    data.qpos[layout.qpos] = task.UPRIGHT
    data.ctrl[:] = task.UPRIGHT
    for _ in range(600):
        mujoco.mj_step(model, data)
    start = float(data.qpos[layout.qpos[2]])
    goal = data.ctrl.copy()
    goal[2] += np.radians(size_deg)
    wait = round(delay_s / dt)
    first = half = None
    for tick in range(1, 400):
        if tick > wait:
            data.ctrl[:] = goal
        mujoco.mj_step(model, data)
        moved = abs(np.degrees(float(data.qpos[layout.qpos[2]]) - start))
        if first is None and moved >= 0.088:
            first = tick * dt
        if half is None and moved >= size_deg / 2:
            half = tick * dt
    return first, half


def test_a_soft_servo_sags_by_the_measured_compliance():
    error, torque = held_sag(SO101_REAL.sag_rad_per_nm)
    for joint in (1, 2):
        assert error[joint] / -torque[joint] == pytest.approx(SO101_REAL.sag_rad_per_nm[joint], rel=0.1)
    assert error[3] / -torque[3] > 0.0
    stiff, _ = held_sag((0.0,) * 6)
    assert np.abs(np.degrees(stiff[1:4])).max() < 0.1
    assert stiffness(so101.ServoThermal(), 0.0) == 1.0


def test_the_learning_worlds_read_the_measured_delay_and_sag():
    assert Ranges().delay_s == (SO101_REAL.delay_s, SO101_REAL.delay_s + SO101_REAL.lag_s)
    assert Ranges().sag_rad_per_nm == SO101_REAL.sag_rad_per_nm
    first, half = step_timing(SO101_REAL.delay_s)
    assert SO101_REAL.delay_s <= first <= SO101_REAL.delay_s + 0.02
    assert 0.12 <= half <= 0.16
    assert step_timing(Ranges().delay_s[1])[1] <= 0.22


def test_learning_worlds_draw_the_quirks_and_warm_starts():
    worlds = sample_worlds(np.random.default_rng(1), 200, Ranges(), task.Spec())
    low, high = Ranges().delay_s
    assert all(low <= w.delay_s <= high for w in worlds)
    shares = np.array([w.sag_rad_per_nm[2] / SO101_REAL.sag_rad_per_nm[2] for w in worlds])
    assert shares.min() >= 0.75 and shares.max() <= 1.25
    for w in worlds:
        ratio = np.array(w.sag_rad_per_nm) / np.maximum(np.array(SO101_REAL.sag_rad_per_nm), 1e-12)
        assert np.ptp(ratio[np.array(SO101_REAL.sag_rad_per_nm) > 0]) < 1e-9
    warms = np.array([w.warm_c for w in worlds])
    assert warms.shape == (200, 6) and warms.min() >= 0.0 and warms.max() <= 15.0 and warms.std() > 3.0


def test_a_world_starts_at_room_plus_its_warm_start():
    worlds = Worlds([task.World(room_c=22.0, warm_c=(13.0,) * 6), task.World(room_c=30.0, warm_c=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0))], ONE_WORLD, threads=1)
    obs = worlds.reset()
    np.testing.assert_allclose(worlds.temps()[0], 35.0)
    np.testing.assert_allclose(worlds.temps()[1], [30.0, 31.0, 32.0, 33.0, 34.0, 35.0])
    np.testing.assert_allclose(obs[:, 7], [(22.0 - 25.0) / 10.0, (30.0 - 25.0) / 10.0], atol=1e-6)
    worlds.reset(warm_k=np.full((2, 6), 20.0))
    np.testing.assert_allclose(worlds.temps()[0], 42.0)
    worlds.close()


def test_a_warmer_motor_ambient_keeps_the_motors_warmer_but_the_policy_sees_the_room():
    plain = Worlds([task.World(room_c=22.0, warm_c=(11.0,) * 6)], ONE_WORLD, threads=1)
    warm = Worlds([task.World(room_c=22.0, warm_c=(11.0,) * 6, ambient_c=11.0)], ONE_WORLD, threads=1)
    actions = np.zeros((1, ACTION_SIZE))
    np.testing.assert_allclose(plain.reset(), warm.reset(), atol=1e-6)
    for _ in range(24):
        cooled = plain.step(actions)
        kept = warm.step(actions)
    assert (kept.temps_c[0] > cooled.temps_c[0] + 2.0).all()
    assert kept.obs[0, 7] == pytest.approx(cooled.obs[0, 7])
    plain.close()
    warm.close()


def test_gpu_worlds_match_cpu_worlds_with_the_real_arm_quirks():
    pytest.importorskip("mujoco_warp")
    from qurie.sim.gpu import GpuWorlds

    spec = task.Spec()
    worlds = sample_worlds(np.random.default_rng(7), 3, Ranges(ambient_c=(2.0, 9.0), warm_c=(5.0, 15.0)), spec)
    assert len({round(w.delay_s / 0.005) for w in worlds}) > 1
    cpu = Worlds(worlds, spec, threads=3)
    gpu = GpuWorlds(worlds, spec, device="cpu")
    np.testing.assert_allclose(gpu.reset(), cpu.reset(), atol=1e-6)
    rng = np.random.default_rng(9)
    for _ in range(2):
        actions = rng.uniform(-0.6, 0.6, (3, 6))
        want = cpu.step(actions)
        got = gpu.step(actions)
        np.testing.assert_array_equal(got.lifted, want.lifted)
        np.testing.assert_allclose(got.temps_c, want.temps_c, atol=0.01)
        np.testing.assert_allclose(got.reward, want.reward, atol=2e-3)
        np.testing.assert_allclose(got.obs, want.obs, atol=1e-3)
    np.testing.assert_allclose(gpu.peak_c, cpu.peak_c, atol=0.01)
    cpu.close()


def thermal_file(tmp_path, placeholder=True) -> str:
    path = tmp_path / fit.THERMAL_FILE
    motors = [
        {"joint": "shoulder_lift", "fitted": True, "rth_k_per_w": 11.0, "cth_j_per_k": 54.0, "room_c": 30.0},
        {"joint": "elbow_flex", "fitted": True, "rth_k_per_w": 13.0, "cth_j_per_k": 64.0, "room_c": 32.0},
    ]
    path.write_text(json.dumps({"placeholder": placeholder, "room_c": 22.0, "motors": motors}))
    return path


def test_the_real_arm_reads_heat_values_from_the_thermal_file_and_quirks_from_the_arm_data(tmp_path):
    arm = realistic.real_arm(thermal=thermal_file(tmp_path))
    assert arm.heat_source == "placeholder"
    assert arm.servos[1].rth_k_per_w == 11.0 and arm.servos[2].cth_j_per_k == 64.0
    assert arm.servos[0] == so101.DEFAULT_SERVOS[0]
    assert arm.ambient_c == 9.0
    assert arm.start_rise_c == SO101_REAL.idle_rise_c
    assert arm.delay_s == Ranges().delay_s and arm.sag_rad_per_nm == SO101_REAL.sag_rad_per_nm
    assert realistic.real_arm(thermal=thermal_file(tmp_path, placeholder=False)).heat_source == "measured"
    saved = json.loads((tmp_path / fit.THERMAL_FILE).read_text())
    (tmp_path / fit.THERMAL_FILE).write_text(json.dumps({**saved, "source": "sim"}))
    assert realistic.real_arm(thermal=tmp_path / fit.THERMAL_FILE).heat_source == "placeholder"
    assert realistic.real_arm().heat_source == "generic"
    learn = arm.learn_ranges(Ranges())
    assert learn.ambient_c == (9.0, 9.0) and learn.delay_s == arm.delay_s
    generic = arm.generic()
    assert generic.ambient_c == 0.0 and generic.servos == so101.DEFAULT_SERVOS and generic.delay_s == arm.delay_s


def test_measured_servo_values_in_the_arm_record_replace_the_profile_defaults(tmp_path):
    record = tmp_path / body.BODY_FILE
    assert realistic.arm_profile(record) == SO101_REAL
    body.write(record, "servo", {"lag_s": 0.1, "sag_rad": SO101_REAL.sag_max_rad / 2, "noise_rad": 0.001, "measured": ["sag_rad", "noise_rad"]}, "probe")
    found = realistic.arm_profile(record)
    assert found.lag_s == SO101_REAL.lag_s
    assert found.sag_rad_per_nm[2] == pytest.approx(SO101_REAL.sag_rad_per_nm[2] / 2)
    arm = realistic.real_arm(found)
    assert arm.sag_rad_per_nm == found.sag_rad_per_nm
    assert arm.learn_ranges(Ranges()).sag_rad_per_nm == found.sag_rad_per_nm


def test_before_and_after_get_the_same_matched_starts(tmp_path):
    arm = realistic.real_arm(thermal=thermal_file(tmp_path))
    check = realistic.RealCheck(worlds=30)
    one = realistic.starts(arm, task.Spec(), check)
    two = realistic.starts(arm.generic(), task.Spec(), check)
    assert [(w.room_c, w.delay_s, w.warm_c) for w in one] == [(w.room_c, w.delay_s, w.warm_c) for w in two]
    assert all(20.0 <= w.room_c <= 30.0 for w in one)
    assert {w.warm_c for w in one} == {SO101_REAL.idle_rise_c}


def test_the_realistic_check_is_the_same_every_time_and_uses_the_robot_stop(tmp_path):
    policy = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())
    check = realistic.RealCheck(worlds=4, threads=2)
    arm = realistic.real_arm(thermal=thermal_file(tmp_path))
    one = realistic.evaluate(policy, replace(ONE_WORLD, stop_at_c=55.0), arm, check)
    two = realistic.evaluate(policy, replace(ONE_WORLD, stop_at_c=55.0), arm, check)
    assert one.cycles == two.cycles and one.peak_c == two.peak_c
    assert one.of_cycles == ONE_WORLD.cycles and one.worlds == 4
    assert one.stop_c == 55.0 and one.heat_source == "placeholder" and one.peak_joint in so101.JOINTS
    hot = realistic.evaluate(policy, replace(ONE_WORLD, stop_at_c=21.0), realistic.real_arm(), check)
    assert hot.stopped == 4 and not hot.passed and hot.first_stop_min is not None


def test_a_paired_sim_comparison_reports_intervals_and_differences(tmp_path):
    arm = realistic.real_arm(thermal=thermal_file(tmp_path))
    one = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())
    report = realistic.compare_policies(one, one, ONE_WORLD, arm, realistic.RealCheck(worlds=6, threads=2))
    assert report.pairs == 6 and report.where == "sim"
    assert report.difference["cycles"].mean == 0.0 and report.difference["peak_c"].mean == pytest.approx(0.0)
    assert report.before["cycles"].n == 6 and report.before["held"].known
    assert len(report.lines()) == 5 and all("after − before" in line for line in report.lines())


def real_trials() -> dict:
    trials = []
    for order, (side, cycles, peak) in enumerate([("before", 300, 58.0), ("after", 350, 52.0), ("before", 320, 57.0), ("after", 355, 51.0)], 1):
        times = [0.0, 600.0, 1200.0]
        temps = [[24.0] * 6, [24.0, 40.0, 45.0, 35.0, 24.0, 30.0], [24.0, 45.0, peak, 40.0, 24.0, 33.0]]
        trials.append({"order": order, "side": side, "room_c": 23.0, "start_c": [24.0] * 6, "cycles": cycles, "held": cycles > 340, "stopped_at_min": None, "minutes": 20.0, "peak_c": peak, "times_s": times, "temps_c": temps})
    return {"format": realistic.TRIALS_FORMAT, "trials": trials}


def test_a_few_alternating_real_trials_get_the_same_summary_with_wide_intervals():
    found = realistic.read_trials(real_trials())
    report = realistic.real_report(found)
    assert report.where == "real" and report.pairs == 2
    assert report.difference["cycles"].mean == pytest.approx(42.5)
    wide = report.difference["cycles"]
    assert wide.known and wide.high - wide.low > 50.0
    assert report.before["held"].low == pytest.approx(0.0) and report.before["held"].high > 0.6
    with pytest.raises(ValueError):
        realistic.read_trials({"format": "other", "trials": []})


def test_sim_to_real_agreement_gives_curve_errors_and_rank_agreement(tmp_path):
    arm = realistic.real_arm(thermal=thermal_file(tmp_path))
    found = realistic.read_trials(real_trials())
    policy = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())
    sim = realistic.compare_policies(policy, policy, ONE_WORLD, arm, realistic.RealCheck(worlds=2, threads=1))
    short = task.Spec(minutes=20.0)
    result = realistic.agreement(found[:1], {"before": policy, "after": policy}, short, arm, sim)
    trial = result["trials"][0]
    assert trial["samples"] == 18 and trial["rmse_c"] >= 0.0 and trial["max_c"] >= trial["rmse_c"]
    assert set(result["rank"]) == {"tau", "agree", "sim_order", "real_order"}
    exact = realistic.Trial("before", 1, 23.0, (24.0,) * 6, 0, False, False, None, 20.0, 30.0, "", (0.0, 600.0), ((24.0,) * 6, (30.0,) * 6))
    assert realistic.curve_error(exact, exact) == {"rmse_c": 0.0, "max_c": 0.0, "samples": 12}


def test_the_sim_worlds_keep_to_the_cpu_thread_cap(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    capped = Worlds([task.World()] * 6, ONE_WORLD)
    assert capped.threads == 2
    capped.close()
    monkeypatch.delenv("OMP_NUM_THREADS")
    free = Worlds([task.World()] * 6, ONE_WORLD)
    assert free.threads == min(6, os.cpu_count() or 4)
    free.close()
