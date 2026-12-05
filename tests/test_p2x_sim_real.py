import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from qurie.arm import body, sim_arm
from qurie.arm.arm import STEADY_READINGS
from qurie.arm.sim_arm import SO101_REAL, SimArm, load_profile, profile_from_env
from qurie.arm.sim_servos import CURRENT_A_PER_TICK
from qurie.heat import plan
from qurie.settings import Settings
from qurie.sim import so101, task

MOVES = [json.loads(line) for line in (Path(__file__).parent / "data" / "real_arm_moves.jsonl").read_text().splitlines()]
MOVING = [1, 2, 3, 5]


def replayed() -> tuple[np.ndarray, np.ndarray]:
    expect = np.radians([row["expect"] for row in MOVES])
    measured = np.radians([row["q"] for row in MOVES])
    arm = SimArm(seed=1, start_pose=expect[0], profile=SO101_REAL)
    arm.hold_pose(expect[0])
    arm.advance(1.0)
    seen = []
    for goal in expect:
        arm.hold_pose(goal)
        arm.advance(0.02)
        seen.append(arm.read_radians())
    return np.degrees(np.array(seen) - measured), expect


def test_the_realistic_arm_follows_a_real_run_within_a_degree():
    error, _ = replayed()
    rms = np.sqrt(np.mean(error**2, axis=0))
    assert np.sqrt(np.mean(error[:, MOVING] ** 2)) <= 1.2
    assert rms.max() <= 1.5
    assert np.percentile(np.abs(error[:, MOVING]), 95) <= 2.5


def test_a_command_starts_late_and_is_half_way_after_the_real_lag():
    arm = SimArm(seed=0, start_pose=np.array(task.UPRIGHT), profile=SO101_REAL)
    arm.hold_pose(np.array(task.UPRIGHT))
    arm.advance(1.0)
    start = arm.read_radians()[4]
    arm.hold_pose(np.array(task.UPRIGHT) + np.radians([0, 0, 0, 0, 10, 0]))
    path = []
    for _ in range(30):
        arm.advance(0.01)
        path.append(np.degrees(arm.read_radians()[4] - start))
    path = np.array(path)
    first = (np.argmax(path > 0.2) + 1) * 0.01
    half = (np.argmax(path >= 5.0) + 1) * 0.01
    assert 0.07 <= first <= 0.1
    assert 0.12 <= half <= 0.16


def test_gravity_sags_the_held_pose_by_about_two_degrees():
    held = np.array(plan.for_task(task.Spec(cube_kg=0.2), 70.0).cycle[3])
    arm = SimArm(seed=0, start_pose=held, profile=SO101_REAL)
    arm.attach_load(0.2)
    arm.hold_pose(held)
    arm.advance(2.0)
    sag = np.degrees(np.abs(arm.read_radians() - held))
    assert 1.0 <= sag[1:4].max() <= np.degrees(SO101_REAL.sag_max_rad) + 0.2
    stiff = SimArm(seed=0, start_pose=held)
    stiff.attach_load(0.2)
    stiff.hold_pose(held)
    stiff.advance(2.0)
    assert np.degrees(np.abs(stiff.read_radians() - held)).max() < 0.5


def test_a_still_hold_reads_about_zero_amps_and_moving_reads_current():
    heat = plan.for_task(task.Spec(cube_kg=0.2), 70.0)
    held = np.array(heat.cycle[3])
    arm = SimArm(seed=0, start_pose=held, profile=SO101_REAL)
    arm.attach_load(0.2)
    arm.hold_pose(held)
    arm.advance(2.0)
    still = []
    for _ in range(20):
        arm.advance(0.1)
        still.append(arm.read_health().current_a)
    assert np.max(still) <= SO101_REAL.current_step_a + 1e-9
    arm = SimArm(seed=0, start_pose=np.array(heat.rest), profile=SO101_REAL)
    arm.attach_load(0.2)
    arm.hold_pose(np.array(heat.rest))
    arm.advance(1.0)
    moving = []
    for step in range(int(heat.cycle_s / 0.02)):
        arm.hold_pose(plan.warm_pose(heat, step * 0.02))
        arm.advance(0.02)
        if step % 5 == 0:
            moving.append(arm.read_health().current_a)
    moving = np.array(moving)
    assert moving[:, heat.weight_joint].mean() > 3 * SO101_REAL.current_step_a
    assert np.allclose(moving / SO101_REAL.current_step_a, np.round(moving / SO101_REAL.current_step_a))


def test_the_steady_read_removes_single_temperature_spikes():
    arm = SimArm(seed=5, profile=SO101_REAL)
    truth = np.round(np.array(arm.winding_c()))
    raw = np.array([[p.temperature_c for p in arm.read_present()] for _ in range(3000)])
    steady = np.array([arm.read_health().temperature_c for _ in range(3000)])[STEADY_READINGS:]
    assert (raw - truth >= 2).sum() >= 15
    assert np.abs(steady - truth).max() == 0


def test_idle_power_warms_the_motors_about_two_degrees_over_minutes():
    arm = SimArm(seed=0, room_c=22.0, profile=replace(SO101_REAL, cold_start=True))
    assert np.allclose(arm.winding_c(), 22.0)
    arm.advance(SO101_REAL.idle_tau_s)
    rise = np.array(arm.winding_c()) - 22.0
    assert np.allclose(rise, np.array(SO101_REAL.idle_rise_c) * (1 - np.exp(-1)), atol=0.01)
    assert max(SO101_REAL.idle_rise_c) <= 3.0
    assert 300.0 <= SO101_REAL.idle_tau_s <= 600.0
    warm = SimArm(seed=0, room_c=22.0, profile=SO101_REAL)
    assert np.allclose(warm.winding_c(), 22.0 + np.array(SO101_REAL.idle_rise_c))


def test_the_realistic_arm_reports_twelve_volts_and_one_degree_steps():
    arm = SimArm(seed=0, profile=SO101_REAL)
    health = arm.read_health()
    assert min(health.voltage_v) == pytest.approx(12.0)
    assert all(float(t).is_integer() for t in health.temperature_c)


def test_the_default_sim_arm_stays_as_it_was(monkeypatch):
    monkeypatch.delenv("QURIE_ARM", raising=False)
    arm = SimArm(seed=0)
    assert arm.profile is None
    arm.hold_pose(np.array(so101.FOLDED))
    arm.advance(0.5)
    force = np.abs(arm.data.actuator_force[arm.handles.actuators])
    expected = force / np.array([s.kt_nm_per_a for s in arm.servos])
    assert np.allclose(arm.read_health().current_a, expected, atol=CURRENT_A_PER_TICK)


def test_sim_real_reads_the_arm_record_over_the_so101_values(monkeypatch, tmp_path):
    monkeypatch.setenv("QURIE_HOME", str(tmp_path))
    monkeypatch.delenv("QURIE_ARM", raising=False)
    assert profile_from_env() is None
    monkeypatch.setenv("QURIE_ARM", "sim-real")
    assert Settings.from_env().arm == "sim-real"
    assert profile_from_env() == SO101_REAL
    record = body.path_for(Settings.from_env())
    body.write(record, "servo", {"lag_s": 0.1, "sag_rad": SO101_REAL.sag_max_rad / 2, "measured": ["lag_s", "sag_rad"]}, "test")
    measured = profile_from_env()
    assert measured.lag_s == 0.1 and measured.delay_s == SO101_REAL.delay_s
    assert measured.sag_rad_per_nm == pytest.approx(tuple(v / 2 for v in SO101_REAL.sag_rad_per_nm))
    assert measured.idle_rise_c == SO101_REAL.idle_rise_c
    robot = record.parent
    motors = [{"joint": name, "fitted": name == "elbow_flex", "rth_k_per_w": 7.0, "cth_j_per_k": 40.0} for name in so101.JOINTS]
    (robot / "thermal.json").write_text(json.dumps({"motors": motors}))
    arm = SimArm(seed=0)
    assert arm.profile == measured
    assert arm.servos[2].rth_k_per_w == 7.0 and arm.servos[2].cth_j_per_k == 40.0
    assert arm.servos[1] == so101.DEFAULT_SERVOS[1]


def test_the_so101_values_live_in_one_data_file():
    assert load_profile(sim_arm.SO101_FILE) == SO101_REAL
    data = json.loads(sim_arm.SO101_FILE.read_text())
    assert data["measured_from"] and data["delay_s"] == SO101_REAL.delay_s
