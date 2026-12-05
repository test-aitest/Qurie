import json
import math

import numpy as np
import pytest
from p19_fakes import REAL_RANGES, REAL_REST_DEG, real_calibration

from qurie.arm import body
from qurie.arm.calibration import Calibration
from qurie.arm.limits import MAX_RELATIVE_TARGET_RAD, Refused, SoftLimits, cable_window, joint_specs
from qurie.sim import so101

UNSET = [(0, 0)] * 6


@pytest.fixture(scope="module")
def specs():
    return joint_specs(so101.build(scene=True), so101.JOINTS)


def deg(*values: float) -> np.ndarray:
    return np.radians(np.array(values, float))


def test_kinds_come_from_the_model(specs):
    assert [s.kind for s in specs] == ["revolute", "revolute", "revolute", "revolute", "continuous", "gripper"]
    low, high = cable_window(specs[4])
    assert np.degrees([low, high]) == pytest.approx([-157.2, 162.8], abs=0.1)


def test_a_target_past_the_window_is_clipped_with_a_reason(specs):
    limits = SoftLimits.fallback(specs, UNSET, Calibration.centered())
    here = deg(0, 0, 92, 0, 0, 0)
    verdict = limits.check(here, deg(0, 0, 96, 0, 0, 0), seconds=1.0)
    assert verdict.ok
    assert np.degrees(verdict.target[2]) == pytest.approx(np.degrees(specs[2].high) - 3.0, abs=0.01)
    assert verdict.clipped == ("elbow_flex",)
    assert "elbow flex" in verdict.reason


def test_a_jump_past_the_per_step_cap_is_refused(specs):
    limits = SoftLimits.fallback(specs, UNSET, Calibration.centered())
    verdict = limits.check(deg(0, 0, 0, 0, 0, 0), deg(5, 0, 0, 0, 0, 0), seconds=10.0)
    assert not verdict.ok and verdict.target is None
    assert "shoulder pan" in verdict.reason and "max_relative_target" in verdict.reason


def test_moving_too_fast_is_refused_and_a_task_brings_its_own_speed(specs):
    limits = SoftLimits.fallback(specs, UNSET, Calibration.centered())
    here, there = deg(0, 0, 0, 0, 0, 0), deg(0, 2, 0, 0, 0, 0)
    slow = limits.check(here, there, seconds=0.05)
    assert not slow.ok and "0.20 rad/s" in slow.reason and "outside a learned task" in slow.reason
    assert limits.check(here, there, seconds=0.05, max_speed=1.0).ok
    assert limits.check(here, there, seconds=0.5).ok


def test_the_wrist_roll_stays_inside_its_cable_window(specs):
    limits = SoftLimits.fallback(specs, [(0, 0), (0, 0), (0, 0), (0, 0), (0, 4095), (0, 0)], Calibration.centered())
    here = deg(0, 0, 0, 0, 158, 0)
    verdict = limits.check(here, deg(0, 0, 0, 0, 161, 0), seconds=1.0)
    assert np.degrees(verdict.target[4]) == pytest.approx(np.degrees(specs[4].high) - 3.0, abs=0.01)
    assert not limits.check(deg(0, 0, 0, 0, 150, 0), deg(0, 0, 0, 0, 200, 0), seconds=10.0).ok


def test_without_a_probe_the_servo_registers_and_sim_range_are_used(specs, tmp_path):
    calibration = real_calibration()
    limits = SoftLimits.from_body(tmp_path / "body.json", specs, REAL_RANGES, calibration)
    sim = so101.joint_ranges()
    assert limits.sources == ["registers"] * 6
    register_high = np.degrees(calibration.to_radians(np.array([r[1] for r in REAL_RANGES], float)))
    assert np.degrees(limits.hard[2, 1]) == pytest.approx(min(register_high[2], np.degrees(sim[2][1])), abs=0.01)
    assert np.degrees(limits.hard[4]) == pytest.approx([-157.2, 162.8], abs=0.1)


def test_todays_rest_pose_is_a_fine_start_and_the_arm_can_leave_it(specs):
    limits = SoftLimits.fallback(specs, REAL_RANGES, real_calibration())
    rest = deg(*REAL_REST_DEG)
    started = limits.start(rest)
    assert started.ok and "elbow_flex" in started.clipped and "elbow flex" in started.reason
    held = limits.check(rest, rest, seconds=0.1)
    assert held.ok and np.allclose(held.target, rest)
    further = limits.check(rest, rest + deg(0, 0, 2, 0, 0, 0), seconds=0.5)
    assert further.ok and further.target[2] == pytest.approx(rest[2])
    inward = limits.check(rest, rest - deg(0, 0, 2, 0, 0, 0), seconds=0.5)
    assert inward.ok and inward.target[2] == pytest.approx(rest[2] - math.radians(2))


def test_a_reading_far_past_the_range_is_not_a_start(specs):
    limits = SoftLimits.fallback(specs, REAL_RANGES, real_calibration())
    verdict = limits.start(deg(*REAL_REST_DEG) + deg(0, 0, 30, 0, 0, 0))
    assert not verdict.ok and "elbow flex" in verdict.reason


def test_probed_limits_and_the_cap_per_joint_come_from_the_arm_record(specs, tmp_path):
    calibration = Calibration.centered()
    record = tmp_path / "body.json"
    body.write(record, "fingerprint", body.fingerprint("feetech_sts", {}, UNSET, (1, 2, 3, 4, 5, 6)), "sim")
    rows = {"elbow_flex": {"low_ticks": 2048 - 500, "high_ticks": 2048 + 600}}
    body.write_joints(record, "limits", rows, "sim", extra={"guards": {"max_relative_target_rad": {"gripper": math.radians(1.0)}}})
    limits = SoftLimits.from_body(record, specs, UNSET, calibration)
    assert limits.sources[2] == "sim"
    assert limits.hard[2] == pytest.approx([-500 * 2 * math.pi / 4096, 600 * 2 * math.pi / 4096])
    assert limits.max_step[5] == pytest.approx(math.radians(1.0))
    assert limits.max_step[0] == pytest.approx(MAX_RELATIVE_TARGET_RAD)
    assert json.loads(record.read_text())["limits"]["source"] == "sim"


def test_probed_limits_are_dropped_for_a_motor_whose_registers_changed(specs, tmp_path):
    record = tmp_path / "body.json"
    body.write(record, "fingerprint", body.fingerprint("feetech_sts", {}, REAL_RANGES, (1, 2, 3, 4, 5, 6)), "real")
    body.write_joints(record, "limits", {"elbow_flex": {"low_ticks": 2000, "high_ticks": 3000}}, "real")
    swapped = list(REAL_RANGES)
    swapped[2] = (900, 3100)
    limits = SoftLimits.from_body(record, specs, swapped, real_calibration())
    assert limits.sources[2] == "registers"


def test_the_gate_hook_refuses_with_the_same_reason(specs):
    limits = SoftLimits.fallback(specs, UNSET, Calibration.centered())

    class Holding:
        calibration = Calibration.centered()
        _last_goal = np.zeros(6)

        def read_radians(self):
            return np.zeros(6)

    target, speeds = limits.gate(Holding(), deg(1, 0, 0, 0, 0, 0), np.full(6, 5.0))
    assert np.degrees(target[0]) == pytest.approx(1.0)
    assert speeds.max() <= 0.2 / (2 * math.pi / 4096) + 1e-9
    with pytest.raises(Refused, match="max_relative_target"):
        limits.gate(Holding(), deg(10, 0, 0, 0, 0, 0), np.zeros(6))
