import numpy as np
import pytest

from qurie.arm import body, guard, quirks
from qurie.arm.limits import SoftLimits, joint_specs
from qurie.arm.pose_check import check_pose, fit_step
from qurie.arm.sim_arm import SO101_REAL, SimArm
from qurie.sim import so101

REACHING = np.radians([0, 0, 30, 0, 0, 20])


@pytest.fixture(scope="module")
def model():
    return so101.build(scene=True)


def test_a_step_answer_gives_the_delay_and_the_lag():
    delay, lag = 0.07, 0.083
    samples = [(t, 0.0 if t < delay else 1.0 - np.exp(-(t - delay) / lag)) for t in np.arange(0.01, 0.6, 0.01)]
    found = fit_step(samples, 0.0, 1.0)
    assert found[0] == pytest.approx(delay, abs=0.005) and found[1] == pytest.approx(lag, abs=0.005)


def test_the_small_motion_check_measures_the_servo_timing_and_writes_it_as_measured(model, tmp_path):
    arm = SimArm(seed=1, start_pose=REACHING, profile=SO101_REAL)
    arm.hold_pose(REACHING)
    arm.advance(1.5)
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), arm.read_ranges(), arm.calibration)
    record = tmp_path / "body.json"
    report = check_pose(arm, model, limits, record=record, may_move=True, timing=quirks.timing(None, SO101_REAL))
    motion = next(check for check in report.result.checks if check.name == "small_motion")
    assert motion.verdict == "pass", motion.reason
    servo = body.section(record, "servo")
    assert servo["delay_s"] == pytest.approx(SO101_REAL.delay_s, abs=0.02)
    assert servo["lag_s"] == pytest.approx(SO101_REAL.lag_s, abs=0.025)
    assert set(servo["measured"]) >= {"delay_s", "lag_s"}
    assert "trail their goals by" in motion.reason
    assert guard.measured_window(record) == pytest.approx(guard.servo_window(servo["delay_s"], servo["lag_s"]))
    assert quirks.timing(record, SO101_REAL).measured == ("delay_s", "lag_s")


def test_a_lag_that_was_not_measured_is_not_used(tmp_path):
    record = tmp_path / "body.json"
    body.write(record, "servo", {"lag_s": 0.2, "sag_rad": 0.03, "measured": ["sag_rad"]}, "probe")
    assert guard.measured_window(record) is None
    assert quirks.timing(record).lag_s == quirks.UNMEASURED.lag_s
    assert quirks.timing(record).sag_rad == 0.03
