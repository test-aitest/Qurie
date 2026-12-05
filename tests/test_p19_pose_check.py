import math

import numpy as np
import pytest
from p19_fakes import REAL_RANGES, REAL_REST_DEG, FakeServos, fake_arm, real_calibration, rest_ticks

from qurie.arm import body
from qurie.arm.calibration import RAD_PER_TICK
from qurie.arm.families import FEETECH_STS
from qurie.arm.home_pose import go_to_pose
from qurie.arm.limits import SoftLimits, joint_specs
from qurie.arm.motion import ArmModel
from qurie.arm.pose_check import POSE_RULES, check_pose
from qurie.sim import so101

IDS = (1, 2, 3, 4, 5, 6)
REACHING_DEG = [0, 0, 30, 0, 0, 20]


@pytest.fixture(scope="module")
def model():
    return so101.build(scene=True)


@pytest.fixture(scope="module")
def specs(model):
    return joint_specs(model, so101.JOINTS)


def remember(record, rest_deg=REAL_REST_DEG, registers=REAL_RANGES):
    calibration = real_calibration()
    body.write(record, "fingerprint", body.fingerprint("feetech_sts", {m: 777 for m in IDS}, registers, IDS), "real", "/dev/fake")
    body.write(record, "rest", {"names": list(so101.JOINTS), "ticks": [round(float(t), 1) for t in rest_ticks(calibration, rest_deg)]}, "real", "/dev/fake")


def setup(model, specs, degrees=REAL_REST_DEG, registers=REAL_RANGES, **kwargs):
    calibration = real_calibration()
    servos = FakeServos(registers, rest_ticks(calibration, degrees), **kwargs)
    arm = fake_arm(servos, calibration)
    limits = SoftLimits.fallback(specs, REAL_RANGES, calibration)
    return servos, arm, limits


def gravity(model, flipped=()):
    shape = ArmModel(model, so101.JOINTS)
    calibration = real_calibration()
    signs = np.array([-1.0 if i in flipped else 1.0 for i in range(6)])

    def push(ticks):
        true = calibration.to_radians(ticks) * signs
        return shape.holding_torque(true) * signs / FEETECH_STS.rated_nm * FEETECH_STS.full_load_pct

    return push


def test_the_pose_rules_run_through_the_preflight_runner(model, specs, tmp_path):
    servos, arm, limits = setup(model, specs)
    report = check_pose(arm, model, limits, record=tmp_path / "body.json", at_rest=True, wait=servos.advance)
    assert [check.name for check in report.result.checks] == [rule.name for rule in POSE_RULES]
    assert all(check.stage == "pose" for check in report.result.checks)


def test_todays_rest_is_trusted_with_the_elbow_just_outside_its_range(model, specs, tmp_path):
    record = tmp_path / "body.json"
    remember(record)
    servos, arm, limits = setup(model, specs)
    assert np.degrees(arm.read_radians()[2]) > np.degrees(specs[2].high)
    report = check_pose(arm, model, limits, record=record, at_rest=True, wait=servos.advance)
    for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper"):
        assert report.joint(name).state == "trusted", report.joint(name).reasons
    roll = report.joint("wrist_roll")
    assert roll.state == "unknown" and roll.fix == "go_to_pose"
    assert "cable-safe window" in report.line() and "\n" not in report.line()


def test_a_wrist_roll_turned_by_hand_is_straightened_by_go_to_pose(model, specs, tmp_path):
    stored = list(REAL_REST_DEG)
    stored[4] = 0.0
    record = tmp_path / "body.json"
    remember(record, rest_deg=stored)
    servos, arm, limits = setup(model, specs)
    before = check_pose(arm, model, limits, record=record, at_rest=True, wait=servos.advance)
    roll = before.joint("wrist_roll")
    assert roll.state == "unknown" and roll.fix == "go_to_pose"
    assert any("100° from where it rested" in reason for reason in roll.reasons)
    assert before.blocked == ["wrist_roll"]
    arrival = go_to_pose(arm, np.radians(stored), model, limits, record=record, wait=servos.advance)
    assert arrival.reached, arrival.reason
    assert np.degrees(arm.read_radians()[4]) == pytest.approx(0.0, abs=2.0)
    after = check_pose(arm, model, limits, record=record, wait=servos.advance)
    assert after.ok, after.line()
    assert after.line() == "All 6 joints read as expected."


def test_a_slipped_horn_is_suspect_and_asks_for_a_probe(model, specs, tmp_path):
    record = tmp_path / "body.json"
    remember(record)
    offsets = np.zeros(6)
    offsets[0] = math.radians(30.0) / RAD_PER_TICK
    servos, arm, limits = setup(model, specs, offsets=offsets)
    report = check_pose(arm, model, limits, record=record, at_rest=True, wait=servos.advance)
    pan = report.joint("shoulder_pan")
    assert pan.state == "suspect" and pan.fix == "probe"
    assert "30° from where it rested last time" in pan.reasons[0]
    assert report.line().startswith("The shoulder pan is 30° from where it rested last time. I will probe it again before moving.")


def test_a_swapped_motor_shows_in_the_range_registers(model, specs, tmp_path):
    record = tmp_path / "body.json"
    remember(record)
    swapped = list(REAL_RANGES)
    swapped[2] = (900, 3100)
    servos, arm, limits = setup(model, specs, registers=swapped)
    report = check_pose(arm, model, limits, record=record, at_rest=True, wait=servos.advance)
    elbow = report.joint("elbow_flex")
    assert elbow.state == "suspect" and elbow.fix == "probe"
    assert "range registers changed from 1806–3992 to 900–3100" in elbow.reasons[0]
    assert report.joint("shoulder_pan").state == "trusted"


def test_a_flipped_direction_shows_in_the_gravity_load(model, specs, tmp_path):
    servos, arm, limits = setup(model, specs, degrees=REACHING_DEG, gravity=gravity(model, flipped=(2,)))
    arm.hold_pose(arm.read_radians())
    report = check_pose(arm, model, limits, holding=True, wait=servos.advance)
    elbow = report.joint("elbow_flex")
    assert elbow.state == "suspect"
    assert "holds against gravity the other way" in elbow.reasons[0]


def test_gravity_that_matches_the_model_is_trusted(model, specs):
    servos, arm, limits = setup(model, specs, degrees=REACHING_DEG, gravity=gravity(model))
    arm.hold_pose(arm.read_radians())
    report = check_pose(arm, model, limits, holding=True, wait=servos.advance)
    assert report.joint("elbow_flex").state == "trusted"
    assert report.joint("shoulder_lift").state == "trusted"


def test_a_small_nudge_answers_on_every_joint_and_returns(model, specs):
    servos, arm, limits = setup(model, specs, degrees=REACHING_DEG)
    start = arm.read_radians()
    report = check_pose(arm, model, limits, may_move=True, wait=servos.advance)
    assert next(check for check in report.result.checks if check.name == "small_motion").verdict == "pass"
    assert all(report.joint(name).state == "trusted" for name in so101.JOINTS if name != "wrist_roll")
    assert np.degrees(arm.read_radians()) == pytest.approx(np.degrees(start), abs=0.5)
    moved = np.max(np.abs(np.array(servos.goals) - rest_ticks(real_calibration(), REACHING_DEG)), axis=0) * RAD_PER_TICK
    assert np.degrees(moved) == pytest.approx([2.0] * 6, abs=0.1)


def test_a_motor_that_runs_the_wrong_way_fails_the_nudge_and_holds(model, specs):
    servos, arm, limits = setup(model, specs, degrees=REACHING_DEG, reversed_motors={0})
    report = check_pose(arm, model, limits, may_move=True, wait=servos.advance)
    pan = report.joint("shoulder_pan")
    assert pan.state == "suspect" and "moved the wrong way" in pan.reasons[0]
    assert next(check for check in report.result.checks if check.name == "small_motion").verdict == "block"
    assert arm.powered
