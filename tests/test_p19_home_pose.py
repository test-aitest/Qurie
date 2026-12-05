import math

import numpy as np
import pytest
from p19_fakes import REAL_RANGES, REAL_REST_DEG, FakeServos, fake_arm, real_calibration, rest_ticks

from qurie.arm import body
from qurie.arm.calibration import RAD_PER_TICK
from qurie.arm.home_pose import go_to_pose
from qurie.arm.limits import SoftLimits, joint_specs
from qurie.arm.motion import ArmModel
from qurie.arm.sim_arm import SimArm
from qurie.sim import so101, task

MATCH_POSE = [0.0, -0.243787, 0.282315, -0.038528, 0.0, 0.35]
POSES = {"start": MATCH_POSE, "rest": so101.FOLDED, "upright": task.UPRIGHT}
LOW_REACH = np.radians([-74.0, 3.0, 27.0, 91.0, -121.0, -5.0])
FAR_REACH = np.radians([41.0, 79.0, -79.0, -38.0, 61.0, 61.0])


@pytest.fixture(scope="module")
def model():
    return so101.build(scene=True)


def real_rest_arm(model, **kwargs):
    calibration = real_calibration()
    servos = FakeServos(REAL_RANGES, rest_ticks(calibration), **kwargs)
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), REAL_RANGES, calibration)
    return servos, fake_arm(servos, calibration), limits


def roll_path(servos, calibration, since=0):
    return np.degrees(calibration.to_radians(np.array(servos.goals[since:]))[:, 4])


def settled_sim(pose):
    arm = SimArm(seed=1, profile=None, start_pose=pose)
    arm.hold_pose(pose)
    arm.advance(1.5)
    return arm


def test_from_todays_rest_to_the_start_pose_on_the_bus(model):
    servos, arm, limits = real_rest_arm(model)
    arrival = go_to_pose(arm, "start", model, limits, poses=POSES, wait=servos.advance)
    assert arrival.reached, arrival.reason
    assert arrival.off_deg <= 2.0
    assert np.degrees(arm.read_radians()) == pytest.approx(np.degrees(MATCH_POSE), abs=2.0)
    roll = roll_path(servos, arm.calibration)
    assert roll[0] == pytest.approx(-100.0, abs=1.5) and roll[-1] == pytest.approx(0.0, abs=0.5)
    assert np.all(np.diff(roll) >= -1e-6)
    steps = np.abs(np.diff(np.array(servos.goals), axis=0)) * RAD_PER_TICK
    assert steps.max() <= math.radians(3.0)
    assert steps.max() / 0.1 <= 0.2 + 1e-6


def test_going_to_rest_releases_only_there_and_marks_the_turns_unknown(model, tmp_path):
    servos, arm, limits = real_rest_arm(model)
    record = tmp_path / "body.json"
    upright = go_to_pose(arm, "upright", model, limits, poses=POSES, release=True, record=record, wait=servos.advance)
    assert upright.reached and not upright.released and arm.powered
    assert body.turns(record)["joints"]["wrist_roll"]["known"] is True
    rest = go_to_pose(arm, "rest", model, limits, poses=POSES, release=True, record=record, wait=servos.advance)
    assert rest.reached and rest.released and not arm.powered
    turns = body.turns(record)
    assert turns["powered"] is False and turns["joints"]["wrist_roll"]["known"] is False
    stored = body.section(record, "rest")
    assert stored["names"] == list(so101.JOINTS)
    assert stored["ticks"] == pytest.approx(arm.read_ticks(), abs=0.1)


def test_the_wrist_roll_turns_the_cable_safe_way_and_never_wraps(model):
    servos, arm, limits = real_rest_arm(model)
    here = np.array(MATCH_POSE)
    here[4] = math.radians(150.0)
    assert go_to_pose(arm, here, model, limits, wait=servos.advance).reached
    since = len(servos.goals)
    target = np.array(here)
    target[4] = math.radians(-170.0)
    arrival = go_to_pose(arm, target, model, limits, wait=servos.advance)
    low, high = np.degrees(limits.window[0][4]), np.degrees(limits.window[1][4])
    roll = roll_path(servos, arm.calibration, since)
    assert arrival.reached
    assert np.all(np.diff(roll) <= 1e-6)
    assert roll.min() >= low - 0.5 and roll.max() <= high + 0.5
    assert roll[-1] == pytest.approx(low, abs=0.5)


def test_a_joint_that_stops_on_the_way_holds_the_arm(model):
    calibration = real_calibration()
    stop = calibration.to_ticks(np.radians([0, 0, 60, 0, 0, 0]))[2]
    stops = [(-math.inf, math.inf)] * 6
    stops[2] = (stop, math.inf)
    servos, arm, limits = real_rest_arm(model, stops=stops)
    arrival = go_to_pose(arm, "start", model, limits, poses=POSES, wait=servos.advance)
    assert not arrival.reached
    assert "elbow flex" in arrival.reason and "held the arm where it is" in arrival.reason
    assert arm.powered
    assert np.degrees(arm._last_goal[2]) == pytest.approx(np.degrees(arm.read_radians()[2]), abs=1.0)


def test_from_todays_rest_to_the_start_pose_in_the_sim(model):
    arm = settled_sim(np.radians(REAL_REST_DEG))
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), arm.read_ranges(), arm.calibration)
    sent = []
    move = arm.move
    arm.move = lambda radians, seconds: (sent.append(np.array(radians)), move(radians, seconds))
    arrival = go_to_pose(arm, "start", model, limits, poses=POSES)
    assert arrival.reached, arrival.reason
    roll = np.degrees(np.array(sent)[:, 4])
    assert roll[0] < -95.0 and roll[-1] == pytest.approx(0.0, abs=0.5)
    assert np.all(np.diff(roll) >= -1e-6)
    assert np.degrees(arm.read_radians()) == pytest.approx(np.degrees(MATCH_POSE), abs=2.0)


def test_a_start_whose_straight_path_dips_into_the_desk_is_reordered(model):
    shape = ArmModel(model, so101.JOINTS)
    assert shape.route_blocked(LOW_REACH, [FAR_REACH])
    arm = settled_sim(LOW_REACH)
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), arm.read_ranges(), arm.calibration)
    sent = []
    move = arm.move
    arm.move = lambda radians, seconds: (sent.append(np.array(radians)), move(radians, seconds))
    arrival = go_to_pose(arm, FAR_REACH, model, limits, poses=POSES)
    assert arrival.reached, arrival.reason
    assert arrival.route == ("raise", "turn", "lower")
    assert min(shape.gap(pose) for pose in sent) > 0.0


def test_a_target_inside_the_desk_is_refused_without_moving(model):
    servos, arm, limits = real_rest_arm(model)
    arrival = go_to_pose(arm, np.radians([0, 95, 0, 0, 0, 0]), model, limits, wait=servos.advance)
    assert not arrival.reached and "desk" in arrival.reason
    assert servos.goals == [] and not arm.powered


def test_a_start_far_outside_the_range_is_refused(model):
    calibration = real_calibration()
    ticks = rest_ticks(calibration)
    ticks[2] += math.radians(30.0) / RAD_PER_TICK
    servos = FakeServos(REAL_RANGES, ticks)
    arm = fake_arm(servos, calibration)
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), REAL_RANGES, calibration)
    arrival = go_to_pose(arm, "start", model, limits, poses=POSES, wait=servos.advance)
    assert not arrival.reached and "elbow flex" in arrival.reason and "past its range" in arrival.reason
    assert servos.goals == []
