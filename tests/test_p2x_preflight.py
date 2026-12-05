import json

import numpy as np
import pytest

from qurie.arm import preflight
from qurie.arm.families import FEETECH_STS
from qurie.arm.sim_arm import SimArm
from qurie.sim import so101, task


@pytest.fixture
def arm():
    made = SimArm(seed=1)
    yield made
    made.close()


def facts_for(arm, **changes):
    base = {"stop_at_c": 55.0, "port": None, "calibration": None, "rest": arm.read_radians(), "joint_ranges": so101.joint_ranges(), "wait": lambda seconds: None}
    return preflight.Facts(arm, **{**base, **changes})


def verdicts(result):
    return {check.name: check.verdict for check in result.checks}


def test_a_cool_resting_arm_with_the_motors_off_passes_every_check_and_gives_its_start_temperatures(arm):
    result = preflight.run(facts_for(arm))
    assert result.passed
    assert [check.name for check in result.checks] == ["port", "motors", "torque", "voltage", "steady", "cool", "calibration", "rest"]
    assert result.start_c == [25.0] * 6


def test_motors_left_on_stop_it_with_a_plain_reason(arm):
    arm.hold_pose(arm.read_radians())
    result = preflight.run(facts_for(arm))
    assert result.failed.name == "torque"
    assert result.failed.reason == "Motors 1, 2, 3, 4, 5 and 6 are on. Fold the arm back and turn the motors off first"


def test_a_start_too_close_to_the_stop_temperature_is_refused(arm):
    result = preflight.run(facts_for(arm, stop_at_c=29.0))
    assert verdicts(result)["cool"] == preflight.BLOCK
    assert "too close to the 29 °C stop" in result.failed.reason


def test_temperatures_still_climbing_are_refused(arm):
    climbing = np.array([[30.0 + 0.2 * i] * 6 for i in range(11)])
    result = preflight.run(facts_for(arm, readings=climbing))
    assert verdicts(result)["steady"] == preflight.BLOCK
    assert result.failed.reason == "Motor 1 warmed 2 °C in 10 s. Let it cool, then try again"


def test_one_sensor_spike_does_not_count_as_a_climb(arm):
    spiky = np.full((11, 6), 30.0)
    spiky[5, 2] = 37.0
    assert verdicts(preflight.run(facts_for(arm, readings=spiky)))["steady"] == preflight.PASS


def test_a_missing_calibration_file_or_rest_pose_is_refused(arm, tmp_path):
    result = preflight.run(facts_for(arm, calibration=tmp_path / "calibration.json", rest=None))
    assert verdicts(result)["calibration"] == preflight.BLOCK
    assert verdicts(result)["rest"] == preflight.BLOCK
    assert result.failed.reason == "No position calibration is saved. Bring the arm into the sim first"


def test_a_rest_pose_a_little_past_the_sim_range_passes_but_not_far_past(arm):
    here = arm.read_radians()
    ranges = [list(r) for r in so101.joint_ranges()]
    ranges[2][1] = float(here[2] - np.radians(0.6))
    assert verdicts(preflight.run(facts_for(arm, joint_ranges=ranges)))["rest"] == preflight.PASS
    ranges[2][1] = float(here[2] - np.radians(2.5))
    result = preflight.run(facts_for(arm, joint_ranges=ranges))
    assert result.failed.reason == "Joint 3 rests 2.5° past the sim's range. Calibrate the arm again"


def test_the_arm_away_from_its_rest_pose_is_refused(arm):
    rest = arm.read_radians() + np.radians([0, 0, 5.0, 0, 0, 0])
    assert preflight.run(facts_for(arm, rest=rest)).failed.reason == "Joint 3 is 5° from where the arm rests. Set it down at rest first"


def test_the_live_run_also_needs_the_measured_delay_and_heat_values_from_this_arm(arm, tmp_path):
    thermal = tmp_path / "thermal.json"
    thermal.write_text(json.dumps({"source": "sim", "port": None, "motors": []}))
    result = preflight.run(facts_for(arm, thermal=thermal), (preflight.ARM, preflight.RUN))
    assert verdicts(result)["delay"] == preflight.BLOCK
    assert verdicts(result)["heat_source"] == preflight.BLOCK
    thermal.write_text(json.dumps({"source": "real", "port": "/dev/cu.usbmodem1", "motors": []}))
    result = preflight.run(facts_for(arm, thermal=thermal, port=None, window_s=0.236), (preflight.ARM, preflight.RUN))
    assert verdicts(result)["delay"] == preflight.PASS
    assert verdicts(result)["heat_source"] == preflight.BLOCK


def test_new_hardware_can_swap_or_add_rules():
    strict = preflight.Rule("cool", lambda f: 1.0, lambda value, f: False, lambda value, f, ok: "Too warm for this arm")
    extra = preflight.Rule("fan", lambda f: True, lambda value, f: value, lambda value, f, ok: "The fan spins")
    rules = preflight.replaced(preflight.RULES, strict, extra)
    assert [rule.name for rule in rules][5] == "cool" and rules[5] is strict
    assert rules[-1] is extra


def test_a_second_run_must_start_within_a_degree_of_the_first():
    assert preflight.same_start([30.0] * 6, [30.5, 29.5, 30.0, 30.0, 31.0, 30.0]).passed
    late = preflight.same_start([30.0] * 6, [30.0, 32.0, 30.0, 30.0, 30.0, 30.0])
    assert not late.passed and late.reason.startswith("Motor 2 starts at 32 °C, +2 °C from the first run")


def judge(**changes):
    spec = task.Spec(cube_kg=changes.pop("kg", 0.2), cycle_s=changes.pop("cycle_s", 10.0))
    return {check.name: check for check in preflight.run(preflight.TaskFacts(spec, FEETECH_STS, **changes), (preflight.TASK,)).checks}


def test_a_200_g_weight_six_times_a_minute_passes_every_task_rule():
    checks = judge()
    assert [check.verdict for check in checks.values()] == [preflight.PASS] * 3
    assert checks["weight"].reason.startswith("The 200 g weight needs ")


def test_a_weight_the_motors_cannot_hold_at_full_reach_is_blocked():
    check = judge(kg=1.0)["weight"]
    assert check.verdict == preflight.BLOCK
    assert check.reason.endswith("over the 80% limit. Try a lighter weight")


def test_a_place_point_out_of_reach_or_under_the_desk_is_blocked():
    far = judge(place=np.array([0.5, 0.0, task.CUBE_HALF]))["reach"]
    assert far.verdict == preflight.BLOCK and far.reason == "The place point 50 cm out and 12 cm up is beyond the arm's reach"
    low = judge(place=np.array([0.3, 0.0, -0.02]))["reach"]
    assert low.verdict == preflight.BLOCK and low.reason == "The place point is below the desk"


def test_lifts_too_fast_for_the_servos_are_blocked():
    check = judge(cycle_s=3.0)["speed"]
    assert check.verdict == preflight.BLOCK
    assert check.reason.startswith("20 lifts a minute needs joints up to ")
