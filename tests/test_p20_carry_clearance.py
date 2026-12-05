import json
from pathlib import Path

import numpy as np
import pytest

from qurie.arm import preflight
from qurie.arm.sim_arm import SimArm
from qurie.heat import plan
from qurie.sim import so101, task

LOG = Path(__file__).parent / "data" / "live-201523.jsonl"
WEIGHT_KG = 0.2
SWING_DIRECTION = np.array([0.0, 1.0, 0.5, -0.5, 0.0, 0.0])
SWING_DEG = 60.0
SWING_PERIOD_S = 4.0


def learned_path() -> list[np.ndarray]:
    rows = [json.loads(line) for line in LOG.read_text().splitlines()]
    return [np.radians(row["expect"]) for row in rows if "expect" in row]


def forward_swing() -> list[np.ndarray]:
    span = SWING_DIRECTION * np.radians(SWING_DEG)
    return [np.array(task.UPRIGHT) + span * (1.0 - np.cos(2.0 * np.pi * t / SWING_PERIOD_S)) / 2.0 for t in np.arange(0.0, 2 * SWING_PERIOD_S, 0.02)]


@pytest.fixture
def arm():
    made = SimArm(seed=1)
    yield made
    made.close()


def carry_rule(arm, path, kg=WEIGHT_KG, size=None) -> preflight.Check:
    facts = preflight.Facts(arm, stop_at_c=55.0, port=None, calibration=None, rest=None, joint_ranges=so101.joint_ranges(), path=path, load_kg=kg, load_size_m=size)
    return preflight.run(facts, (preflight.RUN,), (preflight.CARRY,)).checks[0]


def test_tonights_learned_pick_takes_the_gripper_to_half_a_centimetre_and_points_it_down():
    found = plan.carry_check(plan.carry_model(WEIGHT_KG), learned_path())
    assert found.lowest_m == pytest.approx(0.005, abs=0.001)
    assert found.head_down_deg > plan.HEAD_DOWN_LIMIT_DEG + 30.0
    assert found.low and found.tipped and not found.ok


def test_the_forward_swing_stays_eighteen_centimetres_up_with_the_gripper_raised():
    found = plan.carry_check(plan.carry_model(WEIGHT_KG), forward_swing())
    assert found.lowest_m >= 0.18
    assert found.head_down_deg < 0.0
    assert found.ok


def test_the_run_rule_refuses_the_learned_pick_with_the_weight_attached(arm):
    check = carry_rule(arm, learned_path())
    assert check.verdict == preflight.BLOCK and check.stage == preflight.RUN
    assert check.reason == "With the 200 g weight in the gripper, this motion takes the gripper to 0.5 cm above the desk, under the 12 cm clearance. Take the weight out of the gripper first"


def test_the_run_rule_accepts_the_forward_swing_and_any_motion_without_a_weight(arm):
    assert carry_rule(arm, forward_swing()).verdict == preflight.PASS
    assert carry_rule(arm, learned_path(), kg=0.0).verdict == preflight.PASS


def test_a_known_load_size_sets_the_clearance():
    assert plan.clearance_for() == plan.CARRY_CLEARANCE_M == 0.12
    assert plan.clearance_for(0.03) == pytest.approx(0.03 + plan.CARRY_MARGIN_M)


def test_a_head_pointed_down_is_refused_even_high_above_the_desk(arm):
    high = np.array([0.0, -0.25, -0.25, 1.6, 0.0, task.GRIP_CLOSED])
    down = plan.carry_check(plan.carry_model(WEIGHT_KG), [high])
    assert down.lowest_m > plan.CARRY_CLEARANCE_M and down.tipped
    check = carry_rule(arm, [np.array(task.UPRIGHT), high])
    assert check.verdict == preflight.BLOCK and "° down, past the 45° limit" in check.reason


def test_heat_calibration_with_the_weight_carries_it_in_the_air_on_the_tasks_joint():
    heat = plan.for_task(task.Spec(cube_kg=WEIGHT_KG), 70.0)
    path = plan.dense([np.array(pose) for pose in heat.cycle])
    found = plan.carry_check(plan.carry_model(WEIGHT_KG), path)
    assert found.ok and found.lowest_m >= plan.CARRY_CLEARANCE_M
    assert heat.weight_joint == so101.JOINTS.index("shoulder_lift")
    without = plan.for_task(task.Spec(cube_kg=0.0), 70.0)
    assert plan.carry_check(plan.carry_model(0.0), plan.dense([np.array(p) for p in without.cycle])).lowest_m < plan.CARRY_CLEARANCE_M
