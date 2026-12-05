import json
from pathlib import Path

import numpy as np
import pytest

from qurie.arm import body
from qurie.arm.home_pose import go_to_pose
from qurie.arm.limits import SoftLimits, joint_specs
from qurie.arm.motion import ArmModel
from qurie.arm.probe import CARRY_END, PARTIAL, probe
from qurie.arm.sim_arm import SimArm
from qurie.heat import plan
from qurie.sim import so101, task

WEIGHT = plan.Carrying(0.2)
LOG = Path(__file__).parent / "data" / "live-201523.jsonl"
SWING_REACH = np.array(task.UPRIGHT) + np.array([0.0, 1.0, 0.5, -0.5, 0.0, 0.0]) * np.radians(60.0)


@pytest.fixture(scope="module")
def model():
    return so101.build(scene=True)


def tonights_lowest_pose() -> np.ndarray:
    rows = [json.loads(line) for line in LOG.read_text().splitlines()]
    path = [np.radians(row["expect"]) for row in rows if "expect" in row]
    return path[plan.carry_check(plan.carry_model(0.2), path).lowest_at]


class Recorded(SimArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sent: list[np.ndarray] = []

    def move(self, radians, seconds):
        self.sent.append(np.array(radians, float))
        super().move(radians, seconds)

    def hold_pose(self, radians):
        self.sent.append(np.array(radians, float))
        super().hold_pose(radians)


def settled(pose) -> Recorded:
    arm = Recorded(seed=1, profile=None, start_pose=np.array(pose, float))
    arm.hold_pose(np.array(pose, float))
    arm.advance(1.0)
    arm.sent.clear()
    return arm


def keeps_clear(sent: list[np.ndarray], start: np.ndarray) -> bool:
    floor = WEIGHT.floor(start)
    return not any(WEIGHT.breaks(pose, floor) for pose in sent)


def test_tonights_lowest_pose_is_a_refused_target_with_the_weight_attached(model):
    arm = settled(task.UPRIGHT)
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), arm.read_ranges(), arm.calibration)
    arrival = go_to_pose(arm, tonights_lowest_pose(), model, limits, carry=WEIGHT)
    assert not arrival.reached
    assert arrival.reason.startswith("With the 200 g weight in the gripper, the target pose would take the gripper under 12 cm above the desk")
    assert arm.sent == []


def test_a_route_with_the_weight_attached_never_takes_it_under_the_clearance(model):
    arm = settled(task.UPRIGHT)
    start = arm.read_radians()
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), arm.read_ranges(), arm.calibration)
    arrival = go_to_pose(arm, SWING_REACH, model, limits, carry=WEIGHT)
    assert arrival.reached, arrival.reason
    assert keeps_clear(arm.sent, start)
    assert min(plan.clearance(0.2).measure(pose)[0] for pose in arm.sent) >= 0.18


def test_the_arm_model_blocks_the_first_pose_under_the_clearance(model):
    shape = ArmModel(model, so101.JOINTS, WEIGHT)
    low = tonights_lowest_pose()
    path = plan.approach(np.array(task.UPRIGHT), low, step=np.radians(2.0))
    blocked = shape.first_blocked(np.array(task.UPRIGHT), path)
    assert blocked is not None and blocked < len(path) - 1
    assert plan.clearance(0.2).measure(path[blocked])[0] < plan.CARRY_CLEARANCE_M or plan.clearance(0.2).measure(path[blocked])[1] > plan.HEAD_DOWN_LIMIT_DEG
    assert ArmModel(model, so101.JOINTS).first_blocked(np.array(task.UPRIGHT), path[: blocked + 1]) is None


def test_a_probe_with_the_weight_attached_sweeps_only_where_it_stays_clear(model, tmp_path):
    arm = settled(task.UPRIGHT)
    start = arm.read_radians()
    result = probe(arm, model, so101.JOINTS, only=["shoulder_lift", "elbow_flex", "wrist_flex"], carry=WEIGHT)
    assert result.halted is None
    assert keeps_clear(arm.sent, start)
    assert result.partial
    assert all(CARRY_END in result.joint(name).ends for name in result.partial)
    assert result.line().startswith("Checked the joints where the 200 g weight stays clear of the desk; the rest uses the motors' own limits for now")
    record = tmp_path / "body.json"
    result.save(record)
    rows = body.section(record, "limits")["joints"]
    assert all(rows[name]["partial"] == PARTIAL for name in result.partial)
    assert np.degrees(np.abs(arm.read_radians() - start)).max() <= 1.0
