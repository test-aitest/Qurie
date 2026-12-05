import json
import math

import numpy as np
import pytest
from p19_fakes import REAL_RANGES, real_calibration

from qurie.arm import body
from qurie.arm.lerobot_calibration import SOURCE, calibration_root, files, import_into, rows
from qurie.arm.limits import MAX_RELATIVE_TARGET_RAD, SoftLimits, joint_specs
from qurie.sim import so101

IDS = (1, 2, 3, 4, 5, 6)
MOTORS = {m: 777 for m in IDS}


@pytest.fixture(scope="module")
def specs():
    return joint_specs(so101.build(scene=True), so101.JOINTS)


def write_calibration(root, joints, robot_type="so101_follower", name="my_arm.json", shift=0, flip=()):
    folder = root / "robots" / robot_type
    folder.mkdir(parents=True, exist_ok=True)
    data = {}
    for index, joint in enumerate(so101.JOINTS):
        if joint not in joints:
            continue
        low, high = REAL_RANGES[index]
        data[joint] = {"id": index + 1, "drive_mode": int(joint in flip), "homing_offset": -100 + index, "range_min": low + shift, "range_max": high + shift}
    path = folder / name
    path.write_text(json.dumps(data, indent=4))
    return path


def test_the_search_order_follows_the_lerobot_environment(tmp_path):
    assert calibration_root({"HF_LEROBOT_CALIBRATION": str(tmp_path / "a")}) == tmp_path / "a"
    assert calibration_root({"HF_LEROBOT_HOME": str(tmp_path / "b")}) == tmp_path / "b" / "calibration"
    assert calibration_root({"HF_HOME": str(tmp_path / "c")}) == tmp_path / "c" / "lerobot" / "calibration"


def test_a_matching_file_is_imported_and_its_joints_skip_the_probe(specs, tmp_path):
    env = {"HF_LEROBOT_CALIBRATION": str(tmp_path / "cal")}
    file = write_calibration(tmp_path / "cal", so101.JOINTS, shift=3, flip=("elbow_flex",))
    assert files("so101_follower", env) == [file]
    record = tmp_path / "robot" / "body.json"
    done = import_into(record, "so101_follower", specs, IDS, MOTORS, REAL_RANGES, env=env)
    assert done.file == file and done.covered == tuple(so101.JOINTS)
    assert "Imported the LeRobot calibration my_arm.json for 6 joints" in done.line
    stored = body.read(record)
    for name in ("fingerprint", "limits", "orientation"):
        assert stored[name]["source"] == SOURCE and stored[name]["file"] == str(file)
    elbow = stored["orientation"]["data"]["joints"]["elbow_flex"]
    assert elbow["sign"] == -1 and elbow["reference"] == SOURCE and elbow["status"] == "ok"
    assert stored["limits"]["data"]["joints"]["shoulder_pan"]["low_ticks"] == REAL_RANGES[0][0] + 3


def test_imported_limits_feed_the_gate_and_keep_the_wrist_roll_cable_window(specs, tmp_path):
    env = {"HF_LEROBOT_CALIBRATION": str(tmp_path / "cal")}
    write_calibration(tmp_path / "cal", so101.JOINTS)
    record = tmp_path / "body.json"
    import_into(record, "so101_follower", specs, IDS, MOTORS, REAL_RANGES, env=env)
    limits = SoftLimits.from_body(record, specs, REAL_RANGES, real_calibration())
    assert limits.sources == [SOURCE] * 6
    assert np.degrees(limits.hard[4]) == pytest.approx(np.degrees([specs[4].low, specs[4].high]), abs=0.01)
    assert np.all(limits.max_step == pytest.approx(MAX_RELATIVE_TARGET_RAD))
    assert MAX_RELATIVE_TARGET_RAD == pytest.approx(math.radians(3.0))


def test_a_file_whose_ranges_do_not_match_the_servos_is_ignored(specs, tmp_path):
    env = {"HF_LEROBOT_CALIBRATION": str(tmp_path / "cal")}
    write_calibration(tmp_path / "cal", so101.JOINTS, shift=40)
    record = tmp_path / "body.json"
    done = import_into(record, "so101_follower", specs, IDS, MOTORS, REAL_RANGES, env=env)
    assert done.file is None and done.covered == ()
    assert done.line.startswith("Ignored the LeRobot calibration my_arm.json: its shoulder pan range")
    assert "\n" not in done.line
    assert not record.exists()


def test_no_file_falls_back_to_probing_every_joint(specs, tmp_path):
    env = {"HF_LEROBOT_CALIBRATION": str(tmp_path / "nothing")}
    done = import_into(tmp_path / "body.json", "so101_follower", specs, IDS, MOTORS, REAL_RANGES, env=env)
    assert done.covered == () and "probe every joint" in done.line


def test_a_partial_file_leaves_the_missing_joints_to_the_probe(specs, tmp_path):
    env = {"HF_LEROBOT_CALIBRATION": str(tmp_path / "cal")}
    write_calibration(tmp_path / "cal", ("shoulder_pan", "shoulder_lift", "elbow_flex"))
    record = tmp_path / "body.json"
    done = import_into(record, "so101_follower", specs, IDS, MOTORS, REAL_RANGES, env=env)
    assert done.covered == ("shoulder_pan", "shoulder_lift", "elbow_flex")
    assert "I will probe the wrist flex, wrist roll, gripper" in done.line
    limits = SoftLimits.from_body(record, specs, REAL_RANGES, real_calibration())
    assert limits.sources == [SOURCE] * 3 + ["registers"] * 3


def test_the_reader_tolerates_missing_optional_fields(tmp_path):
    path = tmp_path / "loose.json"
    path.write_text(json.dumps({"gripper": {"range_min": "1329", "range_max": 2831.0}, "notes": "x"}))
    assert rows(path) == {"gripper": {"id": None, "drive_mode": 0, "homing_offset": 0, "range_min": 1329, "range_max": 2831}}
