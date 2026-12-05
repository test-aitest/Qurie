import threading

import numpy as np
import pytest

from qurie.arm import body, guard, quirks, setup
from qurie.arm.calibration import Calibration
from qurie.arm.sim_arm import SO101_REAL, SimArm
from qurie.robots import catalog
from qurie.sim import so101


@pytest.fixture(scope="module")
def model():
    return so101.build(scene=True)


def sim(profile=SO101_REAL) -> SimArm:
    return SimArm(seed=2, profile=profile)


def harness(arm, model, tmp_path) -> setup.Setup:
    return setup.Setup(arm, model, tmp_path / "robot" / "body.json")


def leash(arm, halted=lambda: False):
    return guard.Leash(arm, halted, threading.RLock())


def test_connecting_reads_the_arm_and_says_what_it_found_without_moving(model, tmp_path):
    arm = sim()
    found = harness(arm, model, tmp_path)
    assert found.identify().status == "match"
    found.look(lambda seconds: None)
    lines = {line.key: line for line in found.lines}
    assert lines["identify"].text == "Found an SO-101 arm · 6 STS3215 motors"
    assert "Using the usual directions for 6 joints, because the SO-101 follower is assembled the LeRobot way" in lines["lerobot"].text
    assert found.covered == so101.JOINTS and not found.asks
    assert arm.calibration == Calibration.centered()
    assert body.section(found.record, "rest")["names"] == list(so101.JOINTS)
    assert not any(arm.torque_on)
    assert found.needs_motion()
    assert found.view()["robot"]["id"] == "so101" and found.view()["ask"] is None


def test_after_the_first_press_it_nudges_measures_the_delay_reaches_the_start_pose_and_rests(model, tmp_path):
    arm = sim()
    found = harness(arm, model, tmp_path)
    found.identify()
    found.look(lambda seconds: None)
    rest = arm.read_radians()
    assert found.move(leash(arm), arm.advance) == setup.OK
    lines = {line.key: line.text for line in found.lines}
    assert "probe" not in lines
    assert lines["pose"].startswith("Each joint answered a small nudge the right way. The motors trail their goals by ")
    assert lines["start"].startswith("Reached the start pose within ")
    assert lines["record"] == "Back at rest with the motors off. Saved the rest pose and the calibration for this arm"
    assert quirks.timing(found.record, SO101_REAL).measured == ("delay_s", "lag_s")
    assert guard.measured_window(found.record) == pytest.approx(guard.servo_window(SO101_REAL.delay_s, SO101_REAL.lag_s), abs=0.06)
    assert not any(arm.torque_on)
    assert np.degrees(np.abs(arm.read_radians() - rest)).max() <= 3.0
    assert body.turns(found.record)["powered"] is False
    assert not found.needs_motion()


def test_stop_during_the_setup_motion_holds_the_arm_and_sends_nothing_more(model, tmp_path):
    arm = sim()
    found = harness(arm, model, tmp_path)
    found.identify()
    found.look(lambda seconds: None)
    waited = []

    def wait(seconds: float) -> None:
        waited.append(seconds)
        arm.advance(seconds)

    stopped = leash(arm, halted=lambda: sum(waited) > 3.0)
    assert found.move(stopped, wait) == setup.STOPPED
    assert found.lines[-1].text == "Stopped by you. The arm is held where it is"
    assert not found.moving


def test_a_joint_the_probe_cannot_read_becomes_one_question_with_a_picture(model, tmp_path):
    arm = sim()
    found = harness(arm, model, tmp_path)
    found.identify()
    found.look(lambda seconds: None)
    found.asks = [found._ask("shoulder_pan")]
    view = found.view()["ask"]
    assert view["joint"] == "shoulder_pan" and view["words"] == "shoulder pan"
    assert view["turned"][0] - view["start"][0] == pytest.approx(np.radians(20.0))
    found.answer("shoulder_pan", same=False)
    row = body.section(found.record, "orientation")["joints"]["shoulder_pan"]
    assert row["sign"] == -1 and row["sign_from"] == "you" and row["source"] == "you"
    assert arm.calibration.sign[0] == -1 and not found.asks


def test_a_robot_without_a_known_convention_is_probed_where_nothing_covers_it(model, tmp_path):
    arm = sim(profile=None)
    found = harness(arm, model, tmp_path)
    found.identify()
    found.entry = catalog.RobotEntry(**{**found.entry.__dict__, "convention": None})
    found.look(lambda seconds: None)
    assert found.covered == () and found.needs_motion()
