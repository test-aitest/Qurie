import time
from dataclasses import replace

import numpy as np
import pytest
from conftest import TASK

from qurie.arm import home
from qurie.arm.sim_arm import SimArm
from qurie.robots import store
from qurie.server import session as session_module
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import so101


class ShoulderThatStops(SimArm):
    stuck = False

    def move(self, radians, seconds):
        goal = np.array(radians, float)
        if self.stuck:
            goal[1] = self.read_radians()[1]
        super().move(goal, seconds)


@pytest.fixture
def session(settings):
    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    made = Session(quiet, Hub())
    yield made
    made.close()


def wait_for(check, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.005)
    raise AssertionError("It did not happen in time")


def stop_heat_calibration(session: Session) -> None:
    session.act("send", {"text": TASK})
    session.worker.join(timeout=60)
    assert session.snapshot()["crew"]["done"]
    session.act("start_test", {})
    wait_for(lambda: session.heat.started and not session.heat.route and session.heat.clock >= 20)
    session.act("stop", {})
    session.worker.join(timeout=10)
    assert session.snapshot()["stage"] == "tstopped"


def test_fold_back_retraces_the_trail_to_where_the_arm_rested_then_turns_the_motors_off(session):
    with pytest.raises(ValueError):
        session.act("release_arm", {})
    stop_heat_calibration(session)
    start = session.trail.start.copy()
    assert np.allclose(start, so101.FOLDED, atol=0.01)
    assert len(session.trail.points) > 3
    assert np.max(np.abs(session.arm.read_radians() - start)) > np.radians(60)
    assert session.snapshot()["fold"] is None

    session.act("fold_back", {})
    assert session.snapshot()["fold"]["state"] == "run"
    with pytest.raises(ValueError):
        session.act("release_arm", {})
    assert any(session.arm.torque_on)
    session.worker.join(timeout=60)

    state = session.snapshot()
    assert state["stage"] == "tstopped"
    assert state["fold"] == {"state": "done", "detail": "", "done_share": 1.0, "left_s": 0.0}
    assert not any(session.arm.torque_on)
    assert np.max(np.abs(session.arm.read_radians() - start)) <= home.REST_RAD


def test_stop_during_the_fold_holds_the_arm_and_resume_starts_heat_calibration_again(session):
    stop_heat_calibration(session)
    stopped_heat = session.heat
    session.act("fold_back", {})
    wait_for(lambda: session.fold.done_share > 0.2)
    session.act("stop", {})
    session.worker.join(timeout=10)

    state = session.snapshot()
    assert state["stage"] == "tstopped"
    assert state["fold"]["state"] == "stopped"
    assert 0.2 < state["fold"]["done_share"] < 1.0
    assert all(session.arm.torque_on)
    held = session.arm.read_radians()
    time.sleep(0.3)
    assert np.max(np.abs(session.arm.read_radians() - held)) < np.radians(1.0)

    session.act("resume", {})
    state = session.snapshot()
    assert state["stage"] == "test"
    assert state["fold"] is None
    assert session.heat is not stopped_heat
    session.act("stop", {})
    session.worker.join(timeout=10)
    assert session.snapshot()["fold"] is None


def test_a_joint_that_does_not_follow_holds_the_arm_until_the_motors_are_turned_off(session, monkeypatch):
    monkeypatch.setattr(session_module, "SimArm", ShoulderThatStops)
    stop_heat_calibration(session)
    session.arm.stuck = True
    session.act("fold_back", {})
    session.worker.join(timeout=60)

    state = session.snapshot()
    assert state["fold"]["state"] == "stuck"
    assert state["fold"]["detail"].startswith("The shoulder did not follow")
    assert all(session.arm.torque_on)

    session.act("release_arm", {})
    assert session.snapshot()["fold"]["state"] == "off"
    assert not any(session.arm.torque_on)


def test_a_new_task_clears_the_fold(session):
    stop_heat_calibration(session)
    session.act("fold_back", {})
    session.worker.join(timeout=60)
    assert session.snapshot()["fold"]["state"] == "done"
    session.act("new", {})
    assert session.snapshot()["fold"] is None
