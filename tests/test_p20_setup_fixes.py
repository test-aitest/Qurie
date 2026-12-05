import threading
import time
from dataclasses import replace

import numpy as np
import pytest
from conftest import TASK

from qurie.arm import body, guard, setup
from qurie.arm.home import REST_RAD
from qurie.arm.sim_arm import SO101_REAL, SimArm
from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import so101, task


@pytest.fixture
def session(settings):
    made = Session(replace(settings, agent="none"), Hub())
    yield made
    made.close()


def finish(session: Session) -> dict:
    if session.worker is not None:
        session.worker.join(timeout=120)
    return session.snapshot()


def planned(session: Session) -> dict:
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("not_now", {})
    return finish(session)


def wait_for(check, seconds: float = 60.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


def test_a_new_task_starts_with_fresh_setup_lines(session):
    planned(session)
    session.harness.say("probe", setup.FAIL, "Failed.")
    session.harness.asks = [session.harness._ask("shoulder_pan")]
    session.act("new", {})
    session.act("send", {"text": TASK})
    state = finish(session)
    lines = {line["key"]: line for line in state["setup"]["lines"]}
    assert "probe" not in lines and state["setup"]["ask"] is None
    assert lines["identify"]["text"] == "Found an SO-101 arm · 6 STS3215 motors"
    assert "look" in lines and state["setup"]["press"] == "move"


def test_picking_the_robot_by_hand_on_a_real_arm_goes_straight_on_to_the_plan(session, monkeypatch):
    connect = session._connect_arm

    def as_real() -> None:
        connect()
        session.arm_mode = "real"

    monkeypatch.setattr(session, "_connect_arm", as_real)
    session.act("send", {"text": TASK})
    assert session.snapshot()["stage"] == "pick"
    session.act("pick", {"robot": "so101"})
    state = finish(session)
    assert state["stage"] == "plan" and state["crew"]["done"]
    assert {"pose", "mirror"} <= session.skipped
    assert store.lock_path(session.settings).exists()


def test_the_sim_still_waits_on_found_after_a_pick(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    assert session.snapshot()["stage"] == "found"


def test_stop_during_the_setup_motion_clears_stale_lines_and_offers_move_again(session):
    planned(session)
    session.act("start_test", {})
    assert wait_for(lambda: session.harness.moving, 30.0)
    session.harness.asks = [session.harness._ask("shoulder_lift")]
    session.harness.say("probe", setup.ASK, "I could not tell which way the shoulder lift turns")
    session.harness.say("pose", setup.FAIL, "The elbow flex stopped short. Failed.")
    session.act("stop", {})
    state = finish(session)
    assert state["stage"] == "tstopped" and session.heat is None
    states = {line["state"] for line in state["setup"]["lines"]}
    assert not states & {setup.ASK, setup.FAIL, setup.RUN}
    assert state["setup"]["ask"] is None
    assert state["setup"]["lines"][-1]["text"] == "Stopped by you. The arm is held where it is"
    assert state["setup"]["press"] == "move"
    session.act("start_test", {})
    assert wait_for(lambda: session.heat is not None and session.heat.started, 90.0)
    lines = {line["key"]: line for line in session.snapshot()["setup"]["lines"]}
    assert lines["record"]["state"] == setup.OK
    assert not session.setup_paused and session.snapshot()["setup"]["press"] is None
    session.act("stop", {})
    finish(session)


def test_a_setup_resumed_mid_air_goes_back_to_the_recorded_rest_not_where_it_was_held(tmp_path):
    model = so101.build(scene=True)
    arm = SimArm(seed=2, profile=SO101_REAL)
    found = setup.Setup(arm, model, tmp_path / "body.json")
    found.identify()
    found.look(lambda seconds: None)
    rest = np.array(arm.read_radians())
    held = np.array(task.UPRIGHT)
    arm.hold_pose(held)
    arm.advance(4.0)
    found.look(lambda seconds: None)
    assert not found.suspects
    assert found.move(guard.Leash(arm, lambda: False, threading.RLock()), arm.advance) == setup.OK
    assert not any(arm.torque_on)
    assert np.abs(arm.read_radians() - rest).max() <= REST_RAD
    assert np.allclose(body.section(found.record, "rest")["ticks"], arm.read_ticks(), atol=0.5)
