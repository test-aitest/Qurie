import time
from dataclasses import replace
from typing import ClassVar

import pytest
from conftest import TASK

from qurie.arm import body, quirks
from qurie.robots import store
from qurie.server import session as session_module
from qurie.server.hub import Hub
from qurie.server.session import Session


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


def test_planning_identifies_the_arm_and_reads_it_without_moving(session):
    state = planned(session)
    setup = state["setup"]
    assert setup["robot"]["id"] == "so101" and setup["robot"]["status"] == "match"
    lines = {line["key"]: line for line in setup["lines"]}
    assert lines["identify"]["text"] == "Found an SO-101 arm · 6 STS3215 motors"
    assert lines["identify"]["state"] == "ok" and "lerobot" in lines and "look" in lines
    assert setup["press"] == "move" and setup["ask"] is None and not setup["moving"]
    assert not any(session.arm.torque_on)
    assert setup["attached_g"] == 0 and setup["clearance_cm"] is None


def test_the_first_press_runs_the_setup_motion_then_heat_calibration(session):
    planned(session)
    session.act("start_test", {})
    record = session._record()
    assert wait_for(lambda: any(line["key"] == "record" and line["state"] == "ok" for line in session.snapshot()["setup"]["lines"]))
    assert wait_for(lambda: session.heat is not None and session.heat.started)
    lines = {line["key"]: line["text"] for line in session.snapshot()["setup"]["lines"]}
    assert lines["pose"].startswith("Each joint answered a small nudge the right way")
    assert lines["start"].startswith("Reached the start pose within ")
    assert "lag_s" in quirks.timing(record).measured
    assert record != body.path_for(session.settings) and not body.path_for(session.settings).exists()
    session.act("stop", {})
    assert finish(session)["stage"] == "tstopped"


def test_stop_during_the_setup_motion_holds_the_arm_and_drops_the_heat_test(session):
    planned(session)
    session.act("start_test", {})
    assert wait_for(lambda: session.harness.moving, 20.0)
    session.act("stop", {})
    state = finish(session)
    assert state["stage"] == "tstopped" and session.heat is None
    assert state["setup"]["lines"][-1]["text"] == "Stopped by you. The arm is held where it is"
    assert any(session.arm.torque_on)


class Keeper:
    running: ClassVar[list[bool]] = []

    def __init__(self, args):
        Keeper.running.append(True)

    def terminate(self):
        Keeper.running.append(False)

    def wait(self):
        return 0


def test_the_mac_stays_awake_while_the_real_arm_does_its_setup_motion(session, monkeypatch):
    planned(session)
    monkeypatch.setattr(session_module.subprocess, "Popen", Keeper)
    seen = []
    monkeypatch.setattr(session, "_preflight", lambda *args, **kwargs: True)
    monkeypatch.setattr(session, "_setup_motion", lambda job: seen.append(list(Keeper.running)) or False)
    session.arm_mode = "real"
    session.act("start_test", {})
    finish(session)
    assert seen == [[True]]
    assert Keeper.running == [True, False]


def test_a_plugged_in_arm_it_recognises_skips_the_robot_picker(session, monkeypatch):
    monkeypatch.setattr(session, "_plugged_in", lambda: True)
    session.act("send", {"text": TASK})
    state = finish(session)
    assert state["stage"] == "plan" and state["crew"]["done"]
    assert not {"pick", "found", "pose", "mirror"} & set(state["path"])
    assert store.lock_path(session.settings).exists()


def test_a_weight_fixed_to_the_gripper_is_remembered_and_sets_the_clearance(session):
    planned(session)
    session.act("attach", {"grams": 200})
    setup = session.snapshot()["setup"]
    assert setup["attached_g"] == 200 and setup["clearance_cm"] == 12.0
    assert body.section(session._record(), "load") == {"kg": 0.2, "size_m": None}
    assert session.harness.carry.load_kg == 0.2
    session.act("attach", {"grams": 200, "size_cm": 4})
    assert session.snapshot()["setup"]["clearance_cm"] == 9.0
    session.act("unload", {})
    assert session.snapshot()["setup"]["attached_g"] == 0 and session.harness.carry is None
