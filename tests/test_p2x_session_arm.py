from dataclasses import replace
from typing import ClassVar

import numpy as np
import pytest

from qurie.arm import body, preflight
from qurie.robots import store
from qurie.server import session as session_module
from qurie.server.hub import Hub
from qurie.server.session import Session, awake


@pytest.fixture
def session(settings):
    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    made = Session(quiet, Hub())
    made._connect_arm()
    yield made
    made.close()


def plan(session: Session, text: str) -> dict:
    session.act("send", {"text": text})
    session.worker.join(timeout=60)
    return session.snapshot()


def test_the_motors_only_turn_off_where_the_arm_rests(session):
    session.stage = "tstopped"
    arm = session.arm
    arm.hold_pose(arm.read_radians() + np.radians([0, 20, -20, 0, 0, 0]))
    arm.advance(1.0)
    with pytest.raises(ValueError, match="Fold the arm back first"):
        session.act("release_arm", {})
    assert any(arm.torque_on)
    arm.hold_pose(session.trail.start)
    arm.advance(1.0)
    session.act("release_arm", {})
    assert session.snapshot()["fold"]["state"] == "off"
    assert not any(arm.torque_on)


def test_a_real_arm_that_skipped_setup_cannot_start_heat_calibration(session, monkeypatch):
    monkeypatch.setattr(preflight, "WATCH_S", 0.0)
    monkeypatch.setattr(session.arm, "read_ranges", lambda: [(1000, 3000)] * 6)
    session.stage = "found"
    session.arm_mode = "real"
    session.act("not_now", {})
    session.worker.join(timeout=60)
    assert not session._preflight((preflight.ARM,), 55.0)
    assert session.snapshot()["check"]["text"] == "I don't know where the arm rests yet. Finish bringing the arm into the sim first"


def test_a_weight_too_heavy_for_the_motors_stops_before_any_plan(session):
    state = plan(session, "Lift a 1500 g weight 6 times a minute for an hour.")
    assert "over the 80% limit. Try a lighter weight" in state["error"]
    assert state["heat_plan"] is None


def test_a_weight_close_to_the_limit_gets_one_line_before_it_starts(session):
    state = plan(session, "Carry a 400 g weight forward and back 6 times a minute for an hour.")
    assert state["crew"]["done"]
    assert state["check"]["state"] == "warn"
    assert state["check"]["text"].startswith("The 400 g weight needs ")


def test_a_real_arm_does_not_move_until_every_check_passes(session, monkeypatch):
    monkeypatch.setattr(preflight, "WATCH_S", 0.0)
    session.arm_mode = "real"
    assert not session._preflight((preflight.ARM,), 55.0)
    assert session.snapshot()["check"] == {"state": "fail", "text": "No position calibration is saved. Bring the arm into the sim first"}
    robot = session.settings.path("robot")
    session.arm.calibration.save(robot / store.CALIBRATION_FILE)
    monkeypatch.setattr(session.arm, "read_ranges", lambda: [(1000, 3000)] * 6)
    rest = session.arm.calibration.to_ticks(session.arm.read_radians())
    body.write(body.path_for(session.settings), "rest", {"ticks": [float(t) for t in rest]}, "probe")
    assert session._preflight((preflight.ARM,), 55.0)
    assert session.snapshot()["check"] is None
    assert session.start_c == [25.0] * 6
    assert not session._preflight((preflight.ARM, preflight.RUN), 55.0)
    assert session.snapshot()["check"]["text"] == "This arm's motor delay is not measured yet, so I won't run the task on it"
    body.write(body.path_for(session.settings), "servo", {"lag_s": 0.083, "delay_s": 0.07}, "probe")
    assert session._window() == pytest.approx(0.236)


class Keeper:
    started: ClassVar[list[list[str]]] = []
    stopped = 0

    def __init__(self, args):
        Keeper.started.append(args)

    def terminate(self):
        Keeper.stopped += 1

    def wait(self):
        return 0


def test_the_mac_stays_awake_only_while_a_real_arm_moves(monkeypatch):
    monkeypatch.setattr(session_module.subprocess, "Popen", Keeper)
    with awake(False):
        assert Keeper.started == []
    with awake(True):
        assert Keeper.started[0][:3] == ["caffeinate", "-i", "-w"]
        assert Keeper.stopped == 0
    assert Keeper.stopped == 1


def test_the_room_temperature_comes_from_the_arm_not_a_fixed_guess(session):
    session.arm.room_c = None
    session.arm_temps = [29.0, 28.0, 30.0, 29.0, 29.0, 29.0]
    assert session._room_c() == 28.0
