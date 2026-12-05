import json
from dataclasses import replace

import pytest
from conftest import TASK

from qurie.arm.calibration import Calibration
from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session

SETUP_STAGES = {"pick", "found", "pose", "mirror"}


@pytest.fixture
def session(settings):
    made = Session(replace(settings, agent="none"), Hub())
    yield made
    made.close()


def finish(session: Session) -> dict:
    if session.worker is not None:
        session.worker.join(timeout=60)
    return session.snapshot()


def saved_setup(session: Session) -> dict:
    return json.loads(store.setup_path(session.settings).read_text())


def test_a_first_task_sets_the_arm_up_before_the_plan(session):
    session.act("send", {"text": TASK})
    state = session.snapshot()
    assert state["stage"] == "pick"
    assert state["path"][:4] == ["pick", "found", "pose", "mirror"]
    assert state["path"][4] == "plan"
    session.act("pick", {"robot": "so101"})
    assert session.snapshot()["stage"] == "found"
    assert not store.lock_path(session.settings).exists()


def test_not_now_saves_the_robot_and_the_task_goes_on_to_the_plan(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("not_now", {})
    assert store.lock_path(session.settings).exists()
    assert saved_setup(session) == {"brought_in": False, "pose_deg": None}
    state = finish(session)
    assert state["stage"] == "plan"
    assert state["crew"]["done"]
    assert state["heat_plan"] is not None


def test_bringing_it_in_saves_the_pose_match_with_the_robot(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("bring_in", {})
    assert not store.lock_path(session.settings).exists()
    session.act("use_arm", {"within_deg": 0.84})
    assert store.lock_path(session.settings).exists()
    assert saved_setup(session) == {"brought_in": True, "pose_deg": 0.8}
    session.act("plan", {})
    state = finish(session)
    assert state["stage"] == "plan"
    assert state["crew"]["done"]


def test_the_next_task_goes_straight_to_the_plan_with_no_setup(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("bring_in", {})
    session.act("use_arm", {"within_deg": 1.2})
    session.act("plan", {})
    finish(session)
    session.act("new", {})
    session.act("send", {"text": TASK})
    state = finish(session)
    assert state["stage"] == "plan"
    assert not SETUP_STAGES & set(state["path"])
    assert state["crew"]["done"]
    assert [step["role"] for step in state["crew"]["steps"]] == ["Setup", "Robot", "Scene", "Gate"]


def test_a_new_session_remembers_the_setup(settings):
    first = Session(replace(settings, agent="none"), Hub())
    try:
        first.act("send", {"text": TASK})
        first.act("pick", {"robot": "so101"})
        first.act("not_now", {})
        finish(first)
    finally:
        first.close()
    again = Session(replace(settings, agent="none"), Hub())
    try:
        assert again.snapshot()["robot"] is not None
        again.act("send", {"text": TASK})
        state = finish(again)
        assert state["stage"] == "plan"
        assert not SETUP_STAGES & set(state["path"])
    finally:
        again.close()


def test_setup_steps_do_nothing_inside_a_task_for_a_robot_already_set_up(session):
    store.add(session.settings, "so101")
    session.act("send", {"text": TASK})
    planned = finish(session)
    for action, payload in [("bring_in", {}), ("use_arm", {"within_deg": 0.5}), ("pick", {"robot": "so101"}), ("not_now", {}), ("plan", {})]:
        session.act(action, payload)
        state = finish(session)
        assert state["stage"] == "plan"
        assert state["path"] == planned["path"]
        assert state["pose_deg"] is None
        assert state["job"] == planned["job"]
    assert not store.setup_path(session.settings).exists()


def test_a_setup_left_halfway_starts_again_with_the_next_task(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("new", {})
    assert session.snapshot()["robot"] is None
    session.act("send", {"text": TASK})
    assert session.snapshot()["stage"] == "pick"


def test_planning_shows_no_temperature_before_heat_calibration(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("not_now", {})
    state = finish(session)
    rows = [f"{step['name']} {step['detail']}" for step in state["crew"]["steps"]]
    assert len(rows) == 4
    assert not [row for row in rows if "°C" in row]
    robot = next(step for step in state["crew"]["steps"] if step["role"] == "Robot")
    assert robot["detail"] == "6 of 6 motors"


def test_the_arm_health_and_cutoff_are_still_read_behind_the_screen(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    arm = session.snapshot()["arm"]
    assert arm["motors"] == 6
    assert 15 <= arm["temp_c"] <= 40
    session.act("not_now", {})
    state = finish(session)
    assert state["spec"]["cuts_at_c"] == 70
    assert state["heat_plan"]["stop_at_c"] == 60


def test_a_real_arm_keeps_its_calibration_after_setup(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.arm_mode = "real"
    session.arm.calibration = Calibration.centered().shifted([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    session.act("not_now", {})
    finish(session)
    kept = Calibration.load(session.settings.path("robot", store.CALIBRATION_FILE))
    assert kept == session.arm.calibration


def test_a_saved_calibration_is_not_replaced(session):
    path = session.settings.path("robot", store.CALIBRATION_FILE)
    Calibration.centered().save(path)
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.arm_mode = "real"
    session.arm.calibration = Calibration.centered().shifted([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    session.act("not_now", {})
    finish(session)
    assert Calibration.load(path) == Calibration.centered()


def test_the_sim_arm_saves_no_calibration(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("not_now", {})
    finish(session)
    assert not session.settings.path("robot", store.CALIBRATION_FILE).exists()
