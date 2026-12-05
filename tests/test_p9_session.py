from dataclasses import replace

import pytest
from conftest import TASK
from test_p9_agent import UNUSUAL, fake_cli

from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session


def open_session(settings, agent_choice: str) -> Session:
    chosen = replace(settings, agent=agent_choice)
    store.add(chosen, "so101")
    return Session(chosen, Hub())


@pytest.fixture
def session(settings):
    made = open_session(settings, "none")
    yield made
    made.close()


@pytest.fixture
def with_claude(settings, tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    marker = tmp_path / "asked"
    fake_cli(folder, "claude", f"""touch {marker}\necho '{{"weight_g": 100, "lifts_per_minute": 10, "minutes": 120}}'""")
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    made = open_session(settings, "auto")
    yield made, marker
    made.close()


def finish(session: Session) -> dict:
    if session.worker is not None:
        session.worker.join(timeout=60)
    return session.snapshot()


@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_sentence_it_cannot_read_marks_the_step_and_says_why(session):
    session.act("send", {"text": "Make it nice."})
    state = finish(session)
    assert state["error"].startswith("I could not read")
    assert "NotUnderstood" not in state["error"]
    failed = [step for step in state["crew"]["steps"] if step["state"] == "fail"]
    assert [step["role"] for step in failed] == ["Scene"]
    assert not state["crew"]["done"]


def test_new_task_goes_home_and_keeps_the_robot(session):
    session.act("send", {"text": TASK})
    planned = finish(session)
    assert planned["crew"]["done"]
    session.act("new", {})
    state = session.snapshot()
    assert state["stage"] == "home"
    assert state["request"] == ""
    assert state["spec"] is None and state["heat_plan"] is None and state["cert"] is None and state["test"] is None
    assert state["crew"]["steps"] == [] and not state["crew"]["done"]
    assert state["learn"]["tests"] == [] and state["learn"]["progress"] == 0.0
    assert state["error"] == ""
    assert state["job"] != planned["job"]
    assert state["robot"] is not None


def test_new_task_after_an_error_clears_it(session):
    session.act("send", {"text": "Make it nice."})
    finish(session)
    session.act("new", {})
    assert session.snapshot()["error"] == ""
    session.act("send", {"text": TASK})
    assert finish(session)["spec"]["cube_g"] == 200


def test_the_plain_reader_goes_first_and_the_agent_is_not_asked(with_claude):
    session, marker = with_claude
    session.act("send", {"text": TASK})
    state = finish(session)
    assert state["crew"]["done"]
    assert [step["role"] for step in state["crew"]["steps"]] == ["Setup", "Robot", "Scene", "Gate"]
    assert not marker.exists()


def test_the_agent_reads_what_the_plain_reader_cannot_in_its_own_step(with_claude):
    session, marker = with_claude
    session.act("send", {"text": UNUSUAL})
    state = finish(session)
    assert marker.exists()
    assert state["crew"]["done"]
    steps = state["crew"]["steps"]
    assert [step["role"] for step in steps] == ["Setup", "Robot", "Gate", "Scene", "Gate"]
    assert steps[2]["name"] == "Read by claude"
    assert steps[3]["name"] == "Desk and a 100 g weight" and steps[3]["detail"] == "10 a minute"
    assert state["spec"]["minutes"] == 120


def test_not_now_leaves_the_skipped_stages_off_the_path(settings):
    fresh = Session(replace(settings, agent="none"), Hub())
    try:
        fresh.act("send", {"text": TASK})
        assert fresh.snapshot()["stage"] == "pick"
        fresh.act("pick", {"robot": "so101"})
        fresh.act("not_now", {})
        path = finish(fresh)["path"]
        assert "pose" not in path and "mirror" not in path
        assert path[:3] == ["pick", "found", "plan"]
        fresh.act("new", {})
        assert "pose" not in fresh.snapshot()["path"] or fresh.snapshot()["path"][0] == "home"
    finally:
        fresh.close()
