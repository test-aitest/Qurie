import json
import platform
import time
from dataclasses import replace

from fastapi.testclient import TestClient

from qurie import doctor
from qurie.crew import agent
from qurie.limits import Quota
from qurie.server.app import create_app

SERVER_ROWS = ("Python", "Free disk", "Screens", "Compute", "Cloud GPU")


def _open(settings, **changes):
    app = create_app(replace(settings, login="open", **changes), token="unused")
    client = TestClient(app)
    client.get("/")
    return app, client


def test_a_served_qurie_shows_the_sim_the_models_the_reader_and_the_arm(settings):
    _, client = _open(settings, agent="vertex")
    body = client.get("/api/doctor").json()
    rows = [(row["name"], row["status"], row["detail"]) for row in body["checks"]]
    assert rows == [
        ("MuJoCo", "ok", "4.1, the physics sim"),
        ("Robot models", "ok", "4 robot models"),
        ("Reading", "ok", "Gemini"),
        ("Arm on USB", "off", "Needs Qurie on your computer"),
    ]


def test_a_served_qurie_never_shows_the_server_itself(settings):
    _, client = _open(settings, agent="vertex")
    body = client.get("/api/doctor").json()
    text = json.dumps(body)
    assert not {row["name"] for row in body["checks"]} & set(SERVER_ROWS)
    for secret in (platform.python_version(), platform.machine(), str(settings.home), "cores", " GB", "Vertex", agent.VERTEX_MODEL, "this Mac"):
        assert secret not in text


def test_the_home_shows_what_is_left_to_learn(settings):
    settings.home.mkdir(parents=True)
    settings.path("usage.json").write_text(json.dumps({"people": {"someone-else": {"seconds": 720, "usd": 0.4}}, "months": {time.strftime("%Y-%m", time.gmtime()): 0.4}, "tasks": []}))
    app, client = _open(settings, agent="none", compute="gpu")
    client.get("/api/doctor")
    (room,) = app.state.rooms.rooms.values()
    room.session.quota.spent(1320, "learn")
    usage = client.get("/api/doctor").json()["usage"]
    assert usage == {
        "budget_usd": 5.0,
        "used_usd": 0.9378,
        "used_s": 1320,
        "left_usd": 4.0622,
        "task_usd": 1.6189,
        "task_s": 1860,
        "gpu": "L40S",
        "cpus": 32,
        "learn_cpus": 4.0,
        "learn_usd_hour": 2.5576,
        "check_usd_hour": 4.5408,
    }


def test_the_home_shows_the_learning_panel_when_learning_runs_on_the_server(settings):
    _, client = _open(settings, agent="none", compute="mac")
    assert client.get("/api/doctor").json()["usage"] is None


def test_a_signed_in_qurie_shows_its_5_dollars_and_only_a_local_one_has_no_limits(settings):
    app = create_app(replace(settings, login="workos", agent="none"), token="unused")
    try:
        usage = app.state.rooms.get("user_01A").session.quota.summary()
        assert (usage["budget_usd"], usage["used_usd"], usage["left_usd"]) == (5.0, 0.0, 5.0)
    finally:
        app.state.rooms.close()
    assert Quota.unlimited().summary() is None


def test_without_a_model_qurie_reads_set_phrases_itself(settings):
    rows = {row.name: row for row in doctor.served(replace(settings, login="workos", agent="none"))}
    assert (rows["Reading"].status, rows["Reading"].detail) == ("ok", "Qurie")


def test_a_qurie_on_this_computer_still_checks_this_computer(settings):
    client = TestClient(create_app(settings, token="t0k"))
    body = client.get("/api/doctor", headers={"Authorization": "Bearer t0k"}).json()
    assert [row["name"] for row in body["checks"]] == [name for name, _ in doctor.CHECKS]
    assert "usage" not in body
