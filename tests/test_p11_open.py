from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from qurie.learn import cloud
from qurie.limits import Limits, Quota, Usage, dollars, open_limits
from qurie.server.app import create_app
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.settings import Settings


def test_login_is_chosen_once_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("QURIE_HOME", str(tmp_path))
    monkeypatch.delenv("QURIE_LOGIN", raising=False)
    assert Settings.from_env().login == "local"
    monkeypatch.setenv("QURIE_LOGIN", "open")
    monkeypatch.setenv("QURIE_MONTH_USD", "120")
    chosen = Settings.from_env()
    assert chosen.login == "open"
    assert chosen.month_usd == 120
    monkeypatch.setenv("QURIE_LOGIN", "everyone")
    with pytest.raises(ValueError, match="QURIE_LOGIN"):
        Settings.from_env()


def test_the_host_to_listen_on_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("QURIE_HOME", str(tmp_path))
    monkeypatch.delenv("QURIE_HOST", raising=False)
    assert Settings.from_env().host == "127.0.0.1"
    monkeypatch.setenv("QURIE_HOST", "0.0.0.0")
    assert Settings.from_env().host == "0.0.0.0"


def _open_app(settings: Settings):
    return create_app(replace(settings, login="open"), token="unused")


def test_open_needs_no_key_and_no_sign_in(settings):
    client = TestClient(_open_app(settings))
    assert client.get("/").status_code == 200
    assert client.cookies.get("qurie_browser")
    assert client.get("/api/state").status_code == 200
    with client.websocket_connect("/api/stream") as socket:
        assert socket.receive_text()


def test_each_browser_gets_its_own_work(settings):
    app = _open_app(settings)
    first, second = TestClient(app), TestClient(app)
    for client in (first, second):
        client.get("/")
    assert first.post("/api/act/send", json={"text": "Lift a 200 g weight 6 times a minute for an hour."}).status_code == 200
    assert first.get("/api/state").json()["request"]
    assert second.get("/api/state").json()["request"] == ""
    homes = {room.session.settings.home for room in app.state.rooms.rooms.values()}
    assert len(homes) == 2
    assert all(settings.home in home.parents for home in homes)


def test_a_made_up_browser_id_cannot_reach_outside_the_people_folder(settings):
    app = _open_app(settings)
    client = TestClient(app)
    client.cookies.set("qurie_browser", "../../etc")
    assert client.get("/api/state").status_code == 200
    for room in app.state.rooms.rooms.values():
        assert room.session.settings.home.parent == settings.home / "people"


def test_open_mode_limits_every_browser(settings):
    app = _open_app(settings)
    client = TestClient(app)
    client.get("/")
    client.get("/api/state")
    (room,) = app.state.rooms.rooms.values()
    assert room.session.quota.limits.budget_usd is not None
    assert room.session.quota.limits.month_usd == settings.month_usd


def test_local_mode_has_one_unlimited_room_in_the_home_folder(settings):
    app = create_app(settings, token="t0k")
    client = TestClient(app)
    assert client.get("/api/state", headers={"Authorization": "Bearer t0k"}).status_code == 200
    (room,) = app.state.rooms.rooms.values()
    assert room.session.settings.home == settings.home
    assert room.session.quota.limits.budget_usd is None


def test_zero_in_the_environment_means_no_free_credit(tmp_path, monkeypatch):
    monkeypatch.setenv("QURIE_HOME", str(tmp_path))
    monkeypatch.setenv("QURIE_BUDGET_USD", "0")
    monkeypatch.setenv("QURIE_MONTH_USD", "0")
    chosen = Settings.from_env()
    assert open_limits(chosen.budget_usd, chosen.month_usd) == Limits(budget_usd=0.0, month_usd=None)
    assert Quota("a", open_limits(chosen.budget_usd, chosen.month_usd), Usage(None), cloud.RATES).check().kind == "budget"
    monkeypatch.delenv("QURIE_BUDGET_USD")
    monkeypatch.delenv("QURIE_MONTH_USD")
    chosen = Settings.from_env()
    assert open_limits(chosen.budget_usd, chosen.month_usd) == Limits(budget_usd=5.0, month_usd=25.0)


def test_a_started_run_is_never_cut_short_by_the_limits(settings, tmp_path):
    usage = Usage(tmp_path / "usage.json")
    session = Session(replace(settings, agent="none"), Hub(), quota=Quota("a", Limits(budget_usd=0.01, month_usd=0.01), usage))
    asked = []

    class Coach:
        trainer = SimpleNamespace(policy=None)

        def __init__(self, should_stop):
            self.should_stop = should_stop

        def run(self, resume):
            usage.charge("other", 3600, 1.0)
            asked.append(self.should_stop())
            return SimpleNamespace(finished=False, paused="")

        def close(self):
            pass

    try:
        session._new_coach = lambda on_event, should_stop: Coach(should_stop)
        session._learn_loop(resume=False)
        assert asked == [False]
    finally:
        session.close()


def test_no_limits_never_blocks(tmp_path):
    quota = Quota.unlimited()
    for _ in range(5):
        quota.spent(3600, "learn")
        quota.spent(3600, "check")
    assert quota.check() is None


def test_a_used_up_quota_keeps_learning_from_starting(settings, tmp_path):
    usage = Usage(tmp_path / "usage.json")
    quota = Quota("a", Limits(budget_usd=5.0), usage, cloud.RATES)
    usage.charge("a", 3600, 5.0)
    session = Session(replace(settings, agent="none", compute="gpu"), Hub(), quota=quota)
    try:
        session.cert = SimpleNamespace(passed=True)
        session._cert_view = lambda: None
        session.stage = "cert"
        session.act("learn", {})
        session.worker.join(timeout=10)
        shown = session.snapshot()
        assert shown["error"] == ""
        assert shown["limit"]["kind"] == "budget"
        assert shown["limit"]["text"].endswith("of cloud time and $0.00 is left.")
        assert session.stage == "cert"
    finally:
        session.close()


def test_agents_and_the_cli_read_the_same_limit_notice(settings, tmp_path):
    from qurie import client
    from qurie.cli import CLI_NEXT

    usage = Usage(tmp_path / "usage.json")
    quota = Quota("a", Limits(budget_usd=5.0), usage, cloud.RATES)
    usage.charge("a", 3600, 4.2)
    session = Session(replace(settings, agent="none", compute="gpu"), Hub(), quota=quota)
    try:
        session._start_learning()
        lines = client.describe(session.snapshot(), CLI_NEXT)
        assert f"Learning did not start. This task needs about {dollars(quota.need())} of cloud time and $0.80 is left." in lines
    finally:
        session.close()
