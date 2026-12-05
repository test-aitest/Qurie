import json
import stat

from conftest import TASK, free_port

from qurie import cli, client


def test_announce_is_private_and_forget_removes_it(settings):
    path = client.announce(settings, "http://127.0.0.1:9", "secret")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text())["token"] == "secret"
    client.forget(settings)
    assert not path.exists()


def test_status_without_a_server_says_how_to_start(settings, monkeypatch, capsys):
    monkeypatch.setenv("QURIE_HOME", str(settings.home))
    assert cli.main(["status"]) == 1
    assert "qurie serve" in capsys.readouterr().err


def test_a_stale_announcement_is_treated_as_not_running(settings, monkeypatch, capsys):
    monkeypatch.setenv("QURIE_HOME", str(settings.home))
    client.announce(settings, f"http://127.0.0.1:{free_port()}", "old")
    assert cli.main(["status"]) == 1
    assert "qurie serve" in capsys.readouterr().err


def test_status_prints_json_for_agents(running, capsys):
    assert cli.main(["status", "--json"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["stage"] == "home"
    assert state["error"] == ""


def test_status_says_what_to_do_next(running, capsys):
    assert cli.main(["status"]) == 0
    assert "qurie task" in capsys.readouterr().out


def test_task_reads_the_sentence_and_points_to_the_heat_test(running, capsys):
    assert cli.main(["task", TASK, "--wait"]) == 0
    out = capsys.readouterr().out
    assert "200 g" in out
    assert "qurie heat" in out
    state = client.Client.connect(running).state()
    assert state["spec"]["cube_g"] == 200
    assert state["heat_plan"] is not None


def test_an_empty_task_is_refused(running, capsys):
    assert cli.main(["task", "   "]) == 1
    assert "Type what the robot should do" in capsys.readouterr().err


def test_a_sentence_nobody_can_read_reports_the_reason(running, capsys):
    assert cli.main(["task", "Make it nice.", "--wait"]) == 1
    assert "could not read" in capsys.readouterr().err


def test_a_wrong_token_is_reported(running, capsys):
    path = running.path(client.ANNOUNCE)
    data = json.loads(path.read_text())
    client.announce(running, data["url"], "wrong")
    assert cli.main(["status"]) == 1
    assert "token" in capsys.readouterr().err
