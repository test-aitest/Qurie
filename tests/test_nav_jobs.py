import json
import os

from fastapi.testclient import TestClient

from qurie import jobs
from qurie.server.app import create_app

TODAY = 1_764_806_400.0


def write_job(home, name: str, at: float, *, cube_kg: float = 0.25, minutes: float = 120.0, heat=None, sim=None, run=None, trip=None) -> None:
    folder = home / "jobs" / name
    folder.mkdir(parents=True)
    spec = {"cube_kg": cube_kg, "lift_m": 0.1, "cycle_s": 6.0, "minutes": minutes, "stop_at_c": 60.0}
    (folder / "spec.json").write_text(json.dumps({"request": f"Request for {name}", "spec": spec, "cuts_at_c": 70.0}))
    if heat is not None:
        (folder / "heat.json").write_text(json.dumps({"cert": {"passed": heat}, "log": {"trip": None}}))
    if sim is not None:
        (folder / "gate.json").write_text(json.dumps({"held": 1000, "of": 1000, "passed": sim}))
    if run is not None:
        (folder / "run.json").write_text(json.dumps({"arm": run, "result": {"trip": trip}}))
    for path in folder.iterdir():
        os.utime(path, (at, at))
    os.utime(folder, (at, at))


def test_earlier_jobs_come_newest_first_with_how_far_each_got(settings):
    home = settings.home
    write_job(home, "planned1", TODAY - 300)
    write_job(home, "heated01", TODAY - 200, heat=True)
    write_job(home, "simfail1", TODAY - 100, heat=True, sim=False)
    write_job(home, "ranonsim", TODAY, cube_kg=0.2, minutes=60.0, heat=True, sim=True, run="sim")
    listed = jobs.recent(home)
    assert [job["job"] for job in listed] == ["ranonsim", "simfail1", "heated01", "planned1"]
    first = listed[0]
    assert first["request"] == "Request for ranonsim"
    assert first["cube_g"] == 200
    assert first["minutes"] == 60.0
    assert first["at"] == TODAY
    assert first["heat"] is True
    assert first["sim"] is True
    assert first["run"] == {"arm": "sim", "finished": True}
    assert listed[1]["sim"] is False
    assert listed[1]["run"] is None
    assert listed[2]["heat"] is True
    assert listed[2]["sim"] is None
    assert listed[3]["heat"] is None


def test_a_run_that_tripped_is_not_called_finished(settings):
    write_job(settings.home, "tripped1", TODAY, heat=True, sim=True, run="real", trip={"reason": "hot", "detail": "61 °C"})
    assert jobs.recent(settings.home)[0]["run"] == {"arm": "real", "finished": False}


def test_the_open_job_and_folders_without_a_task_are_left_out(settings):
    home = settings.home
    write_job(home, "openjob1", TODAY)
    write_job(home, "earlier1", TODAY - 60)
    (home / "jobs" / ".git").mkdir()
    (home / "jobs" / "nospec01").mkdir()
    broken = home / "jobs" / "broken01"
    broken.mkdir()
    (broken / "spec.json").write_text("{not json")
    (home / "jobs" / "notes.txt").write_text("loose file")
    assert [job["job"] for job in jobs.recent(home, skip="openjob1")] == ["earlier1"]


def test_only_the_latest_few_are_listed(settings):
    for index in range(9):
        write_job(settings.home, f"job{index:05d}", TODAY - index)
    listed = jobs.recent(settings.home, limit=5)
    assert [job["job"] for job in listed] == [f"job{index:05d}" for index in range(5)]


def test_no_jobs_folder_lists_nothing(settings):
    assert jobs.recent(settings.home) == []


def test_the_server_lists_earlier_jobs_but_not_the_open_one(settings):
    app = create_app(settings, token="t0k")
    client = TestClient(app)
    write_job(settings.home, app.state.session.job, TODAY)
    write_job(settings.home, "earlier1", TODAY - 60, heat=True)
    assert client.get("/api/jobs").status_code == 401
    response = client.get("/api/jobs", headers={"Authorization": "Bearer t0k"})
    assert response.status_code == 200
    assert [job["job"] for job in response.json()["jobs"]] == ["earlier1"]
    app.state.session.close()
