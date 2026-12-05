import json
import subprocess

from qurie import ledger


def log(home):
    out = subprocess.run(["git", "-C", str(home / "jobs"), "log", "--format=%H %s"], capture_output=True, text=True, check=True).stdout
    return [line.split(" ", 1) for line in out.strip().splitlines()]


def test_the_prediction_is_committed_before_the_run_and_never_changes(tmp_path):
    folder = tmp_path / "jobs" / "abc123"
    folder.mkdir(parents=True)
    (folder / "prediction.json").write_text(json.dumps({"peak_c": 54.2}))
    sealed = ledger.commit(tmp_path, "abc123", "Seal the prediction for job abc123")
    assert len(sealed) == 40
    (folder / "run.json").write_text(json.dumps({"peak_c": 54.0}))
    ran = ledger.commit(tmp_path, "abc123", "Run result for job abc123")
    assert ran != sealed
    assert log(tmp_path) == [[ran, "Run result for job abc123"], [sealed, "Seal the prediction for job abc123"]]
    changed = subprocess.run(["git", "-C", str(tmp_path / "jobs"), "diff", "--name-only", sealed, ran], capture_output=True, text=True, check=True).stdout.split()
    assert changed == ["abc123/run.json"]


def test_nothing_new_to_commit_returns_the_last_commit(tmp_path):
    folder = tmp_path / "jobs" / "abc123"
    folder.mkdir(parents=True)
    (folder / "spec.json").write_text("{}")
    first = ledger.commit(tmp_path, "abc123", "Lock the task")
    assert ledger.commit(tmp_path, "abc123", "Lock the task again") == first


def test_without_git_nothing_is_claimed(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    folder = tmp_path / "jobs" / "abc123"
    folder.mkdir(parents=True)
    assert ledger.commit(tmp_path, "abc123", "Seal") == ""


def test_the_session_commits_the_sealed_prediction_and_the_run(settings, monkeypatch):
    from dataclasses import replace

    from qurie.learn import gate
    from qurie.learn.ppo import PPOConfig, Trainer
    from qurie.robots import store
    from qurie.server.hub import Hub
    from qurie.server.session import Session
    from qurie.sim import task
    from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    small = gate.GatePlan(worlds=8, batch=8, seed=3)
    monkeypatch.setattr(gate, "GatePlan", lambda: small)
    session = Session(quiet, Hub())
    try:
        session._connect_arm()
        session.spec = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=1.0, stop_at_c=60.0)
        session._gate(session.job, Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy)
        sealed = session.snapshot()["gate"]["commit"]
        assert len(sealed) == 40
        session.gate["result"]["passed"] = True
        session.act("run_live", {})
        session.worker.join(timeout=120)
        ran = session.snapshot()["live"]["commit"]
        assert len(ran) == 40 and ran != sealed
        assert [subject for _, subject in log(quiet.home)] == [f"Run result for job {session.job}", f"Seal the prediction for job {session.job}"]
    finally:
        session.close()
