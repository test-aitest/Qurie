import json
import signal
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import pytest

from qurie import live
from qurie.arm.sim_arm import SimArm
from qurie.learn import gate
from qurie.learn.ppo import PPOConfig, Trainer
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

SHORT = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=1.0, stop_at_c=60.0)
RUN_TICKS = round(SHORT.minutes * 60.0 / live.STEP_S)
KILLED_RUN = """
import sys
from pathlib import Path
from types import SimpleNamespace

from qurie import live
from qurie.arm.sim_arm import SimArm
from qurie.learn.ppo import PPOConfig, Trainer
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

spec = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=30.0, stop_at_c=60.0)
policy = Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy
prediction = SimpleNamespace(times_s=[0.0], shoulder_c=[25.0], peak_c=40.0, band_c=2.0, room_c=25.0)
run = live.LiveRun(SimArm(seed=1), policy, spec, so101.DEFAULT_SERVOS, prediction, journal=Path(sys.argv[1]))
while not run.finished and not run.halted:
    run.tick()
"""


@pytest.fixture(scope="module")
def policy():
    return Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy


@pytest.fixture(scope="module")
def prediction(policy):
    return gate.predict(policy, SHORT, so101.DEFAULT_SERVOS, room_c=25.0)


def finish(run: live.LiveRun, limit: int = 20_000) -> None:
    for _ in range(limit):
        if run.finished or run.halted:
            return
        run.tick()
    raise AssertionError("The run did not end")


def test_the_record_is_on_disk_while_the_run_goes(policy, prediction, tmp_path):
    path = tmp_path / live.JOURNAL_FILE
    run = live.LiveRun(SimArm(seed=1), policy, SHORT, so101.DEFAULT_SERVOS, prediction, journal=path)
    while run.log.cycle < 2:
        run.tick()
    (found,) = live.read_journal(path)
    assert found["ended"] == live.ABRUPT
    assert found["start"]["joints"] == list(so101.JOINTS)
    assert found["start"]["spec"]["cube_kg"] == 0.2 and found["start"]["arm"] == "sim"
    assert [cycle["n"] for cycle in found["cycles"]] == [0, 1, 2]
    for cycle in found["cycles"]:
        assert len(cycle["action"]) == ACTION_SIZE
        assert {"speed_rad_s", "rest", "lift_cm", "wrist_deg", "reach_mm"} <= set(cycle["choice"])
    assert found["ticks"] and found["health"]
    run.close()


def test_the_record_keeps_every_control_tick_and_all_six_temperatures_each_second(policy, prediction, tmp_path):
    path = tmp_path / live.JOURNAL_FILE
    run = live.LiveRun(SimArm(seed=1), policy, SHORT, so101.DEFAULT_SERVOS, prediction, journal=path)
    finish(run)
    (found,) = live.read_journal(path)
    ticks = [tick for tick in found["ticks"] if tick["phase"] == "run"]
    assert abs(len(ticks) - RUN_TICKS) <= 1
    steps = np.diff([tick["t"] for tick in found["ticks"]])
    np.testing.assert_allclose(steps, live.STEP_S, atol=1e-3)
    assert 1.0 / float(np.median(steps)) >= 10.0
    assert all(len(tick["goal"]) == len(so101.JOINTS) and len(tick["q"]) == len(so101.JOINTS) for tick in found["ticks"])
    running = [reading for reading in found["health"] if reading["run_s"] > 0]
    assert len(running) >= round(SHORT.minutes * 60.0)
    np.testing.assert_allclose(np.diff([reading["run_s"] for reading in running]), 1.0, atol=live.STEP_S + 1e-6)
    assert all(len(reading["temps_c"]) == 6 for reading in found["health"])
    assert found["ended"] == "finished"
    assert found["end"]["cycles"] == SHORT.cycles and found["end"]["folded"] is True


def test_a_stop_then_fold_is_marked_folded_and_a_run_left_behind_is_marked_closed(policy, prediction, tmp_path):
    path = tmp_path / live.JOURNAL_FILE
    run = live.LiveRun(SimArm(seed=1), policy, SHORT, so101.DEFAULT_SERVOS, prediction, journal=path)
    for _ in range(600):
        run.tick()
    run.mark("stop")
    run.fold()
    finish(run)
    left = live.LiveRun(SimArm(seed=2), policy, SHORT, so101.DEFAULT_SERVOS, prediction, journal=path)
    for _ in range(300):
        left.tick()
    left.close()
    folded, closed = live.read_journal(path)
    assert folded["ended"] == "folded" and folded["end"]["folded"] is True
    assert [event["kind"] for event in folded["events"] if event["kind"] in ("stop", "fold")] == ["stop", "fold"]
    assert closed["ended"] == "closed" and closed["end"]["folded"] is False


def test_a_killed_app_leaves_everything_up_to_that_moment(tmp_path):
    path = tmp_path / live.JOURNAL_FILE
    script = tmp_path / "killed_run.py"
    script.write_text(KILLED_RUN)
    worker = subprocess.Popen([sys.executable, str(script), str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if path.is_file() and path.read_text().count('"kind":"cycle"') >= 3:
                break
            time.sleep(0.2)
        worker.send_signal(signal.SIGKILL)
        worker.wait(timeout=30)
    finally:
        if worker.poll() is None:
            worker.kill()
    (found,) = live.read_journal(path)
    assert found["ended"] == live.ABRUPT and found["end"] is None
    assert len(found["cycles"]) >= 3
    assert found["ticks"][-1]["t"] >= found["cycles"][-1]["t"]
    assert all(len(reading["temps_c"]) == 6 for reading in found["health"])


def test_the_session_saves_the_record_next_to_the_run_and_keeps_run_json(policy, settings, monkeypatch):
    from qurie.robots import store
    from qurie.server.hub import Hub
    from qurie.server.session import Session

    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    small = gate.GatePlan(worlds=8, batch=8, seed=3)
    monkeypatch.setattr(gate, "GatePlan", lambda: small)
    session = Session(quiet, Hub())
    try:
        session._connect_arm()
        session.spec = SHORT
        session._gate(session.job, policy)
        session.gate["result"]["passed"] = True
        session.policy = policy
        session.act("run_live", {})
        deadline = time.monotonic() + 60
        while session.live.log.cycle < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        session.act("stop", {})
        assert session.snapshot()["stage"] == "stopped"
        folder = quiet.path("jobs", session.job)
        (stopped,) = live.read_journal(folder / live.JOURNAL_FILE)
        assert stopped["ended"] == live.ABRUPT and stopped["events"][-1]["kind"] == "stop"
        session.act("fold", {})
        session.worker.join(timeout=120)
        assert session.snapshot()["stage"] == "done"
        (folded,) = live.read_journal(folder / live.JOURNAL_FILE)
        assert folded["ended"] == "folded"
        saved = json.loads((folder / live.RUN_FILE).read_text())
        assert saved["record"] == live.JOURNAL_FILE
        assert {"spec", "arm", "policy_sha256", "prediction_sha256", "result", "notes", "times_s", "shoulder_c", "predicted_c"} <= set(saved)
        assert saved["result"]["folded"] is True
    finally:
        session.close()
