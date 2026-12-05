import json
import subprocess
import sys
from dataclasses import asdict, replace

import pytest
import torch

from qurie.learn import cloud, gate
from qurie.learn.ppo import Policy, PPOConfig
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

SPEC = task.Spec(minutes=0.5)
PLAN = gate.GatePlan(worlds=6, batch=3)


def _policy() -> Policy:
    torch.manual_seed(3)
    return Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())


class FakeBox:
    def __init__(self, job, lines):
        self.job = job
        self.planned = lines
        self.terminated = False
        self.closed = False

    def lines(self):
        for line in self.planned:
            if self.terminated:
                return
            yield dict(line)

    def terminate(self):
        self.terminated = True

    def close(self):
        self.closed = True


def test_the_gate_job_holds_only_the_policy_the_task_and_the_plan():
    job = cloud.gate_job(_policy(), SPEC, so101.DEFAULT_SERVOS, PLAN)
    assert set(job) == {"kind", "spec", "servos", "plan", "weights"}
    assert job["kind"] == "gate"
    assert job["plan"] == {**asdict(PLAN), "threads": cloud.CPU_BOX}
    assert "home" not in json.dumps(job)


def test_the_box_program_gives_the_same_answer_as_this_machine():
    policy = _policy()
    here = gate.run(policy, SPEC, so101.DEFAULT_SERVOS, PLAN)
    job = cloud.gate_job(policy, SPEC, so101.DEFAULT_SERVOS, PLAN)
    job["plan"]["threads"] = 2
    done = subprocess.run([sys.executable, "-m", "qurie.learn.box"], input=json.dumps(job), capture_output=True, text=True, check=True, timeout=300)
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    kinds = [line["kind"] for line in lines]
    assert kinds.count("gate.progress") == 2
    assert "gate.share" in kinds
    result = lines[-1]
    assert result["kind"] == "gate.result"
    result.pop("kind")
    result.pop("seconds")
    expected = asdict(here)
    expected.pop("seconds")
    assert result == expected


def test_the_cloud_gate_passes_progress_and_returns_the_result():
    expected = gate.GateResult(held=6, of=6, stopped=0, missed=0, peak_c=50.0, hottest_room_c=30.0, hottest_peak_c=49.0, passed=True, seconds=1.0)
    lines = [
        {"kind": "gate.share", "share": 0.25},
        {"kind": "gate.progress", "done": 3, "of": 6},
        {"kind": "gate.share", "share": 0.75},
        {"kind": "gate.progress", "done": 6, "of": 6},
        {"kind": "gate.result", **asdict(expected)},
    ]
    boxes = []

    def opener(job):
        boxes.append(FakeBox(job, lines))
        return boxes[-1]

    progress, shares = [], []
    result = cloud.run_gate(_policy(), SPEC, so101.DEFAULT_SERVOS, PLAN, on_progress=lambda d, o: progress.append((d, o)), on_share=shares.append, open_box=opener)
    assert result == expected
    assert progress == [(3, 6), (6, 6)]
    assert shares == [0.25, 0.75]
    assert boxes[0].closed


def test_stopping_turns_the_gate_box_off():
    lines = [{"kind": "gate.progress", "done": 3, "of": 6}, {"kind": "gate.progress", "done": 6, "of": 6}]
    boxes = []

    def opener(job):
        boxes.append(FakeBox(job, lines))
        return boxes[-1]

    seen = []
    result = cloud.run_gate(_policy(), SPEC, so101.DEFAULT_SERVOS, PLAN, on_progress=lambda d, o: seen.append(d), should_stop=lambda: bool(seen), open_box=opener)
    assert result is None
    assert boxes[0].terminated and boxes[0].closed


def test_a_box_that_ends_without_an_answer_is_an_error():
    def opener(job):
        return FakeBox(job, [{"kind": "gate.progress", "done": 3, "of": 6}])

    with pytest.raises(RuntimeError, match="1,000 worlds"):
        cloud.run_gate(_policy(), SPEC, so101.DEFAULT_SERVOS, PLAN, open_box=opener)


@pytest.mark.parametrize(("compute", "where"), [("mac", "here"), ("gpu", "cloud")])
def test_the_session_tries_new_worlds_where_the_learning_ran(settings, monkeypatch, compute, where):
    used = []
    monkeypatch.setattr(gate, "run", lambda *a, **k: used.append("here"))
    monkeypatch.setattr(cloud, "run_gate", lambda *a, **k: used.append("cloud"))
    session = Session(replace(settings, agent="none", compute=compute), Hub())
    try:
        session.spec = SPEC
        session._gate(session.job, _policy())
    finally:
        session.close()
    assert used == [where]
