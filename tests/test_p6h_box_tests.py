import json
import subprocess
import sys
from dataclasses import asdict, replace

import numpy as np
import pytest

from qurie.learn import cloud
from qurie.learn import coach as learning
from qurie.learn.coach import Coach, LearnPlan, pack_arrays
from qurie.learn.ppo import PPOConfig
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import task

SPEC = task.Spec(minutes=0.5)
PLAN = LearnPlan(iterations=4, worlds=8, episode_cycles=2, test_worlds=3, tests=2, seed=0)


def _test_line(at: float, held: int = 0) -> dict:
    return {"kind": "learn.test", **asdict(learning.TestResult(at=at, held=held, of=3, lift_rate=0.4, peak_c=40.0, peaks_c=[40.0] * 3, stopped_at=[-1] * 3, choice={}))}


def _arms_line(at: float) -> dict:
    data = {"at": at, "cycle": 1, "of": 3, "joints": np.zeros((3, 4, 6)), "cubes": np.zeros((3, 4, 3)), "temps": np.full((3, 6), 30.0), "alive": np.ones(3, bool)}
    return {"kind": "learn.arms", **pack_arrays(data)}


class BoxThatTests:
    def __init__(self, job: dict, held: list[int]):
        self.job = job
        self.held = held
        self.terminated = False
        self.closed = False

    def lines(self):
        weights = self.job["start"]["weights"]
        first = self.job["start"]["iteration"]
        of = self.job["plan"]["iterations"]
        every = of // self.job["plan"]["tests"]
        held = iter(self.held)
        if self.job["test"]["start"]:
            yield _arms_line(first / of)
            yield _test_line(first / of, next(held))
        for iteration in range(first + 1, of + 1):
            if self.terminated:
                return
            yield {"kind": "learn.progress", "iteration": iteration, "of": of, "reward": 0.5, "lift_rate": 0.4, "seconds": 1.0, "round_sim_s": 20.0}
            if iteration % every == 0:
                yield {"kind": "learn.weights", "at": iteration / of, "iteration": iteration, "weights": weights, "optimizer": ""}
                yield _arms_line(iteration / of)
                yield _test_line(iteration / of, next(held))

    def terminate(self):
        self.terminated = True

    def close(self):
        self.closed = True


def _coach(tmp_path, held, plan=PLAN):
    boxes, events = [], []

    def opener(job):
        boxes.append(BoxThatTests(job, held))
        return boxes[-1]

    coach = cloud.CloudCoach(SPEC, tmp_path, plan, config=PPOConfig(), on_event=lambda kind, data: events.append((kind, data)), open_box=opener, box_tests=True)
    return coach, boxes, events


def test_a_shared_server_takes_the_small_tests_from_the_box_and_runs_none_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(Coach, "small_test", lambda self, at: pytest.fail("the server ran a small test"))
    coach, boxes, events = _coach(tmp_path, [0, 1, 3])
    state = coach.run()
    assert boxes[0].job["test"] == {"start": True}
    assert [data["at"] for kind, data in events if kind == "learn.test"] == [0.0, 0.5, 1.0]
    assert [test.held for test in state.tests] == [0, 1, 3]
    arms = [data for kind, data in events if kind == "learn.arms"]
    assert len(arms) == 3
    assert arms[0]["joints"].shape == (3, 4, 6) and arms[0]["joints"].dtype == np.float32
    assert arms[0]["alive"].dtype == bool and arms[0]["temps"][0, 0] == pytest.approx(30.0)
    assert state.finished and events[-1][0] == "learn.done"
    assert boxes[0].closed
    coach.close()


def test_a_stalled_box_test_pauses_the_learning_and_turns_the_box_off(tmp_path):
    plan = replace(PLAN, iterations=8, tests=8, pause_after=0.3, pause_streak=3)
    coach, boxes, events = _coach(tmp_path, [0] * 9, plan)
    state = coach.run()
    assert state.paused.startswith("3 tests in a row did not get better")
    assert boxes[0].terminated and boxes[0].closed
    assert not state.finished
    assert [kind for kind, _ in events][-1] == "learn.paused"
    coach.close()


def test_a_resumed_box_tests_its_start_weights_only_when_they_were_not_tested(tmp_path):
    coach, _, _ = _coach(tmp_path, [])
    coach.state.iteration, coach.state.progress = 2, 0.5
    coach.state.tests = [learning.TestResult(at=0.5, held=0, of=3, lift_rate=0.0, peak_c=30.0, peaks_c=[], stopped_at=[], choice={})]
    assert coach.job()["test"] == {"start": False}
    coach.state.iteration, coach.state.progress = 3, 0.75
    assert coach.job()["test"] == {"start": True}
    coach.close()


def test_a_mac_server_keeps_its_job_and_tests_as_before(tmp_path):
    coach = cloud.CloudCoach(SPEC, tmp_path, PLAN, config=PPOConfig())
    assert "test" not in coach.job()
    coach.close()


@pytest.mark.parametrize(("login", "in_box"), [("local", False), ("open", True)])
def test_the_box_runs_the_small_tests_only_when_the_server_is_shared(settings, login, in_box):
    session = Session(replace(settings, agent="none", compute="gpu", login=login), Hub())
    try:
        session.spec = SPEC
        coach = session._new_coach(lambda kind, data: None, lambda: False)
        assert coach.box_tests is in_box
        coach.close()
    finally:
        session.close()


def test_the_box_tests_give_the_same_numbers_as_the_server_for_the_same_weights(tmp_path):
    coach = cloud.CloudCoach(SPEC, tmp_path, PLAN, config=PPOConfig(minibatch=16), box_tests=True)
    job = coach.job()
    done = subprocess.run([sys.executable, "-m", "qurie.learn.box"], input=json.dumps(job), capture_output=True, text=True, check=True, timeout=600)
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    kinds = [line["kind"] for line in lines]
    assert kinds.index("learn.test") < kinds.index("learn.progress")
    box_tests = {line["at"]: line for line in lines if line["kind"] == "learn.test"}
    assert sorted(box_tests) == [0.0, 0.5, 1.0]
    weights = {0.0: job["start"]["weights"], **{line["at"]: line["weights"] for line in lines if line["kind"] == "learn.weights"}}
    for at, packed in weights.items():
        coach.trainer.policy.load_state_dict(cloud.unpack(packed))
        here = asdict(coach.small_test(round(at, 3)))
        there = {key: value for key, value in box_tests[round(at, 3)].items() if key != "kind"}
        assert there == here
    coach.close()
