import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from qurie.robots import store
from qurie.server import session as module
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import task


class SlowCoach:
    runs: list[bool] = []
    release = threading.Event()

    def __init__(self, *args, **kwargs):
        self.trainer = SimpleNamespace(policy=None)

    def run(self, resume: bool = False):
        SlowCoach.runs.append(resume)
        SlowCoach.release.wait(10)
        return SimpleNamespace(finished=False)

    def close(self):
        pass


@pytest.fixture
def waiting(settings, monkeypatch):
    SlowCoach.runs = []
    SlowCoach.release = threading.Event()
    monkeypatch.setattr(module, "Coach", SlowCoach)
    monkeypatch.setattr(Session, "_cert_view", lambda self: None)
    chosen = replace(settings, agent="none")
    store.add(chosen, "so101")
    made = Session(chosen, Hub())
    made.spec = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=10.0, stop_at_c=60.0)
    made.cert = SimpleNamespace(passed=True)
    made.stage = "cert"
    yield made
    SlowCoach.release.set()
    made.close()


def test_asking_to_learn_while_it_learns_does_not_start_a_second_run(waiting):
    waiting.act("learn", {})
    first = waiting.worker
    waiting.act("learn", {})
    waiting.act("learn", {})
    assert waiting.worker is first
    SlowCoach.release.set()
    first.join(timeout=10)
    assert SlowCoach.runs == [False]


def test_learning_needs_a_passed_heat_check(waiting):
    waiting.cert = SimpleNamespace(passed=False)
    with pytest.raises(ValueError):
        waiting.act("learn", {})
    assert SlowCoach.runs == []


def test_learn_after_a_pause_resumes_the_same_coach(waiting):
    waiting.act("learn", {})
    SlowCoach.release.set()
    waiting.worker.join(timeout=10)
    SlowCoach.release.clear()
    waiting.act("learn", {})
    SlowCoach.release.set()
    waiting.worker.join(timeout=10)
    assert SlowCoach.runs == [False, True]


def test_resume_while_it_runs_does_not_start_a_second_run(waiting):
    waiting.act("learn", {})
    first = waiting.worker
    waiting.act("resume", {})
    assert waiting.worker is first
    SlowCoach.release.set()
    first.join(timeout=10)
    assert SlowCoach.runs == [False]
