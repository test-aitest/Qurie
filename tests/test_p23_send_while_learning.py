import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from test_p17_brain import cert

from qurie.learn import realistic
from qurie.learn.coach import LearnState
from qurie.learn.ppo import Policy
from qurie.robots import store
from qurie.server import session as module
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

NEXT = "Lift the 200 g weight 6 times a minute for 30 minutes."


class SlowCoach:
    running = threading.Event()
    release = threading.Event()

    def __init__(self, spec, home, plan, servos, config, on_event, should_stop, ranges):
        self.on_event = on_event
        self.should_stop = should_stop
        self.trainer = SimpleNamespace(policy=Policy(OBS_SIZE, ACTION_SIZE, config))

    def run(self, resume: bool = False):
        self.on_event("learn.start", {"plan": {"iterations": 60, "worlds": 64}, "spec": {}})
        SlowCoach.running.set()
        SlowCoach.release.wait(30)
        self.on_event("learn.arms", {"at": 0.1, "cycle": 1, "joints": np.zeros((1, 2, 6)), "cubes": np.zeros((1, 2, 3)), "temps": np.zeros((1, 6)), "alive": np.ones(1, bool)})
        return LearnState(paused="Stopped by you") if self.should_stop() else LearnState(iteration=1)

    def close(self):
        pass


def test_a_new_request_while_learning_stops_the_old_learning_and_starts_the_new_task(settings, monkeypatch):
    SlowCoach.running, SlowCoach.release = threading.Event(), threading.Event()
    monkeypatch.setattr(module, "Coach", SlowCoach)
    monkeypatch.setattr(module, "ROUNDS", 1)
    monkeypatch.setattr(module, "CHECK", realistic.RealCheck(worlds=1, batch=1, threads=1))
    chosen = replace(settings, agent="none", agree_motion=True)
    store.add(chosen, "so101")
    made = Session(chosen, Hub())
    try:
        made.arm_mode = "sim"
        made.request = "Lift 300 g 6 times a minute for an hour."
        made.spec = task.Spec(cube_kg=0.3, cycle_s=10.0, minutes=60.0, stop_at_c=60.0)
        made.cert = cert()
        made.stage = "cert"
        made.settings.path("jobs", made.job).mkdir(parents=True)
        old_job = made.job
        made.act("learn", {})
        learning = made.worker
        assert SlowCoach.running.wait(30)
        made.act("send", {"text": NEXT})
        SlowCoach.release.set()
        learning.join(timeout=30)
        made.worker.join(timeout=60)
        state = made.snapshot()
        assert not learning.is_alive()
        assert state["error"] == ""
        assert made.job != old_job
        assert state["request"] == NEXT
        assert state["stage"] == "motion"
        assert state["motion"]["state"] == "proposed"
        assert state["learn"]["of"] == 0
    finally:
        made.close()
