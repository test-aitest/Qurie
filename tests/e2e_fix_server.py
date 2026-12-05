import sys
import time
import uuid
from types import SimpleNamespace

import torch

from qurie import cli
from qurie.brain import advise
from qurie.crew import agent
from qurie.learn import realistic
from qurie.learn.coach import LearnState
from qurie.learn.gate import GateResult
from qurie.learn.ppo import Policy
from qurie.server import session
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

PAUSE = "3 tests in a row did not get better, 13 of 64 held the hour"


class StallingCoach:
    made = 0

    def __init__(self, spec, home, plan, servos, config, on_event, should_stop, ranges):
        StallingCoach.made += 1
        self.first = StallingCoach.made == 1
        self.spec = spec
        self.home = home
        self.on_event = on_event
        self.trainer = SimpleNamespace(policy=Policy(OBS_SIZE, ACTION_SIZE, config))

    def run(self, resume: bool = False):
        self.on_event("learn.start", {"plan": {"iterations": 60, "worlds": 64}, "spec": {}})
        cycles = round(40 * 60 / self.spec.cycle_s)
        for step, held in enumerate((0, 9, 12, 13, 13, 13), start=1):
            time.sleep(0.2)
            self.on_event("learn.progress", {"progress": step / 10, "iteration": step * 6, "of": 60, "elapsed_s": step * 30.0, "seconds": 5.0, "round_sim_s": 1.0, "lift_rate": 0.4})
            self.on_event("learn.test", {"at": step / 10, "held": held, "of": 64, "peak_c": 61.0, "lift_rate": 0.4, "stopped_at": [cycles] * (64 - held - 4) + [-1] * (held + 4)})
        if self.first:
            self.on_event("learn.paused", {"reason": PAUSE})
            return LearnState(paused=PAUSE)
        path, digest = self.save()
        self.on_event("learn.done", {"policy": path, "sha256": digest, "elapsed_s": 180.0})
        return LearnState(iteration=60, finished=True, policy_path=path)

    def save(self) -> tuple[str, str]:
        folder = self.home / "policies"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"policy-{uuid.uuid4().hex[:12]}.pt"
        torch.save({"state_dict": self.trainer.policy.weights()}, path)
        return str(path), "0" * 64

    def close(self):
        pass


def failing_gate(*args, on_progress=None, **kwargs):
    for done in (250, 500, 750, 1000):
        time.sleep(0.2)
        on_progress(done, 1000)
    return GateResult(held=912, of=1000, stopped=81, missed=7, peak_c=61.0, hottest_room_c=32.0, hottest_peak_c=61.0, passed=False, seconds=12.0)


def no_network(*args, **kwargs):
    raise RuntimeError("The fix e2e server never calls a real model")


def default_motion(found, request, spec, kinds, *args, **kwargs):
    return session.motion.default(spec, kinds[0])


def reads_the_evidence(found, evidence, was, tried=(), fixed=()):
    heat = [line.id for line in evidence if line.label.endswith("K/W")][:1]
    tests = [line.id for line in evidence if line.at is not None][-3:]
    checked = [line.id for line in evidence if "world check" in line.label]
    cause = (checked + heat) if checked else (tests + heat)
    raw = {
        "cause": [{"text": "Most tries reach 60 °C at the shoulder near 40 minutes.", "cites": cause}],
        "why": [{"text": "Fewer lifts give the shoulder more time to cool between lifts.", "cites": heat}],
        "change": {"weight_g": was["weight_g"], "lifts_per_minute": was["per_minute"] - 1, "minutes": was["minutes"]},
    }
    return advise.check(raw, evidence, was, by="Gemini", model="gemini-4-carbon", tried=list(tried))


session.SIM_SPEED = 2000.0
session.ROUNDS = 1
session.CHECK = realistic.RealCheck(worlds=1, batch=1, threads=1)
session.Coach = StallingCoach
session.gate.run = failing_gate
session.gate.predict = lambda *args: SimpleNamespace(times_s=[0.0, 60.0], shoulder_c=[30.0, 55.0], peak_c=55.0, band_c=2.0, room_c=25.0)
session.gate.seal = lambda path, prediction: "0" * 64
session.ledger.commit = lambda *args: ""
session.advise.ask = reads_the_evidence
agent.find = lambda choice="auto": agent.Agent("Gemini", "gemini-4-carbon", via=agent.VERTEX)
agent.ask_vertex = no_network
session.motion.propose = default_motion
session.gate.GatePlan = lambda: SimpleNamespace(worlds=1000)
sys.exit(cli.main(["serve", "--no-open", "--port", sys.argv[1]]))
