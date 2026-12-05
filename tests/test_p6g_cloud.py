import hashlib
import json

import torch

from qurie.learn import cloud
from qurie.learn.coach import LearnPlan
from qurie.learn.ppo import PPOConfig
from qurie.sim import so101, task

SPEC = task.Spec(minutes=0.5)
PLAN = LearnPlan(iterations=4, worlds=8, test_worlds=2, tests=2, seed=0)


class FakeBox:
    def __init__(self, job: dict, steps: list[float]):
        self.job = job
        self.steps = steps
        self.terminated = False
        self.closed = False

    def lines(self):
        weights = cloud.unpack(self.job["start"]["weights"])
        first = self.job["start"]["iteration"]
        of = self.job["plan"]["iterations"]
        for iteration in range(first + 1, of + 1):
            if self.terminated:
                return
            weights = {key: value + 0.01 for key, value in weights.items()}
            yield {
                "kind": "learn.progress",
                "iteration": iteration,
                "of": of,
                "reward": 0.5,
                "lift_rate": 0.4,
                "seconds": 2.0,
                "round_sim_s": 600.0,
                "policy_loss": 0.0,
                "value_loss": 0.1,
                "kl": 0.0,
                "std": 0.6,
                "samples": 100,
            }
            if iteration / of in self.steps:
                yield {"kind": "learn.weights", "at": iteration / of, "iteration": iteration, "weights": cloud.pack(weights), "optimizer": ""}

    def terminate(self):
        self.terminated = True

    def close(self):
        self.closed = True


class Opener:
    def __init__(self, steps=(0.5, 1.0)):
        self.boxes: list[FakeBox] = []
        self.steps = list(steps)

    def __call__(self, job: dict) -> FakeBox:
        box = FakeBox(job, self.steps)
        self.boxes.append(box)
        return box


def _coach(tmp_path, opener, stop=lambda: False):
    events = []
    coach = cloud.CloudCoach(SPEC, tmp_path, PLAN, config=PPOConfig(), on_event=lambda kind, data: events.append((kind, data)), should_stop=stop, open_box=opener)
    return coach, events


def test_job_holds_only_the_task_the_heat_values_and_how_to_learn(tmp_path):
    coach, _ = _coach(tmp_path, Opener())
    job = coach.job()
    assert set(job) == {"spec", "servos", "plan", "ppo", "start"}
    assert job["spec"] == {"cube_kg": 0.2, "lift_m": 0.1, "cycle_s": 10.0, "minutes": 0.5, "stop_at_c": 60.0}
    assert [set(s) for s in job["servos"]] == [{"rth_k_per_w", "cth_j_per_k"}] * len(so101.JOINTS)
    assert job["start"]["iteration"] == 0
    text = json.dumps(job)
    assert str(tmp_path) not in text
    assert "home" not in text
    coach.close()


def test_box_weights_are_tested_on_the_mac_and_saved_at_the_end(tmp_path):
    opener = Opener()
    coach, events = _coach(tmp_path, opener)
    state = coach.run()
    kinds = [kind for kind, _ in events]
    tests = [data["at"] for kind, data in events if kind == "learn.test"]
    assert tests == [0.0, 0.5, 1.0]
    assert kinds.count("learn.progress") == PLAN.iterations
    assert state.finished and kinds[-1] == "learn.done"
    blob = (tmp_path / "policies").glob("policy-*.pt")
    path = next(blob)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == state.policy_sha256
    saved = torch.load(path, weights_only=True)["state_dict"]
    for key, value in coach.trainer.policy.state_dict().items():
        torch.testing.assert_close(saved[key], value)
    assert opener.boxes[0].closed
    coach.close()


def test_stop_turns_the_box_off_and_resumes_from_the_last_weights(tmp_path):
    opener = Opener()
    events = []

    def stop():
        return any(kind == "learn.test" and data["at"] == 0.5 for kind, data in events)

    coach = cloud.CloudCoach(SPEC, tmp_path, PLAN, config=PPOConfig(), on_event=lambda kind, data: events.append((kind, data)), should_stop=stop, open_box=opener)
    state = coach.run()
    assert state.paused == "Stopped by you"
    assert opener.boxes[0].terminated and opener.boxes[0].closed
    assert ("learn.paused", {"reason": "Stopped by you"}) in events
    assert not state.finished
    assert state.iteration == 2
    kept = {key: value.clone() for key, value in coach.trainer.policy.state_dict().items()}
    coach.should_stop = lambda: False
    state = coach.run(resume=True)
    again = opener.boxes[1].job["start"]
    assert again["iteration"] == 2
    for key, value in cloud.unpack(again["weights"]).items():
        torch.testing.assert_close(value, kept[key])
    assert state.finished
    coach.close()
