import json
import multiprocessing
import os
import queue
import sys
import threading
import time
from dataclasses import asdict

import numpy as np
import torch

from qurie.learn import gate
from qurie.learn.coach import LearnPlan, collect, pack_arrays, sample_tests, try_policy
from qurie.learn.ppo import Policy, PPOConfig, Trainer, pack, unpack
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE, Ranges, Worlds, sample_worlds

SHARE_STEP = 0.005
TEST_THREADS = 16


def _servos(job: dict) -> tuple[so101.ServoThermal, ...]:
    return so101.scaled(so101.DEFAULT_SERVOS, [s["rth_k_per_w"] for s in job["servos"]], [s["cth_j_per_k"] for s in job["servos"]])


def _ranges(job: dict) -> Ranges:
    return Ranges(**{k: tuple(v) if isinstance(v, list | tuple) else v for k, v in job.get("ranges", {}).items()})


def _gate(job: dict, emit) -> None:
    policy = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())
    policy.load_state_dict(unpack(job["weights"]))
    last = [0.0]

    def share(value: float) -> None:
        if value - last[0] >= SHARE_STEP or value >= 1.0:
            last[0] = value
            emit("gate.share", share=value)

    result = gate.run(policy, task.Spec(**job["spec"]), _servos(job), gate.GatePlan(**job["plan"]), on_progress=lambda done, of: emit("gate.progress", done=done, of=of), on_share=share)
    emit("gate.result", **asdict(result))


def main() -> None:
    events = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    job = json.loads(sys.stdin.read())

    writing = threading.Lock()

    def emit(kind: str, **data) -> None:
        line = json.dumps({"kind": kind, **data}) + "\n"
        with writing:
            events.write(line)

    if job.get("kind") == "gate":
        _gate(job, emit)
        return
    _learn(job, emit)


def _tests(job: dict, inbox, outbox) -> None:
    torch.set_num_threads(1)
    spec = task.Spec(**job["spec"])
    plan = LearnPlan(**job["plan"])
    worlds = Worlds(sample_tests(plan, spec, _ranges(job)), spec, _servos(job), threads=TEST_THREADS)
    policy = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig(**job["ppo"]))
    while (item := inbox.get()) is not None:
        at, weights = item
        policy.load_state_dict(unpack(weights))
        result = try_policy(worlds, policy, spec, at, lambda kind, data: outbox.put((kind, pack_arrays(data))), lambda: False)
        outbox.put(("learn.test", asdict(result)))
    worlds.close()
    outbox.put(None)


class Tester:
    def __init__(self, job: dict, emit):
        context = multiprocessing.get_context("spawn")
        self.inbox = context.Queue()
        self.outbox = context.Queue()
        self.process = context.Process(target=_tests, args=({key: job[key] for key in ("spec", "servos", "plan", "ppo", "ranges") if key in job}, self.inbox, self.outbox), daemon=True)
        self.process.start()
        self.failed = False
        self.relay = threading.Thread(target=self._relay, args=(emit,), daemon=True)
        self.relay.start()

    def _relay(self, emit) -> None:
        while True:
            try:
                item = self.outbox.get(timeout=1.0)
            except queue.Empty:
                if not self.process.is_alive():
                    self.failed = True
                    return
                continue
            if item is None:
                return
            kind, data = item
            emit(kind, **data)

    def check(self, at: float, weights: str) -> None:
        if self.failed:
            raise RuntimeError("The small tests stopped in the cloud box")
        self.inbox.put((at, weights))

    def finish(self) -> None:
        self.inbox.put(None)
        self.relay.join()
        self.process.join()
        if self.failed or self.process.exitcode != 0:
            raise RuntimeError("The small tests stopped in the cloud box")


def _learn(job: dict, emit) -> None:
    from qurie.sim.gpu import GpuWorlds

    spec = task.Spec(**job["spec"])
    servos = _servos(job)
    plan = LearnPlan(**job["plan"])
    config = PPOConfig(**job["ppo"])
    first = int(job["start"]["iteration"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = Trainer(OBS_SIZE, ACTION_SIZE, config, seed=plan.seed + first, device=device)
    trainer.policy.load_state_dict(unpack(job["start"]["weights"], device))
    if job["start"]["optimizer"]:
        trainer.optimizer.load_state_dict(unpack(job["start"]["optimizer"], device))
    rng = np.random.default_rng(plan.seed + first)
    worlds = GpuWorlds(sample_worlds(rng, plan.worlds, _ranges(job), spec), spec, servos)
    test_every = max(1, plan.iterations // plan.tests)
    tester = Tester(job, emit) if job.get("test") else None
    if tester is not None and job["test"]["start"]:
        tester.check(round(first / plan.iterations, 3), pack(trainer.policy.weights()))
    for iteration in range(first + 1, plan.iterations + 1):
        began = time.monotonic()
        batch, collected = collect(worlds, trainer.policy, rng, spec, plan.episode_cycles)
        stats = trainer.update(batch)
        emit(
            "learn.progress",
            iteration=iteration,
            of=plan.iterations,
            reward=float(batch.rewards[batch.valid].mean()),
            lift_rate=collected[0] / max(1, collected[1]),
            seconds=time.monotonic() - began,
            round_sim_s=plan.episode_cycles * spec.cycle_s,
            worlds=plan.worlds,
            **stats,
        )
        if iteration % test_every == 0 or iteration == plan.iterations:
            weights = pack(trainer.policy.weights())
            emit("learn.weights", at=iteration / plan.iterations, iteration=iteration, weights=weights, optimizer=pack(trainer.optimizer.state_dict()))
            if tester is not None:
                tester.check(round(iteration / plan.iterations, 3), weights)
    if tester is not None:
        tester.finish()


if __name__ == "__main__":
    main()
