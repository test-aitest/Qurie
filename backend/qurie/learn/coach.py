import base64
import hashlib
import io
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from qurie import words
from qurie.learn.ppo import Batch, Policy, PPOConfig, Trainer
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE, Ranges, Worlds, sample_worlds

TYPICAL_RISE_K = np.array([0.5, 18.0, 22.0, 10.0, 0.5, 12.0])
TAU_S = 720.0
FRAME_EVERY = 13
TEST_SEED = 10_000


@dataclass(frozen=True)
class LearnPlan:
    iterations: int = 60
    worlds: int = 64
    episode_cycles: int = 60
    test_worlds: int = 64
    tests: int = 10
    seed: int = 0
    pause_after: float = 0.3
    pause_streak: int = 3
    pause_gain: int = 3
    target_share: float = 0.94


@dataclass
class TestResult:
    at: float
    held: int
    of: int
    lift_rate: float
    peak_c: float
    peaks_c: list[float]
    stopped_at: list[int]
    choice: dict


@dataclass
class LearnState:
    progress: float = 0.0
    iteration: int = 0
    tests: list[TestResult] = field(default_factory=list)
    paused: str = ""
    finished: bool = False
    policy_path: str = ""
    policy_sha256: str = ""
    started_s: float = 0.0
    elapsed_s: float = 0.0


Event = Callable[[str, dict], None]


def warm_start(rng: np.random.Generator, count: int, cycles: int, cycle_s: float, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    start = rng.integers(0, max(1, cycles - horizon // 2), count)
    elapsed = start * cycle_s
    level = 1.0 - np.exp(-elapsed / TAU_S)
    warm = level[:, None] * TYPICAL_RISE_K[None, :] * rng.uniform(0.5, 1.3, (count, 6))
    return start, warm


def collect(worlds: Worlds, policy: Policy, rng: np.random.Generator, spec: task.Spec, horizon: int) -> tuple[Batch, list[int]]:
    start, warm = warm_start(rng, worlds.count, spec.cycles, spec.cycle_s, horizon)
    obs = worlds.reset(start, warm)
    shape = (horizon, worlds.count)
    batch = Batch(
        obs=np.zeros((*shape, OBS_SIZE), np.float32),
        actions=np.zeros((*shape, ACTION_SIZE), np.float32),
        logp=np.zeros(shape, np.float32),
        values=np.zeros(shape),
        rewards=np.zeros(shape),
        terminated=np.zeros(shape, bool),
        truncated=np.zeros(shape, bool),
        next_values=np.zeros(shape),
        valid=np.zeros(shape, bool),
    )
    collected = [0, 0]
    for t in range(horizon):
        alive = worlds.alive & (worlds.cycle < spec.cycles)
        action, logp, value = policy.act(obs)
        result = worlds.step(action)
        collected[0] += int((result.lifted & alive).sum())
        collected[1] += int(alive.sum())
        batch.obs[t], batch.actions[t], batch.logp[t], batch.values[t] = obs, action, logp, value
        batch.rewards[t] = result.reward
        batch.terminated[t] = result.terminated
        batch.truncated[t] = result.truncated | (alive & ~result.terminated & (t == horizon - 1))
        batch.next_values[t] = policy.values(result.obs)
        batch.valid[t] = alive
        obs = result.obs
        if not (worlds.alive & (worlds.cycle < spec.cycles)).any():
            break
    return batch, collected


def sample_tests(plan: LearnPlan, spec: task.Spec, ranges: Ranges = Ranges()) -> list[task.World]:
    return sample_worlds(np.random.default_rng(plan.seed + TEST_SEED), plan.test_worlds, ranges, spec)


def try_policy(worlds: Worlds, policy: Policy, spec: task.Spec, at: float, on_event: Event, should_stop: Callable[[], bool]) -> TestResult:
    obs = worlds.reset()
    for cycle in range(spec.cycles):
        action, _, _ = policy.act(obs, deterministic=True)
        result = worlds.step(action)
        obs = result.obs
        if cycle % 6 == 0 or cycle == spec.cycles - 1:
            on_event(
                "learn.arms",
                {
                    "at": at,
                    "cycle": cycle + 1,
                    "of": spec.cycles,
                    "joints": worlds.joint_paths(FRAME_EVERY),
                    "cubes": worlds.cube_paths(FRAME_EVERY),
                    "temps": worlds.temps(),
                    "alive": worlds.alive.copy(),
                },
            )
        if should_stop():
            break
        if not worlds.alive.any():
            break
    held = worlds.held()
    return TestResult(
        at=at,
        held=int(held.sum()),
        of=worlds.count,
        lift_rate=float(worlds.lifts.sum() / max(1, worlds.tries.sum())),
        peak_c=float(worlds.peak_c.max()),
        peaks_c=[round(float(v), 1) for v in worlds.peak_c],
        stopped_at=[int(v) for v in worlds.stopped_at],
        choice=worlds.choices[0].describe() if worlds.choices else {},
    )


def _wire(value: np.ndarray) -> np.ndarray:
    return value.astype("<f4") if value.dtype.kind == "f" else value


def pack_arrays(data: dict) -> dict:
    return {
        key: {"dtype": _wire(value).dtype.str, "shape": list(value.shape), "bytes": base64.b64encode(_wire(value).tobytes()).decode()} if isinstance(value, np.ndarray) else value
        for key, value in data.items()
    }


def unpack_arrays(data: dict) -> dict:
    return {
        key: np.frombuffer(base64.b64decode(value["bytes"]), dtype=value["dtype"]).reshape(value["shape"]) if isinstance(value, dict) and "bytes" in value else value for key, value in data.items()
    }


class Coach:
    def __init__(
        self,
        spec: task.Spec,
        home: Path,
        plan: LearnPlan = LearnPlan(),
        servos: tuple[so101.ServoThermal, ...] = so101.DEFAULT_SERVOS,
        config: PPOConfig = PPOConfig(),
        on_event: Event | None = None,
        should_stop: Callable[[], bool] | None = None,
        ranges: Ranges = Ranges(),
    ):
        self.spec = spec
        self.home = home
        self.plan = plan
        self.servos = servos
        self.config = config
        self.ranges = ranges
        self.on_event = on_event or (lambda kind, data: None)
        self.should_stop = should_stop or (lambda: False)
        self.state = LearnState()
        self.rng = np.random.default_rng(plan.seed)
        self.trainer = Trainer(OBS_SIZE, ACTION_SIZE, config, seed=plan.seed)
        self.test_worlds = sample_tests(plan, spec, ranges)
        self._train_worlds: Worlds | None = None
        self.tester = Worlds(self.test_worlds, spec, servos)

    @property
    def train_worlds(self) -> Worlds:
        if self._train_worlds is None:
            self._train_worlds = Worlds(sample_worlds(self.rng, self.plan.worlds, self.ranges, self.spec), self.spec, self.servos)
        return self._train_worlds

    def close(self) -> None:
        if self._train_worlds is not None:
            self._train_worlds.close()
        self.tester.close()

    def _collect(self) -> Batch:
        batch, self.collected = collect(self.train_worlds, self.trainer.policy, self.rng, self.spec, self.plan.episode_cycles)
        return batch

    def small_test(self, at: float) -> TestResult:
        test = try_policy(self.tester, self.trainer.policy, self.spec, at, self.on_event, self.should_stop)
        self.state.tests.append(test)
        self.on_event("learn.test", asdict(test))
        return test

    def _should_pause(self) -> str:
        tests = self.state.tests
        if self.state.progress < self.plan.pause_after or len(tests) < self.plan.pause_streak + 1:
            return ""
        recent = tests[-(self.plan.pause_streak + 1) :]
        gains = [b.held - a.held for a, b in pairwise(recent)]
        latest = recent[-1]
        if all(g < self.plan.pause_gain for g in gains) and latest.held < self.plan.target_share * latest.of:
            return f"{len(gains)} tests in a row did not get better, {latest.held} of {latest.of} held {words.span(self.spec.minutes)}"
        return ""

    def save(self) -> tuple[str, str]:
        folder = self.home / "policies"
        folder.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        torch.save(
            {
                "state_dict": self.trainer.policy.weights(),
                "spec": asdict(self.spec),
                "plan": asdict(self.plan),
                "obs_size": OBS_SIZE,
                "action_size": ACTION_SIZE,
                "actions": list(task.ACTION_NAMES),
            },
            buffer,
        )
        blob = buffer.getvalue()
        digest = hashlib.sha256(blob).hexdigest()
        path = folder / f"policy-{digest[:12]}.pt"
        path.write_bytes(blob)
        return str(path), digest

    def run(self, resume: bool = False) -> LearnState:
        state = self.state
        if not resume:
            state.started_s = time.monotonic()
            self.on_event("learn.start", {"plan": asdict(self.plan), "spec": asdict(self.spec)})
            self.small_test(0.0)
        state.paused = ""
        test_every = max(1, self.plan.iterations // self.plan.tests)
        while state.iteration < self.plan.iterations:
            if self.should_stop():
                state.paused = "Stopped by you"
                self.on_event("learn.paused", {"reason": state.paused})
                return state
            began = time.monotonic()
            batch = self._collect()
            stats = self.trainer.update(batch)
            state.iteration += 1
            state.progress = state.iteration / self.plan.iterations
            state.elapsed_s = time.monotonic() - state.started_s
            per_iteration = time.monotonic() - began
            self.on_event(
                "learn.progress",
                {
                    "progress": state.progress,
                    "iteration": state.iteration,
                    "of": self.plan.iterations,
                    "reward": float(batch.rewards[batch.valid].mean()),
                    "lift_rate": self.collected[0] / max(1, self.collected[1]),
                    "seconds": per_iteration,
                    "round_sim_s": self.plan.episode_cycles * self.spec.cycle_s,
                    "elapsed_s": state.elapsed_s,
                    **stats,
                },
            )
            if state.iteration % test_every == 0 or state.iteration == self.plan.iterations:
                self.small_test(round(state.progress, 3))
                reason = self._should_pause()
                if reason and state.iteration < self.plan.iterations:
                    state.paused = reason
                    self.on_event("learn.paused", {"reason": reason})
                    return state
        state.policy_path, state.policy_sha256 = self.save()
        state.finished = True
        state.elapsed_s = time.monotonic() - state.started_s
        self.on_event("learn.done", {"policy": state.policy_path, "sha256": state.policy_sha256, "elapsed_s": state.elapsed_s})
        return state
