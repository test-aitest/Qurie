import hashlib
import itertools
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from qurie.learn.ppo import Policy
from qurie.sim import so101, task
from qurie.sim.worlds import Ranges, Worlds, sample_worlds

PASS_SHARE = 0.99
BAND_C = 2.0
PREDICTION_FILE = "prediction.json"
GATE_FILE = "gate.json"
POLICY_FILE = "policy.json"


@dataclass(frozen=True)
class GatePlan:
    worlds: int = 1000
    batch: int = 250
    seed: int = 20_000
    threads: int = 0


@dataclass(frozen=True)
class GateResult:
    held: int
    of: int
    stopped: int
    missed: int
    peak_c: float
    hottest_room_c: float
    hottest_peak_c: float
    passed: bool
    seconds: float


@dataclass(frozen=True)
class Prediction:
    room_c: float
    times_s: list[float]
    shoulder_c: list[float]
    peak_c: float
    band_c: float


def verdict(held: int, of: int, reached_stop: bool) -> bool:
    return held >= math.ceil(PASS_SHARE * of - 1e-9) and not reached_stop


def _hour(policy: Policy, worlds: Worlds, spec: task.Spec, should_stop: Callable[[], bool], each: Callable[[], None] | None = None) -> bool:
    obs = worlds.reset()
    for _ in range(spec.cycles):
        action, _, _ = policy.act(obs, deterministic=True)
        obs = worlds.step(action).obs
        if each is not None:
            each()
        if should_stop():
            return False
        if not worlds.alive.any():
            break
    return True


def _sharer(on_share: Callable[[float], None], start: int, size: int, total: int, cycles: int) -> Callable[[], None]:
    count = itertools.count(1)
    return lambda: on_share((start + size * next(count) / cycles) / total)


def run(
    policy: Policy,
    spec: task.Spec,
    servos: tuple[so101.ServoThermal, ...],
    plan: GatePlan = GatePlan(),
    on_progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_share: Callable[[float], None] | None = None,
) -> GateResult | None:
    stop = should_stop or (lambda: False)
    began = time.monotonic()
    every = sample_worlds(np.random.default_rng(plan.seed), plan.worlds, Ranges(), spec)
    held = stopped = 0
    peaks: list[float] = []
    for start in range(0, plan.worlds, plan.batch):
        chunk = every[start : start + plan.batch]
        worlds = Worlds(chunk, spec, servos, threads=plan.threads)
        each = None if on_share is None else _sharer(on_share, start, len(chunk), plan.worlds, spec.cycles)
        try:
            if not _hour(policy, worlds, spec, stop, each):
                return None
            held += int(worlds.held().sum())
            stopped += int((worlds.stopped_at >= 0).sum())
            peaks.extend(float(v) for v in worlds.peak_c)
        finally:
            worlds.close()
        if on_progress is not None:
            on_progress(start + len(chunk), plan.worlds)
    hottest = int(np.argmax([w.room_c for w in every]))
    peak = max(peaks)
    return GateResult(
        held=held,
        of=plan.worlds,
        stopped=stopped,
        missed=plan.worlds - held - stopped,
        peak_c=round(peak, 2),
        hottest_room_c=round(every[hottest].room_c, 1),
        hottest_peak_c=round(peaks[hottest], 2),
        passed=verdict(held, plan.worlds, peak >= spec.stop_at_c),
        seconds=round(time.monotonic() - began, 1),
    )


def predict(policy: Policy, spec: task.Spec, servos: tuple[so101.ServoThermal, ...], room_c: float) -> Prediction:
    worlds = Worlds([task.World(room_c=room_c, cube_kg=spec.cube_kg)], spec, servos)
    trace: list[float] = []
    try:
        _hour(policy, worlds, spec, lambda: False, lambda: trace.append(float(worlds.temps()[0][1])))
    finally:
        worlds.close()
    trace.insert(0, room_c)
    trace += [trace[-1]] * (spec.cycles + 1 - len(trace))
    return Prediction(
        room_c=room_c,
        times_s=[i * spec.cycle_s for i in range(spec.cycles + 1)],
        shoulder_c=[round(v, 3) for v in trace],
        peak_c=round(max(trace), 3),
        band_c=BAND_C,
    )


def _digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seal(path: Path, prediction: Prediction) -> str:
    body = asdict(prediction)
    digest = _digest(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"prediction": body, "sha256": digest}, indent=2) + "\n")
    temporary.replace(path)
    return digest


def open_sealed(path: Path) -> Prediction:
    data = json.loads(path.read_text())
    if _digest(data["prediction"]) != data["sha256"]:
        raise ValueError("The prediction changed after it was sealed")
    return Prediction(**data["prediction"])
