import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from qurie.arm import quirks
from qurie.arm.quirks import SO101_REAL, Profile
from qurie.heat import fit
from qurie.learn import gate, stats
from qurie.learn.ppo import Policy, PPOConfig
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE, Ranges, Worlds

TRIALS_FORMAT = "qurie.real-trials/1"
COMPARISON_FORMAT = "qurie.comparison/1"
COMPARISON_FILE = "comparison.json"
SIDES = ("before", "after")
METRICS = ("cycles", "minutes_running", "peak_c")
SHARES = ("held", "stopped")


@dataclass(frozen=True)
class RealArm:
    robot: str
    heat_source: str
    servos: tuple[so101.ServoThermal, ...]
    ambient_c: float
    start_rise_c: tuple[float, ...]
    delay_s: tuple[float, float]
    sag_rad_per_nm: tuple[float, ...]
    supply_v: float
    joints: tuple[str, ...] = so101.JOINTS
    note: str = ""
    fingerprint: str = ""
    torque_loss_per_c: float = 0.0

    def generic(self) -> "RealArm":
        return replace(self, heat_source="generic", servos=so101.DEFAULT_SERVOS, ambient_c=0.0, note="generic heat values of the motor model")

    def world(self, room_c: float, spec: task.Spec, delay_s: float) -> task.World:
        return task.World(
            room_c=room_c,
            cube_kg=spec.cube_kg,
            supply_v=self.supply_v,
            delay_s=delay_s,
            sag_rad_per_nm=self.sag_rad_per_nm,
            warm_c=self.start_rise_c,
            ambient_c=self.ambient_c,
            torque_loss_per_c=self.torque_loss_per_c,
        )

    def learn_ranges(self, ranges: Ranges) -> Ranges:
        return replace(ranges, delay_s=self.delay_s, sag_rad_per_nm=self.sag_rad_per_nm, ambient_c=(self.ambient_c, self.ambient_c), torque_loss_per_c=self.torque_loss_per_c)


def ambient_rise(thermal: dict) -> float:
    room = thermal.get("room_c")
    if room is None:
        return 0.0
    rises = [m["room_c"] - room for m in thermal.get("motors", []) if m.get("fitted") and m.get("room_c") is not None]
    return round(max(0.0, float(np.mean(rises))), 2) if rises else 0.0


arm_profile = quirks.measured


def real_arm(arm: Profile = SO101_REAL, thermal: Path | None = None, robot: str = "robots/desk-arm", fingerprint: str = "") -> RealArm:
    servos, source, ambient, note = so101.DEFAULT_SERVOS, "generic", 0.0, ""
    if thermal is not None and Path(thermal).is_file():
        data = json.loads(Path(thermal).read_text())
        servos = fit.load_servos(Path(thermal), so101.DEFAULT_SERVOS)
        source = "placeholder" if data.get("placeholder") or data.get("source") == "sim" else "measured"
        ambient = ambient_rise(data)
        note = data.get("note", "")
    return RealArm(
        robot=robot,
        heat_source=source,
        servos=servos,
        ambient_c=ambient,
        start_rise_c=tuple(float(v) for v in arm.idle_rise_c),
        delay_s=(arm.delay_s, arm.delay_s + arm.lag_s),
        sag_rad_per_nm=tuple(float(v) for v in arm.sag_rad_per_nm),
        supply_v=arm.supply_v,
        note=note,
        fingerprint=fingerprint,
        torque_loss_per_c=arm.torque_loss_per_c,
    )


@dataclass(frozen=True)
class RealCheck:
    worlds: int = 128
    seed: int = 30_000
    room_c: tuple[float, float] = (20.0, 30.0)
    batch: int = 256
    threads: int = 0


@dataclass(frozen=True)
class Trial:
    side: str
    order: int
    room_c: float
    start_c: tuple[float, ...]
    cycles: float
    held: bool
    stopped: bool
    stop_min: float | None
    minutes: float
    peak_c: float
    peak_joint: str
    times_s: tuple[float, ...] = ()
    temps_c: tuple[tuple[float, ...], ...] = ()

    @property
    def minutes_running(self) -> float:
        return self.stop_min if self.stopped and self.stop_min is not None else self.minutes

    def value(self, name: str) -> float:
        return float(getattr(self, name))


def starts(arm: RealArm, spec: task.Spec, check: RealCheck) -> list[task.World]:
    rng = np.random.default_rng(check.seed)
    worlds = []
    for _ in range(check.worlds):
        room = float(rng.uniform(*check.room_c))
        delay = float(rng.uniform(*arm.delay_s))
        worlds.append(arm.world(room, spec, delay))
    return worlds


def run_trials(
    policy: Policy,
    spec: task.Spec,
    arm: RealArm,
    worlds: list[task.World],
    side: str = "",
    check: RealCheck = RealCheck(),
    curves: bool = False,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Trial] | None:
    stop = should_stop or (lambda: False)
    found: list[Trial] = []
    for first in range(0, len(worlds), check.batch):
        chunk = worlds[first : first + check.batch]
        sim = Worlds(chunk, spec, arm.servos, threads=check.threads)
        try:
            obs = sim.reset()
            begin = sim.temps().copy()
            peaks = begin.copy()
            trace = [begin.copy()]
            for _ in range(spec.cycles):
                alive = sim.alive.copy()
                action, _, _ = policy.act(obs, deterministic=True)
                obs = sim.step(action).obs
                path = sim.temps(sim.state_out).max(axis=1)
                peaks[alive] = np.maximum(peaks[alive], path[alive])
                if curves:
                    trace.append(sim.temps().copy())
                if stop():
                    return None
                if not curves and not sim.alive.any():
                    break
            held = sim.held()
            for row, world in enumerate(chunk):
                stopped = bool(sim.stopped_at[row] >= 0)
                hottest = int(np.argmax(peaks[row]))
                found.append(
                    Trial(
                        side=side,
                        order=first + row,
                        room_c=world.room_c,
                        start_c=tuple(round(float(v), 3) for v in begin[row]),
                        cycles=float(sim.lifts[row]),
                        held=bool(held[row]),
                        stopped=stopped,
                        stop_min=round(float(sim.stopped_at[row]) * spec.cycle_s / 60.0, 2) if stopped else None,
                        minutes=spec.minutes,
                        peak_c=round(float(peaks[row].max()), 3),
                        peak_joint=arm.joints[hottest],
                        times_s=tuple(i * spec.cycle_s for i in range(len(trace))) if curves else (),
                        temps_c=tuple(tuple(round(float(v), 3) for v in step[row]) for step in trace) if curves else (),
                    )
                )
        finally:
            sim.close()
        if on_progress is not None:
            on_progress(first + len(chunk), len(worlds))
    return found


@dataclass(frozen=True)
class Score:
    worlds: int
    cycles: float
    cycles_low: float | None
    cycles_high: float | None
    of_cycles: int
    held: int
    held_share: float
    passed: bool
    stopped: int
    first_stop_min: float | None
    median_stop_min: float | None
    peak_c: float
    peak_joint: str
    stop_c: float
    heat_source: str
    seconds: float

    @property
    def value(self) -> float:
        return self.cycles

    def line(self) -> str:
        stops = f"{self.stopped} of {self.worlds} reached {self.stop_c:g} °C (first at {self.first_stop_min:.0f} min)" if self.stopped else f"none reached {self.stop_c:g} °C"
        return f"{self.cycles:.0f} of {self.of_cycles} cycles per hour, {self.held_share:.0%} held, {stops}, peak {self.peak_c:.1f} °C at the {self.peak_joint.replace('_', ' ')}"


def score(found: list[Trial], spec: task.Spec, arm: RealArm, seconds: float = 0.0) -> Score:
    count = len(found)
    cycles = stats.mean_ci(t.cycles for t in found)
    held = sum(t.held for t in found)
    stops = sorted(t.stop_min for t in found if t.stopped and t.stop_min is not None)
    hottest = max(found, key=lambda t: t.peak_c)
    return Score(
        worlds=count,
        cycles=round(cycles.mean, 2),
        cycles_low=None if cycles.low is None else round(cycles.low, 2),
        cycles_high=None if cycles.high is None else round(cycles.high, 2),
        of_cycles=spec.cycles,
        held=held,
        held_share=round(held / count, 4),
        passed=gate.verdict(held, count, bool(stops)),
        stopped=len(stops),
        first_stop_min=round(stops[0], 1) if stops else None,
        median_stop_min=round(float(np.median(stops)), 1) if stops else None,
        peak_c=round(hottest.peak_c, 2),
        peak_joint=hottest.peak_joint,
        stop_c=spec.stop_at_c,
        heat_source=arm.heat_source,
        seconds=round(seconds, 1),
    )


def evaluate(
    policy: Policy,
    spec: task.Spec,
    arm: RealArm,
    check: RealCheck = RealCheck(),
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Score | None:
    began = time.monotonic()
    found = run_trials(policy, spec, arm, starts(arm, spec, check), check=check, should_stop=should_stop, on_progress=on_progress)
    if found is None:
        return None
    return score(found, spec, arm, time.monotonic() - began)


@dataclass(frozen=True)
class PairedReport:
    where: str
    pairs: int
    before: dict
    after: dict
    difference: dict
    trials: tuple[tuple[Trial, Trial], ...] = ()

    def lines(self) -> list[str]:
        found = []
        for name, unit in (("cycles", " cycles"), ("minutes_running", " min"), ("peak_c", " °C"), ("held", ""), ("stopped", "")):
            found.append(f"{name}: before {self.before[name].line(unit)}, after {self.after[name].line(unit)}, after − before {self.difference[name].line(unit)}")
        return found

    def to_json(self) -> dict:
        return {"where": self.where, "pairs": self.pairs, **{part: {k: _interval(v) for k, v in getattr(self, part).items()} for part in ("before", "after", "difference")}}


def _interval(value: stats.Interval) -> dict:
    clean = lambda x: None if x is None or x != x else round(float(x), 4)
    return {"mean": clean(value.mean), "low": clean(value.low), "high": clean(value.high), "n": value.n}


def summary(found: list[Trial]) -> dict:
    out = {name: stats.mean_ci(t.value(name) for t in found) for name in METRICS}
    out.update({name: stats.share_ci(sum(bool(getattr(t, name)) for t in found), len(found)) for name in SHARES})
    return out


def paired(where: str, before: list[Trial], after: list[Trial]) -> PairedReport:
    count = min(len(before), len(after))
    before, after = before[:count], after[:count]
    difference = {name: stats.paired_ci([t.value(name) for t in before], [t.value(name) for t in after]) for name in METRICS}
    difference.update({name: stats.paired_ci([float(getattr(t, name)) for t in before], [float(getattr(t, name)) for t in after]) for name in SHARES})
    return PairedReport(where, count, summary(before), summary(after), difference, tuple(zip(before, after)))


def compare_policies(before: Policy, after: Policy, spec: task.Spec, arm: RealArm, check: RealCheck = RealCheck(), should_stop: Callable[[], bool] | None = None) -> PairedReport | None:
    worlds = starts(arm, spec, check)
    first = run_trials(before, spec, arm, worlds, "before", check, curves=True, should_stop=should_stop)
    second = None if first is None else run_trials(after, spec, arm, worlds, "after", check, curves=True, should_stop=should_stop)
    return None if second is None else paired("sim", first, second)


def load_policy(path: Path) -> Policy:
    policy = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
    return policy


def read_trials(data: dict) -> list[Trial]:
    if data.get("format") != TRIALS_FORMAT:
        raise ValueError(f"Real trials must have format {TRIALS_FORMAT}")
    found = []
    for item in sorted(data["trials"], key=lambda t: t["order"]):
        if item["side"] not in SIDES:
            raise ValueError(f"A real trial side must be before or after, not {item['side']}")
        stop = item.get("stopped_at_min")
        found.append(
            Trial(
                side=item["side"],
                order=int(item["order"]),
                room_c=float(item["room_c"]),
                start_c=tuple(float(v) for v in item["start_c"]),
                cycles=float(item["cycles"]),
                held=bool(item["held"]),
                stopped=stop is not None,
                stop_min=None if stop is None else float(stop),
                minutes=float(item.get("minutes", 60.0)),
                peak_c=float(item["peak_c"]),
                peak_joint=item.get("peak_joint", ""),
                times_s=tuple(float(v) for v in item.get("times_s", [])),
                temps_c=tuple(tuple(float(v) for v in row) for row in item.get("temps_c", [])),
            )
        )
    return found


def load_trials(path: Path) -> list[Trial]:
    return read_trials(json.loads(Path(path).read_text()))


def real_report(found: list[Trial]) -> PairedReport:
    return paired("real", [t for t in found if t.side == "before"], [t for t in found if t.side == "after"])


def predict(policy: Policy, spec: task.Spec, arm: RealArm, trial: Trial, check: RealCheck = RealCheck()) -> Trial:
    rise = tuple(s - trial.room_c for s in trial.start_c)
    world = replace(arm.world(trial.room_c, spec, arm.delay_s[0]), warm_c=rise)
    timed = replace(spec, minutes=trial.minutes)
    return run_trials(policy, timed, arm, [world], trial.side, replace(check, threads=1), curves=True)[0]


def curve_error(real: Trial, sim: Trial) -> dict:
    if not real.times_s or not sim.times_s:
        return {"rmse_c": None, "max_c": None, "samples": 0}
    sim_times = np.asarray(sim.times_s)
    real_times = np.asarray(real.times_s)
    ends = [sim_times[-1]] + [t.stop_min * 60.0 for t in (real, sim) if t.stopped and t.stop_min is not None]
    inside = real_times <= min(ends)
    sim_temps = np.asarray(sim.temps_c)
    real_temps = np.asarray(real.temps_c)[inside]
    guess = np.stack([np.interp(real_times[inside], sim_times, sim_temps[:, m]) for m in range(sim_temps.shape[1])], axis=1)
    error = guess - real_temps
    return {"rmse_c": round(float(np.sqrt(np.mean(error**2))), 3), "max_c": round(float(np.abs(error).max()), 3), "samples": int(error.size)}


def _key(part: dict) -> tuple[float, float]:
    return (part["cycles"].mean, -part["peak_c"].mean)


def rank_agreement(sim: PairedReport, real: PairedReport) -> dict:
    sides = ("before", "after")
    sim_keys = [_key(getattr(sim, side)) for side in sides]
    real_keys = [_key(getattr(real, side)) for side in sides]
    sim_rank = [sorted(sim_keys).index(k) for k in sim_keys]
    real_rank = [sorted(real_keys).index(k) for k in real_keys]
    tau = stats.kendall(sim_rank, real_rank)
    order = lambda ranks: " > ".join(side for _, side in sorted(zip(ranks, sides), reverse=True))
    return {"tau": tau, "agree": bool(tau > 0), "sim_order": order(sim_rank), "real_order": order(real_rank)}


def hottest(trial: Trial) -> int:
    if not trial.temps_c:
        return 0
    return int(np.argmax(np.asarray(trial.temps_c).max(axis=0)))


def per_minute(trial: Trial, motor: int) -> list[float | None]:
    if not trial.times_s:
        return []
    times = np.asarray(trial.times_s)
    temps = np.asarray(trial.temps_c)[:, motor]
    grid = np.arange(0.0, trial.minutes * 60.0 + 1e-6, 60.0)
    return [round(float(np.interp(t, times, temps)), 2) if t <= times[-1] else None for t in grid]


def agreement(found: list[Trial], policies: dict[str, Policy], spec: task.Spec, arm: RealArm, sim: PairedReport) -> dict:
    per_trial = []
    for trial in found:
        guess = predict(policies[trial.side], spec, arm, trial)
        motor = hottest(trial)
        per_trial.append(
            {
                "order": trial.order,
                "side": trial.side,
                **curve_error(trial, guess),
                "sim_peak_c": guess.peak_c,
                "real_peak_c": trial.peak_c,
                "joint": arm.joints[motor],
                "predicted_c": per_minute(guess, motor),
                "measured_c": per_minute(trial, motor),
            }
        )
    return {"trials": per_trial, "rank": rank_agreement(sim, real_report(found))}


def _trial_row(trial: Trial) -> dict:
    return {
        "side": trial.side,
        "order": trial.order,
        "room_c": round(trial.room_c, 2),
        "start_c": list(trial.start_c),
        "cycles": trial.cycles,
        "held": trial.held,
        "stopped": trial.stopped,
        "stop_min": trial.stop_min,
        "minutes_running": trial.minutes_running,
        "peak_c": trial.peak_c,
        "peak_joint": trial.peak_joint,
    }


def _part(report: PairedReport) -> dict:
    curves = []
    for pair in report.trials:
        for trial in pair:
            motor = hottest(trial)
            curves.append({"side": trial.side, "order": trial.order, "joint": trial.peak_joint or so101.JOINTS[motor], "temps_c": per_minute(trial, motor)})
    return {
        **report.to_json(),
        "trials": [_trial_row(trial) for pair in report.trials for trial in pair],
        "curves": curves,
    }


def comparison_data(spec: task.Spec, arm: RealArm, sim: PairedReport, labels: dict[str, str], real: list[Trial] | None = None, agreed: dict | None = None) -> dict:
    data = {
        "format": COMPARISON_FORMAT,
        "task": asdict(spec),
        "arm": {"robot": arm.robot, "heat_source": arm.heat_source, "note": arm.note, "stop_c": spec.stop_at_c, "delay_s": list(arm.delay_s), "sag_rad_per_nm": list(arm.sag_rad_per_nm), "start_rise_c": list(arm.start_rise_c), "ambient_c": arm.ambient_c},
        "sides": labels,
        "sim": _part(sim),
    }
    if real:
        data["real"] = _part(real_report(real))
    if agreed:
        data["agreement"] = agreed
    return data


def write_comparison(folder: Path, data: dict) -> Path:
    path = Path(folder) / COMPARISON_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    spare = path.with_name(path.name + ".tmp")
    spare.write_text(json.dumps(data, indent=1) + "\n")
    spare.replace(path)
    return path
