import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from qurie.arm import home, home_pose, quirks
from qurie.arm.arm import SLOW_RAD_S
from qurie.arm.bus import BusError
from qurie.arm.guard import HOT_S, NO_REPLY_LIMIT, OFF_SIM_DEG, RUN, Follow, Trip, Watchdog
from qurie.arm.home import FoldBack, Trail
from qurie.arm.limits import SoftLimits, model_limits
from qurie.heat.plan import Carrying, carry_model
from qurie.learn.gate import Prediction
from qurie.learn.ppo import Policy
from qurie.sim import so101, task
from qurie.sim.worlds import Worlds

STEP_S = 0.02
GLIDE_RAD_S = SLOW_RAD_S
SETTLE_S = 1.0
NOTE_EVERY_S = 300.0
SHOULDER = 1
RUN_FILE = "run.json"
JOURNAL_FILE = "run-record.jsonl"
JOURNAL_FORMAT = 1
FOLD_EVERY = round(home.STEP_S / STEP_S)
DIGITS = 5
ABRUPT = "abrupt"

__all__ = ["JOURNAL_FILE", "OFF_SIM_DEG", "RUN_FILE", "STEP_S", "Journal", "LiveLog", "LiveRun", "read_journal"]


def _row(values, digits: int = DIGITS) -> list[float]:
    return [round(float(v), digits) for v in values]


class Journal:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()
        self.file = path.open("a", encoding="utf-8")

    @property
    def ended(self) -> bool:
        return self.file is None

    def write(self, kind: str, sync: bool = False, **data) -> None:
        with self.lock:
            if self.file is None:
                return
            self.file.write(json.dumps({"kind": kind, **data}, separators=(",", ":")) + "\n")
            self.file.flush()
            if sync:
                os.fsync(self.file.fileno())

    def end(self, how: str, **data) -> None:
        self.write("end", sync=True, how=how, **data)
        with self.lock:
            if self.file is not None:
                self.file.close()
                self.file = None


def read_journal(path: Path) -> list[dict]:
    runs: list[dict] = []
    for text in path.read_text(encoding="utf-8").splitlines():
        try:
            line = json.loads(text)
        except json.JSONDecodeError:
            continue
        kind = line.get("kind")
        if kind == "start":
            runs.append({"start": line, "ticks": [], "health": [], "cycles": [], "events": [], "ended": ABRUPT, "end": None})
        elif runs and kind == "end":
            runs[-1].update(ended=line["how"], end=line)
        elif runs:
            runs[-1]["ticks" if kind == "tick" else "health" if kind == "health" else "cycles" if kind == "cycle" else "events"].append(line)
    return runs


def torque_loss(arm, record: Path | None = None) -> float:
    return 0.0 if hasattr(arm, "advance") else quirks.measured(record).torque_loss_per_c


def planned_path(policy: Policy, spec: task.Spec, servos: tuple[so101.ServoThermal, ...], room_c: float, torque_loss_per_c: float = 0.0) -> list[np.ndarray]:
    return timed_path(policy, spec, servos, room_c, torque_loss_per_c)[0]


def timed_path(policy: Policy, spec: task.Spec, servos: tuple[so101.ServoThermal, ...], room_c: float, torque_loss_per_c: float = 0.0) -> tuple[list[np.ndarray], float]:
    twin = Worlds([task.World(room_c=room_c, cube_kg=spec.cube_kg, torque_loss_per_c=torque_loss_per_c)], spec, servos, threads=1)
    try:
        twin.reset()
        action, _, _ = policy.act(twin.observe(), deterministic=True)
        twin.step(action)
        return [np.array(row[:6], float) for row in twin.control[0]], float(twin.dt)
    finally:
        twin.close()


@dataclass
class LiveLog:
    times_s: list[float] = field(default_factory=list)
    shoulder_c: list[float] = field(default_factory=list)
    predicted_c: list[float] = field(default_factory=list)
    now_deg: list[float] = field(default_factory=lambda: [0.0] * len(so101.JOINTS))
    worst_deg: list[float] = field(default_factory=lambda: [0.0] * len(so101.JOINTS))
    notes: list[tuple[float, str]] = field(default_factory=list)
    cycle: int = 0
    peak_c: float = 0.0
    trip: Trip | None = None
    folded: bool = False


class LiveRun:
    def __init__(
        self,
        arm,
        policy: Policy,
        spec: task.Spec,
        servos: tuple[so101.ServoThermal, ...],
        prediction: Prediction,
        on_sample: Callable[[LiveLog], None] | None = None,
        rest: np.ndarray | None = None,
        window_s: float = 0.0,
        model: mujoco.MjModel | None = None,
        limits: SoftLimits | None = None,
        record: Path | None = None,
        carry: Carrying | None = None,
        journal: Path | None = None,
    ):
        self.arm = arm
        self.model = model or carry_model(0.0)
        self.limits = limits or model_limits(self.model, so101.JOINTS)
        self.record = record
        self.carry = carry
        self.allowance = home_pose.allowance_for(arm, spec.cube_kg, self.limits.names, record)
        self.load_extra = home_pose.load_allowance(arm, spec.cube_kg, self.limits.names, record)
        self.policy = policy
        self.spec = spec
        self.prediction = prediction
        self.on_sample = on_sample or (lambda log: None)
        self.twin = Worlds([task.World(room_c=prediction.room_c, cube_kg=spec.cube_kg, torque_loss_per_c=torque_loss(arm, record))], spec, servos, threads=1)
        self.twin.reset()
        self.every = max(1, round(STEP_S / self.twin.dt))
        self.log = LiveLog()
        self.watchdog = Watchdog(self, self._tripped, stop_at_c=spec.stop_at_c, clock=lambda: self.clock, hot_s=HOT_S)
        self.phase = "start"
        self.clock = 0.0
        self.next_reading = 0.0
        self.route: list[np.ndarray] = []
        self.ctrl: np.ndarray | None = None
        self.expect: np.ndarray | None = None
        self.index = 0
        self.loaded = False
        self.temps = np.full(len(so101.JOINTS), prediction.room_c)
        self.window_deg = 0.0
        self.started = False
        self.rest = None if rest is None else np.array(rest, float)
        self.trail: Trail | None = None
        self.folding: FoldBack | None = None
        self.fold_ticks = 0
        self.fold_misses = 0
        family = getattr(arm, "family", None)
        self.follow = Follow(RUN, window_s, push_share=family.contact_share if family else None, full_load=family.full_load_pct if family else 100.0)
        self.window_s = window_s
        self.goal: np.ndarray | None = None
        self.moved_s = 0.0
        self.journal = None if journal is None else Journal(journal)
        self.mark(
            "start",
            sync=True,
            format=JOURNAL_FORMAT,
            wall=round(time.time(), 3),
            arm="sim" if hasattr(arm, "advance") else "real",
            joints=list(so101.JOINTS),
            step_s=STEP_S,
            spec=asdict(spec),
            motion=self._motion(),
            room_c=prediction.room_c,
        )

    @property
    def finished(self) -> bool:
        return self.phase == "done"

    @property
    def halted(self) -> bool:
        folding = self.phase == "fold" and self.folding is not None and self.folding.state == "run"
        return self.log.trip is not None and not folding and not self.finished

    def hold(self) -> None:
        self.arm.hold()

    def close(self) -> None:
        self.end_journal("closed")
        self.twin.close()

    def _motion(self) -> dict | None:
        motion = getattr(self.spec, "motion", None)
        return None if motion is None else motion.view()

    def mark(self, kind: str, sync: bool = False, **data) -> None:
        if self.journal is not None:
            self.journal.write(kind, sync=sync, t=round(self.moved_s, 3), run_s=round(self.clock, 3), **data)

    def end_journal(self, how: str) -> None:
        if self.journal is None or self.journal.ended:
            return
        trip = self.log.trip
        self.journal.end(how, t=round(self.moved_s, 3), run_s=round(self.clock, 3), phase=self.phase, cycles=self.log.cycle, folded=self.log.folded, trip=asdict(trip) if trip else None)

    def _tripped(self, trip: Trip) -> None:
        self.log.trip = trip
        self.mark("trip", reason=trip.reason, detail=trip.detail)
        self.note(f"Stopped by itself. {trip.detail}.")
        if trip.reason == "contact" and self.trail is not None:
            self.fold()

    def note(self, text: str) -> None:
        self.log.notes.append((round(self.clock, 1), text))
        self.mark("note", text=text)

    def _move(self, pose: np.ndarray) -> None:
        self.goal = np.asarray(pose, float)
        if hasattr(self.arm, "advance"):
            self.arm.move(self.goal, STEP_S)
            self.arm.advance(STEP_S)
        else:
            self.arm.hold_pose(self.goal)
        self.moved_s += STEP_S

    def _load(self, on: bool) -> None:
        if on != self.loaded and hasattr(self.arm, "attach_load"):
            self.arm.attach_load(self.spec.cube_kg if on else 0.0)
        self.loaded = on

    def _health(self):
        try:
            health = self.arm.read_health()
        except BusError:
            self.watchdog.on_no_reply()
            return None
        self.watchdog.on_reply()
        self.temps = np.asarray(health.temperature_c, float)
        self.mark("health", temps_c=_row(health.temperature_c, 2), volts=_row(health.voltage_v, 2))
        self.watchdog.on_health(health)
        return health

    def _start(self) -> None:
        self.started = True
        here = np.asarray(self.arm.read_radians(), float)
        start = np.clip(here, self.limits.hard[:, 0], self.limits.hard[:, 1])
        planned = home_pose.plan_to(start, task.UPRIGHT, self.model, self.limits, carry=self.carry)
        self.goal = start
        self.arm.hold_pose(self.goal)
        self._trail(here)
        if planned.goal is None:
            self.log.trip = Trip("route", planned.reason)
            self.note(f"Did not start. {planned.reason}.")
            return
        route = home_pose.path_to(start, planned, GLIDE_RAD_S * STEP_S)
        self.follow.sent(self.moved_s, self.goal)
        self.watchdog.arm_run()
        health = self._health()
        if health is not None:
            self.twin.reset(warm_k=self.temps - self.prediction.room_c)
            self.note(f"Started. {len(health.temperature_c)} motors, {min(health.voltage_v):.1f} V, {max(health.temperature_c):.0f} °C.")
        self.route = route + [np.array(task.UPRIGHT, float)] * round(SETTLE_S / STEP_S)

    def _trail(self, here: np.ndarray) -> None:
        if self.rest is None:
            self.rest = here
        self.trail = Trail(self.rest)
        self.trail.mark(here)

    def fold(self) -> None:
        self._load(False)
        try:
            here = np.asarray(self.arm.read_radians(), float)
        except BusError:
            here = self.goal
        if self.trail is None:
            self._trail(here)
        names = tuple(self.limits.names)
        route, reason = self.trail.route_back(here, home_pose.anchored(self.model, self.limits, self.carry))
        if route is None:
            self.arm.hold()
            self.folding = FoldBack(self.arm, [], self.rest, state="stuck", detail=reason, release=False, names=names)
        else:
            self.folding = FoldBack(self.arm, route, self.rest, window_s=self.window_s, record=self.record, names=names, allowance=self.allowance)
        self.fold_ticks = 0
        self.fold_misses = 0
        self.phase = "fold"
        self.mark("fold", state=self.folding.state, detail=self.folding.detail)

    def predicted_at(self, seconds: float) -> float:
        return float(np.interp(seconds, self.prediction.times_s, self.prediction.shoulder_c))

    def _observe(self) -> np.ndarray:
        obs = self.twin.observe()
        obs[0, :6] = (self.temps - 25.0) / 35.0
        obs[0, 8] = (self.spec.stop_at_c - float(self.temps.max())) / 35.0
        return obs

    def _next_cycle(self) -> bool:
        if self.log.cycle >= self.spec.cycles:
            return False
        action, _, _ = self.policy.act(self._observe(), deterministic=True)
        self.twin.step(action)
        self.mark("cycle", sync=True, n=self.log.cycle, action=_row(np.ravel(action)), choice=self.twin.choices[0].describe() if self.twin.choices else None, motion=self._motion())
        self.ctrl = self.twin.control[0].copy()
        self.expect = self.twin.joint_paths(1)[0].copy()
        self.index = 0
        self.log.now_deg = [0.0] * len(so101.JOINTS)
        return True

    def _check(self, expected: np.ndarray) -> None:
        self.follow.sent(self.moved_s, expected)
        try:
            measured = np.asarray(self.arm.read_radians(), float)
            load = self.arm.read_load() if self.follow.push_share is not None else None
        except BusError:
            self.mark("tick", phase=self.phase, goal=_row(self.goal), q=None)
            self.watchdog.on_no_reply()
            return
        self.mark("tick", phase=self.phase, goal=_row(self.goal), q=_row(measured))
        self.watchdog.on_reply()
        self.trail.mark(measured)
        lapse = self.follow.check(self.moved_s, measured, load, self.load_extra(measured) if self.load_extra is not None else None)
        if self.phase == "run":
            degrees = np.degrees(np.abs(self.follow.last_off))
            self.log.now_deg = np.maximum(self.log.now_deg, degrees).round(2).tolist()
            self.log.worst_deg = np.maximum(self.log.worst_deg, degrees).round(2).tolist()
            self.window_deg = max(self.window_deg, float(degrees.max()))
        self.watchdog.on_lapse(lapse)

    def _reading(self) -> None:
        if self.clock + 1e-9 < self.next_reading:
            return
        self.next_reading += 1.0
        if self._health() is None:
            return
        shoulder = float(self.temps[SHOULDER])
        self.log.times_s.append(round(self.clock, 2))
        self.log.shoulder_c.append(round(shoulder, 2))
        self.log.predicted_c.append(round(self.predicted_at(self.clock), 2))
        self.log.peak_c = max(self.log.peak_c, round(shoulder, 2))
        mark = round(self.clock / NOTE_EVERY_S)
        if mark >= 1 and abs(self.clock - mark * NOTE_EVERY_S) < 0.5:
            if mark % 2:
                said = self.predicted_at(self.clock)
                outside = " Outside the band." if abs(shoulder - said) > self.prediction.band_c else ""
                self.note(f"Shoulder {shoulder:.0f} °C. The sim said {said:.1f}.{outside}")
            else:
                self.note(f"Joints within {self.window_deg:.1f}° of the sim.")
                self.window_deg = 0.0

    def _fold_tick(self) -> None:
        if self.fold_ticks % FOLD_EVERY == 0:
            try:
                self.folding.tick(home.STEP_S)
                self.fold_misses = 0
            except BusError:
                self.fold_misses += 1
                if self.fold_misses >= NO_REPLY_LIMIT:
                    self.folding.state = "stuck"
                    self.folding.detail = "The arm stopped answering while it folded back, so I left it held"
        self.fold_ticks += 1
        if self.folding.state == "done":
            self.watchdog.disarm()
            self.log.folded = True
            self.phase = "done"
            self.end_journal("finished" if self.log.cycle >= self.spec.cycles else "folded")
            self.on_sample(self.log)
        elif self.folding.state == "stuck":
            self.log.trip = Trip("fold", self.folding.detail)
            self.note(f"Stopped while folding. {self.folding.detail}.")

    def tick(self) -> None:
        if self.finished or self.halted:
            return
        if not self.started:
            self._start()
            if self.halted:
                return
        if self.phase == "fold":
            self._fold_tick()
            return
        if self.phase == "start":
            if self.route:
                target = self.route.pop(0)
                self._move(target)
                self._check(target)
                return
            self.phase = "run"
            self.trail.hold_at(np.array(task.UPRIGHT, float))
        if self.ctrl is None or self.index >= len(self.ctrl):
            if self.ctrl is not None:
                self.log.cycle += 1
            if not self._next_cycle():
                self.fold()
                return
        row = self.ctrl[self.index]
        self._load(row[6] > 0.5)
        self._move(row[:6])
        self.index += self.every
        self.clock += STEP_S
        self._check(self.expect[min(len(self.expect) - 1, self.index - 1)])
        self._reading()
        self.on_sample(self.log)
