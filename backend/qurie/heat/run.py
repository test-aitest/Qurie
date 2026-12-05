from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from qurie.arm import home, home_pose, preflight
from qurie.arm.arm import Arm
from qurie.arm.bus import BusError
from qurie.arm.guard import HOT_S, RUN, Follow, Trip, Watchdog, servo_window
from qurie.arm.home import FoldBack, Trail
from qurie.arm.limits import SoftLimits, model_limits
from qurie.arm.motion import ArmModel
from qurie.arm.preflight import Rule
from qurie.heat.plan import Carrying, HeatPlan, carry_model, warm_pose
from qurie.sim import so101

STEP_S = 0.02
TICK_CAP_S = 2 * STEP_S
READ_S = 0.1
CLOCK_SLACK_S = 1e-6
CHECK_CYCLES = 2
WEIGHT_CHANGE = 0.25
WEIGHT = "weight"


@dataclass
class HeatLog:
    times_s: list[float] = field(default_factory=list)
    temps_c: list[list[float]] = field(default_factory=list)
    current_a: list[list[float]] = field(default_factory=list)
    voltage_v: list[float] = field(default_factory=list)
    phase: list[str] = field(default_factory=list)
    load_pct: list[list[float]] = field(default_factory=list)
    angles_rad: list[list[float]] = field(default_factory=list)
    speed_rad_s: list[list[float]] = field(default_factory=list)
    stopped_s: float | None = None
    trip: Trip | None = None


@dataclass
class Carried:
    joint: int
    grams: float
    unloaded: list[float] = field(default_factory=list)
    loaded: list[float] = field(default_factory=list)


def _carry_change(facts: Carried) -> float:
    return float(np.mean(facts.loaded) - np.mean(facts.unloaded))


def _carry_says(change: float, facts: Carried, ok: bool) -> str:
    joint = home.JOINT_WORDS[facts.joint]
    if ok:
        return f"The {joint} load rose {change:.1f}% after lifting the {facts.grams:.0f} g weight"
    return f"The {joint} load did not change after lifting the {facts.grams:.0f} g weight, so I stopped. Check the weight is in the gripper, then press Resume"


CARRIES_WEIGHT = Rule(WEIGHT, _carry_change, lambda change, facts: change > WEIGHT_CHANGE * float(np.mean(facts.unloaded)), _carry_says)


def arm_window(arm) -> float:
    profile = getattr(arm, "profile", None)
    return 0.0 if profile is None else servo_window(profile.delay_s, profile.lag_s)


class HeatTest:
    def __init__(
        self,
        arm: Arm,
        plan: HeatPlan,
        on_sample: Callable[[HeatLog], None] | None = None,
        model: mujoco.MjModel | None = None,
        limits: SoftLimits | None = None,
        record: Path | None = None,
        window_s: float | None = None,
        carry: Carrying | None = None,
    ):
        self.arm = arm
        self.plan = plan
        self.on_sample = on_sample or (lambda log: None)
        self.model = model or carry_model(0.0)
        self.limits = limits or model_limits(self.model, so101.JOINTS)
        self.shape = ArmModel(self.model, self.limits.names, carry)
        self.record = record
        self.window_s = arm_window(arm) if window_s is None else window_s
        self.allowance = home_pose.allowance_for(arm, plan.cube_kg, self.limits.names, record)
        self.follow = Follow(RUN, self.window_s)
        self.goal: np.ndarray | None = None
        self.log = HeatLog()
        self.clock = 0.0
        self.phase = "warm"
        self.step = "rise"
        self.cool_from = 0.0
        self.watchdog = Watchdog(self, self._tripped, stop_at_c=plan.stop_at_c, clock=lambda: self.clock, hot_s=HOT_S)
        self.started = False
        self.simulated = hasattr(arm, "attach_load")
        attached = carry is not None and carry.load_kg > 0
        asks = bool(plan.cycle) and plan.cube_kg > 0 and not self.simulated and not attached
        self.carried = Carried(plan.weight_joint, plan.cube_kg * 1000) if asks else None
        self.trail: Trail | None = None
        self.targets: list[np.ndarray] = []
        self.fold: FoldBack | None = None
        self.motion_from = 0.0
        self.next_read = 0.0
        self.next_fold = 0.0
        self.last: tuple[float, np.ndarray] | None = None
        self.squares: list[np.ndarray] = []

    @property
    def finished(self) -> bool:
        return self.phase == "done" or self.log.trip is not None

    @property
    def route(self) -> list[np.ndarray]:
        return [*self.fold.route, *self.targets] if self.step == "rise" and self.fold is not None else []

    def hold(self) -> None:
        self.arm.hold()

    def _tripped(self, trip: Trip) -> None:
        self.log.trip = trip

    def start(self) -> None:
        if self.simulated:
            self.arm.attach_load(self.plan.cube_kg)
        self.trail = Trail(self.arm.read_radians())
        self.targets = [np.array(self.plan.rest, float)] + ([] if self.plan.cycle else [np.array(self.plan.pose, float)])
        self._head_for(self.targets.pop(0))
        self.watchdog.arm_run()
        self.started = True

    def resume(self) -> None:
        if self.log.trip is None or self.log.trip.reason != WEIGHT:
            return
        self.log.trip = None
        self.carried.loaded.clear()
        self.step = "warm"
        self._moving()
        self.watchdog.arm_run()

    def _moving(self) -> None:
        self.motion_from = self.clock
        self.goal = np.array(self.plan.cycle[0] if self.plan.cycle else self.plan.pose or self.plan.rest, float)
        if self.trail is not None:
            self.trail.hold_at(self.goal)
        self.follow = Follow(RUN, self.window_s)
        self.follow.sent(self.clock, self.goal)

    def _head_for(self, pose: np.ndarray) -> None:
        self.fold = home_pose.glide(self.arm, pose, self.model, self.limits, window_s=self.window_s, drives=False, shape=self.shape, allowance=self.allowance)
        self.next_fold = self.clock

    def _ask(self, detail: str) -> None:
        self.arm.hold()
        self.watchdog.disarm()
        self.log.trip = Trip(WEIGHT, detail)

    def _cycle(self, seconds: float) -> None:
        if self.plan.cycle:
            self.motion_from += max(0.0, seconds - TICK_CAP_S)
            pose = warm_pose(self.plan, self.clock + seconds - self.motion_from)
            self.arm.hold_pose(pose)
            self.follow.sent(self.clock, pose, seconds, start=self.goal)
            self.goal = pose

    def _command(self, seconds: float) -> None:
        if self.step in ("unloaded", "warm"):
            self._cycle(seconds)
        elif self.step in ("rise", "return") and self.clock + CLOCK_SLACK_S >= self.next_fold:
            self.fold.tick(home.STEP_S)
            self.next_fold += home.STEP_S
            if self.fold.state != "run":
                self._arrived()

    def _arrived(self) -> None:
        if self.fold.state == "stuck":
            self.log.trip = Trip(self.step, self.fold.detail)
        elif self.step == "return":
            self.watchdog.disarm()
            self.step = "cool"
            self.cool_from = self.clock
        elif self.targets:
            self._head_for(self.targets.pop(0))
        else:
            self.step = "unloaded" if self.carried is not None else "warm"
            self._moving()

    def _moves(self) -> bool:
        return self.step in ("rise", "return") or (self.step in ("unloaded", "warm") and bool(self.plan.cycle))

    def _cycles_done(self) -> int:
        return int((self.clock - self.motion_from + CLOCK_SLACK_S) // self.plan.cycle_s) if self.plan.cycle else 0

    def _return(self) -> None:
        self.log.stopped_s = self.clock
        self.phase = "cool"
        self.step = "return"
        self.watchdog.stop_at_c = self.plan.cuts_at_c
        route, reason = self.trail.route_back(self.arm.read_radians(), home_pose.anchored(self.model, self.limits, shape=self.shape))
        names = tuple(self.limits.names)
        if route is None:
            self.fold = FoldBack(self.arm, [], self.trail.start, state="stuck", detail=reason, release=False, names=names, drives=False)
            self.arm.hold()
        else:
            self.fold = FoldBack(self.arm, route, self.trail.start, window_s=self.window_s, record=self.record, names=names, drives=False, allowance=self.allowance)
        self.next_fold = self.clock

    def _label(self) -> str:
        return {"rise": "move", "unloaded": "move"}.get(self.step, self.step)

    def _angles(self) -> np.ndarray | None:
        try:
            here = self.arm.read_radians()
        except BusError:
            self.watchdog.on_no_reply()
            return None
        if self.step in ("rise", "unloaded", "warm"):
            self.trail.mark(here)
        if self.step in ("unloaded", "warm") and self.plan.cycle:
            self.watchdog.on_lapse(self.follow.check(self.clock, here, extra_deg=self.allowance(here) if self.plan.cube_kg > 0 else None))
        return here

    def _drive(self, seconds: float) -> None:
        if not hasattr(self.arm, "advance"):
            self._command(seconds)
            self.clock += seconds
            return
        began = self.clock
        count = max(1, round(seconds / STEP_S)) if self._moves() else 1
        for index in range(count):
            self._command(seconds / count)
            self.arm.advance(seconds / count)
            self.clock = began + seconds * (index + 1) / count
            if index < count - 1 and self._moves():
                self._angles()
                self.squares.append(np.array([p.current_a for p in self.arm.read_present()]) ** 2)

    def _checking(self) -> bool:
        if self.carried is None or self.step not in ("unloaded", "warm"):
            return False
        start, end = self.plan.carry_s
        within = start <= (self.clock - self.motion_from) % self.plan.cycle_s <= end
        return within and self._cycles_done() < (1 if self.step == "unloaded" else CHECK_CYCLES)

    def _read(self) -> None:
        if self.clock + CLOCK_SLACK_S < self.next_read:
            return
        self.next_read = max(self.next_read + READ_S, self.clock)
        here = self._angles()
        try:
            health = self.arm.read_health()
        except BusError:
            self.watchdog.on_no_reply()
            return
        self.watchdog.on_reply()
        self.watchdog.on_heartbeat()
        angles = here if here is not None else (self.last[1] if self.last else np.zeros(len(health.temperature_c)))
        speed = (angles - self.last[1]) / max(self.clock - self.last[0], CLOCK_SLACK_S) if self.last else np.zeros(len(angles))
        self.last = (self.clock, angles)
        log = self.log
        log.times_s.append(self.clock)
        log.temps_c.append(list(health.temperature_c))
        squares = [*self.squares, np.array(health.current_a) ** 2]
        self.squares = []
        log.current_a.append(np.sqrt(np.mean(squares, axis=0)).tolist())
        log.voltage_v.append(min(health.voltage_v))
        log.phase.append(self._label())
        log.load_pct.append(list(health.load_pct))
        log.angles_rad.append([float(v) for v in angles])
        log.speed_rad_s.append([float(v) for v in speed])
        if self._checking():
            (self.carried.loaded if self.step == "warm" else self.carried.unloaded).append(abs(health.load_pct[self.carried.joint]))
        if self.step in ("rise", "unloaded", "warm") and (max(health.temperature_c) >= self.plan.stop_at_c or self.clock >= self.plan.max_warm_s):
            self._return()
        elif self.step == "cool" and self.clock - self.cool_from >= self.plan.cool_s:
            self.phase = "done"
        self.watchdog.on_health(health)

    def _weigh(self) -> None:
        carried = self.carried
        if carried is None or self.log.trip is not None or self.step not in ("unloaded", "warm"):
            return
        if self._cycles_done() < (1 if self.step == "unloaded" else CHECK_CYCLES):
            return
        if self.step == "unloaded":
            self._ask(f"Put the {carried.grams:.0f} g weight in the gripper, then press Resume")
            return
        check = preflight.run(carried, (CARRIES_WEIGHT.stage,), (CARRIES_WEIGHT,)).checks[0]
        if check.passed:
            self.carried = None
        else:
            self._ask(check.reason)

    def tick(self, seconds: float = 1.0) -> None:
        if not self.started:
            self.start()
        if self.finished:
            return
        self._drive(seconds)
        self._read()
        self._weigh()
        self.on_sample(self.log)

    def run_all(self, seconds: float = 1.0) -> HeatLog:
        while not self.finished:
            self.tick(seconds)
        return self.log
