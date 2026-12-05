import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from qurie.arm import body
from qurie.arm.types import Health

LOW_VOLTAGE_V = 10.5
NO_REPLY_LIMIT = 3
OFF_SIM_DEG = 10.0
SCREEN_TIMEOUT_S = 2.0
CUT_MARGIN_C = 10.0
HOT_S = 2.0
LAG_SPANS = 2.0
LOAD_READS = 3
KEPT_POINTS = 256
EPS_S = 1e-9


def stop_at(cuts_at_c: float) -> float:
    return cuts_at_c - CUT_MARGIN_C


def servo_window(delay_s: float, lag_s: float) -> float:
    return delay_s + LAG_SPANS * lag_s


def measured_window(record: Path) -> float | None:
    servo = body.section(record, "servo") or {}
    taken = set(servo.get("measured", servo))
    if "lag_s" not in servo or "lag_s" not in taken:
        return None
    return servo_window(float(servo["delay_s"]) if "delay_s" in taken and "delay_s" in servo else 0.0, float(servo["lag_s"]))


@dataclass(frozen=True)
class Context:
    off_deg: float
    off_s: float
    stall_deg: float
    stall_s: float


RUN = Context(off_deg=OFF_SIM_DEG, off_s=0.0, stall_deg=OFF_SIM_DEG / 2, stall_s=0.3)
PROBE = RUN
FOLD = Context(off_deg=8.0, off_s=2.0, stall_deg=8.0, stall_s=2.0)


@dataclass(frozen=True)
class Lapse:
    kind: str
    joint: int
    degrees: float
    load_share: float = 0.0


class ServoBand:
    def __init__(self, window_s: float = 0.0):
        self.window_s = window_s
        self.times: deque[float] = deque(maxlen=KEPT_POINTS)
        self.poses: deque[np.ndarray] = deque(maxlen=KEPT_POINTS)

    def add(self, at: float, pose: np.ndarray) -> None:
        while self.times and self.times[-1] >= at:
            self.times.pop()
            self.poses.pop()
        self.times.append(at)
        self.poses.append(np.array(pose, float))

    def off(self, at: float, measured: np.ndarray) -> np.ndarray:
        measured = np.asarray(measured, float)
        if not self.times:
            return np.zeros_like(measured)
        start = at - self.window_s
        while len(self.times) > 1 and self.times[1] <= start + EPS_S:
            self.times.popleft()
            self.poses.popleft()
        times = np.array(self.times)
        poses = np.array(self.poses)
        inside = poses[(times >= start - EPS_S) & (times <= at + EPS_S)]
        ends = np.array([[np.interp(t, times, poses[:, j]) for j in range(poses.shape[1])] for t in (start, at)])
        band = np.vstack([inside, ends])
        return measured - np.clip(measured, band.min(axis=0), band.max(axis=0))


class Follow:
    def __init__(self, context: Context, window_s: float = 0.0, push_share: float | None = None, full_load: float = 100.0):
        self.context = context
        self.band = ServoBand(window_s)
        self.push_share = push_share
        self.full_load = full_load
        self.pushes: deque[np.ndarray] = deque(maxlen=LOAD_READS)
        self.off_since: float | None = None
        self.stall_since: float | None = None
        self.last_off: np.ndarray | None = None

    def sent(self, at: float, pose: np.ndarray, seconds: float = 0.0, start: np.ndarray | None = None) -> None:
        if start is not None:
            self.band.add(at, start)
        self.band.add(at + seconds, pose)

    def check(self, at: float, measured: np.ndarray, load: np.ndarray | None = None, extra_deg: np.ndarray | None = None) -> Lapse | None:
        off = self.band.off(at, measured)
        self.last_off = off
        degrees = np.degrees(np.abs(off))
        beyond = degrees if extra_deg is None else np.maximum(0.0, degrees - np.asarray(extra_deg, float))
        worst = int(np.argmax(beyond))
        context = self.context
        self.off_since = _since(self.off_since, at, beyond[worst] > context.off_deg)
        if self.off_since is not None and at - self.off_since >= context.off_s - EPS_S:
            return Lapse("off", worst, float(degrees[worst]))
        stuck = beyond > context.stall_deg
        pushed = self._pushed(stuck, degrees, load)
        if pushed is not None:
            return pushed
        self.stall_since = _since(self.stall_since, at, bool(stuck.any()))
        if self.stall_since is not None and at - self.stall_since >= context.stall_s - EPS_S:
            return Lapse("stall", worst, float(degrees[worst]))
        return None

    def _pushed(self, stuck: np.ndarray, degrees: np.ndarray, load: np.ndarray | None) -> Lapse | None:
        if load is None or self.push_share is None:
            return None
        self.pushes.append(np.where(stuck, np.abs(np.asarray(load, float)) / self.full_load, 0.0))
        if len(self.pushes) < LOAD_READS:
            return None
        share = np.median(self.pushes, axis=0)
        hardest = int(np.argmax(share))
        if share[hardest] < self.push_share:
            return None
        return Lapse("push", hardest, float(degrees[hardest]), float(share[hardest]))


def _since(since: float | None, at: float, over: bool) -> float | None:
    if not over:
        return None
    return at if since is None else since


class Holdable(Protocol):
    def hold(self) -> None: ...


@dataclass(frozen=True)
class Trip:
    reason: str
    detail: str


class Watchdog:
    def __init__(self, arm: Holdable, on_trip: Callable[[Trip], None], stop_at_c: float, clock: Callable[[], float] = time.monotonic, hot_s: float = 0.0):
        self.arm = arm
        self.on_trip = on_trip
        self.stop_at_c = stop_at_c
        self.clock = clock
        self.hot_s = hot_s
        self.hot_since: float | None = None
        self.armed = False
        self.missed = 0
        self.last_heartbeat = 0.0
        self.tripped: Trip | None = None

    def arm_run(self) -> None:
        self.armed = True
        self.tripped = None
        self.missed = 0
        self.hot_since = None
        self.last_heartbeat = self.clock()

    def disarm(self) -> None:
        self.armed = False

    def _trip(self, reason: str, detail: str) -> None:
        if not self.armed:
            return
        self.armed = False
        self.tripped = Trip(reason, detail)
        self.arm.hold()
        self.on_trip(self.tripped)

    def on_health(self, health: Health) -> None:
        hottest = max(range(len(health.temperature_c)), key=lambda i: health.temperature_c[i])
        hot = health.temperature_c[hottest] >= self.stop_at_c
        now = self.clock()
        self.hot_since = (self.hot_since if self.hot_since is not None else now) if hot else None
        if hot and now - self.hot_since >= self.hot_s - EPS_S:
            self._trip("heat", f"Motor {hottest + 1} reached {health.temperature_c[hottest]:.0f} °C")
            return
        lowest = min(health.voltage_v)
        if lowest < LOW_VOLTAGE_V:
            self._trip("voltage", f"Power dropped to {lowest:.1f} V")

    def on_reply(self) -> None:
        self.missed = 0

    def on_no_reply(self) -> None:
        self.missed += 1
        if self.missed >= NO_REPLY_LIMIT:
            self._trip("no_reply", f"The arm did not answer {self.missed} times in a row")

    def on_deviation(self, radians: np.ndarray) -> None:
        degrees = np.degrees(np.abs(np.asarray(radians, float)))
        worst = int(np.argmax(degrees))
        if degrees[worst] > OFF_SIM_DEG:
            self.on_lapse(Lapse("off", worst, float(degrees[worst])))

    def on_lapse(self, lapse: Lapse | None) -> None:
        if lapse is None:
            return
        joint = lapse.joint + 1
        if lapse.kind == "off":
            self._trip("off_sim", f"Joint {joint} is {lapse.degrees:.0f}° away from the sim")
        elif lapse.kind == "push":
            self._trip("contact", f"Joint {joint} hit something and pushed at {lapse.load_share:.0%} load")
        else:
            self._trip("contact", f"Joint {joint} stalled {lapse.degrees:.0f}° behind where it should be")

    def on_heartbeat(self) -> None:
        self.last_heartbeat = self.clock()

    def tick(self) -> None:
        quiet = self.clock() - self.last_heartbeat
        if quiet > SCREEN_TIMEOUT_S and not math.isclose(quiet, SCREEN_TIMEOUT_S):
            self._trip("screen_lost", f"The screen was out of sight for {quiet:.1f} s")


class Stopped(Exception):
    pass


class Leash:
    def __init__(self, arm, halted: Callable[[], bool], lock):
        object.__setattr__(self, "_arm", arm)
        object.__setattr__(self, "_halted", halted)
        object.__setattr__(self, "_lock", lock)

    def __getattr__(self, name: str):
        return getattr(self._arm, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._arm, name, value)

    def _guarded(self, command: Callable, *args):
        with self._lock:
            if self._halted():
                raise Stopped("Stopped by you")
            return command(*args)

    def move(self, radians: np.ndarray, seconds: float) -> None:
        self._guarded(self._arm.move, radians, seconds)

    def hold_pose(self, radians: np.ndarray) -> None:
        self._guarded(self._arm.hold_pose, radians)

    def release(self) -> None:
        self._guarded(self._arm.release)
