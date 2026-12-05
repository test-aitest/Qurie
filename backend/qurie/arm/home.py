import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qurie.arm import body
from qurie.arm.bus import BusError
from qurie.arm.guard import FOLD, Follow

MARK_RAD = float(np.radians(2.0))
STEP_RAD = float(np.radians(3.0))
STEP_S = 0.5
FOLLOW_RAD = float(np.radians(FOLD.off_deg))
FOLLOW_WAIT_S = FOLD.off_s
REST_RAD = float(np.radians(3.0))
STILL_RAD = float(np.radians(0.5))
STILL_S = 1.0
RELEASE_TRIES = 3
JOINT_WORDS = ("base", "shoulder", "elbow", "wrist", "wrist roll", "gripper")
PROTECT_MARGIN_PCT = 5.0


def rest_pose(record: Path, calibration) -> np.ndarray | None:
    rest = body.section(record, "rest") or {}
    if "ticks" not in rest:
        return None
    return calibration.to_radians(np.array(rest["ticks"], float))


def release_at_rest(arm, record: Path | None = None, names: Sequence[str] = ()) -> None:
    read = getattr(arm, "read_torque", None)
    for _ in range(RELEASE_TRIES):
        arm.release()
        if read is None or not any(read()):
            break
    else:
        arm.powered = True
        raise BusError("The motors did not turn off when told to")
    if record is None:
        return
    body.release_turns(record)
    ticks = arm.read_ticks()
    body.write(record, "rest", {"names": list(names), "ticks": [round(float(t), 1) for t in ticks]}, "release")


def at_rest(arm, rest: np.ndarray, wait: Callable[[float], None] = time.sleep) -> bool:
    before = np.asarray(arm.read_radians(), float)
    wait(STILL_S)
    after = np.asarray(arm.read_radians(), float)
    return bool(np.max(np.abs(after - rest)) <= REST_RAD and np.max(np.abs(after - before)) <= STILL_RAD)


Approach = Callable[[np.ndarray, np.ndarray], tuple[list[np.ndarray] | None, str]]


class Trail:
    def __init__(self, start: np.ndarray):
        self.points = [np.array(start, float)]
        self.anchor_at: int | None = None

    @property
    def start(self) -> np.ndarray:
        return self.points[0]

    @property
    def anchor(self) -> np.ndarray | None:
        return None if self.anchor_at is None else self.points[self.anchor_at]

    def hold_at(self, pose: np.ndarray) -> None:
        self.anchor_at = None
        self.mark(pose)
        self.anchor_at = len(self.points) - 1

    def go_on(self) -> None:
        self.anchor_at = None

    def rebase(self, moved: Callable[[np.ndarray], np.ndarray]) -> None:
        self.points = [np.asarray(moved(point), float) for point in self.points]

    def mark(self, pose: np.ndarray) -> None:
        if self.anchor_at is not None:
            return
        pose = np.array(pose, float)
        if np.max(np.abs(pose - self.points[-1])) < MARK_RAD:
            return
        for index, point in enumerate(self.points):
            if np.max(np.abs(pose - point)) < MARK_RAD:
                del self.points[index + 1 :]
                return
        self.points.append(pose)

    def way_back(self, here: np.ndarray, to_anchor: Approach | None = None) -> list[np.ndarray]:
        found, _ = self.route_back(here, to_anchor)
        return found if found is not None else []

    def route_back(self, here: np.ndarray, to_anchor: Approach | None = None) -> tuple[list[np.ndarray] | None, str]:
        here = np.array(here, float)
        points = self.points
        path: list[np.ndarray] = []
        if self.anchor_at is not None:
            anchor = points[self.anchor_at]
            head, reason = to_anchor(here, anchor) if to_anchor is not None else (_line(here, [anchor]), "")
            if head is None:
                return None, reason
            path, here, points = list(head), anchor, points[: self.anchor_at]
        return path + _line(here, list(reversed(points))), ""


def _line(here: np.ndarray, points: Sequence[np.ndarray]) -> list[np.ndarray]:
    path = []
    last = np.array(here, float)
    for point in points:
        count = int(np.ceil(np.max(np.abs(point - last)) / STEP_RAD))
        path.extend(last + (point - last) * (i / count) for i in range(1, count + 1))
        last = point
    return path


@dataclass
class FoldBack:
    arm: object
    route: list[np.ndarray]
    rest: np.ndarray
    state: str = "run"
    detail: str = ""
    window_s: float = 0.0
    total: int = 0
    goal: np.ndarray | None = None
    clock: float = 0.0
    behind_s: float = 0.0
    still_s: float = 0.0
    last: np.ndarray | None = None
    started: bool = field(default=False)
    follow: Follow | None = None
    release: bool = True
    record: Path | None = None
    names: tuple[str, ...] = ()
    drives: bool = True
    allowance: Callable[[np.ndarray], np.ndarray] | None = None
    protected: bool = False

    def __post_init__(self) -> None:
        self.total = len(self.route)
        self.follow = Follow(FOLD, self.window_s)

    def word(self, joint: int) -> str:
        return JOINT_WORDS[joint] if joint < len(JOINT_WORDS) else self.names[joint].replace("_", " ")

    @property
    def done_share(self) -> float:
        return 1.0 if not self.total else 1.0 - len(self.route) / self.total

    @property
    def left_s(self) -> float:
        return len(self.route) * STEP_S

    def tick(self, seconds: float = STEP_S) -> None:
        if self.state != "run":
            return
        if self.drives and hasattr(self.arm, "advance"):
            self.arm.advance(seconds)
        self.clock += seconds
        here = np.asarray(self.arm.read_radians(), float)
        if not self.started:
            self.started = True
            self.arm.hold_pose(here)
            self.goal = here
            self.follow.sent(self.clock, here)
            return
        extra = self.allowance(here) if self.allowance is not None else np.zeros(len(here))
        lapse = self.follow.check(self.clock, here, extra_deg=extra)
        if lapse is not None:
            self._stuck(f"The {self.word(lapse.joint)} did not follow, so I held the arm where it is")
            self._protected(lapse.joint)
            return
        if self.route:
            if np.max(np.degrees(np.abs(self.follow.last_off)) - extra) > FOLD.off_deg:
                return
            goal = self.route.pop(0)
            self.arm.move(goal, seconds)
            self.follow.sent(self.clock, goal, seconds, start=self.goal)
            self.goal = goal
            return
        self._arrive(here, seconds, extra)

    def _arrive(self, here: np.ndarray, seconds: float, extra: np.ndarray) -> None:
        lag = np.abs(here - self.rest)
        still = self.last is not None and np.max(np.abs(here - self.last)) <= STILL_RAD
        self.last = here
        if np.max(lag) > REST_RAD:
            self.still_s = 0.0
            self.behind_s += seconds
            if self.behind_s >= FOLLOW_WAIT_S and np.max(lag - REST_RAD - np.radians(extra)) > 0:
                self._stuck(f"The {self.word(int(np.argmax(lag)))} stopped short of where it rests, so I held the arm where it is")
            return
        self.behind_s = 0.0
        self.still_s = self.still_s + seconds if still else 0.0
        if self.still_s < STILL_S - 1e-9:
            return
        if self.release:
            release_at_rest(self.arm, self.record, self.names)
        self.state = "done"

    def let_go(self, wait: Callable[[float], None] = time.sleep) -> None:
        if self.state == "run":
            raise ValueError("Stop the arm first")
        if self.state != "stuck" and not at_rest(self.arm, self.rest, wait):
            raise ValueError("Fold the arm back first. I only turn the motors off where the arm rests")
        release_at_rest(self.arm, self.record if self.state != "stuck" else None, self.names)
        self.state = "off"

    def _protected(self, joint: int) -> None:
        read = getattr(self.arm, "read_protection", None)
        if read is None:
            return
        try:
            rows = read()
            load = abs(float(self.arm.read_load()[joint]))
        except (BusError, OSError, ValueError, RuntimeError):
            return
        row = rows.get(self.arm.ids[joint], {}) if hasattr(self.arm, "ids") else {}
        protective = float(row.get("protective_torque_pct", 0.0))
        if not protective or load < protective - PROTECT_MARGIN_PCT:
            return
        self.protected = True
        self.detail = (
            f"The {self.word(joint)} stopped while pushing at {load:.0f}% load, so its own overload protection may have cut it to {protective:.0f}%. "
            "I am holding the arm. Support it, then turn the motors off and on to reset the protection"
        )

    def _stuck(self, detail: str) -> None:
        self.arm.hold()
        self.state = "stuck"
        self.detail = detail
