import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from qurie.arm import body
from qurie.brain import recall
from qurie.brain.notes import KNOBS, ROBOTS, describe, numbers
from qurie.brain.pages import Brain, Page
from qurie.sim.so101 import JOINTS
from qurie.sim.task import Spec

MAX_JOBS = 8
MAX_FIXES = 8
FRESH_DAYS = 7.0
CHECK_S = 300.0
AGREE_C = 2.0
FINGERPRINT_KEYS = ("bus", "ids", "models", "registers")
LEAD = "Picking up from your last project on this arm: "
ARMS = {ROBOTS["sim"]: "the sim arm", ROBOTS["real"]: "your arm"}
OUTCOMES = {"learning": "started learning", "paused": "paused", "passed": "passed", "failed": "did not pass"}
STATUSES = {"verified": "held", "refuted": "did not hold", "proposed": "not tried yet"}


def _day(value: str) -> str:
    try:
        moment = time.strptime(value, "%Y-%m-%d")
    except (TypeError, ValueError):
        return ""
    return f"{time.strftime('%b', moment)} {moment.tm_mday}"


def _joint(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _mine(page: Page, robot: str) -> bool:
    return page.meta.get("robot") == [robot]


def _newest(found: list[Page], most: int) -> list[Page]:
    return sorted(found, key=lambda page: (str(page.meta.get("date", "")), page.slug), reverse=True)[:most]


def _joint_line(page: Page) -> str:
    meta = page.meta
    day = _day(str(meta.get("measured_in", "")).removeprefix("jobs/")[:10])
    return f"{_joint(meta['joint'])}: {meta['rth_k_per_w']:g} K/W, {meta['cth_j_per_k']:g} J/K ({day}, heat calibration)"


def _held(meta: dict) -> str:
    if "held" not in meta:
        return ""
    where = "in the 1,000-world check" if meta.get("of") == 1000 else "in the last small test"
    return f", {meta['held']:,} of {meta['of']:,} held {where}"


def _job_line(page: Page) -> str:
    meta = page.meta
    values = {knob: meta[knob] for knob in KNOBS}
    outcome = OUTCOMES.get(meta.get("outcome", ""), meta.get("outcome", ""))
    return f"{describe(values)}: {outcome}{_held(meta)} ({_day(meta.get('date', ''))}, job)"


def _fix_line(page: Page) -> str:
    meta = page.meta
    status = STATUSES.get(meta.get("status", ""), meta.get("status", ""))
    return f"{meta['title']}: {status} ({_day(meta.get('date', ''))}, fix by {meta.get('by', 'an agent')})"


def lines(brain: Brain, robot: str) -> list[str]:
    arm = ARMS.get(robot, robot.split("/", 1)[-1])
    joints = sorted((page for page in brain.each("joint") if _mine(page, robot) and "rth_k_per_w" in page.meta), key=lambda page: -page.meta["rth_k_per_w"])
    jobs = _newest([page for page in brain.each("job") if _mine(page, robot)], MAX_JOBS)
    fixes = _newest([page for page in brain.each("fix") if _mine(page, robot)], MAX_FIXES)
    if not (joints or jobs or fixes):
        return [f"Qurie remembers nothing about {arm} yet. It starts with the first heat calibration."]
    found = [f"What Qurie remembers about {arm}"]
    if joints:
        found += ["Joints, from heat calibration:", *(_joint_line(page) for page in joints)]
    if jobs:
        found += ["Jobs, newest first:", *(_job_line(page) for page in jobs)]
    if fixes:
        found += ["Fixes, newest first:", *(_fix_line(page) for page in fixes)]
    return found


@dataclass(frozen=True)
class HeatReuse:
    plan: str
    reason: str
    saved_at: str = ""
    check_s: float = 0.0
    agree_c: float = AGREE_C


@dataclass(frozen=True)
class ShortCheck:
    agrees: bool
    worst_c: float
    joint: str


def arm_key(record: Path) -> str:
    found = body.section(Path(record), "fingerprint")
    if not found:
        return ""
    core = json.dumps({key: found.get(key) for key in FINGERPRINT_KEYS}, sort_keys=True)
    return hashlib.sha256(core.encode()).hexdigest()[:16]


def remember_heat(brain: Brain, robot: str, thermal: Path, record: Path, values: dict, job: str) -> None:
    if not Path(thermal).is_file():
        return
    saved = json.loads(Path(thermal).read_text())
    page = brain.read(robot)
    page.meta["heat"] = {"saved_at": saved.get("saved_at", ""), "source": saved.get("source", ""), "arm": arm_key(record), "job": job, **values}
    brain.write(page)


def _load(values: dict) -> str:
    return f"{values['weight_g']:g} g {values['per_minute']:g} times a minute"


def heat_reuse(brain: Brain, robot: str, thermal: Path, record: Path, spec: Spec, now: datetime | None = None) -> HeatReuse:
    if not Path(thermal).is_file():
        return HeatReuse("full", "no heat values are saved for this arm yet")
    saved = json.loads(Path(thermal).read_text())
    at = saved.get("saved_at", "")
    if saved.get("source") != "real":
        return HeatReuse("full", "the saved heat values come from the sim, not from the arm", at)
    arm = arm_key(record)
    if not arm:
        return HeatReuse("full", "this arm has no fingerprint yet", at)
    page = brain.read(robot)
    kept = (page.meta.get("heat") if page is not None else None) or {}
    if not at or kept.get("saved_at") != at:
        return HeatReuse("full", "Qurie has no record of which arm the saved heat values came from", at)
    if kept.get("arm") != arm:
        return HeatReuse("full", "the saved heat values came from a different arm", at)
    days = ((now or datetime.now(UTC)) - datetime.fromisoformat(at)).total_seconds() / 86400.0
    if days > FRESH_DAYS:
        return HeatReuse("full", f"the saved heat values are {days:.0f} days old", at)
    was, task = {knob: kept[knob] for knob in KNOBS}, numbers(spec)
    if recall._distance(task, was) is None:
        return HeatReuse("short", f"the heat values came from {_load(was)} and this task is {_load(task)}", at, CHECK_S)
    return HeatReuse("skip", "the heat values are recent and come from this arm and a similar task", at)


def short_check(measured_c, predicted_c, agree_c: float = AGREE_C) -> ShortCheck:
    gap = np.atleast_2d(np.abs(np.asarray(measured_c, float) - np.asarray(predicted_c, float))).max(axis=0)
    motor = int(np.argmax(gap))
    worst = round(float(gap[motor]), 2)
    return ShortCheck(worst <= agree_c, worst, JOINTS[motor])


def _saved_day(at: str) -> str:
    return _day(datetime.fromisoformat(at).astimezone().strftime("%Y-%m-%d"))


def pickup(heat: HeatReuse | None = None, best_round: int = 0, check: ShortCheck | None = None) -> str:
    parts = []
    reused = heat is not None and (heat.plan == "skip" or (heat.plan == "short" and (check is None or check.agrees)))
    if reused:
        checked = "" if heat.plan == "skip" else f" after a {heat.check_s / 60:g}-minute check" if check is None else f" (a {heat.check_s / 60:g}-minute check agreed within {check.worst_c:.1f} °C)"
        parts.append(f"heat values from {_saved_day(heat.saved_at)}{checked}")
    if best_round:
        parts.append(f"best settings from round {best_round}")
    line = LEAD + ", ".join(parts) + "." if parts else ""
    if check is not None and not check.agrees:
        line = f"{line} The {heat.check_s / 60:g}-minute check was {check.worst_c:.1f} °C off at the {_joint(check.joint).lower()}, so heat calibration runs in full.".strip()
    return line
