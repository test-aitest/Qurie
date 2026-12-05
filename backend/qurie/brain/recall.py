import math
from dataclasses import dataclass
from datetime import date

from qurie.brain.notes import KNOBS, describe, numbers
from qurie.brain.pages import Brain, Page
from qurie.heat.fit import Certificate
from qurie.sim.task import Spec

BUDGET = 2000
MAX_HELD = 3
MAX_FAILED = 2
MAX_TESTS = 4
MAX_JOINTS = 2
NEAR_WEIGHT = 0.25
NEAR_PER_MINUTE = 2.0


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    source: str
    label: str = ""
    at: float | None = None


def tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def render(found: list[Evidence]) -> str:
    return "\n".join(f"{line.id} ({line.source}): {line.text}" for line in found)


def _distance(now: dict, was: dict) -> float | None:
    if abs(now["weight_g"] - was["weight_g"]) > NEAR_WEIGHT * now["weight_g"] or abs(now["per_minute"] - was["per_minute"]) > NEAR_PER_MINUTE:
        return None
    return abs(now["weight_g"] - was["weight_g"]) / now["weight_g"] + abs(now["per_minute"] - was["per_minute"]) / now["per_minute"] + 0.5 * abs(now["minutes"] - was["minutes"]) / now["minutes"]


def _was(page: Page) -> dict:
    return {knob: page.meta[f"was_{knob}"] for knob in KNOBS}


def _day(text: str) -> str:
    day = date.fromisoformat(text)
    return f"{day:%b} {day.day}"


def _fix_line(brain: Brain, page: Page) -> tuple[str, str]:
    held = page.meta["status"] == "verified"
    proof = (page.meta.get("verified_by") if held else page.meta.get("refuted_by")) or [""]
    tried = brain.read(proof[0])
    counted = tried is not None and "held" in tried.meta
    result = f": {tried.meta['held']:,} of {tried.meta['of']:,} in {proof[0]}" if counted else ""
    change = {knob: page.meta[knob] for knob in KNOBS}
    when = _day((tried.meta if tried is not None else page.meta)["date"])
    outcome = "held" if held else "did not hold,"
    label = f"{when}, {outcome} {tried.meta['held']:,} of {tried.meta['of']:,} sim worlds" if counted else f"{when}, {outcome.rstrip(',')}"
    return f"{describe(_was(page))} stalled before. Changed to {describe(change)} and it {'held' if held else 'did not hold'}{result}.", label


def _closest(found: list[tuple[float, Page]], most: int) -> list[Page]:
    return [page for _, page in sorted(found, key=lambda item: (item[0], item[1].slug))[:most]]


def near(brain: Brain, robot: str, now: dict, skip: str = "") -> tuple[list[Page], list[Page]]:
    scored: dict[str, list[tuple[float, Page]]] = {"verified": [], "refuted": []}
    for page in brain.each("fix"):
        status = page.meta.get("status")
        if status not in scored or page.meta.get("robot") != [robot] or skip in page.meta.get("verified_by", []) + page.meta.get("refuted_by", []):
            continue
        distance = _distance(now, _was(page))
        if distance is not None:
            scored[status].append((distance, page))
    return _closest(scored["verified"], MAX_HELD), _closest(scored["refuted"], MAX_FAILED)


def _joint_name(joint: str) -> str:
    return joint.replace("_", " ").capitalize()


def _joints(brain: Brain, robot: str, cert: Certificate, job: str) -> list[tuple[str, str, str]]:
    order = [cert.hottest] + sorted((i for i, motor in enumerate(cert.motors) if motor.fitted and i != cert.hottest), key=lambda i: -cert.motors[i].rise_k)
    lines = []
    for index in order[:MAX_JOINTS]:
        motor = cert.motors[index]
        slug = f"joints/{robot.split('/', 1)[1]}/{motor.joint}"
        source = slug if brain.read(slug) is not None else job
        role = "the hottest joint in heat calibration" if index == cert.hottest else f"rose {motor.rise_k:.1f} K in heat calibration"
        rth = f"{round(motor.rth, 2):g} K/W"
        lines.append((f"{motor.joint}: thermal resistance {rth}, heat capacity {round(motor.cth, 1):g} J/K, {role}.", source, f"{_joint_name(motor.joint)} heat calibration, {rth}"))
    return lines


def _test_line(test: dict) -> str:
    stop = f", the first stop near {test['stop_minutes']:.0f} min" if test.get("stop_minutes") is not None else ""
    return f"Small test at {test['at']:.0%} of learning: {test['held']} of {test['of']} worlds held, {test['stopped']} stopped by heat{stop}, {test['missed']} missed the lift, peak {test['peak_c']:.1f} °C."


def bundle(brain: Brain, robot: str, spec: Spec, job: str, cert: Certificate | None = None, tests: list[dict] = (), gate: dict | None = None, budget: int = BUDGET) -> list[Evidence]:
    now = numbers(spec)
    own: list[tuple] = [(f"Requested {describe(now)}. A joint at {spec.stop_at_c:.0f} °C stops the arm.", job, f"The task: {describe(now)}")]
    if cert is not None:
        own += _joints(brain, robot, cert, job)
    recent: list[tuple] = [(_test_line(test), job, f"Small test at {test['at']:.0%}", test["at"]) for test in list(tests)[-MAX_TESTS:]]
    if gate:
        recent.append(
            (
                f"1,000-world check: {gate['held']:,} of {gate['of']:,} held, {gate['stopped']} stopped by heat, {gate['missed']} missed the lift, peak {gate['peak_c']:.1f} °C, hottest room {gate.get('hottest_room_c', 0):.0f} °C.",
                job,
                f"{gate['of']:,}-world check, {gate['stopped']} stopped by heat",
            )
        )
    held, failed = near(brain, robot, now, skip=job)
    past: list[tuple] = [(text, page.slug, label) for page in held + failed for text, label in [_fix_line(brain, page)]]
    while True:
        lines = own + recent + past
        found = [Evidence(f"E{n}", *line) for n, line in enumerate(lines, 1)]
        if tokens(render(found)) <= budget or not (past or len(recent) > 1):
            return found
        if past:
            past.pop()
        else:
            recent.pop(0)


def _group(line: Evidence) -> str:
    return "small tests" if line.at is not None else line.label


def _tests_label(ats: list[float]) -> str:
    if len(ats) == 1:
        return f"Small test at {ats[0]:.0%}"
    return f"Small tests at {min(ats) * 100:.0f}–{max(ats):.0%}"


def numbered(found: list[Evidence], lines: list[list[str]]) -> tuple[list[str], list[list[int]]]:
    by_id = {line.id: line for line in found}
    groups: list[str] = []
    ats: dict[str, set[float]] = {}
    labels: dict[str, str] = {}
    for cites in lines:
        for cite in cites:
            line = by_id[cite]
            group = _group(line)
            if group not in groups:
                groups.append(group)
                labels[group] = line.label
            if line.at is not None:
                ats.setdefault(group, set()).add(line.at)
    names = [_tests_label(sorted(ats[group])) if group in ats else labels[group] for group in groups]
    return names, [sorted({groups.index(_group(by_id[cite])) + 1 for cite in cites}) for cites in lines]
