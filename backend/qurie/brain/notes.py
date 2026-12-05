from dataclasses import replace

from qurie import words
from qurie.brain.pages import Brain, Fact, Page
from qurie.heat.fit import Certificate
from qurie.sim.task import Spec

ROBOTS = {"real": "robots/desk-arm", "sim": "robots/sim-arm"}
KNOBS = ("weight_g", "per_minute", "minutes")


def robot_slug(arm_mode: str) -> str:
    return ROBOTS.get(arm_mode, ROBOTS["sim"])


def job_slug(day: str, job: str) -> str:
    return f"jobs/{day}-{job}"


def numbers(spec: Spec) -> dict:
    return {"weight_g": round(spec.cube_kg * 1000), "per_minute": round(60.0 / spec.cycle_s, 2), "minutes": spec.minutes}


def task_slug(values: dict) -> str:
    return f"tasks/{values['weight_g']:g}g-{values['per_minute']:g}pm-{values['minutes']:g}min"


def describe(values: dict) -> str:
    return f"{values['weight_g']:g} g, {values['per_minute']:g} a minute, {values['minutes']:g} min"


def differences(was: dict, now: dict) -> list[str]:
    found = []
    if now["weight_g"] != was["weight_g"]:
        found.append(f"{now['weight_g']:g} g instead of {was['weight_g']:g}")
    if now["per_minute"] != was["per_minute"]:
        found.append(f"{now['per_minute']:g} lifts a minute instead of {was['per_minute']:g}")
        if now["minutes"] == was["minutes"]:
            found.append(f"{round(now['per_minute'] * now['minutes']):,} in {words.span(now['minutes'])} instead of {round(was['per_minute'] * was['minutes']):,}")
    if now["minutes"] != was["minutes"]:
        found.append(f"{now['minutes']:g} min instead of {was['minutes']:g}")
    return found


def _name(slug: str) -> str:
    return slug.split("/", 1)[1]


def _touch(brain: Brain, slug: str, meta: dict, summary: str) -> Page:
    page = brain.read(slug) or Page(slug, meta, summary)
    page.meta.update(meta)
    return page


def _note(page: Page, day: str, text: str) -> None:
    if (day, text) not in page.timeline:
        page.timeline.append((day, text))


def _robot(brain: Brain, robot: str, day: str, text: str) -> None:
    page = _touch(brain, robot, {"type": "robot", "title": _name(robot)}, f"{'The SO-101 in the MuJoCo sim' if robot == ROBOTS['sim'] else 'The SO-101 on the desk'}. Six STS3215 motors.")
    _note(page, day, text)
    brain.write(page)


def imported(brain: Brain, robot: str, cert: Certificate, runs: list[str], day: str) -> None:
    heat(brain, robot, cert, "import", day)
    _robot(brain, robot, day, f"Heat values imported from measured runs on this arm: {', '.join(runs)}")


def _joint_summary(brain: Brain, page: Page) -> str:
    meta = page.meta
    lines = [f"{meta['joint']} on {_name(meta['robot'][0])}. Thermal resistance {meta['rth_k_per_w']:g} K/W, heat capacity {meta['cth_j_per_k']:g} J/K ({meta['measured_in']})."]
    held = [fix for fix in brain.each("fix") if fix.meta.get("status") == "verified" and fix.meta.get("joint") == [page.slug]]
    for fix in held[-3:]:
        lines.append(f"Held after {fix.meta['title']} ({fix.slug}).")
    return "\n".join(lines)


def heat(brain: Brain, robot: str, cert: Certificate, job: str, day: str) -> None:
    source = job_slug(day, job)
    for motor in cert.motors:
        if not motor.fitted:
            continue
        slug = f"joints/{_name(robot)}/{motor.joint}"
        page = _touch(brain, slug, {"type": "joint", "title": f"{_name(robot)} {motor.joint}", "robot": [robot], "joint": motor.joint}, "")
        if page.meta.get("measured_in") == source:
            continue
        page.facts = [replace(fact, valid_until=day) if not fact.valid_until else fact for fact in page.facts]
        rth, cth = round(motor.rth, 2), round(motor.cth, 1)
        page.facts += [Fact(f"Thermal resistance is {rth:g} K/W", day, source), Fact(f"Heat capacity is {cth:g} J/K", day, source)]
        page.meta.update(rth_k_per_w=rth, cth_j_per_k=cth, measured_in=source)
        _note(page, day, f"Heat calibration, {rth:g} K/W and {cth:g} J/K ({source})")
        page.summary = _joint_summary(brain, page)
        brain.write(page)
    _robot(brain, robot, day, f"Heat calibration, hottest {cert.motors[cert.hottest].joint} ({source})")


def _job_summary(values: dict, outcome: str, tests: list[dict], gate: dict | None) -> str:
    lines = [f"{describe(values)}. {outcome.capitalize()}."]
    if tests:
        last = tests[-1]
        lines.append(f"Last small test at {last['at']:.0%}: {last['held']} of {last['of']} held, {last['stopped']} stopped by heat, peak {last['peak_c']:.1f} °C.")
    if gate:
        lines.append(f"1,000-world check: {gate['held']:,} of {gate['of']:,} held, {gate['stopped']} stopped by heat, peak {gate['peak_c']:.1f} °C.")
    return "\n".join(lines)


def job(brain: Brain, robot: str, spec: Spec, job_id: str, day: str, outcome: str, tests: list[dict] | None = None, gate: dict | None = None, fix: str = "") -> str:
    slug = job_slug(day, job_id)
    values = numbers(spec)
    task = task_slug(values)
    tests = list(tests or [])
    meta = {"type": "job", "title": f"Job {job_id}", "date": day, "robot": [robot], "task": [task], **values, "outcome": outcome}
    if fix:
        meta["fix"] = [fix]
    if tests:
        last = tests[-1]
        meta.update(held=last["held"], of=last["of"], heat_stops=last["stopped"], peak_c=round(last["peak_c"], 1))
        stops = [test["stop_minutes"] for test in tests if test.get("stop_minutes") is not None]
        if stops:
            meta["stop_minutes"] = round(stops[-1], 1)
    if gate:
        meta.update(held=gate["held"], of=gate["of"], heat_stops=gate["stopped"], peak_c=round(gate["peak_c"], 1))
    page = _touch(brain, slug, meta, "")
    page.summary = _job_summary(values, outcome, tests, gate)
    _note(page, day, f"{outcome.capitalize()} ({slug})")
    brain.write(page)
    task_page = _touch(brain, task, {"type": "task", "title": describe(values), **values}, f"Lift {values['weight_g']:g} g {values['per_minute']:g} times a minute for {values['minutes']:g} min.")
    _note(task_page, day, f"{outcome.capitalize()} on {_name(robot)} ({slug})")
    brain.write(task_page)
    _robot(brain, robot, day, f"{describe(values)}, {outcome} ({slug})")
    return slug


def finding(brain: Brain, job: str, joint: str, lines: list[str], by: str, day: str) -> str:
    slug = f"findings/{_name(job)}"
    page = Page(slug, {"type": "finding", "title": f"Why {_name(job)} stalled", "date": day, "job": [job], "joint": [joint], "status": "proposed", "by": by}, "\n".join(lines))
    _note(page, day, f"Proposed by {by} ({job})")
    brain.write(page)
    return slug


def fix(brain: Brain, finding_slug: str, was: dict, change: dict, why: list[str], by: str, day: str) -> str:
    slug = f"fixes/{_name(finding_slug)}"
    found = brain.read(finding_slug) or Page(finding_slug, {})
    stalled = brain.read((found.meta.get("job") or [""])[0])
    joint = found.meta.get("joint", [])
    robot = stalled.meta.get("robot", []) if stalled is not None else []
    meta = {"type": "fix", "title": ", ".join(differences(was, change)) or "No change", "date": day, "finding": [finding_slug], "robot": robot, "joint": joint, "status": "proposed", "by": by}
    meta.update({f"was_{knob}": was[knob] for knob in KNOBS})
    meta.update({knob: change[knob] for knob in KNOBS})
    page = Page(slug, meta, "\n".join([f"From {describe(was)} to {describe(change)}.", *why]))
    _note(page, day, f"Proposed by {by} ({finding_slug})")
    brain.write(page)
    return slug


def settle(brain: Brain, fix_slug: str, job: str, held: bool, day: str) -> None:
    page = brain.read(fix_slug)
    if page is None:
        return
    status, link = ("verified", "verified_by") if held else ("refuted", "refuted_by")
    page.meta["status"] = status
    page.meta[link] = sorted({*page.meta.get(link, []), job})
    _note(page, day, f"{'Held' if held else 'Did not hold'} in {job}")
    brain.write(page)
    for found in page.meta.get("finding", []):
        finding_page = brain.read(found)
        if finding_page is not None:
            finding_page.meta["status"] = status
            _note(finding_page, day, f"{'Confirmed' if held else 'Not confirmed'} by {job}")
            brain.write(finding_page)
    for joint in page.meta.get("joint", []):
        joint_page = brain.read(joint)
        if joint_page is not None and "rth_k_per_w" in joint_page.meta:
            joint_page.summary = _joint_summary(brain, joint_page)
            brain.write(joint_page)
