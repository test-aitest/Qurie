import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from qurie import limits, words
from qurie.settings import Settings

ANNOUNCE = "server.json"
START_HINT = "Qurie is not running. Start it with: qurie serve"
TOKEN_HINT = "Qurie refused the launch token. Restart it with: qurie serve"


class NotRunning(RuntimeError):
    pass


class Refused(RuntimeError):
    pass


def announce(settings: Settings, url: str, token: str) -> Path:
    path = settings.path(ANNOUNCE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as file:
        json.dump({"url": url, "token": token, "pid": os.getpid()}, file)
    return path


def forget(settings: Settings) -> None:
    settings.path(ANNOUNCE).unlink(missing_ok=True)


def planned(state: dict) -> bool:
    if state["stage"] == "motion":
        return bool(state["error"]) or (state.get("motion") or {}).get("state") in ("ask", "proposed")
    return bool(state["error"]) or state["stage"] not in ("home", "plan") or bool(state["crew"].get("done"))


def tested(state: dict) -> bool:
    return bool(state["error"]) or state["stage"] in (
        "cert",
        "learn",
        "tstopped",
        "ready",
        "stopped",
    )


def settled(state: dict) -> bool:
    advice = state.get("advice") or {}
    return not state.get("busy") and advice.get("state") != "thinking"


def learned(state: dict) -> bool:
    learn = state["learn"]
    return bool(state["error"]) or ((bool(learn["paused"]) or state["stage"] in ("ready", "stopped")) and settled(state))


RUN_WAIT_S = 25 * 3600.0


def ran(state: dict) -> bool:
    live = state.get("live") or {}
    return bool(state["error"]) or state["stage"] == "done" or (state["stage"] == "stopped" and bool(live.get("trip")))


def _clock(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 60:02d}:{whole % 60:02d}"


@dataclass(frozen=True)
class Client:
    url: str
    token: str

    @classmethod
    def connect(cls, settings: Settings) -> "Client":
        try:
            data = json.loads(settings.path(ANNOUNCE).read_text())
            return cls(str(data["url"]), str(data["token"]))
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise NotRunning(START_HINT) from error

    def _call(self, method: str, route: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.url}/api{route}",
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            if error.code == 401:
                raise Refused(TOKEN_HINT) from error
            try:
                detail = json.loads(error.read()).get("detail", "")
            except ValueError:
                detail = ""
            raise Refused(str(detail) or f"Qurie answered {error.code}") from error
        except (urllib.error.URLError, OSError) as error:
            raise NotRunning(START_HINT) from error

    def state(self) -> dict:
        return self._call("GET", "/state")

    def act(self, action: str, **payload: object) -> None:
        self._call("POST", f"/act/{action}", payload)

    def memory(self) -> list[str]:
        return list(self._call("GET", "/memory")["lines"])

    def wait(
        self,
        done: Callable[[dict], bool],
        timeout_s: float = 3600.0,
        every_s: float = 0.5,
    ) -> dict:
        return wait_for(self.state, done, timeout_s, every_s)


def wait_for(read: Callable[[], dict], done: Callable[[dict], bool], timeout_s: float, every_s: float = 0.5) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        state = read()
        if done(state):
            return state
        if time.monotonic() > deadline:
            raise TimeoutError(f"Still waiting after {timeout_s:g} s, stage {state['stage']}")
        time.sleep(every_s)


def _from(advice: dict) -> str:
    parts = []
    if advice.get("tests"):
        parts.append(f"{advice['tests']} small test{'' if advice['tests'] == 1 else 's'}")
    if advice.get("checked"):
        parts.append("the 1,000-world check")
    if advice.get("past"):
        parts.append(f"{advice['past']} past fix{'' if advice['past'] == 1 else 'es'} on this arm")
    if not parts:
        return ""
    return ", from " + (parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}")


def _advice(advice: dict, stalled: bool) -> list[str]:
    by = advice.get("by", "The agent")
    if advice["state"] == "thinking":
        return [f"{by} is looking at why it {'stalled' if stalled else 'did not pass'} and what to change."]
    if advice["state"] == "none":
        return [f"No fix from {by}: {advice.get('reason', '')}"]
    found = [f"Suggested by {by}{_from(advice)}"]
    for line in [*advice.get("cause", []), *advice.get("why", [])]:
        marks = "".join(f"[{cite}]" for cite in line.get("cites", []))
        found.append(f"{line['text']} {marks}" if marks else line["text"])
    found.append("Try instead: " + "; ".join(advice.get("differences", [])))
    found += [f"[{n}] {label}" for n, label in enumerate(advice.get("labels", []), 1)]
    return found


def _with_advice(lines: list[str], state: dict, next_names: dict[str, str]) -> list[str]:
    advice = state.get("advice")
    if not advice or advice.get("state") not in ("thinking", "none", "ready"):
        return lines
    at = max((i for i, line in enumerate(lines) if line.startswith("Next: ")), default=len(lines))
    after = lines[at].removeprefix("Next: ") if at < len(lines) else ""
    if advice["state"] == "ready":
        step = f"Next: {next_names['try_fix']}, or {after}" if after else f"Next: {next_names['try_fix']}"
    elif advice["state"] == "thinking":
        step = f"Next: wait for the fix, or {after}" if after else "Next: wait for the fix"
    else:
        step = lines[at] if after else ""
    stalled = bool((state.get("learn") or {}).get("paused"))
    return [*lines[:at], *_advice(advice, stalled), *([step] if step else []), *lines[at + 1 :]]


def describe(state: dict, next_names: dict[str, str]) -> list[str]:
    return _with_advice(_describe(state, next_names), state, next_names)


def _describe(state: dict, next_names: dict[str, str]) -> list[str]:
    lines: list[str] = []
    stage = state["stage"]
    spec = state.get("spec")
    if state["request"]:
        lines.append(f"Task: {state['request']}")
    if spec:
        lines.append(f"Read as: {spec['cube_g']} g, {spec['per_minute']:g} a minute, {spec['minutes']:g} min, stop at {spec['stop_at_c']:.0f} °C (motors cut power at {spec['cuts_at_c']:.0f} °C)")
    agreed = state.get("motion") or {}
    if agreed.get("state") == "approved" and stage != "motion":
        lines.append(f"Motion, fixed: {agreed['summary']}")
    if state["error"]:
        lines.append(f"Error: {state['error']}")
    if state.get("limit"):
        lines.append(f"{limits.HEAD} {state['limit']['text']}")
        lines.append(f"Next: {next_names['task']}")
        return lines
    test = state.get("test")
    cert = state.get("cert")
    learn = state["learn"]
    if stage == "home":
        lines.append("Nothing planned yet.")
        lines.append(f"Next: {next_names['task']}")
    elif stage == "motion":
        lines.extend(_motion(state, next_names))
    elif stage in ("pick", "found", "pose", "mirror"):
        lines.append("Waiting for the robot to be connected in the Qurie screens.")
        lines.append("Next: finish connecting the robot in the screens")
    elif stage == "plan":
        steps = state["crew"]["steps"]
        if not state["crew"].get("done"):
            lines.append("Planning: " + ", ".join(f"{step['name']} ({step['state']})" for step in steps))
            lines.append("Next: wait")
        else:
            plan = state.get("heat_plan") or {}
            weight = f" with {plan['cube_g']} g" if plan.get("cube_g") else ""
            lines.append(
                f"Heat calibration plan: repeat the {'agreed' if plan.get('agreed') else 'task'} motion{weight}, {plan.get('per_minute', 0):g} a minute, stop when a motor reaches {plan.get('stop_at_c', 0):.0f} °C, then cool {plan.get('cool_min', 0)} min and measure all 6 motors"
            )
            lines.append(f"Next: {next_names['heat']}")
    elif stage in ("test", "tstopped"):
        if test:
            lines.append(f"Heat calibration: {test['hot_joint']} at {test['hot_c']:.1f} °C after {test['clock_s'] / 60:.1f} min, {test['phase']}")
        if stage == "tstopped":
            lines.append("Heat calibration is stopped.")
            lines.append(f"Next: {next_names['resume']}")
        else:
            lines.append(f"Next: wait, or {next_names['stop']}")
    if cert and stage in ("cert", "learn", "ready"):
        verdict = "passed" if cert["passed"] else "failed"
        lines.append(f"Heat calibration {verdict}: warming off by {cert['warm_rmse_c']} °C, cooling off by {cert['cool_rmse_c']} °C (Rth {cert['rth']} K/W, Cth {cert['cth']} J/K)")
        if stage == "cert" and not cert["passed"]:
            lines.append(f"Next: {next_names['heat']}")
        elif stage == "cert":
            lines.append("Next: wait, learning starts by itself")
    if stage in ("learn", "ready"):
        lines.append(f"Learning {learn['progress'] * 100:.0f}%, round {learn['iteration']} of {learn['of']}")
        if learn["tests"]:
            last = learn["tests"][-1]
            lines.append(f"Last small test at {last['at'] * 100:.0f}%: {last['held']} of {last['of']} held {words.span(spec['minutes'], full=True)}")
        if learn["finished"]:
            lines.append(f"Learned. Policy {learn.get('policy', '')}, sha256 {str(learn.get('sha256', ''))[:12]}")
            gate = state.get("gate") or {}
            if stage == "learn" and gate.get("of"):
                lines.append(f"Testing it in {gate['of']:,} new worlds: {gate['done']:,} done")
                lines.append("Next: wait")
        elif learn["paused"]:
            lines.append(f"Paused: {learn['paused']}")
            lines.append(f"Next: {next_names['resume']}")
        elif stage == "learn":
            lines.append(f"Next: wait, or {next_names['stop']}")
    if stage == "ready":
        lines.extend(_ready(state, next_names))
    live = state.get("live")
    if stage == "live" and live:
        if live["phase"] == "run":
            said = f" (the sim said {live['predicted_c']:.1f})" if live.get("predicted_c") is not None else ""
            shoulder = f", shoulder {live['shoulder_c']:.0f} °C{said}" if live.get("shoulder_c") is not None else ""
            lines.append(f"Running: {_clock(live['clock_s'])} of {_clock(live['total_s'])}{shoulder}, joints within {max(live['now_deg']):.1f}° of the sim")
        else:
            lines.append("Getting into position" if live["phase"] == "start" else "Folding the arm")
        lines.append(f"Next: wait, or {next_names['stop']}")
    if stage == "stopped":
        if live and live.get("trip"):
            lines.append(f"Stopped by itself at {_clock(live['clock_s'])}: {live['trip']['detail']}. The arm is holding still.")
            lines.append(f"Next: {next_names['fold']}")
        elif live:
            lines.append(f"Stopped at {_clock(live['clock_s'])}. The arm is holding still.")
            lines.append(f"Next: {next_names['resume']}, or {next_names['fold']}")
        else:
            lines.append("Stopped.")
            lines.append(f"Next: {next_names['task']}")
    if stage == "done" and live:
        prediction = (state.get("gate") or {}).get("prediction") or {}
        heading = f"Finished all {state['spec']['minutes']:g} minutes." if live["cycle"] >= live["of"] else f"Folded after {_clock(live['clock_s'])}."
        predicted = f", predicted {prediction['peak_c']:.1f} °C ±{prediction['band_c']:.1f} °C" if prediction else ""
        lines.append(f"{heading} Shoulder peaked at {live['peak_c']:.0f} °C{predicted}. Joints stayed within {max(live['worst_deg']):.1f}° of the sim. Arm folded, motors off.")
        lines.append(f"Next: {next_names['task']}")
    return lines


def _motion(state: dict, next_names: dict[str, str]) -> list[str]:
    shown = state.get("motion") or {}
    kind = shown.get("state")
    if kind == "ask":
        return [shown["ask"], f"Next: {next_names['motion_change']}"]
    if kind != "proposed":
        steps = state["crew"]["steps"]
        working = "Reading the video" if shown.get("video") else "Planning"
        return [f"{working}: " + ", ".join(f"{step['name']} ({step['state']})" for step in steps), "Next: wait"]
    asked = shown.get("question")
    lines = [f"Motion proposed by {shown['by']}: {shown['summary']}", shown["how"]]
    lines += [f"{shown['labels'].get(key, key)}: {shown['why'][key]}" for key in shown["why"]]
    measured = shown.get("measured") or {}
    if measured.get("period_s"):
        lines.append(f"The video repeats every {measured['period_s']:g} s.")
    if not (shown.get("path") or {}).get("lifted", True):
        lines.append("In the sim this motion does not finish the lift yet.")
    for said in (shown.get("note"), shown.get("blocked"), shown.get("warned")):
        if said:
            lines.append(said)
    if asked:
        lines.append(f"Question: {asked['text']}")
        lines += [f"[{choice['id']}] {choice['label']}: {choice['summary']}" for choice in asked["choices"]]
        lines.append(f"Next: ask the person, then {next_names['motion_choose']}, or {next_names['motion_change']}")
        return lines
    lines.append(f"Next: ask the person, then {next_names['motion_ok']}, or {next_names['motion_change']}")
    return lines


def _ready(state: dict, next_names: dict[str, str]) -> list[str]:
    gate = state.get("gate") or {}
    result = gate.get("result")
    if not result:
        return []
    minutes = state["spec"]["minutes"]
    lines = [
        f"Held {words.span(minutes)} in {result['held']:,} of {result['of']:,} sim worlds. The hottest room, {result['hottest_room_c']:.1f} °C, took the shoulder to {result['hottest_peak_c']:.1f} °C."
    ]
    if not result["passed"]:
        need = -(-result["of"] * 99 // 100)
        lines.append(f"Not ready: it needs {need:,} of {result['of']:,} to hold {words.span(minutes)}.")
        lines.append(f"Next: {next_names['task']}")
        return lines
    prediction = gate.get("prediction")
    if prediction:
        lines.append(
            f"Prediction sealed before the run: shoulder peaks at {prediction['peak_c']:.1f} °C, ±{prediction['band_c']:.1f} °C (sha256 {gate['sha256'][:12]}{f', commit {gate["commit"][:7]}' if gate.get('commit') else ''})"
        )
    if state["arm"]["mode"] == "real":
        lines.append(f"Next: ask the person to clamp the arm and say yes, then {next_names['run']}")
    else:
        lines.append(f"Next: {next_names['run']}")
    return lines
