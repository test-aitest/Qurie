import io
import json
import tarfile
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from qurie.learn import gate
from qurie.settings import Settings

WAIT_S = 5.0
LIMIT_S = 4 * 3600.0
CARRIED = ("robot", "brain", "policies")


def learn(settings: Settings, sentence: str, say: Callable[[str], None] = print, limit_s: float = LIMIT_S, motion: dict | None = None) -> dict:
    from qurie.server.hub import Hub
    from qurie.server.session import Session

    session = Session(replace(settings, arm="away", agent="none", agree_motion=motion is not None), Hub())
    try:
        session.act("send", {"text": sentence})
        if motion is not None:
            state = _wait(session, shown, say, limit_s)
            if state["error"] or state["motion"]["state"] != "proposed":
                return _result(session, state)
            session.act("motion_change", {"values": motion})
            state = _wait(session, shown, say, limit_s)
            if state["error"]:
                return _result(session, state)
            session.act("motion_ok", {})
        state = _wait(session, lambda s: bool(s["heat_plan"] or s["error"]), say, limit_s)
        if state["error"] or not state["heat_plan"]:
            return _result(session, state)
        session.act("start_test", {})
        state = _wait(session, finished, say, limit_s)
        return _result(session, state)
    finally:
        session.close()


def shown(state: dict) -> bool:
    return bool(state["error"]) or (state.get("motion") or {}).get("state") in ("ask", "proposed")


def finished(state: dict) -> bool:
    from qurie.server.session import STOPPED_BY_YOU

    learned = state.get("learn") or {}
    return bool(state["error"] or state["stage"] == "ready" or state.get("limit") or learned.get("paused") == STOPPED_BY_YOU)


def _wait(session, done: Callable[[dict], bool], say: Callable[[str], None], limit_s: float) -> dict:
    began, last = time.monotonic(), ""
    while True:
        state = session.snapshot()
        line = _line(state)
        if line != last:
            say(line)
            last = line
        if done(state) or time.monotonic() - began > limit_s:
            return state
        time.sleep(WAIT_S)


def _line(state: dict) -> str:
    learned = state.get("learn") or {}
    checked = state.get("gate") or {}
    held = [f"{test['held']}/{test['of']}" for test in learned.get("tests", [])][-1:]
    return f"{state['stage']} · learning {learned.get('iteration', 0)}/{learned.get('of', 0)} {' '.join(held)} · check {checked.get('done', 0)}/{checked.get('of', 0)}".strip()


def _result(session, state: dict) -> dict:
    checked = state.get("gate") or {}
    return {"job": session.job, "stage": state["stage"], "error": state["error"], "spec": state.get("spec"), "gate": checked.get("result")}


def pack(home: Path, names: tuple[str, ...] = CARRIED) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in names:
            if (home / name).exists():
                tar.add(home / name, arcname=name)
    return buffer.getvalue()


def unpack(data: bytes, home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(home, filter="data")


def result_pack(home: Path, job: str) -> bytes:
    return pack(home, ("brain", "policies", f"jobs/{job}"))


def take(data: bytes, home: Path) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        jobs = sorted({Path(member.name).parts[1] for member in tar.getmembers() if Path(member.name).parts[:1] == ("jobs",) and len(Path(member.name).parts) > 1})
    unpack(data, home)
    for job in jobs:
        kept_path = home / "jobs" / job / gate.POLICY_FILE
        if not kept_path.is_file():
            continue
        kept = json.loads(kept_path.read_text())
        local = home / "policies" / Path(kept["path"]).name
        if local.is_file() and str(local) != kept["path"]:
            kept_path.write_text(json.dumps({**kept, "path": str(local)}, indent=2) + "\n")
    return jobs
