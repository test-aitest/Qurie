import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qurie.arm.bus import BusError
from qurie.arm.home import STEP_S, FoldBack, Trail
from qurie.arm.sts import PacketError

STALE_S = 2.0
POLL_S = 0.2
GONE_S = 2.0
FOLD_SPARE_S = 30.0
HEARTBEAT_FILE = "heartbeat.json"
TRAIL_FILE = "trail.jsonl"
REPORT_FILE = "sentinel.json"
NOTICE_FILE = "SENTINEL-NOTICE.txt"
LOG_FILE = "sentinel.log"
RUNNING, ENDED, CLOSED = "running", "ended", "closed"
WAITING, FINE, BLOCKED, FOLDED, HELD, OFF = "waiting", "fine", "blocked", "folded", "held", "off"
DONE = (ENDED, FOLDED, HELD, OFF)
FAULTS = (BusError, PacketError, OSError, ValueError, RuntimeError)


def write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".tmp")
    draft.write_text(json.dumps(data) + "\n")
    os.replace(draft, path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


class Heartbeat:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.path = self.folder / HEARTBEAT_FILE
        self.trail_path = self.folder / TRAIL_FILE

    def start_trail(self, start: Sequence[float]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.trail_path.write_text(json.dumps([round(float(v), 6) for v in start]) + "\n")

    def marked(self, pose: Sequence[float]) -> None:
        self._add([round(float(v), 6) for v in pose])

    def anchored(self, pose: Sequence[float]) -> None:
        self._add({"anchor": [round(float(v), 6) for v in pose]})

    def went_on(self) -> None:
        self._add({"go_on": True})

    def _add(self, line) -> None:
        with self.trail_path.open("a") as trail:
            trail.write(json.dumps(line) + "\n")

    def beat(
        self,
        phase: str,
        powered: bool,
        port: str | None,
        calibration,
        record: Path | None,
        window_s: float,
        names: Sequence[str],
        load_kg: float = 0.0,
        load_size_m: float | None = None,
    ) -> None:
        write_json(
            self.path,
            {
                "state": RUNNING,
                "pid": os.getpid(),
                "at": time.time(),
                "phase": phase,
                "powered": bool(powered),
                "port": port,
                "zero_ticks": [float(v) for v in calibration.zero_ticks],
                "sign": [int(v) for v in calibration.sign],
                "record": None if record is None else str(record),
                "window_s": float(window_s),
                "names": list(names),
                "trail": str(self.trail_path),
                "load_kg": float(load_kg),
                "load_size_m": load_size_m,
            },
        )

    def end(self, state: str = ENDED) -> None:
        beat = read_json(self.path) or {}
        write_json(self.path, {**beat, "state": state, "at": time.time()})


def read_trail(path: Path) -> Trail | None:
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return None
    trail = None
    for line in lines:
        try:
            found = json.loads(line)
        except ValueError:
            continue
        if trail is None:
            trail = Trail(np.array(found, float)) if isinstance(found, list) else None
        elif isinstance(found, list):
            trail.mark(np.array(found, float))
        elif "anchor" in found:
            trail.hold_at(np.array(found["anchor"], float))
        elif found.get("go_on"):
            trail.go_on()
    return trail


def way_back(arm, beat: dict, trail: Trail, here: np.ndarray) -> tuple[list[np.ndarray] | None, str, Any]:
    from qurie.arm import home_pose
    from qurie.arm.limits import model_limits
    from qurie.heat.plan import Carrying, carry_model

    load = float(beat.get("load_kg") or 0.0)
    names = beat.get("names") or None
    model = carry_model(0.0)
    limits = model_limits(model, names) if names else None
    carry = Carrying(load, beat.get("load_size_m")) if load > 0 else None
    planner = home_pose.anchored(model, limits, carry) if limits is not None else None
    route, reason = trail.route_back(here, planner)
    record = Path(beat["record"]) if beat.get("record") else None
    allowance = home_pose.allowance_for(arm, load, names, record) if names else None
    return route, reason, allowance


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def end_process(pid: int, alive: Callable[[int], bool] = pid_alive, wait: Callable[[float], None] = time.sleep) -> bool:
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.kill(pid, sent)
        except ProcessLookupError:
            return True
        waited = 0.0
        while alive(pid) and waited < GONE_S:
            wait(POLL_S)
            waited += POLL_S
        if not alive(pid):
            return True
    return not alive(pid)


def notify(text: str, folder: Path) -> bool:
    quoted = text.replace("\\", "\\\\").replace('"', '\\"')
    try:
        subprocess.run(["osascript", "-e", f'display notification "{quoted}" with title "Qurie"'], check=True, timeout=5, capture_output=True)
        return True
    except (OSError, subprocess.SubprocessError):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / NOTICE_FILE).write_text(text + "\n")
        return False


def open_real_arm(beat: dict):
    from qurie.arm.arm import Arm
    from qurie.arm.bus import StsBus
    from qurie.arm.calibration import Calibration
    from qurie.arm.serial_transport import SerialTransport

    return Arm(StsBus(SerialTransport(beat["port"])), Calibration(zero_ticks=tuple(beat["zero_ticks"]), sign=tuple(beat["sign"])))


@dataclass
class Sentinel:
    heartbeat: Path
    open_arm: Callable[[dict], Any] = open_real_arm
    alive: Callable[[int], bool] = pid_alive
    end: Callable[[int], bool] | None = None
    clock: Callable[[], float] = time.time
    wait: Callable[[float], None] = time.sleep
    tell: Callable[[str, Path], bool] = notify
    stale_s: float = STALE_S

    @property
    def folder(self) -> Path:
        return Path(self.heartbeat).parent

    def check(self) -> str:
        beat = read_json(self.heartbeat)
        if beat is None:
            return WAITING
        if beat.get("state") == ENDED:
            return ENDED
        pid = int(beat["pid"])
        if beat.get("state") == CLOSED:
            return FINE if self.alive(pid) else self.recover(beat, "closed") if beat.get("powered") else ENDED
        if self.clock() - float(beat["at"]) < self.stale_s:
            return FINE
        living = self.alive(pid)
        if not beat.get("powered"):
            return FINE if living else ENDED
        if living and not (self.end or (lambda found: end_process(found, self.alive)))(pid):
            return BLOCKED
        return self.recover(beat, "hung" if living else "gone")

    def recover(self, beat: dict, why: str) -> str:
        found = {"at": time.time(), "pid": beat["pid"], "phase": beat.get("phase"), "main": why, "result": HELD, "detail": "", "steps": 0}
        arm = None
        try:
            arm = self.open_arm(beat)
            if not any(arm.read_torque()):
                found.update(result=OFF, detail="The motors were already off")
                return OFF
            here = np.asarray(arm.read_radians(), float)
            trail = read_trail(Path(beat["trail"])) or Trail(here)
            route, reason, allowance = way_back(arm, beat, trail, here)
            if route is None:
                arm.hold()
                found.update(result=HELD, detail=reason)
                return HELD
            found["steps"] = len(route)
            record = Path(beat["record"]) if beat.get("record") else None
            fold = FoldBack(arm, route, trail.start, window_s=float(beat.get("window_s", 0.0)), record=record, names=tuple(beat.get("names", ())), allowance=allowance)
            spent, limit = 0.0, len(route) * STEP_S + FOLD_SPARE_S
            while fold.state == "run" and spent < limit:
                fold.tick(STEP_S)
                self.wait(STEP_S)
                spent += STEP_S
            if fold.state == "done":
                found.update(result=FOLDED, detail="Folded back along the saved trail and turned the motors off at rest")
                return FOLDED
            if fold.state == "run":
                arm.hold()
            found.update(result=HELD, detail=fold.detail or "The fold did not reach rest in time, so the arm is held")
            return HELD
        except FAULTS as error:
            found.update(result=HELD, detail=f"{type(error).__name__}: {error}")
            if arm is not None:
                try:
                    arm.hold()
                except FAULTS as missed:
                    found["detail"] += f"; holding failed: {missed}"
            return HELD
        finally:
            write_json(self.folder / REPORT_FILE, found)
            self.tell(said(found), self.folder)

    def watch(self, poll_s: float = POLL_S) -> str:
        while True:
            state = self.check()
            if state in DONE:
                return state
            self.wait(poll_s)


def said(found: dict) -> str:
    head = "The Qurie app stopped answering while the arm was powered."
    if found["result"] == FOLDED:
        return f"{head} I folded the arm back to rest and turned the motors off."
    if found["result"] == OFF:
        return f"{head} The motors were already off."
    return f"{head} I could not fold it back ({found['detail']}), so I am holding it. Please come and check the arm."


def start(heartbeat: Path) -> subprocess.Popen:
    folder = Path(heartbeat).parent
    folder.mkdir(parents=True, exist_ok=True)
    log = (folder / LOG_FILE).open("a")
    return subprocess.Popen([sys.executable, "-m", "qurie.arm.sentinel", "--heartbeat", str(heartbeat)], stdout=log, stderr=log, start_new_session=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qurie-sentinel", description="Bring the arm home if the Qurie app stops answering")
    parser.add_argument("--heartbeat", type=Path, required=True)
    args = parser.parse_args(argv)
    print(Sentinel(args.heartbeat).watch(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
