import json
import os
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np

from qurie.arm import preflight, sentinel
from qurie.arm.home import REST_RAD, Trail
from qurie.arm.sim_arm import SimArm
from qurie.arm.types import MotorSettings
from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import so101, task

RAISED = np.array(task.UPRIGHT)


class Counted(SimArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.commands = 0

    def move(self, radians, seconds):
        self.commands += 1
        super().move(radians, seconds)

    def hold_pose(self, radians):
        self.commands += 1
        super().hold_pose(radians)


class Seized(Counted):
    def move(self, radians, seconds):
        goal = np.array(radians, float)
        goal[1] = self.read_radians()[1]
        super().move(goal, seconds)


def raised(tmp_path, kind=Counted) -> tuple[SimArm, sentinel.Heartbeat]:
    arm = kind(seed=1, profile=None)
    beats = sentinel.Heartbeat(tmp_path / "sentinel")
    trail = Trail(arm.read_radians())
    beats.start_trail(trail.start)
    here = arm.read_radians()
    for step in np.linspace(0.0, 1.0, 60):
        pose = here + (RAISED - here) * step
        arm.hold_pose(pose)
        arm.advance(0.1)
        before = len(trail.points)
        trail.mark(arm.read_radians())
        if len(trail.points) != before:
            beats.marked(trail.points[-1])
    arm.advance(1.0)
    arm.commands = 0
    return arm, beats


def stale_beat(beats: sentinel.Heartbeat, arm: SimArm, pid: int, age_s: float) -> None:
    beats.beat("test", True, None, arm.calibration, None, 0.0, so101.JOINTS)
    beat = json.loads(beats.path.read_text())
    sentinel.write_json(beats.path, {**beat, "pid": pid, "at": time.time() - age_s})


def dead_pid() -> int:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    return gone.pid


def watcher(beats, arm, told, **changes) -> sentinel.Sentinel:
    return sentinel.Sentinel(beats.path, open_arm=lambda beat: arm, wait=lambda seconds: None, tell=lambda text, folder: told.append(text) or True, **changes)


def test_after_a_crash_mid_motion_it_folds_back_along_the_trail_and_lets_go_only_at_rest(tmp_path):
    arm, beats = raised(tmp_path)
    assert any(arm.torque_on) and np.degrees(np.abs(arm.read_radians() - so101.FOLDED)).max() > 30
    stale_beat(beats, arm, dead_pid(), age_s=5.0)
    told = []
    assert watcher(beats, arm, told).check() == sentinel.FOLDED
    assert not any(arm.torque_on)
    assert np.abs(arm.read_radians() - so101.FOLDED).max() <= REST_RAD
    report = json.loads((beats.folder / sentinel.REPORT_FILE).read_text())
    assert report["result"] == sentinel.FOLDED and report["main"] == "gone" and report["steps"] > 5
    assert told == ["The Qurie app stopped answering while the arm was powered. I folded the arm back to rest and turned the motors off."]


def test_a_hung_main_process_is_ended_first_then_the_arm_is_folded(tmp_path):
    arm, beats = raised(tmp_path)
    main = subprocess.Popen(["sleep", "30"])
    try:
        stale_beat(beats, arm, main.pid, age_s=sentinel.STALE_S + 1.0)
        told = []
        assert watcher(beats, arm, told, alive=lambda pid: main.poll() is None).check() == sentinel.FOLDED
        assert main.poll() is not None
        assert json.loads((beats.folder / sentinel.REPORT_FILE).read_text())["main"] == "hung"
        assert not any(arm.torque_on)
    finally:
        main.kill()
        main.wait()


def test_a_slow_main_process_that_is_alive_is_never_interrupted(tmp_path):
    arm, beats = raised(tmp_path)
    main = subprocess.Popen(["sleep", "30"])
    try:
        told = []
        guard = watcher(beats, arm, told, alive=lambda pid: main.poll() is None)
        for _ in range(5):
            stale_beat(beats, arm, main.pid, age_s=sentinel.STALE_S * 0.75)
            assert guard.check() == sentinel.FINE
        assert main.poll() is None and arm.commands == 0 and any(arm.torque_on) and told == []
        assert not (beats.folder / sentinel.REPORT_FILE).exists()
    finally:
        main.kill()
        main.wait()


def test_when_the_fold_cannot_follow_it_holds_and_never_lets_go_mid_air(tmp_path):
    arm, beats = raised(tmp_path, kind=Seized)
    stale_beat(beats, arm, dead_pid(), age_s=5.0)
    told = []
    assert watcher(beats, arm, told).check() == sentinel.HELD
    assert all(arm.torque_on)
    assert np.degrees(np.abs(arm.read_radians() - so101.FOLDED)).max() > 30
    assert told[0].startswith("The Qurie app stopped answering while the arm was powered. I could not fold it back (")
    assert told[0].endswith("so I am holding it. Please come and check the arm.")


def test_it_waits_when_the_app_ended_cleanly_or_closed_while_still_alive(tmp_path):
    arm, beats = raised(tmp_path)
    told = []
    stale_beat(beats, arm, dead_pid(), age_s=5.0)
    beats.end()
    assert watcher(beats, arm, told).check() == sentinel.ENDED
    beats.beat("test", False, None, arm.calibration, None, 0.0, so101.JOINTS)
    sentinel.write_json(beats.path, {**json.loads(beats.path.read_text()), "pid": dead_pid(), "at": time.time() - 5.0})
    assert watcher(beats, arm, told).check() == sentinel.ENDED
    stale_beat(beats, arm, dead_pid(), age_s=5.0)
    beats.end(sentinel.CLOSED)
    assert watcher(beats, arm, told, alive=lambda pid: True).check() == sentinel.FINE
    assert arm.commands == 0 and told == []
    assert watcher(beats, arm, told, alive=lambda pid: False).check() == sentinel.FOLDED


def test_a_notice_file_stands_in_when_notifications_are_not_allowed(tmp_path, monkeypatch):
    def refused(*args, **kwargs):
        raise OSError("osascript is not allowed")

    monkeypatch.setattr(sentinel.subprocess, "run", refused)
    assert sentinel.notify("The arm is held", tmp_path) is False
    assert (tmp_path / sentinel.NOTICE_FILE).read_text() == "The arm is held\n"


def test_the_stop_leaves_ten_degrees_below_each_motors_own_cut_off():
    arm = SimArm(seed=1)
    checked = preflight.run(preflight.Facts(arm, stop_at_c=60.0), (preflight.RUN,), (preflight.CUTOFF,)).checks[0]
    assert checked.passed and checked.reason == "The 60 °C stop leaves 10 °C below the motors' own 70 °C cut-off"
    cuts = {motor: MotorSettings(model=777, max_temperature_c=65 if motor == 3 else 70, unloading_condition=44) for motor in arm.ids}
    arm.read_settings = lambda: cuts
    blocked = preflight.run(preflight.Facts(arm, stop_at_c=60.0), (preflight.RUN,), (preflight.CUTOFF,)).checks[0]
    assert not blocked.passed
    assert blocked.reason == "Motor 3 cuts its own power at 65 °C, only 5 °C above the 60 °C stop. Stop at 55 °C or lower so the motor never cuts out by itself"


class Watcher:
    def __init__(self):
        self.ended = False

    def poll(self):
        return 0 if self.ended else None

    def terminate(self):
        self.ended = True

    def wait(self, timeout=None):
        return 0


def test_the_session_beats_and_saves_the_trail_while_a_real_arm_moves_and_stops_the_sentinel_at_rest(settings, monkeypatch):
    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    session = Session(quiet, Hub())
    try:
        session._connect_arm()
        assert session.beats is None
        started = []
        monkeypatch.setattr(sentinel, "start", lambda path: started.append(path) or Watcher())
        session.arm = SimArm(seed=1, profile=None)
        session.arm_mode = "real"
        session.port = "/dev/cu.fake"
        session.trail = Trail(session.arm.read_radians())
        session.beats = sentinel.Heartbeat(session.settings.path("robot", "sentinel"))
        session.beats.start_trail(session.trail.start)
        session.arm.hold_pose(RAISED)
        with session._guarding():
            beat = json.loads(session.beats.path.read_text())
            assert started == [session.beats.path] and beat["state"] == sentinel.RUNNING and beat["powered"] is True
            assert beat["port"] == "/dev/cu.fake" and beat["trail"] == str(session.beats.trail_path) and beat["pid"] == os.getpid()
            session._mark(list(RAISED))
            assert len(session.beats.trail_path.read_text().splitlines()) == 2
        assert session.sentry is not None
        session.arm.release()
        session._unwatch_if_off()
        assert session.sentry is None and json.loads(session.beats.path.read_text())["state"] == sentinel.ENDED
    finally:
        session.arm_mode = "sim"
        session.close()
