import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from qurie.arm import home_pose, quirks, sentinel
from qurie.arm.guard import FOLD, Follow
from qurie.arm.home import STEP_S, FoldBack, Trail
from qurie.arm.limits import model_limits
from qurie.arm.sim_arm import SimArm
from qurie.heat import plan
from qurie.sim import so101, task

LOG = [json.loads(line) for line in (Path(__file__).parent / "data" / "real_whole3_fold.jsonl").read_text().splitlines()]
WEIGHT = plan.Carrying(0.2)
SHOULDER = 1


def phase(name: str) -> list[dict]:
    return [row for row in LOG if row["phase"] == name]


def trails() -> tuple[Trail, Trail, np.ndarray, np.ndarray]:
    rise, heat = phase("rise"), phase("heat")
    old, new = Trail(np.array(rise[0]["q"])), Trail(np.array(rise[0]["q"]))
    for row in rise:
        old.mark(row["q"])
        new.mark(row["q"])
    anchor = np.array(heat[0]["goal"])
    new.hold_at(anchor)
    for row in heat:
        old.mark(row["q"])
        new.mark(row["q"])
    return old, new, anchor, np.array(heat[-1]["q"])


@pytest.fixture(scope="module")
def planner():
    model = plan.carry_model(0.0)
    return home_pose.anchored(model, model_limits(model, so101.JOINTS), WEIGHT)


@pytest.fixture(scope="module")
def allowance():
    profile = quirks.SO101_REAL
    return home_pose.lift_allowance(plan.carry_model(0.2), so101.JOINTS, profile.sag_rad_per_nm, quirks.timing(None, profile))


def test_tonights_trail_kept_every_cycle_and_its_way_back_went_out_to_the_heaviest_pose():
    old, _, _, here = trails()
    route = old.way_back(here)
    assert len(old.points) > 200 and len(route) >= 450
    assert np.degrees(np.array(route)[:, SHOULDER]).max() > 45.0


def test_the_way_back_goes_to_the_anchor_first_then_down_the_rise_path(planner):
    _, new, anchor, here = trails()
    route, reason = new.route_back(here, planner)
    assert reason == "" and len(new.points) < 80 and len(route) < 100
    assert np.max(np.abs(route[0] - anchor)) < np.max(np.abs(here - anchor))
    to_anchor = next(index for index, pose in enumerate(route) if np.max(np.abs(pose - anchor)) < np.radians(0.5))
    leg = np.array(route[: to_anchor + 1])
    assert np.all(np.max(np.abs(leg - anchor), axis=1) <= np.max(np.abs(here - anchor)) + 1e-9)
    assert np.degrees(np.array(route)[:, SHOULDER]).max() <= max(np.degrees(here[SHOULDER]), np.degrees(anchor[SHOULDER])) + 1e-6
    floor = WEIGHT.floor(here)
    assert not any(WEIGHT.breaks(pose, floor) for pose in leg)
    assert np.allclose(route[-1], new.start)


def test_the_lift_allowance_covers_tonights_stall_but_not_more(allowance):
    fold = [row for row in phase("fold") if row["t"] >= 78.0]
    plain, allowed = Follow(FOLD), Follow(FOLD)
    lapses_plain, lapses_allowed = [], []
    for row in fold:
        goal, here = np.array(row["goal"]), np.array(row["q"])
        for follow, found in ((plain, lapses_plain), (allowed, lapses_allowed)):
            follow.sent(row["t"], goal)
        lapses_plain.append(plain.check(row["t"], here))
        lapses_allowed.append(allowed.check(row["t"], here, extra_deg=allowance(here)))
    assert any(lapse is not None and lapse.joint == SHOULDER for lapse in lapses_plain)
    assert all(lapse is None for lapse in lapses_allowed)
    stuck = np.array(fold[-1]["q"])
    extra = allowance(stuck)
    assert 8.2 - FOLD.off_deg < extra[SHOULDER] < 15.0
    assert extra[0] < 1.0 and extra[4] < 1.0


class Seized(SimArm):
    def move(self, radians, seconds):
        goal = np.array(radians, float)
        goal[SHOULDER] = self.read_radians()[SHOULDER]
        super().move(goal, seconds)


def test_a_true_jam_still_holds_the_arm(allowance):
    arm = Seized(seed=1, profile=None, start_pose=np.array(task.UPRIGHT))
    arm.hold_pose(np.array(task.UPRIGHT))
    arm.advance(1.0)
    trail = Trail(np.array(so101.FOLDED))
    fold = FoldBack(arm, trail.way_back(arm.read_radians()), trail.start, allowance=allowance)
    for _ in range(400):
        if fold.state != "run":
            break
        fold.tick(STEP_S)
    assert fold.state == "stuck" and "did not follow" in fold.detail
    assert all(arm.torque_on)


def dead_pid() -> int:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    return gone.pid


class Counted(SimArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sent: list[np.ndarray] = []

    def move(self, radians, seconds):
        self.sent.append(np.array(radians, float))
        super().move(radians, seconds)


def test_the_sentinel_takes_the_same_way_back_through_the_anchor(tmp_path):
    arm = Counted(seed=1, profile=None)
    arm.attach_load(0.2)
    beats = sentinel.Heartbeat(tmp_path / "sentinel")
    trail = Trail(arm.read_radians())
    beats.start_trail(trail.start)
    here = arm.read_radians()
    upright = np.array(task.UPRIGHT)
    for step in np.linspace(0.0, 1.0, 40):
        arm.hold_pose(here + (upright - here) * step)
        arm.advance(0.1)
        before = len(trail.points)
        trail.mark(arm.read_radians())
        if len(trail.points) != before:
            beats.marked(trail.points[-1])
    beats.anchored(upright)
    reach = upright + np.array([0.3, 0.6, 0.3, -0.3, 0.6, 0.0])
    for share in (*np.linspace(0.0, 1.0, 30), *np.linspace(1.0, 0.4, 20)):
        arm.hold_pose(upright + (reach - upright) * share)
        arm.advance(0.1)
    arm.advance(1.0)
    start = arm.read_radians()
    beats.beat("test", True, None, arm.calibration, None, 0.0, so101.JOINTS, 0.2)
    sentinel.write_json(beats.path, {**json.loads(beats.path.read_text()), "pid": dead_pid(), "at": time.time() - 5.0})
    told = []
    guard = sentinel.Sentinel(beats.path, open_arm=lambda beat: arm, wait=lambda seconds: None, tell=lambda text, folder: told.append(text) or True)
    assert guard.check() == sentinel.FOLDED
    assert not any(arm.torque_on)
    sent = np.array(arm.sent)
    reached = int(np.argmax(np.max(np.abs(sent - upright), axis=1) < np.radians(1.0)))
    assert np.all(np.max(np.abs(sent[: reached + 1] - upright), axis=1) <= np.max(np.abs(start - upright)) + np.radians(0.5))
    assert np.abs(arm.read_radians() - so101.FOLDED).max() <= np.radians(3.0)


def test_the_session_stops_its_trail_at_the_cycle_anchor_and_folds_back_through_it(settings):
    from dataclasses import replace

    from conftest import TASK

    from qurie.server.hub import Hub
    from qurie.server.session import Session

    session = Session(replace(settings, agent="none"), Hub())
    try:
        session.act("send", {"text": TASK})
        session.act("pick", {"robot": "so101"})
        session.act("not_now", {})
        session.worker.join(timeout=120)
        session.act("start_test", {})
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and not (session.heat is not None and session.heat.step == "warm" and session.trail.anchor_at is not None and session.heat.clock > 20):
            time.sleep(0.05)
        assert session.trail.anchor_at is not None
        kept = len(session.trail.points)
        time.sleep(1.0)
        assert len(session.trail.points) == kept
        session.act("stop", {})
        session.worker.join(timeout=30)
        session.act("fold_back", {})
        route = list(session.fold.route)
        anchor = session.trail.anchor
        here = session.arm.read_radians()
        to_anchor = next(index for index, pose in enumerate(route) if np.max(np.abs(pose - anchor)) < np.radians(0.5))
        assert np.all(np.max(np.abs(np.array(route[: to_anchor + 1]) - anchor), axis=1) <= np.max(np.abs(here - anchor)) + np.radians(1.0))
        session.worker.join(timeout=120)
        assert session.snapshot()["fold"]["state"] == "done"
    finally:
        session.close()
