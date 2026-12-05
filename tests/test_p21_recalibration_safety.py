import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import TASK
from p19_fakes import REAL_RANGES, FakeServos, fake_arm, real_calibration

from soak.arm.arm import Arm
from soak.arm.bus import StsBus
from soak.arm.calibration import RAD_PER_TICK, Calibration
from soak.arm.home import Trail
from soak.arm.limits import model_limits
from soak.arm.probe import CARRY_END, probe
from soak.arm.sim_arm import SimArm
from soak.heat import plan
from soak.robots import store
from soak.server import session as session_module
from soak.server.hub import Hub
from soak.server.session import Session
from soak.settings import default_home, env
from soak.sim import so101

TONIGHTS_REST_DEG = [4.3, -96.3, 93.5, 40.3, 3.0, 7.9]
ELBOW = so101.JOINTS.index("elbow_flex")
OBSTACLE_TICKS = 70
ALL_FORWARD = [1] * 6


@pytest.fixture(scope="module")
def model():
    return so101.build(scene=True)


def resting_servos() -> FakeServos:
    start = real_calibration().to_ticks(np.radians(TONIGHTS_REST_DEG))
    stops = [(-np.inf, np.inf)] * 6
    stops[ELBOW] = (start[ELBOW] - OBSTACLE_TICKS, np.inf)
    return FakeServos(REAL_RANGES, start, stops=stops)


def elbow_probe(model, carry):
    servos = resting_servos()
    arm = fake_arm(servos, real_calibration())
    result = probe(arm, model, so101.JOINTS, source="test", only=["elbow_flex"], wait=servos.advance, convention=ALL_FORWARD, carry=carry)
    return arm, result


def registered_middle(index: int) -> float:
    low, high = REAL_RANGES[index]
    return (low + high) / 2.0


def test_with_the_weight_on_a_stall_near_rest_is_a_touch_not_the_end_of_the_elbow(model):
    arm, result = elbow_probe(model, plan.Carrying(0.2))
    elbow = result.joint("elbow_flex")
    assert CARRY_END in elbow.ends
    assert "stall" not in elbow.ends
    assert elbow.low_ticks < resting_servos().actual[ELBOW] - 10 * OBSTACLE_TICKS
    zero = result.calibration(arm.calibration).zero_ticks[ELBOW]
    assert abs(zero - registered_middle(ELBOW)) * RAD_PER_TICK < np.radians(2.0)


def test_one_stop_far_from_the_registered_range_does_not_move_the_zero(model):
    arm, result = elbow_probe(model, None)
    elbow = result.joint("elbow_flex")
    assert elbow.ends[0] == "stall"
    assert elbow.reference == "registers"
    assert any("not taken as the end of the joint" in line for line in elbow.evidence)
    zero = result.calibration(arm.calibration).zero_ticks[ELBOW]
    assert abs(zero - registered_middle(ELBOW)) * RAD_PER_TICK < np.radians(2.0)


def gated_arm(model, servos: FakeServos) -> Arm:
    limits = model_limits(model, so101.JOINTS)
    return Arm(StsBus(servos), real_calibration(), ids=servos.ids, gate=limits.gate)


def test_a_new_calibration_keeps_the_last_goal_on_the_same_motor_ticks(model):
    servos = resting_servos()
    arm = gated_arm(model, servos)
    arm.hold_pose(arm.read_radians())
    before = arm.calibration.to_ticks(arm._last_goal)
    arm.calibration = arm.calibration.shifted(np.radians([0, 0, 10.0, 0, 0, 0]))
    assert np.allclose(arm.calibration.to_ticks(arm._last_goal), before)
    arm.hold_pose(arm.read_radians())


def test_holding_where_a_sagging_arm_is_never_refused(model):
    servos = resting_servos()
    arm = gated_arm(model, servos)
    arm.hold_pose(arm.read_radians())
    servos.actual[ELBOW] -= np.radians(6.0) / RAD_PER_TICK
    arm.hold()
    assert np.allclose(arm._last_goal, arm.read_radians())


def test_listeners_hear_each_new_calibration():
    servos = resting_servos()
    arm = fake_arm(servos, real_calibration())
    heard = []
    arm.recalibrated.append(lambda before, found: heard.append((before, found)))
    found = arm.calibration.shifted(np.radians([0, 0, 5.0, 0, 0, 0]))
    arm.calibration = found
    assert len(heard) == 1 and heard[0][1] is found


def test_a_rebased_trail_points_at_the_same_motor_ticks():
    before = real_calibration()
    found = Calibration(zero_ticks=tuple(z + 2097.7 * (i == ELBOW) for i, z in enumerate(before.zero_ticks)), sign=before.sign)
    trail = Trail(np.radians(TONIGHTS_REST_DEG))
    trail.mark(np.radians([4.3, -96.3, 88.0, 40.3, 3.0, 7.9]))
    ticks = [before.to_ticks(p) for p in trail.points]
    trail.rebase(lambda pose: found.to_radians(before.to_ticks(pose)))
    assert all(np.allclose(found.to_ticks(p), t) for p, t in zip(trail.points, ticks, strict=True))


class ArmThatBreaks(SimArm):
    broken = False

    def move(self, radians, seconds):
        if self.broken:
            raise RuntimeError("The bus dropped a reply")
        super().move(radians, seconds)


def wait_for(check, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.005)
    raise AssertionError("It did not happen in time")


@pytest.fixture
def session(settings, monkeypatch):
    monkeypatch.setattr(session_module, "SimArm", ArmThatBreaks)
    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    made = Session(quiet, Hub())
    yield made
    made.close()


def test_a_failure_while_the_motors_are_on_holds_the_arm_and_offers_the_way_back(session):
    session.act("send", {"text": TASK})
    session.worker.join(timeout=60)
    session.act("start_test", {})
    wait_for(lambda: session.heat is not None and session.heat.started and not session.heat.route and session.heat.clock >= 20)
    session.arm.broken = True
    session.worker.join(timeout=30)

    state = session.snapshot()
    assert "The bus dropped a reply" in state["error"]
    assert state["stage"] == "tstopped"
    assert all(session.arm.torque_on)

    session.arm.broken = False
    session.act("fold_back", {})
    session.worker.join(timeout=120)
    assert session.snapshot()["fold"]["state"] == "done"
    assert not any(session.arm.torque_on)


def test_the_overload_line_does_not_call_a_shorter_push_longer():
    from soak.arm.preflight import _overload_says

    class Found:
        joint, limit_pct, seconds, protection_s, peak_pct = 1, 80.0, 1.5, 2.0, 95.0

    said = _overload_says(Found, None, False)
    assert "longer than" not in said
    assert "within 0.5 s of its 2 s protection time" in said


def test_a_command_far_from_both_the_last_goal_and_the_arm_is_still_refused(model):
    from soak.arm.limits import Refused

    servos = resting_servos()
    arm = gated_arm(model, servos)
    arm.hold_pose(arm.read_radians())
    servos.actual[ELBOW] -= np.radians(6.0) / RAD_PER_TICK
    far = arm.read_radians()
    far[ELBOW] -= np.radians(12.0)
    with pytest.raises(Refused, match="elbow flex was asked to move"):
        arm.hold_pose(far)


def test_the_weight_adds_its_own_sag_to_how_far_a_joint_may_trail():
    from soak.arm.home_pose import load_allowance

    stuck = np.radians([4.7, -79.1, 80.2, 32.5, 3.2, 9.6])
    assert load_allowance(object(), 0.0, so101.JOINTS) is None
    extra = load_allowance(object(), 0.2, so101.JOINTS)(stuck)
    assert extra[ELBOW] > 4.0
    assert extra[so101.JOINTS.index("shoulder_pan")] == pytest.approx(0.0, abs=0.05)


def test_with_the_weight_on_the_probe_leaves_the_gripper_closed(model):
    servos = resting_servos()
    arm = fake_arm(servos, real_calibration())
    gripper = so101.JOINTS.index("gripper")
    before = servos.actual[gripper]
    result = probe(arm, model, so101.JOINTS, source="test", only=["gripper"], wait=servos.advance, convention=ALL_FORWARD, carry=plan.Carrying(0.2))
    assert result.joint("gripper").status == "unprobed"
    assert abs(servos.actual[gripper] - before) < 2


def test_with_the_weight_on_the_arm_may_go_back_down_to_where_it_rested_but_no_lower(model):
    from soak.arm.home_pose import plan_to

    limits = model_limits(model, so101.JOINTS)
    upright = np.array(so101.UPRIGHT if hasattr(so101, "UPRIGHT") else np.radians([0, -14.3, -69.3, 0, 0, 16.4]), float)
    rest = np.radians(TONIGHTS_REST_DEG)
    weight = plan.Carrying(0.2)
    back = plan_to(upright, "rest", model, limits, {"rest": tuple(rest)}, carry=weight)
    assert back.goal is not None, back.reason
    lower = rest.copy()
    lower[so101.JOINTS.index("shoulder_lift")] += np.radians(15.0)
    elsewhere = plan_to(upright, lower, model, limits, {"rest": tuple(rest)}, carry=weight)
    assert elsewhere.goal is None
    assert "weight" in elsewhere.reason


def test_while_carrying_the_weight_a_trailing_elbow_is_not_called_a_contact():
    from soak.arm.guard import RUN, Follow
    from soak.arm.home_pose import allowance_for

    rising = np.radians([4.5, -60.0, 40.0, 30.0, 3.0, 9.0])
    sent = rising.copy()
    trailing = rising.copy()
    trailing[ELBOW] += np.radians(10.0)
    allow = allowance_for(object(), 0.2, so101.JOINTS)
    bare, carried = Follow(RUN), Follow(RUN)
    for follow in (bare, carried):
        follow.sent(0.0, sent)
    tripped = [bare.check(t, trailing) for t in np.arange(0.0, 1.0, 0.05)]
    held = [carried.check(t, trailing, extra_deg=allow(trailing)) for t in np.arange(0.0, 1.0, 0.05)]
    assert any(lapse is not None for lapse in tripped)
    assert all(lapse is None for lapse in held)
    pushed = rising.copy()
    pushed[ELBOW] += np.radians(25.0)
    blocked = Follow(RUN)
    blocked.sent(0.0, sent)
    assert any(blocked.check(t, pushed, extra_deg=allow(pushed)) is not None for t in np.arange(0.0, 1.0, 0.05))


def test_a_joint_held_by_a_touch_does_not_stop_the_delay_being_measured_on_a_joint_that_answers(model, tmp_path):
    from soak.arm import body as bodies
    from soak.arm.limits import SoftLimits, joint_specs
    from soak.arm.pose_check import check_pose

    reaching = [0.0, -40.0, 40.0, 10.0, 0.0, 20.0]
    calibration = real_calibration()
    start = calibration.to_ticks(np.radians(reaching))
    stops = [(-np.inf, np.inf)] * 6
    stops[ELBOW] = (start[ELBOW] - 3, start[ELBOW] + 3)
    servos = FakeServos(REAL_RANGES, start, stops=stops)
    arm = fake_arm(servos, calibration)
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), REAL_RANGES, calibration)
    record = tmp_path / "body.json"
    report = check_pose(arm, model, limits, record=record, may_move=True, wait=servos.advance)
    assert report.joint("elbow_flex").state == "suspect"
    assert "lag_s" in (bodies.section(record, "servo") or {}).get("measured", [])


def test_a_weight_fixed_to_the_gripper_before_the_start_is_not_asked_for_again():
    from soak.heat.plan import HeatPlan
    from soak.heat.run import HeatTest

    arm = fake_arm(resting_servos(), real_calibration())
    shaped = HeatPlan(
        cube_kg=0.2,
        pose=(0.0,) * 6,
        stop_at_c=49.0,
        cuts_at_c=70.0,
        shoulder_share=0.5,
        cool_s=600,
        max_warm_s=600,
        rest=(0.0,) * 6,
        folded=so101.FOLDED,
        cycle=((0.0,) * 6, (0.1,) * 6),
        cycle_at_s=(0.0, 1.0),
        cycle_s=1.0,
    )
    assert HeatTest(arm, shaped).carried is not None
    assert HeatTest(arm, shaped, carry=plan.Carrying(0.2)).carried is None


def test_on_the_arm_a_200_g_elbow_trailing_5_degrees_runs_on_and_one_far_off_stops():
    from soak.arm.guard import RUN, Follow
    from soak.arm.home_pose import load_allowance

    carrying = np.radians([0.0, -40.0, 30.0, 40.0, 0.0, 16.0])
    extra = load_allowance(object(), 0.2, so101.JOINTS)
    for off_deg, stops in ((5.1, False), (20.0, True)):
        follow = Follow(RUN)
        follow.sent(0.0, carrying)
        seen = carrying.copy()
        seen[ELBOW] += np.radians(off_deg)
        lapses = [follow.check(t, seen, None, extra(seen)) for t in np.arange(0.0, 1.0, 0.05)]
        assert any(lapse is not None for lapse in lapses) == stops


class SettlingArm:
    def __init__(self, lost_writes: int, drop_ticks: float):
        self.lost = lost_writes
        self.on = True
        self.powered = True
        self.ticks = np.array([2048.0] * 6)
        self.drop = drop_ticks
        self.releases = 0

    def release(self):
        self.releases += 1
        self.powered = False
        if self.lost > 0:
            self.lost -= 1
            return
        self.on = False

    def read_torque(self):
        return [self.on] * 6

    def advance(self, seconds):
        if not self.on and self.drop > 0:
            step = min(self.drop, 10.0)
            self.ticks[ELBOW] += step
            self.drop -= step

    def read_ticks(self):
        return self.ticks.copy()


def test_turning_the_motors_off_is_read_back_and_sent_again_if_it_did_not_take(tmp_path):
    from soak.arm.home import release_at_rest

    arm = SettlingArm(lost_writes=1, drop_ticks=0.0)
    release_at_rest(arm, tmp_path / "body.json", so101.JOINTS)
    assert arm.releases == 2 and not arm.on and not arm.powered


def test_motors_that_never_turn_off_are_reported_and_kept_on(tmp_path):
    from soak.arm.bus import BusError
    from soak.arm.home import release_at_rest

    arm = SettlingArm(lost_writes=9, drop_ticks=0.0)
    with pytest.raises(BusError, match="did not turn off"):
        release_at_rest(arm, tmp_path / "body.json", so101.JOINTS)
    assert arm.powered


def test_a_new_task_leaves_a_resting_arm_with_its_motors_off(session):
    session._connect_arm()
    assert not any(session.arm.torque_on)
    session.act("new", {})
    assert not any(session.arm.torque_on)


def plan_on_disk(home, job: str, passed: bool = True) -> None:
    import hashlib
    import json

    import torch

    from soak.learn import gate
    from soak.learn.ppo import Policy, PPOConfig
    from soak.sim.worlds import ACTION_SIZE, OBS_SIZE

    folder = home / "jobs" / job
    folder.mkdir(parents=True)
    policies = home / "policies"
    policies.mkdir(parents=True, exist_ok=True)
    path = policies / f"policy-{job}.pt"
    torch.save({"state_dict": Policy(OBS_SIZE, ACTION_SIZE, PPOConfig()).weights()}, path)
    spec = {"cube_kg": 0.2, "lift_m": 0.1, "cycle_s": 12.0, "minutes": 60.0, "stop_at_c": 54.0, "carry": True}
    (folder / "spec.json").write_text(json.dumps({"request": "Move the 200 g weight up and down 5 times a minute for an hour without overheating.", "spec": spec, "cuts_at_c": 70.0}))
    (folder / gate.GATE_FILE).write_text(json.dumps({"held": 1000 if passed else 0, "of": 1000, "stopped": 0, "missed": 0, "peak_c": 47.1, "hottest_room_c": 32.0, "hottest_peak_c": 44.8, "passed": passed, "seconds": 297.0}))
    (folder / gate.POLICY_FILE).write_text(json.dumps({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    gate.seal(folder / gate.PREDICTION_FILE, gate.Prediction(room_c=21.7, times_s=[0.0, 60.0], shoulder_c=[21.7, 22.0], peak_c=22.0, band_c=2.0))


def test_a_plan_that_passed_the_check_opens_again_ready_to_run_after_a_restart(session):
    plan_on_disk(session.settings.home, "abc12345")
    plan_on_disk(session.settings.home, "failed01", passed=False)
    session.act("reopen", {})
    state = session.snapshot()
    assert state["stage"] == "ready"
    assert session.arm is not None and session.harness is not None
    assert session.job == "abc12345"
    assert state["gate"]["result"]["passed"]
    assert session.policy is not None and session.spec.cycle_s == 12.0
    with pytest.raises(ValueError, match="no plan that passed"):
        session.act("reopen", {"job": "failed01"})


def test_a_plan_whose_learned_file_changed_does_not_open(session):
    plan_on_disk(session.settings.home, "abc12345")
    (session.settings.home / "policies" / "policy-abc12345.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        session.act("reopen", {"job": "abc12345"})


def test_with_the_weight_fixed_to_the_gripper_a_fix_may_only_change_how_often_and_how_long():
    from soak.brain import advise
    from soak.brain.recall import Evidence

    was = {"weight_g": 200, "per_minute": 15.0, "minutes": 60.0}
    evidence = [Evidence("E1", "Every world stopped by heat near 7 minutes.", "jobs/2026-12-05-e1ca68b0")]

    def reply(weight, rate):
        return {"cause": [{"text": "Heat stopped every world.", "cites": ["E1"]}], "change": {"weight_g": weight, "lifts_per_minute": rate, "minutes": 60}, "why": []}

    with pytest.raises(advise.NoAdvice, match="the weight, which is fixed on the arm"):
        advise.check(reply(150, 8), evidence, was, by="Gemini", model="m", fixed=("weight_g",))
    kept = advise.check(reply(200, 8), evidence, was, by="Gemini", model="m", fixed=("weight_g",))
    assert kept.change["weight_g"] == 200 and kept.change["per_minute"] == 8
    assert "Keep the weight exactly as requested" in advise._contents(evidence, was, ("weight_g",))


def away_session(settings, with_record: bool):
    from soak.arm import body as bodies
    from soak.arm.calibration import Calibration

    away = replace(settings, agent="none", arm="away")
    store.add(away, "so101")
    if with_record:
        robot = away.path("robot")
        robot.mkdir(parents=True, exist_ok=True)
        real_calibration().save(robot / store.CALIBRATION_FILE)
        bodies.write(bodies.path_for(away), "fingerprint", bodies.fingerprint("feetech_sts", {m: 777 for m in range(1, 7)}, REAL_RANGES, tuple(range(1, 7))), "real", "/dev/fake")
        bodies.write(bodies.path_for(away), "load", {"kg": 0.2, "size_m": None}, "you", "/dev/fake")
        assert Calibration.load(robot / store.CALIBRATION_FILE)
    return Session(away, Hub())


def test_with_the_arm_away_the_app_plans_from_its_record_and_refuses_to_move_it(settings):
    made = away_session(settings, with_record=True)
    try:
        made.act("send", {"text": TASK})
        made.worker.join(timeout=60)
        state = made.snapshot()
        assert state["error"] == ""
        assert made.arm_mode == "real" and made.away
        assert state["heat_plan"] is not None
        with pytest.raises(ValueError, match="The arm is away"):
            made.act("start_test", {})
        with pytest.raises(ValueError):
            made.act("run_live", {})
    finally:
        made.close()


def test_an_arm_never_connected_cannot_be_planned_away(settings):
    made = away_session(settings, with_record=False)
    try:
        made.act("send", {"text": TASK})
        made.worker.join(timeout=60)
        assert "Connect the arm once" in made.snapshot()["error"]
    finally:
        made.close()


def test_a_plan_learned_in_the_cloud_comes_home_ready_to_open(tmp_path, settings):
    from soak.learn import away

    cloud_home = tmp_path / "cloud"
    plan_on_disk(cloud_home, "c10udjob")
    (cloud_home / "brain").mkdir()
    (cloud_home / "brain" / "note.md").write_text("learned in the cloud")
    data = away.result_pack(cloud_home, "c10udjob")
    home = settings.home
    assert away.take(data, home) == ["c10udjob"]
    kept = json.loads((home / "jobs" / "c10udjob" / "policy.json").read_text())
    assert kept["path"] == str(home / "policies" / "policy-c10udjob.pt")
    made = Session(replace(settings, agent="none", arm="sim"), Hub())
    try:
        made.act("reopen", {"job": "c10udjob"})
        assert made.snapshot()["stage"] == "ready"
    finally:
        made.close()


def test_what_goes_to_the_cloud_is_the_arm_record_memory_and_plans_only(tmp_path):
    import io
    import tarfile

    from soak.learn import away

    home = tmp_path / "home"
    for name in ("robot", "brain", "policies", "jobs"):
        (home / name).mkdir(parents=True)
        (home / name / "x.txt").write_text(name)
    (home / "server.json").write_text("{}")
    with tarfile.open(fileobj=io.BytesIO(away.pack(home)), mode="r:gz") as tar:
        tops = {Path(m.name).parts[0] for m in tar.getmembers()}
    assert tops == {"robot", "brain", "policies"}


def test_a_reopened_plan_runs_on_the_arm(session):
    plan_on_disk(session.settings.home, "abc12345")
    session.act("reopen", {"job": "abc12345"})
    session.act("run_live", {})
    wait_for(lambda: session.live is not None and session.live.clock > 5.0)
    assert session.snapshot()["stage"] == "live"
    session.act("stop", {})
    session.worker.join(timeout=30)


def test_a_cloud_run_keeps_going_when_a_round_pauses_and_ends_when_ready_stopped_or_out_of_money():
    from soak.learn import away
    from soak.server.session import STOPPED_BY_YOU

    base = {"error": "", "stage": "learn", "limit": None, "learn": {"paused": ""}}
    assert not away.finished({**base, "learn": {"paused": "No gain in the last three tests"}})
    assert away.finished({**base, "stage": "ready"})
    assert away.finished({**base, "learn": {"paused": STOPPED_BY_YOU}})
    assert away.finished({**base, "limit": {"kind": "budget", "text": "out of money"}})
    assert away.finished({**base, "error": "RuntimeError: boom"})


class Garbled:
    def __init__(self, replies: list[list[bytes]]):
        self.replies = replies

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        return self.replies.pop(0)

    def close(self) -> None:
        pass


def _status(motor: int, params: bytes) -> bytes:
    from soak.arm import sts

    body = bytes([motor, len(params) + 2, 0]) + params
    return bytes([0xFF, 0xFF]) + body + bytes([sts.checksum(body)])


def test_a_garbled_reply_from_a_motor_is_a_missed_reply_the_run_can_count_not_a_crash():
    from soak.arm.bus import BadReply, BusError

    good = _status(3, bytes([0x00, 0x08]))
    garbled = good[:-1] + bytes([good[-1] ^ 0xFF])
    with pytest.raises(BusError) as raised:
        StsBus(Garbled([[garbled]])).read(3, 56, 2)
    assert isinstance(raised.value, BadReply) and "checksum" in str(raised.value)
    with pytest.raises(BadReply):
        StsBus(Garbled([[_status(1, bytes([1, 2])), garbled]])).sync_read([1, 3], 56, 2)
    assert StsBus(Garbled([[good]])).read(3, 56, 2) == bytes([0x00, 0x08])


class Watched:
    def __init__(self):
        self.ended = False

    def poll(self):
        return 0 if self.ended else None

    def terminate(self):
        self.ended = True

    def wait(self, timeout=None):
        return 0


def test_an_arm_powered_just_before_a_fault_is_handed_to_the_sentinel_as_powered(settings, monkeypatch):
    from soak.arm import sentinel

    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    session = Session(quiet, Hub())
    session._connect_arm()
    monkeypatch.setattr(sentinel, "start", lambda path: Watched())
    session.arm = SimArm(seed=1, profile=None)
    session.arm_mode = "real"
    session.port = "/dev/cu.fake"
    session.trail = Trail(session.arm.read_radians())
    session.beats = sentinel.Heartbeat(session.settings.path("robot", "sentinel"))
    session.beats.start_trail(session.trail.start)
    with pytest.raises(RuntimeError), session._guarding():
        session.arm.hold_pose(session.arm.read_radians())
        raise RuntimeError("Bad checksum from motor 3")
    assert session.sentry is not None and json.loads(session.beats.path.read_text())["powered"] is False
    session._hold_after_fault(session.job)
    assert json.loads(session.beats.path.read_text())["powered"] is True
    session.arm.powered = True
    session.beats.beat("live", False, session.port, session.arm.calibration, None, 0.0, so101.JOINTS)
    session.close()
    beat = json.loads(session.beats.path.read_text())
    assert beat["state"] == sentinel.CLOSED and beat["powered"] is True


def test_a_qurie_setting_wins_and_the_old_soak_one_is_still_read(monkeypatch):
    monkeypatch.setenv("SOAK_ARM", "sim")
    monkeypatch.setenv("QURIE_ARM", "real")
    assert env("ARM") == "real"
    monkeypatch.delenv("QURIE_ARM")
    assert env("ARM") == "sim"
    monkeypatch.delenv("SOAK_ARM")
    assert env("ARM", "auto") == "auto"


def test_the_home_is_qurie_and_an_old_soak_folder_is_still_used(tmp_path, monkeypatch):
    monkeypatch.delenv("QURIE_HOME", raising=False)
    monkeypatch.delenv("SOAK_HOME", raising=False)
    assert default_home(tmp_path) == tmp_path / ".qurie"
    (tmp_path / ".soak").mkdir()
    assert default_home(tmp_path) == tmp_path / ".soak"
    (tmp_path / ".qurie").mkdir()
    assert default_home(tmp_path) == tmp_path / ".qurie"
    monkeypatch.setenv("SOAK_HOME", str(tmp_path / "kept"))
    assert default_home(tmp_path) == tmp_path / "kept"
