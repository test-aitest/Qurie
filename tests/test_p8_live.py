import json

import numpy as np
import pytest

from qurie import live
from qurie.arm.bus import NoReply
from qurie.arm.sim_arm import SimArm
from qurie.learn import gate
from qurie.learn.ppo import PPOConfig, Trainer
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

SHORT = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=1.0, stop_at_c=60.0)


@pytest.fixture(scope="module")
def policy():
    return Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy


@pytest.fixture(scope="module")
def prediction(policy):
    return gate.predict(policy, SHORT, so101.DEFAULT_SERVOS, room_c=25.0)


def finish(run: live.LiveRun, limit: int = 20_000) -> None:
    for _ in range(limit):
        if run.finished or run.halted:
            return
        run.tick()
    raise AssertionError("The run did not end")


class LaggingArm(SimArm):
    def read_radians(self):
        radians = super().read_radians()
        radians[2] += np.radians(20.0)
        return radians


class SilentArm(SimArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.silent = False

    def read_health(self):
        if self.silent:
            raise NoReply("Motor 1 did not answer")
        return super().read_health()

    def read_radians(self):
        if self.silent:
            raise NoReply("Motor 1 did not answer")
        return super().read_radians()


def test_the_learned_lift_runs_the_whole_time_then_folds_and_turns_off(policy, prediction):
    arm = SimArm(seed=1, room_c=25.0)
    run = live.LiveRun(arm, policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    finish(run)
    assert run.finished and not run.halted
    assert run.log.trip is None
    assert run.log.cycle == SHORT.cycles
    assert run.clock == pytest.approx(SHORT.minutes * 60.0, abs=live.STEP_S)
    assert run.log.folded and not any(arm.torque_on)
    assert np.allclose(arm.read_radians(), so101.FOLDED, atol=0.05)
    assert max(run.log.worst_deg) < live.OFF_SIM_DEG
    assert len(run.log.times_s) == len(run.log.shoulder_c) >= SHORT.minutes * 60 - 1
    assert run.log.notes[0][0] == 0.0 and run.log.notes[0][1].startswith("Started. 6 motors, ")
    assert run.log.peak_c == pytest.approx(max(run.log.shoulder_c))


def test_a_joint_off_the_sim_by_more_than_its_load_explains_stops_and_holds(policy, prediction):
    run = live.LiveRun(LaggingArm(seed=1), policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    finish(run)
    assert run.halted and not run.finished
    assert run.log.trip.reason == "off_sim"
    assert "Joint 3" in run.log.trip.detail


def test_the_stop_temperature_stops_and_holds(policy, prediction):
    cold = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=1.0, stop_at_c=25.5)
    run = live.LiveRun(SimArm(seed=1), policy, cold, so101.DEFAULT_SERVOS, prediction)
    finish(run)
    assert run.halted
    assert run.log.trip.reason == "heat"


def test_a_motor_that_stops_answering_stops_the_run(policy, prediction):
    arm = SilentArm(seed=1)
    run = live.LiveRun(arm, policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    for _ in range(200):
        run.tick()
    arm.silent = True
    finish(run)
    assert run.log.trip.reason == "no_reply"


def test_folding_after_a_stop_ends_with_the_motors_off(policy, prediction):
    arm = SimArm(seed=1)
    run = live.LiveRun(arm, policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    for _ in range(600):
        run.tick()
    run.fold()
    finish(run)
    assert run.finished and run.log.folded
    assert not any(arm.torque_on)
    assert run.log.cycle < SHORT.cycles


def test_the_notes_compare_the_shoulder_with_the_sealed_prediction(policy, prediction):
    longer = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=11.0, stop_at_c=60.0)
    sealed = gate.predict(policy, longer, so101.DEFAULT_SERVOS, room_c=25.0)
    run = live.LiveRun(SimArm(seed=1), policy, longer, so101.DEFAULT_SERVOS, sealed)
    finish(run, limit=60_000)
    times = [at for at, _ in run.log.notes]
    assert times[:3] == [0.0, 300.0, 600.0]
    assert run.log.notes[1][1].startswith("Shoulder ") and "The sim said" in run.log.notes[1][1]
    assert run.log.notes[2][1].startswith("Joints within ")


def test_the_session_runs_live_and_saves_the_run(policy, settings, monkeypatch):
    from dataclasses import replace

    from qurie.robots import store
    from qurie.server.hub import Hub
    from qurie.server.session import Session

    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    small = gate.GatePlan(worlds=8, batch=8, seed=3)
    monkeypatch.setattr(gate, "GatePlan", lambda: small)
    session = Session(quiet, Hub())
    try:
        session._connect_arm()
        session.spec = SHORT
        with pytest.raises(ValueError):
            session.act("run_live", {})
        session._gate(session.job, policy)
        session.gate["result"]["passed"] = True
        session.policy = policy
        session.act("run_live", {})
        session.worker.join(timeout=120)
        state = session.snapshot()
        assert state["stage"] == "done"
        assert state["live"]["folded"] is True
        assert state["live"]["cycle"] == SHORT.cycles
        saved = json.loads(quiet.path("jobs", session.job, live.RUN_FILE).read_text())
        assert saved["prediction_sha256"] == state["gate"]["sha256"]
        assert saved["result"]["folded"] is True
    finally:
        session.close()


def test_a_goal_speed_makes_the_servo_ramp_instead_of_jump():
    arm = SimArm(seed=1)
    arm.hold_pose(np.zeros(6))
    arm.advance(1.0)
    target = np.array([0.0, 0.2, 0.0, 0.0, 0.0, 0.0])
    arm.move(target, seconds=0.1)
    arm.advance(0.05)
    setpoint = arm.data.ctrl[arm.handles.actuators]
    assert setpoint[1] == pytest.approx(0.1, abs=0.01)
    arm.advance(0.1)
    assert arm.data.ctrl[arm.handles.actuators][1] == pytest.approx(0.2, abs=0.002)
    arm.hold_pose(np.zeros(6))
    assert arm.data.ctrl[arm.handles.actuators][1] == pytest.approx(0.0, abs=0.002)


def test_the_arm_warms_like_the_twin(policy, prediction):
    arm = SimArm(seed=1, room_c=25.0, servos=so101.DEFAULT_SERVOS)
    run = live.LiveRun(arm, policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    while run.log.cycle < SHORT.cycles - 1:
        run.tick()
    twin = run.twin.temps()[0]
    measured = arm.winding_c()
    assert max(abs(a - b) for a, b in zip(measured, twin, strict=True)) < 0.5


def test_stop_holds_the_arm_and_nothing_moves_after_it(policy, settings, monkeypatch):
    import time
    from dataclasses import replace

    from qurie.robots import store
    from qurie.server.hub import Hub
    from qurie.server.session import Session

    quiet = replace(settings, agent="none", arm="sim")
    store.add(quiet, "so101")
    small = gate.GatePlan(worlds=8, batch=8, seed=3)
    monkeypatch.setattr(gate, "GatePlan", lambda: small)
    session = Session(quiet, Hub())
    try:
        session._connect_arm()
        session.spec = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=10.0, stop_at_c=60.0)
        session._gate(session.job, policy)
        session.gate["result"]["passed"] = True
        session.act("run_live", {})
        deadline = time.monotonic() + 30
        while session.live.log.cycle < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        session.act("stop", {})
        held = session.arm.goal.copy()
        clock = session.live.clock
        session.worker.join(timeout=5)
        assert session.snapshot()["stage"] == "stopped"
        assert np.array_equal(session.arm.goal, held)
        assert session.live.clock == clock
    finally:
        session.close()
