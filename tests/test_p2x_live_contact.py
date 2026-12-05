import numpy as np
import pytest

from qurie import live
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


class BumpedArm(SimArm):
    def blocked(self) -> bool:
        return 3.0 <= self.sim_time < 6.0

    def move(self, radians, seconds):
        goal = np.array(radians, float)
        if self.blocked():
            goal[2] = self.read_radians()[2]
        super().move(goal, seconds)

    def read_load(self):
        load = super().read_load()
        if self.blocked():
            load[2] = 70.0
        return load


def run_until_done(run: live.LiveRun) -> None:
    for _ in range(20_000):
        if run.finished or run.halted:
            return
        run.tick()


def test_the_approach_glides_slowly_from_where_the_arm_rests(policy, prediction):
    arm = SimArm(seed=1)
    run = live.LiveRun(arm, policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    run.tick()
    steps = np.abs(np.diff(np.array([run.goal, *run.route[:50]]), axis=0))
    assert np.max(steps) <= live.GLIDE_RAD_S * live.STEP_S + 1e-9
    assert np.allclose(run.trail.start, so101.FOLDED, atol=0.01)


def test_the_twin_starts_from_the_measured_motor_temperatures(policy, prediction):
    arm = SimArm(seed=1, room_c=31.0)
    run = live.LiveRun(arm, policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    run.tick()
    assert prediction.room_c == 25.0
    assert run.twin.temps()[0] == pytest.approx([31.0] * 6, abs=0.6)


def test_a_bump_during_the_approach_holds_then_folds_back_to_rest(policy, prediction):
    arm = BumpedArm(seed=1)
    run = live.LiveRun(arm, policy, SHORT, so101.DEFAULT_SERVOS, prediction)
    run_until_done(run)
    assert run.log.trip.reason == "contact"
    assert run.log.notes[1][1].startswith("Stopped by itself. Joint 3 ")
    assert run.finished and run.log.folded
    assert run.log.cycle == 0
    assert not any(arm.torque_on)
    assert np.max(np.abs(arm.read_radians() - so101.FOLDED)) <= np.radians(3.0)
