import numpy as np
import pytest

from qurie.arm.sim_arm import SimArm
from qurie.heat import fit, plan, run


@pytest.fixture(scope="module")
def heat():
    return plan.make(cube_kg=0.203, cuts_at_c=70, max_warm_s=40 * 60)


@pytest.mark.parametrize("seed,room_c", [(2, 24.0), (5, 30.0), (7, 34.0)])
def test_moves_into_and_out_of_the_pose_do_not_bias_the_fit(heat, seed, room_c):
    arm = SimArm(seed=seed, room_c=room_c)
    log = run.HeatTest(arm, heat).run_all()
    assert "move" in log.phase
    cert = fit.certify(log, room_c=room_c)
    shoulder = cert.motors[1]
    assert cert.passed
    assert shoulder.rth == pytest.approx(arm.servos[1].rth_k_per_w, rel=0.03)
    assert shoulder.cth == pytest.approx(arm.servos[1].cth_j_per_k, rel=0.03)


def test_the_approach_never_touches_the_desk(heat):
    arm = SimArm(seed=1)
    path = plan.approach(arm.read_radians(), np.array(heat.rest), np.array(heat.pose))
    assert plan.clear_path(arm.model, arm.data, path)
    assert np.max(np.abs(np.diff(np.array(path), axis=0))) <= plan.STEP_RAD + 1e-9


def test_only_the_shoulder_works_hard_in_the_test_pose(heat):
    arm = SimArm(seed=4)
    log = run.HeatTest(arm, heat).run_all()
    peaks = np.max(np.array(log.temps_c), axis=0)
    assert int(np.argmax(peaks)) == 1
    assert peaks[2] < heat.stop_at_c - 10
