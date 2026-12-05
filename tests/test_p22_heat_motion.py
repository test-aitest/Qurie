from dataclasses import replace

import numpy as np
import pytest

from qurie import cli, client
from qurie.arm.sim_arm import SimArm
from qurie.heat import fit, plan
from qurie.heat.run import HeatTest
from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import task

CUTS_C = 70.0
SWING = task.Swing(60.0, 30.0, -30.0, 3.0)
SWING_TASK = "Swing the 200 g bag up to head height 20 times a minute for an hour."


def swing_spec() -> task.Spec:
    return task.fixed(task.Spec(cube_kg=0.2), SWING)


def test_an_agreed_swing_is_the_heat_calibration_motion():
    heat = plan.for_task(swing_spec(), CUTS_C)
    start, far = SWING.poses()
    assert heat.agreed and heat.cube_kg == 0.2
    np.testing.assert_allclose(np.array(heat.cycle), [start, far, start])
    assert heat.carry_s == (0.0, heat.cycle_at_s[-1]) and heat.cycle_s >= heat.cycle_at_s[-1]
    assert heat.speed_rad_s == pytest.approx(plan.PEAK_PER_MEAN * 2 * np.radians(60.0) / 3.0)
    assert heat.cycle_s == pytest.approx(3.0) and heat.per_minute == pytest.approx(20.0)
    assert heat.weight_joint == 1


def test_an_agreed_carry_is_repeated_between_its_own_start_and_end():
    carry = task.Motion(24.0, 18.0, 10.0, 65.8)
    heat = plan.for_task(task.fixed(task.Spec(cube_kg=0.2, carry=True), carry), CUTS_C)
    back, front = carry.poses(True)
    rest = np.array(task.UPRIGHT)
    assert heat.agreed and heat.raised_m == 0.0
    np.testing.assert_allclose(np.array(heat.cycle), [rest, back, front, back, rest])
    assert heat.carry_s == (heat.cycle_at_s[1], heat.cycle_at_s[3])


def test_without_an_agreed_motion_the_heat_plan_is_the_old_one():
    old = plan.for_task(task.Spec(cube_kg=0.2), CUTS_C)
    assert not old.agreed
    desk = task.fixed(task.Spec(cube_kg=0.2), task.Motion(24.0, 1.6, 10.0, 28.6))
    assert replace(plan.for_task(desk, CUTS_C), agreed=False) == old


@pytest.fixture(scope="module")
def swung():
    heat = plan.for_task(swing_spec(), CUTS_C)
    arm = SimArm(seed=5, room_c=25.0)
    test = HeatTest(arm, heat)
    return heat, test, test.run_all(1.0)


def test_heat_calibration_repeats_the_agreed_swing_until_hot_and_fits_from_it(swung):
    heat, test, log = swung
    start, far = SWING.poses()
    assert test.phase == "done" and log.trip is None
    warm = np.array(log.phase) == "warm"
    shoulder = np.array(log.angles_rad)[warm][:, 1]
    np.testing.assert_allclose(plan.warm_pose(heat, 0.0), start, atol=1e-9)
    np.testing.assert_allclose(plan.warm_pose(heat, heat.cycle_s / 2), far, atol=1e-9)
    assert shoulder.max() == pytest.approx(far[1], abs=0.12) and shoulder.min() < (start[1] + far[1]) / 2 - 0.2
    assert max(log.temps_c[log.phase.index("return") - 1]) >= heat.stop_at_c
    assert fit.certify(log, room_c=25.0).passed


def test_the_session_plans_heat_calibration_with_the_motion_the_person_agreed(settings):
    chosen = replace(settings, agent="none", agree_motion=True)
    store.add(chosen, "so101")
    made = Session(chosen, Hub())
    try:
        made.act("send", {"text": SWING_TASK})
        made.worker.join(timeout=120)
        state = made.snapshot()
        assert state["motion"]["values"]["kind"] == "swing" and state["motion"]["question"]
        made.act("motion_choose", {"choice": "A"})
        made.worker.join(timeout=120)
        made.act("motion_ok", {})
        made.worker.join(timeout=120)
        state = made.snapshot()
        assert state["stage"] == "plan" and state["heat_plan"]["agreed"] is True
        start, far = made.spec.motion.poses()
        np.testing.assert_allclose(np.array(made.heat_plan.cycle), [start, far, start])
        assert any(line.startswith("Heat calibration plan: repeat the agreed motion with 200 g") for line in client.describe(state, cli.CLI_NEXT))
    finally:
        made.close()
