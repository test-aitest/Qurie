import itertools

import numpy as np
import pytest

from qurie import live
from qurie.arm import body, preflight, quirks
from qurie.arm.home import STEP_S, FoldBack, Trail
from qurie.arm.sim_arm import SimArm
from qurie.heat import fit, plan
from qurie.sim import reach, so101, task
from qurie.sim.worlds import Worlds

LOSS = 0.0116
REAL_REGISTERS = {34: 20, 35: 200, 36: 80}
STUCK = np.radians([27.9, 49.9, -37.3, -31.7, -4.5, 7.9])
SHOULDER = 1


def real_registers(arm: SimArm) -> SimArm:
    for motor in arm.ids:
        for address, value in REAL_REGISTERS.items():
            arm.servo_bus.memory[motor][address] = value
    return arm


class Wired:
    def __init__(self, arm):
        self.arm = arm

    def __getattr__(self, name):
        if name == "advance":
            raise AttributeError(name)
        return getattr(self.arm, name)


def test_the_measured_torque_loss_leaves_about_58_percent_near_55_degrees():
    assert quirks.SO101_REAL.torque_loss_per_c == LOSS
    assert preflight.available_share(54.0, LOSS) == pytest.approx(0.596, abs=0.002)
    assert preflight.available_share(55.0, LOSS) == pytest.approx(0.583, abs=0.002)
    assert 0.53 / preflight.available_share(55.0, LOSS) == pytest.approx(0.91, abs=0.01)


def test_the_twin_weakens_like_the_real_arm_and_the_sim_arm_does_not(tmp_path):
    assert live.torque_loss(SimArm(seed=1)) == 0.0
    real = Wired(SimArm(seed=1))
    assert live.torque_loss(real) == LOSS
    record = tmp_path / "body.json"
    body.write(record, "servo", {"torque_loss_per_c": 0.02, "measured": ["torque_loss_per_c"]}, "fit")
    assert live.torque_loss(real, record) == 0.02
    twin = Worlds([task.World(torque_loss_per_c=live.torque_loss(real))], task.Spec(), so101.DEFAULT_SERVOS, threads=1)
    try:
        assert np.allclose(twin.losses, LOSS)
    finally:
        twin.close()


def test_the_thousand_world_check_gets_the_loss_through_the_loaded_servo_values(tmp_path):
    servos = fit.load_servos(tmp_path / "missing.json", so101.DEFAULT_SERVOS, torque_loss_per_c=LOSS)
    assert all(servo.torque_loss_per_c == LOSS for servo in servos)
    worlds = Worlds([task.World(), task.World(torque_loss_per_c=0.005)], task.Spec(), servos, threads=1)
    try:
        assert np.allclose(worlds.losses[0], LOSS) and np.allclose(worlds.losses[1], 0.005)
    finally:
        worlds.close()
    assert fit.load_servos(tmp_path / "missing.json", so101.DEFAULT_SERVOS) == so101.DEFAULT_SERVOS


def test_the_in_air_carry_range_numbers_for_200_g():
    arm = reach.PlanarArm.from_model(so101.build(held_load_kg=0.0, scene=False))
    worst = 0.0
    for x, z, span, pitch in itertools.product(np.linspace(*task.CARRY_X, 3), np.linspace(*task.CARRY_Z, 3), np.linspace(*task.CARRY_SPAN, 3), np.linspace(*task.CARRY_PITCH, 3)):
        for point in (x, x + span):
            joints, ok = arm.solve(point, z, pitch)
            if ok:
                pose = np.array([0.0, *joints, 0.0, task.GRIP_CLOSED])
                worst = max(worst, float(preflight.needed_torque([pose], 1.0, 0.2)[0, SHOULDER]) / so101.TORQUE_LIMIT_NM)
    assert worst == pytest.approx(0.431, abs=0.005)
    assert worst / preflight.available_share(55.0, LOSS) == pytest.approx(0.739, abs=0.01)
    assert worst / preflight.available_share(60.0, LOSS) == pytest.approx(0.825, abs=0.01)


def overload(arm, path, path_s, stop_c=55.0, kg=0.2) -> preflight.Check:
    facts = preflight.Facts(arm, stop_at_c=stop_c, path=path, path_s=path_s, held_kg=kg, torque_loss_per_c=LOSS)
    return preflight.run(facts, (preflight.RUN,), (preflight.OVERLOAD,)).checks[0]


def test_the_servo_protection_registers_are_read_from_the_family_table():
    arm = real_registers(SimArm(seed=1))
    found = arm.read_protection()[2]
    assert found["overload_torque_pct"] == 80 and found["protection_time_s"] == pytest.approx(2.0) and found["protective_torque_pct"] == 20
    assert found["protect_switch"] == 44 and found["max_torque_limit_pct"] == 100
    limits, times, protective = preflight.protection(arm)
    assert list(limits) == [80] * 6 and np.allclose(times, 2.0) and list(protective) == [20] * 6
    assert preflight.protection(SimArm(seed=1)) is None


def test_holding_tonights_reach_past_the_overload_limit_for_three_seconds_is_refused():
    arm = real_registers(SimArm(seed=1))
    check = overload(arm, [STUCK] * 150, 0.02)
    assert check.verdict == preflight.BLOCK
    assert check.reason == ("The shoulder would push past its own 80% overload limit for 3.0 s at this reach, longer than its 2 s protection time allows, so I'll keep the weight closer")
    short = overload(arm, [STUCK] * 50, 0.02)
    assert short.verdict == preflight.PASS


def test_the_in_air_heat_calibration_stays_inside_the_overload_limits():
    arm = real_registers(SimArm(seed=1))
    heat = plan.for_task(task.Spec(cube_kg=0.2), 65.0)
    path = plan.timed_cycle([np.array(pose) for pose in heat.cycle], heat.speed_rad_s)
    check = overload(arm, path, plan.TIMED_STEP_S, stop_c=heat.stop_at_c)
    assert check.verdict == preflight.PASS and check.reason.startswith("Every joint stays inside its own 80% overload limit at the 55 °C stop")
    assert overload(SimArm(seed=1), path, plan.TIMED_STEP_S).reason.startswith("The motors do not report an overload limit")


def test_a_heat_plan_that_would_overload_is_moved_closer_or_refused():
    arm = real_registers(SimArm(seed=1))
    loose = plan.for_task(task.Spec(cube_kg=0.2), 70.0)

    def strict(path, path_s):
        return overload(arm, path, path_s, stop_c=64.0).passed

    adjusted = plan.for_task(task.Spec(cube_kg=0.2), 70.0, fits=strict)
    assert adjusted.cycle != loose.cycle
    assert strict(plan.timed_cycle([np.array(pose) for pose in adjusted.cycle], adjusted.speed_rad_s), plan.TIMED_STEP_S)
    with pytest.raises(ValueError, match="overload limits"):
        plan.for_task(task.Spec(cube_kg=0.2), 70.0, fits=lambda path, path_s: False)


class Seized(SimArm):
    def move(self, radians, seconds):
        goal = np.array(radians, float)
        goal[SHOULDER] = self.read_radians()[SHOULDER]
        super().move(goal, seconds)

    def read_load(self):
        load = super().read_load()
        load[SHOULDER] = 38.4
        return load


def test_a_stall_that_looks_like_overload_protection_holds_and_asks_for_a_power_cycle():
    arm = real_registers(Seized(seed=1, profile=None, start_pose=np.array(task.UPRIGHT)))
    arm.hold_pose(np.array(task.UPRIGHT))
    arm.advance(1.0)
    fold = FoldBack(arm, Trail(np.array(so101.FOLDED)).way_back(arm.read_radians()), np.array(so101.FOLDED))
    for _ in range(400):
        if fold.state != "run":
            break
        fold.tick(STEP_S)
    assert fold.state == "stuck" and fold.protected and all(arm.torque_on)
    assert fold.detail == (
        "The shoulder stopped while pushing at 38% load, so its own overload protection may have cut it to 20%. "
        "I am holding the arm. Support it, then turn the motors off and on to reset the protection"
    )
