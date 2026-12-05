import dataclasses
import math

import numpy as np
import pytest
from p19_fakes import FakeServos, fake_arm

from qurie.arm import body
from qurie.arm.calibration import RAD_PER_TICK, Calibration
from qurie.arm.families import FEETECH_STS
from qurie.arm.limits import SoftLimits, cable_window, joint_specs
from qurie.arm.motion import ArmModel, Reading, Thresholds
from qurie.arm.probe import QUIET, RECIPE, probe, recipe, sign_from_gravity
from qurie.arm.sim_arm import SimArm
from qurie.sim import so101

START_DEG = [0, -90, 90, 43, 0, 0]
PAN_STOPS = (2048 - 900, 2048 + 1000)
GRIPPER_STOPS = (2048 - 100, 2048 + 1100)
TORQUE_AT = 48
WITH_RAM_LIMIT = dataclasses.replace(FEETECH_STS, torque_limit_address=TORQUE_AT)
BACK_OFF_TICKS = math.radians(2.0) / RAD_PER_TICK


@pytest.fixture(scope="module")
def model():
    return so101.build(scene=True)


def stalling_bus(**kwargs) -> FakeServos:
    start = Calibration.centered().to_ticks(np.radians(START_DEG))
    stops = [PAN_STOPS, *[(-math.inf, math.inf)] * 4, GRIPPER_STOPS]
    return FakeServos([(0, 4095)] * 6, start, stops=stops, **kwargs)


@pytest.fixture(scope="module")
def fake_probe(model):
    servos = stalling_bus(torque_address=TORQUE_AT)
    arm = fake_arm(servos, Calibration.centered())
    result = probe(arm, model, so101.JOINTS, profile=WITH_RAM_LIMIT, source="test", port="/dev/fake", only=["shoulder_pan", "wrist_roll", "gripper"], wait=servos.advance)
    return servos, arm, result


@pytest.fixture(scope="module")
def sim_probe(model):
    arm = SimArm(seed=1, profile=None)
    start = arm.read_radians()
    return arm, start, probe(arm, model, so101.JOINTS, source="sim")


def test_the_recipe_is_one_chat_line_per_check():
    lines = recipe()
    assert len(lines) == len(RECIPE) >= 12
    assert all("\n" not in line and line.endswith(".") for line in lines)
    assert any("6°/s" in line for line in lines)


def test_a_stop_at_a_given_tick_is_found_and_backed_off(fake_probe):
    _servos, _arm, result = fake_probe
    pan = result.joint("shoulder_pan")
    assert pan.ends == ("stall", "stall")
    assert pan.low_ticks == pytest.approx(PAN_STOPS[0] + BACK_OFF_TICKS, abs=2)
    assert pan.high_ticks == pytest.approx(PAN_STOPS[1] - BACK_OFF_TICKS, abs=2)
    assert result.halted is None


def test_the_probe_steps_slowly_and_returns_to_the_start(fake_probe):
    servos, arm, _result = fake_probe
    steps = np.diff(np.array(servos.goals), axis=0)
    big = [i for i in range(1, len(steps)) if np.max(np.abs(steps[i])) * RAD_PER_TICK > math.radians(1.0) + 1e-6]
    assert len(big) <= 4
    for i in big:
        joint = int(np.argmax(np.abs(steps[i])))
        assert np.sign(steps[i][joint]) == -np.sign(steps[i - 1][joint])
    assert np.degrees(arm.read_radians()) == pytest.approx(START_DEG, abs=0.5)


def test_the_torque_limit_is_lowered_in_ram_and_restored(fake_probe):
    servos, _arm, result = fake_probe
    written = [(motor, int.from_bytes(data, "little")) for motor, address, data in servos.writes if address == TORQUE_AT]
    assert any(value < 1000 for _, value in written)
    assert all(value == 1000 for _, value in written[-6:])
    assert result.torque["lowered"] and result.torque["restored"] is True
    assert all(address >= FEETECH_STS.sram_start for _, address, _ in servos.writes)


def test_a_torque_limit_that_does_not_read_back_stops_the_probe(model):
    servos = stalling_bus(torque_address=TORQUE_AT, sticky_torque_limit=True)
    arm = fake_arm(servos, Calibration.centered())
    result = probe(arm, model, so101.JOINTS, profile=WITH_RAM_LIMIT, only=["gripper"], wait=servos.advance)
    assert result.torque["restored"] is False
    assert "did not read back" in result.halted


def test_without_a_confirmed_register_the_torque_limit_is_left_alone(model):
    servos = stalling_bus()
    arm = fake_arm(servos, Calibration.centered())
    result = probe(arm, model, so101.JOINTS, only=["gripper"], wait=servos.advance)
    assert not result.torque["lowered"] and "no RAM torque-limit register" in result.torque["note"]
    assert {address for _, address, _ in servos.writes} <= {40, 42}


def test_the_wrist_roll_only_sweeps_its_cable_window(fake_probe, model):
    servos, _arm, result = fake_probe
    roll = result.joint("wrist_roll")
    low, high = cable_window(joint_specs(model, so101.JOINTS)[4])
    assert roll.ends == ("cable", "cable")
    assert roll.status == "registers" and roll.reference == "registers"
    swept = np.array(servos.goals)[:, 4]
    assert Calibration.centered().to_ticks(np.full(6, low))[4] - 1 <= swept.min()
    assert swept.max() <= Calibration.centered().to_ticks(np.full(6, high))[4] + 1


def test_a_lopsided_range_decides_the_direction_and_a_symmetric_one_asks(fake_probe):
    _servos, _arm, result = fake_probe
    assert result.joint("gripper").status == "ok" and result.joint("gripper").sign_from == "range"
    assert result.joint("shoulder_pan").status == "ask"
    assert "shoulder_pan" in result.asks
    assert "shoulder pan" in result.line() and "ask" in result.line()


def test_gravity_decides_the_direction_where_the_mirror_would_hang_differently(model):
    shape = ArmModel(model, so101.JOINTS)
    specs = joint_specs(model, so101.JOINTS)
    th = Thresholds.scaled(FEETECH_STS, QUIET, 0.1, math.radians(1.0))
    pose = np.radians([0, 0, 30, 0, 0, 0])
    torque = shape.holding_torque(pose)[2]
    load = np.zeros(6)
    load[2] = FEETECH_STS.load_sign * np.sign(torque) * abs(torque) / FEETECH_STS.rated_nm * 100
    agree = [(pose, Reading(np.zeros(6), pose, load))]
    flipped = [(pose, Reading(np.zeros(6), pose, -load))]
    assert sign_from_gravity(shape, specs[2], 2, agree, 1, th, QUIET, FEETECH_STS)[0] == 1
    assert sign_from_gravity(shape, specs[2], 2, flipped, 1, th, QUIET, FEETECH_STS)[0] == -1
    folded = np.radians([0, -90, 90, 0, 0, 0])
    assert sign_from_gravity(shape, specs[2], 2, [(folded, Reading(np.zeros(6), folded, load))], 1, th, QUIET, FEETECH_STS)[0] is None


def test_the_sim_probe_finds_every_joint_and_skips_sweeps_into_the_desk(sim_probe, model):
    arm, start, result = sim_probe
    assert result.halted is None
    assert all(j.status != "unprobed" for j in result.joints)
    blocked = [j.name for j in result.joints if "blocked" in j.ends]
    assert blocked
    shape = ArmModel(model, so101.JOINTS)
    for name in blocked:
        index = so101.JOINTS.index(name)
        joint = result.joint(name)
        edge = joint.reached[joint.ends.index("blocked")]
        pose = np.array(start)
        pose[index] = edge
        assert shape.gap(pose) > -0.005
    assert result.joint("wrist_roll").ends == ("cable", "cable")
    assert result.joint("gripper").status == "ok"
    assert np.degrees(arm.read_radians()) == pytest.approx(np.degrees(start), abs=1.0)


def test_the_probe_turns_the_gate_off_while_sweeping_and_back_on(model):
    servos = stalling_bus()
    limits = SoftLimits.fallback(joint_specs(model, so101.JOINTS), [(0, 4095)] * 6, Calibration.centered())
    arm = fake_arm(servos, Calibration.centered())
    arm.gate = limits.gate
    result = probe(arm, model, so101.JOINTS, only=["gripper"], wait=servos.advance)
    assert arm.gate == limits.gate
    assert result.joint("gripper").ends == ("stall", "stall")


def test_the_probe_is_saved_with_provenance(fake_probe, tmp_path):
    _servos, _arm, result = fake_probe
    record = tmp_path / "robot" / "body.json"
    result.save(record)
    stored = body.read(record)
    for name in ("fingerprint", "limits", "orientation", "rest", "servo"):
        assert stored[name]["source"] == "test" and stored[name]["port"] == "/dev/fake" and stored[name]["at"]
    assert stored["fingerprint"]["data"]["registers"] == [[0, 4095]] * 6
    pan = stored["limits"]["data"]["joints"]["shoulder_pan"]
    assert pan["ends"] == ["stall", "stall"] and pan["low_ticks"] < pan["high_ticks"]
    turn = stored["orientation"]["data"]["joints"]["shoulder_pan"]
    assert set(turn) >= {"sign", "offset", "status", "reference", "evidence"}
    assert "shoulder_lift" not in stored["limits"]["data"]["joints"]
    assert stored["limits"]["data"]["torque"]["restored"] is True


def test_saving_keeps_servo_timing_measured_elsewhere(fake_probe, tmp_path):
    _servos, _arm, result = fake_probe
    record = tmp_path / "body.json"
    body.write(record, "servo", {"delay_s": 0.05, "lag_s": 0.16, "measured": ["delay_s", "lag_s"]}, "real")
    result.save(record)
    servo = body.section(record, "servo")
    assert servo["delay_s"] == 0.05 and servo["lag_s"] == 0.16
    assert set(servo["measured"]) == {"delay_s", "lag_s", "sag_rad", "noise_rad", "noise_load_pct"}
