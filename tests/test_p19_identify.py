import numpy as np
from p19_fakes import REAL_RANGES, FakeServos

from qurie.arm.bus import StsBus
from qurie.robots.identify import Seen, identify, scan

REAL = dict(enumerate(REAL_RANGES, start=1))


def seen(models=None, registers=None, bus="feetech_sts") -> Seen:
    registers = REAL if registers is None else registers
    models = {m: 777 for m in registers} if models is None else models
    return Seen(bus, models, registers)


def test_six_sts3215_motors_on_ids_one_to_six_are_an_so101():
    found = identify(seen())
    assert found.status == "match" and found.robot == "so101"
    assert found.description == "Found an SO-101 arm · 6 STS3215 motors"
    assert found.confidence >= 0.95
    assert found.lerobot_type == "so101_follower"
    assert found.model


def test_a_scan_over_the_bus_reads_ids_models_and_range_registers():
    servos = FakeServos(REAL_RANGES, np.full(6, 2048.0))
    found = scan(StsBus(servos))
    assert found.motors == {m: 777 for m in range(1, 7)}
    assert found.registers == REAL
    assert identify(found).robot == "so101"


def test_unset_range_registers_still_match_with_less_confidence():
    found = identify(seen(registers={m: (0, 0) for m in range(1, 7)}))
    assert found.status == "match"
    assert found.confidence < identify(seen()).confidence


def test_a_wrong_motor_model_is_unknown_and_says_what_was_seen():
    models = {m: 777 for m in range(1, 7)}
    models[2] = 1060
    found = identify(seen(models=models))
    assert found.status != "match" and found.robot is None
    assert any("Motor 2 is model 1060" in c.why for c in found.candidates)
    assert found.seen.motors[2] == 1060


def test_a_missing_motor_is_unknown_with_the_so101_as_a_candidate():
    registers = {m: r for m, r in REAL.items() if m != 4}
    found = identify(seen(registers=registers))
    assert found.status != "match"
    assert found.candidates[0].robot == "so101"
    assert "Motor 4 did not answer" in found.candidates[0].why


def test_an_extra_motor_is_not_an_so101():
    registers = {**REAL, 7: (0, 4095)}
    found = identify(seen(registers=registers))
    assert found.status != "match"
    assert any("Motor 7" in c.why for c in found.candidates)


def test_nothing_on_the_bus_is_unknown():
    found = identify(seen(registers={}))
    assert found.status == "unknown" and found.robot is None
    assert "No motors answered" in found.description


def test_another_servo_family_is_unknown():
    found = identify(seen(bus="dynamixel_x"))
    assert found.status == "unknown"
