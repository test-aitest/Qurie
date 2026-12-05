import time

import numpy as np
import pytest

from qurie.arm import guard, sts
from qurie.arm.sim_arm import SimArm
from qurie.arm.types import Health


def test_read_packet_matches_the_sts_layout():
    assert sts.read_packet(1, 56, 2) == bytes([0xFF, 0xFF, 0x01, 0x04, 0x02, 0x38, 0x02, 0xBE])


def test_sync_read_packet_lists_every_motor():
    packet = sts.sync_read_packet([1, 2, 3, 4, 5, 6], 56, 15)
    assert packet[:7] == bytes([0xFF, 0xFF, 0xFE, 0x0A, 0x82, 0x38, 0x0F])
    assert packet[7:13] == bytes([1, 2, 3, 4, 5, 6])
    assert packet[-1] == sts.checksum(packet[2:-1])


def test_status_packet_with_a_bad_checksum_is_rejected():
    good = bytes([0xFF, 0xFF, 0x01, 0x04, 0x00, 0x00, 0x08]) + bytes([sts.checksum(bytes([0x01, 0x04, 0x00, 0x00, 0x08]))])
    status = sts.parse_status(good)
    assert status.id == 1 and status.error == 0 and status.params == bytes([0x00, 0x08])
    with pytest.raises(sts.PacketError):
        sts.parse_status(good[:-1] + bytes([good[-1] ^ 0xFF]))


def test_sign_magnitude_values_decode_per_register():
    assert sts.decode_signed(0x0400 | 125, 10) == -125
    assert sts.decode_signed(125, 10) == 125
    assert sts.decode_signed(0x8000 | 40, 15) == -40


def test_present_block_decodes_to_units():
    block = bytearray(15)
    block[0:2] = (2048).to_bytes(2, "little")
    block[4:6] = (0x0400 | 300).to_bytes(2, "little")
    block[6] = 120
    block[7] = 41
    block[9] = 0b00000100
    block[13:15] = (200).to_bytes(2, "little")
    present = sts.decode_present(bytes(block))
    assert present.position == 2048
    assert present.load_pct == pytest.approx(-30.0)
    assert present.voltage_v == pytest.approx(12.0)
    assert present.temperature_c == 41
    assert present.status_bits == 0b100
    assert present.current_a == pytest.approx(1.3)


@pytest.fixture
def arm():
    arm = SimArm(seed=1)
    yield arm
    arm.close()


def test_sim_arm_answers_like_six_sts3215_motors(arm):
    found = arm.scan()
    assert sorted(found) == [1, 2, 3, 4, 5, 6]
    assert set(found.values()) == {777}
    settings = arm.read_settings()
    assert all(s.max_temperature_c == 70 for s in settings.values())
    health = arm.read_health()
    assert isinstance(health, Health)
    assert len(health.temperature_c) == 6
    assert all(float(t).is_integer() for t in health.temperature_c)
    assert all(11.4 <= v <= 12.6 for v in health.voltage_v)


def test_sim_arm_follows_goal_positions(arm):
    target = np.array([0.2, -0.5, 0.6, 0.3, 0.0, 0.2])
    arm.hold_pose(target)
    arm.advance(2.0)
    assert np.allclose(arm.read_radians()[:5], target[:5], atol=0.03)


def test_sim_arm_shoulder_heats_when_it_holds_a_weight(arm):
    arm.attach_load(0.203)
    arm.hold_pose(np.array([0.0, 0.7, -0.4, 0.0, 0.0, 0.0]))
    start = arm.read_health().temperature_c[1]
    arm.advance(600.0)
    later = arm.read_health().temperature_c[1]
    assert later >= start + 5


def test_six_motor_read_is_fast_in_the_sim(arm):
    arm.read_radians()
    started = time.perf_counter()
    for _ in range(100):
        arm.read_radians()
    assert (time.perf_counter() - started) / 100 < 0.001


class FakeArm:
    def __init__(self):
        self.held = 0

    def hold(self):
        self.held += 1


def sample(temp=40.0, volts=12.0):
    return Health(temperature_c=[temp] * 6, voltage_v=[volts] * 6, current_a=[0.2] * 6, load_pct=[10.0] * 6, status_bits=[0] * 6, max_temperature_c=[70] * 6)


@pytest.mark.parametrize(
    "event,reason",
    [
        (lambda w: w.on_health(sample(temp=60.0)), "heat"),
        (lambda w: w.on_health(sample(volts=10.4)), "voltage"),
        (lambda w: [w.on_no_reply() for _ in range(3)], "no_reply"),
        (lambda w: w.on_deviation(np.radians([0, 11, 0, 0, 0, 0])), "off_sim"),
    ],
)
def test_watchdog_holds_the_arm_for_each_stop_rule(event, reason):
    arm = FakeArm()
    trips = []
    watch = guard.Watchdog(arm, on_trip=trips.append, stop_at_c=60.0)
    watch.arm_run()
    event(watch)
    assert arm.held == 1
    assert trips[0].reason == reason


def test_watchdog_holds_when_the_screen_goes_quiet():
    arm = FakeArm()
    trips = []
    clock = [0.0]
    watch = guard.Watchdog(arm, on_trip=trips.append, stop_at_c=60.0, clock=lambda: clock[0])
    watch.arm_run()
    watch.on_heartbeat()
    clock[0] = 1.5
    watch.tick()
    assert arm.held == 0
    clock[0] = 2.1
    watch.tick()
    assert arm.held == 1 and trips[0].reason == "screen_lost"


def test_watchdog_stays_quiet_in_normal_running():
    arm = FakeArm()
    trips = []
    watch = guard.Watchdog(arm, on_trip=trips.append, stop_at_c=60.0)
    watch.arm_run()
    watch.on_health(sample(temp=55.0, volts=11.8))
    watch.on_reply()
    watch.on_deviation(np.radians([1, 2, 1, 0, 0, 0]))
    assert arm.held == 0 and not trips
