import numpy as np
import pytest

from qurie.arm import sts
from qurie.arm.arm import Arm
from qurie.arm.bus import StsBus
from qurie.arm.calibration import Calibration
from qurie.sim import so101

RANGES = [(812, 3250), (964, 3187), (1806, 3992), (858, 3192), (0, 4095), (1329, 2831)]


class FakeMotors:
    def __init__(self, positions: list[int]):
        self.positions = list(positions)
        self.writes: list[tuple[int, dict[int, bytes]]] = []

    def _status(self, motor: int, params: bytes) -> bytes:
        body = bytes([motor, len(params) + 2, 0]) + params
        return sts.HEADER + body + bytes([sts.checksum(body)])

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        motor, instruction, params = packet[2], packet[4], packet[5:-1]
        if instruction == sts.READ:
            address, length = params[0], params[1]
            low, high = RANGES[motor - 1]
            value = {sts.MIN_POSITION: low, sts.MAX_POSITION: high}[address]
            return [self._status(motor, value.to_bytes(length, "little"))]
        if instruction == sts.SYNC_READ:
            motors = list(params[2:])
            return [self._status(m, self.positions[m - 1].to_bytes(2, "little")) for m in motors]
        if instruction == sts.SYNC_WRITE:
            address, length = params[0], params[1]
            rows = {params[i]: bytes(params[i + 1 : i + 1 + length]) for i in range(2, len(params), length + 1)}
            self.writes.append((address, rows))
            return []
        raise AssertionError(f"unexpected instruction {instruction}")


def test_the_stored_ranges_put_each_joint_at_the_middle_of_the_sims_range():
    motors = FakeMotors([2031, 2075, 2899, 2025, 2047, 1329])
    arm = Arm(StsBus(motors), Calibration.centered())
    assert arm.read_ranges() == RANGES
    sim = so101.joint_ranges()
    arm.calibration = Calibration.from_ranges(arm.read_ranges(), sim)
    for (low, high), (lo, hi), joint in zip(RANGES, sim, range(6), strict=True):
        middle = arm.calibration.to_radians(np.full(6, (low + high) / 2.0))[joint]
        assert middle == pytest.approx((lo + hi) / 2.0)
    closed = arm.calibration.to_radians(np.array([0, 0, 0, 0, 0, 1329]))[5]
    lo, hi = sim[5]
    assert lo - 0.25 < closed < lo + 0.05


def test_holding_again_sends_only_the_goal_so_the_motor_keeps_moving_to_it():
    motors = FakeMotors([2048] * 6)
    arm = Arm(StsBus(motors), Calibration.centered())
    arm.hold_pose(np.zeros(6))
    arm.hold_pose(np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]))
    arm.hold_pose(np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert [address for address, _ in motors.writes] == [sts.GOAL_POSITION, sts.TORQUE_ENABLE, sts.GOAL_POSITION, sts.GOAL_POSITION]
    arm.release()
    arm.hold_pose(np.zeros(6))
    assert [address for address, _ in motors.writes[-3:]] == [sts.TORQUE_ENABLE, sts.GOAL_POSITION, sts.TORQUE_ENABLE]


def test_the_sim_servo_drops_its_goal_when_power_is_turned_on_again_like_the_real_one():
    from qurie.arm.sim_arm import SimArm

    arm = SimArm(seed=1)
    arm.hold_pose(arm.read_radians())
    arm.advance(0.5)
    start = arm.read_radians()
    target = start + np.array([0.0, 0.0, 0.0, -0.3, 0.0, 0.0])
    arm._goal(target, np.full(6, 600.0))
    arm.bus.sync_write(sts.TORQUE_ENABLE, {m: b"\x01" for m in arm.ids})
    arm.advance(1.0)
    assert abs(arm.read_radians()[3] - start[3]) < 0.02
    arm.hold_pose(target)
    arm.advance(1.5)
    assert abs(arm.read_radians()[3] - target[3]) < 0.03
    arm.close()
