import numpy as np
import pytest

from qurie.arm import sts
from qurie.arm.arm import SLOW_RAD_S, Arm, TooFar, small_and_slow
from qurie.arm.bus import StsBus
from qurie.arm.calibration import RAD_PER_TICK, Calibration


class FakeMotors:
    def __init__(self, ticks: list[int]):
        self.ticks = list(ticks)
        self.writes: list[tuple[int, dict[int, bytes]]] = []

    def _status(self, motor: int, params: bytes) -> bytes:
        body = bytes([motor, len(params) + 2, 0]) + params
        return sts.HEADER + body + bytes([sts.checksum(body)])

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        instruction, params = packet[4], packet[5:-1]
        if instruction == sts.SYNC_READ:
            return [self._status(m, self.ticks[m - 1].to_bytes(2, "little")) for m in params[2:]]
        if instruction == sts.SYNC_WRITE:
            address, length = params[0], params[1]
            self.writes.append((address, {params[i]: bytes(params[i + 1 : i + 1 + length]) for i in range(2, len(params), length + 1)}))
            return []
        raise AssertionError(f"unexpected instruction {instruction}")

    def goals(self) -> list[dict[int, bytes]]:
        return [rows for address, rows in self.writes if address == sts.GOAL_POSITION]


def guarded(motors: FakeMotors) -> Arm:
    return Arm(StsBus(motors), Calibration.centered(), gate=small_and_slow)


def test_a_full_speed_goal_far_from_the_arm_is_refused_before_anything_is_sent():
    motors = FakeMotors([2048] * 6)
    arm = guarded(motors)
    with pytest.raises(TooFar, match="Motor 3 was told to jump 10° at full speed"):
        arm.hold_pose(np.radians([0, 0, 10.0, 0, 0, 0]))
    assert motors.writes == []
    assert not arm.powered


def test_small_full_speed_steps_go_straight_to_the_motors():
    motors = FakeMotors([2048] * 6)
    arm = guarded(motors)
    for step in range(1, 30):
        arm.hold_pose(np.radians([0, 0, 2.5 * step, 0, 0, 0]))
    assert len(motors.goals()) == 29


def test_a_large_move_is_slowed_to_the_safe_speed():
    motors = FakeMotors([2048] * 6)
    arm = guarded(motors)
    arm.move(np.radians([0, 90.0, 0, 0, 0, 0]), seconds=0.1)
    speeds = [int.from_bytes(row[4:6], "little") for row in motors.goals()[-1].values()]
    assert max(speeds) == round(SLOW_RAD_S / RAD_PER_TICK)


def test_without_a_gate_the_arm_sends_what_it_is_told():
    motors = FakeMotors([2048] * 6)
    arm = Arm(StsBus(motors), Calibration.centered())
    arm.hold_pose(np.radians([0, 0, 10.0, 0, 0, 0]))
    assert len(motors.goals()) == 1
