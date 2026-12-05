import math

import numpy as np

from qurie.arm import sts
from qurie.arm.arm import Arm
from qurie.arm.bus import StsBus
from qurie.arm.calibration import Calibration
from qurie.sim import so101

REAL_RANGES = [(812, 3250), (964, 3187), (1806, 3992), (858, 3192), (0, 4095), (1329, 2831)]
REAL_REST_DEG = [7.2, -96.4, 97.4, 73.8, -100.0, 9.7]
TOP_SPEED = 3400.0
STEP_S = 0.01


def signed(value: float, bit: int) -> int:
    value = round(value)
    magnitude = min(abs(value), (1 << bit) - 1)
    return magnitude | (1 << bit) if value < 0 else magnitude


def real_calibration() -> Calibration:
    return Calibration.from_ranges(REAL_RANGES, so101.joint_ranges())


class FakeServos:
    def __init__(self, registers, ticks, stops=None, models=None, torque_address=None, gravity=None, offsets=None, reversed_motors=(), ids=None, sticky_torque_limit=False):
        count = len(ticks)
        self.ids = tuple(ids or range(1, count + 1))
        self.registers = [tuple(r) for r in registers]
        self.actual = np.array(ticks, float)
        self.goal = self.actual.copy()
        self.speed = np.zeros(count)
        self.torque = np.zeros(count, bool)
        self.anchor = self.actual.copy()
        self.stops = list(stops or [(-math.inf, math.inf)] * count)
        self.models = list(models or [777] * count)
        self.torque_address = torque_address
        self.gravity = gravity
        self.offsets = np.array(offsets if offsets is not None else np.zeros(count), float)
        self.reversed = set(reversed_motors)
        self.sticky_torque_limit = sticky_torque_limit
        self.memory = {m: bytearray(128) for m in self.ids}
        if torque_address is not None:
            for m in self.ids:
                self.memory[m][torque_address : torque_address + 2] = (1000).to_bytes(2, "little")
        self.writes: list[tuple[int, int, bytes]] = []
        self.goals: list[np.ndarray] = []
        self.time = 0.0

    def _index(self, motor: int) -> int:
        return self.ids.index(motor)

    def advance(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds / STEP_S))):
            for i in range(len(self.actual)):
                if not self.torque[i]:
                    continue
                low, high = self.registers[i]
                goal = self.goal[i] if high <= low or (low <= 0 and high >= 4095) else min(max(self.goal[i], low), high)
                if i in self.reversed:
                    goal = 2 * self.anchor[i] - goal
                speed = self.speed[i] or TOP_SPEED
                step = float(np.clip(goal - self.actual[i], -speed * STEP_S, speed * STEP_S))
                stop_low, stop_high = self.stops[i]
                self.actual[i] = min(max(self.actual[i] + step, stop_low), stop_high)
            self.time += STEP_S

    def push(self) -> np.ndarray:
        pushes = np.zeros(len(self.actual))
        if self.gravity is not None:
            pushes += self.gravity(self.actual)
        for i, (low, high) in enumerate(self.stops):
            pressed = (self.actual[i] <= low and self.goal[i] < low) or (self.actual[i] >= high and self.goal[i] > high)
            if pressed:
                pushes[i] = 100.0 * np.sign(self.goal[i] - self.actual[i])
        return np.where(self.torque, pushes, 0.0)

    def _image(self, motor: int) -> bytearray:
        i = self._index(motor)
        mem = self.memory[motor]
        mem[3:5] = self.models[i].to_bytes(2, "little")
        mem[9:11] = int(self.registers[i][0]).to_bytes(2, "little")
        mem[11:13] = int(self.registers[i][1]).to_bytes(2, "little")
        mem[40] = int(self.torque[i])
        mem[56:58] = signed(self.actual[i] + self.offsets[i], 15).to_bytes(2, "little")
        mem[60:62] = signed(-self.push()[i] * 10, 10).to_bytes(2, "little")
        mem[62] = 120
        mem[63] = 30
        return mem

    def _status(self, motor: int, params: bytes = b"") -> bytes:
        body = bytes([motor, len(params) + 2, 0]) + params
        return sts.HEADER + body + bytes([sts.checksum(body)])

    def _write(self, motor: int, address: int, data: bytes) -> None:
        i = self._index(motor)
        self.writes.append((motor, address, bytes(data)))
        if address == sts.TORQUE_ENABLE:
            on = bool(data[0])
            if on and not self.torque[i]:
                self.goal[i] = self.actual[i]
                self.anchor[i] = self.actual[i]
            self.torque[i] = on
            return
        if address == sts.GOAL_POSITION:
            self.goal[i] = int.from_bytes(data[0:2], "little") - self.offsets[i]
            self.speed[i] = int.from_bytes(data[4:6], "little")
            return
        if self.sticky_torque_limit and address == self.torque_address and int.from_bytes(data, "little") == 1000:
            return
        self.memory[motor][address : address + len(data)] = data

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        motor, instruction, params = packet[2], packet[4], packet[5:-1]
        if instruction == sts.PING:
            return [self._status(motor)] if motor in self.ids else []
        if instruction == sts.READ:
            if motor not in self.ids:
                return []
            address, length = params[0], params[1]
            return [self._status(motor, bytes(self._image(motor)[address : address + length]))]
        if instruction == sts.WRITE:
            if motor not in self.ids:
                return []
            self._write(motor, params[0], bytes(params[1:]))
            return [self._status(motor)]
        if instruction == sts.SYNC_READ:
            address, length = params[0], params[1]
            return [self._status(m, bytes(self._image(m)[address : address + length])) for m in params[2:] if m in self.ids]
        if instruction == sts.SYNC_WRITE:
            address, length = params[0], params[1]
            for start in range(2, len(params), length + 1):
                if params[start] in self.ids:
                    self._write(params[start], address, bytes(params[start + 1 : start + 1 + length]))
            if address == sts.GOAL_POSITION:
                self.goals.append(self.goal.copy())
            return []
        return []

    def close(self) -> None:
        pass


def fake_arm(servos: FakeServos, calibration: Calibration) -> Arm:
    return Arm(StsBus(servos), calibration, ids=servos.ids)


def rest_ticks(calibration: Calibration, degrees=REAL_REST_DEG) -> np.ndarray:
    return calibration.to_ticks(np.radians(degrees))
