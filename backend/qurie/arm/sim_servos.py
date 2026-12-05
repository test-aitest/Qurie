from qurie.arm import sts
from qurie.arm.types import STS3215_MODEL

DEFAULT_MAX_TEMPERATURE_C = 70
DEFAULT_UNLOADING = 0b101100
OVERHEAT_BIT = 0b100
CURRENT_A_PER_TICK = 0.0065


def _signed(value: int, sign_bit: int) -> int:
    magnitude = min(abs(int(value)), (1 << sign_bit) - 1)
    return magnitude | (1 << sign_bit) if value < 0 else magnitude


class SimServos:
    def __init__(self, ids: tuple[int, ...], read_state, apply_goal, apply_torque):
        self.ids = ids
        self.read_state = read_state
        self.apply_goal = apply_goal
        self.apply_torque = apply_torque
        self.memory = {motor: bytearray(128) for motor in ids}
        for motor in ids:
            mem = self.memory[motor]
            mem[3:5] = STS3215_MODEL.to_bytes(2, "little")
            mem[5] = motor
            mem[13] = DEFAULT_MAX_TEMPERATURE_C
            mem[14] = 140
            mem[15] = 40
            mem[16:18] = (1000).to_bytes(2, "little")
            mem[19] = DEFAULT_UNLOADING

    def _refresh(self) -> None:
        state = self.read_state()
        for index, motor in enumerate(self.ids):
            mem = self.memory[motor]
            ticks = round(state["ticks"][index])
            mem[56:58] = _signed(ticks, 15).to_bytes(2, "little")
            mem[58:60] = _signed(round(state["speed_ticks"][index]), 15).to_bytes(2, "little")
            mem[60:62] = _signed(round(state["load_pct"][index] * 10), 10).to_bytes(2, "little")
            mem[62] = max(0, min(255, round(state["voltage_v"] * 10)))
            temperature = max(0, min(255, round(state["temperature_c"][index])))
            mem[63] = temperature
            status = 0
            if temperature >= mem[13]:
                status |= OVERHEAT_BIT
            mem[65] = status
            mem[66] = 1 if abs(state["speed_ticks"][index]) > 4 else 0
            mem[69:71] = _signed(round(state["current_a"][index] / CURRENT_A_PER_TICK), 15).to_bytes(2, "little")
            if status & OVERHEAT_BIT and mem[19] & OVERHEAT_BIT and mem[40]:
                mem[40] = 0
                self.apply_torque(index, False)

    def _status(self, motor: int, params: bytes = b"") -> bytes:
        body = bytes([motor, len(params) + 2, 0]) + params
        return sts.HEADER + body + bytes([sts.checksum(body)])

    def _write(self, motor: int, address: int, data: bytes) -> None:
        mem = self.memory[motor]
        span = range(address, address + len(data))
        for at, value in zip(span, data):
            if 5 <= at < sts.PRESENT:
                mem[at] = value
        index = self.ids.index(motor)
        if sts.TORQUE_ENABLE in span:
            overheated = bool(mem[65] & OVERHEAT_BIT and mem[19] & OVERHEAT_BIT)
            if overheated:
                mem[sts.TORQUE_ENABLE] = 0
            self.apply_torque(index, bool(mem[sts.TORQUE_ENABLE]))
        if any(at in span for at in range(sts.GOAL_POSITION, sts.GOAL_POSITION + sts.GOAL_BLOCK)):
            goal = int.from_bytes(mem[sts.GOAL_POSITION : sts.GOAL_POSITION + 2], "little")
            speed = int.from_bytes(mem[sts.GOAL_SPEED : sts.GOAL_SPEED + 2], "little")
            self.apply_goal(index, goal, speed)

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        if len(packet) < 6 or packet[:2] != sts.HEADER or sts.checksum(packet[2:-1]) != packet[-1]:
            return []
        motor, instruction, params = packet[2], packet[4], packet[5:-1]
        if instruction == sts.PING:
            return [self._status(motor)] if motor in self.memory else []
        if instruction == sts.READ:
            if motor not in self.memory:
                return []
            self._refresh()
            address, length = params[0], params[1]
            return [self._status(motor, bytes(self.memory[motor][address : address + length]))]
        if instruction == sts.WRITE:
            if motor not in self.memory:
                return []
            self._write(motor, params[0], bytes(params[1:]))
            return [self._status(motor)]
        if instruction == sts.SYNC_READ:
            self._refresh()
            address, length = params[0], params[1]
            return [self._status(m, bytes(self.memory[m][address : address + length])) for m in params[2:] if m in self.memory]
        if instruction == sts.SYNC_WRITE:
            address, length = params[0], params[1]
            rows = params[2:]
            for start in range(0, len(rows), length + 1):
                motor = rows[start]
                if motor in self.memory:
                    self._write(motor, address, bytes(rows[start + 1 : start + 1 + length]))
            return []
        return []

    def close(self) -> None:
        pass
