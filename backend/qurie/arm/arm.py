import time
from collections import deque
from collections.abc import Callable

import numpy as np

from qurie.arm import sts
from qurie.arm.bus import BusError, StsBus
from qurie.arm.calibration import RAD_PER_TICK, Calibration
from qurie.arm.families import FEETECH_STS, FamilyProfile
from qurie.arm.types import MOTOR_IDS, Health, MotorSettings

STEADY_READINGS = 3
AGREE_READINGS = 3
JUMP_RAD = float(np.radians(3.0))
SLOW_RAD_S = 0.2
LOAD_ADDRESS = sts.PRESENT + 4
Gate = Callable[["Arm", np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class TooFar(ValueError):
    pass


def small_and_slow(arm: "Arm", target: np.ndarray, speeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not speeds.all():
        last = arm._last_goal
        if last is None or np.max(np.abs(target - last)) > JUMP_RAD:
            off = np.abs(target - arm.read_radians())
            if np.max(off) > JUMP_RAD:
                worst = int(np.argmax(off))
                raise TooFar(f"Motor {arm.ids[worst]} was told to jump {np.degrees(off[worst]):.0f}° at full speed. Large moves go slowly with move()")
    return target, np.where(speeds > 0, np.minimum(speeds, SLOW_RAD_S / RAD_PER_TICK), speeds)


class PlausibleTemps:
    def __init__(self, count: int, step_c: float, rise_c_per_s: float, clock: Callable[[], float] = time.monotonic, agree: int = AGREE_READINGS):
        self.step_c = step_c
        self.rise_c_per_s = rise_c_per_s
        self.clock = clock
        self.agree = agree
        self.first: list[deque[float]] = [deque(maxlen=agree) for _ in range(count)]
        self.kept: list[float | None] = [None] * count
        self.at = [0.0] * count
        self.pending: list[deque[float]] = [deque(maxlen=agree) for _ in range(count)]

    def add(self, raw: list[float]) -> list[float]:
        now = self.clock()
        return [self._one(index, float(reading), now) for index, reading in enumerate(raw)]

    def _one(self, index: int, reading: float, now: float) -> float:
        kept = self.kept[index]
        if kept is None:
            self.first[index].append(reading)
            if len(self.first[index]) < self.agree:
                return reading
            middle = float(np.median(self.first[index]))
            self._keep(index, middle, now)
            return middle
        pending = self.pending[index]
        if abs(reading - kept) <= self.step_c + self.rise_c_per_s * (now - self.at[index]):
            self._keep(index, reading, now)
            return reading
        pending.append(reading)
        if len(pending) == self.agree and max(pending) - min(pending) <= self.step_c:
            self._keep(index, reading, now)
            return reading
        return kept

    def _keep(self, index: int, reading: float, now: float) -> None:
        self.kept[index] = reading
        self.at[index] = now
        self.pending[index].clear()


class Arm:
    def __init__(
        self,
        bus: StsBus,
        calibration: Calibration,
        ids: tuple[int, ...] = MOTOR_IDS,
        family: FamilyProfile = FEETECH_STS,
        gate: Gate | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.bus = bus
        self._last_goal: np.ndarray | None = None
        self.recalibrated: list[Callable[[Calibration, Calibration], None]] = []
        self._calibration = calibration
        self.ids = ids
        self.family = family
        self.gate = gate
        self._max_temperature = [70] * len(ids)
        self.powered = False
        self._volts: deque[list[float]] = deque(maxlen=STEADY_READINGS)
        self._temps = PlausibleTemps(len(ids), family.sensor_step_c, family.max_rise_c_per_s, clock)

    @property
    def calibration(self) -> Calibration:
        return self._calibration

    @calibration.setter
    def calibration(self, found: Calibration) -> None:
        before = self._calibration
        if self._last_goal is not None:
            self._last_goal = found.to_radians(before.to_ticks(self._last_goal))
        self._calibration = found
        for told in self.recalibrated:
            told(before, found)

    def scan(self) -> dict[int, int]:
        found = {}
        for motor in self.ids:
            if self.bus.ping(motor):
                found[motor] = int.from_bytes(self.bus.read(motor, sts.MODEL_NUMBER, 2), "little")
        return found

    def read_settings(self) -> dict[int, MotorSettings]:
        settings = {}
        for motor in self.ids:
            max_temp = self.bus.read(motor, sts.MAX_TEMPERATURE, 1)[0]
            unloading = self.bus.read(motor, sts.UNLOADING_CONDITION, 1)[0]
            model = int.from_bytes(self.bus.read(motor, sts.MODEL_NUMBER, 2), "little")
            settings[motor] = MotorSettings(model=model, max_temperature_c=max_temp, unloading_condition=unloading)
        self._max_temperature = [settings[m].max_temperature_c for m in self.ids]
        return settings

    def read_ranges(self) -> list[tuple[int, int]]:
        return [(int.from_bytes(self.bus.read(m, sts.MIN_POSITION, 2), "little"), int.from_bytes(self.bus.read(m, sts.MAX_POSITION, 2), "little")) for m in self.ids]

    def read_protection(self) -> dict[int, dict[str, float]]:
        return {m: {r.name: int.from_bytes(self.bus.read(m, r.address, r.length), "little") * r.scale for r in self.family.protection} for m in self.ids}

    def read_torque(self) -> list[bool]:
        return [bool(self.bus.read(m, sts.TORQUE_ENABLE, 1)[0]) for m in self.ids]

    def read_present(self) -> list[sts.Present]:
        blocks = self.bus.sync_read(list(self.ids), sts.PRESENT, sts.PRESENT_LENGTH)
        return [sts.decode_present(blocks[m]) for m in self.ids]

    def read_health(self) -> Health:
        present = self.read_present()
        self._volts.append([p.voltage_v for p in present])
        return Health(
            temperature_c=self._temps.add([float(p.temperature_c) for p in present]),
            voltage_v=np.median(tuple(self._volts), axis=0).tolist() if len(self._volts) == STEADY_READINGS else list(self._volts[-1]),
            current_a=[p.current_a for p in present],
            load_pct=[p.load_pct for p in present],
            status_bits=[p.status_bits for p in present],
            max_temperature_c=list(self._max_temperature),
        )

    def read_ticks(self) -> np.ndarray:
        blocks = self.bus.sync_read(list(self.ids), sts.PRESENT, 2)
        return np.array([sts.decode_signed(int.from_bytes(blocks[m], "little"), 15) for m in self.ids], float)

    def read_radians(self) -> np.ndarray:
        return self.calibration.to_radians(self.read_ticks())

    def read_load(self) -> np.ndarray:
        blocks = self.bus.sync_read(list(self.ids), LOAD_ADDRESS, 2)
        return np.array([sts.decode_signed(int.from_bytes(blocks[m], "little"), 10) / 10.0 for m in self.ids])

    def _goal(self, radians: np.ndarray, speeds: np.ndarray) -> None:
        target, speeds = np.array(radians, float), np.asarray(speeds, float)
        if self.gate is not None:
            target, speeds = self.gate(self, target, speeds)
        rows = {m: sts.encode_position(round(t)) + bytes(2) + round(v).to_bytes(2, "little") for m, t, v in zip(self.ids, self.calibration.to_ticks(target), speeds, strict=True)}
        self.bus.sync_write(sts.GOAL_POSITION, rows)

    def hold_pose(self, radians: np.ndarray) -> None:
        target = np.array(radians, float)
        self._goal(target, np.zeros(len(self.ids)))
        if not self.powered:
            self.bus.sync_write(sts.TORQUE_ENABLE, {m: b"\x01" for m in self.ids})
            self.powered = True
        self._last_goal = target

    def move(self, radians: np.ndarray, seconds: float) -> None:
        start = self._last_goal
        if start is None:
            start = self.read_radians()
        target = np.array(radians, float)
        speeds = np.clip(np.abs(self.calibration.to_ticks(target) - self.calibration.to_ticks(start)) / seconds, 1, sts.MAX_SPEED_TICKS)
        self._goal(target, speeds)
        self._last_goal = target

    def hold(self) -> None:
        try:
            here = self.read_radians()
        except BusError:
            here = self._last_goal
            if here is None:
                raise
        self.hold_pose(here)

    def release(self) -> None:
        self.bus.sync_write(sts.TORQUE_ENABLE, {m: b"\x00" for m in self.ids})
        self.powered = False
        self._last_goal = None

    def close(self) -> None:
        self.bus.close()
