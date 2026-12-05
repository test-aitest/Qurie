import json
from pathlib import Path

import numpy as np
import pytest

from qurie.arm import guard, sts
from qurie.arm.arm import Arm
from qurie.arm.bus import StsBus
from qurie.arm.calibration import Calibration
from qurie.arm.types import Health
from qurie.heat.plan import HeatPlan
from qurie.heat.run import HeatTest
from qurie.sim import so101

READINGS = [json.loads(line) for line in (Path(__file__).parent / "data" / "real_arm_health.jsonl").read_text().splitlines()]
GRIPPER = 5


class ReplayedMotors:
    def __init__(self, readings: list[dict]):
        self.readings = readings
        self.at = 0

    def _status(self, motor: int, params: bytes) -> bytes:
        body = bytes([motor, len(params) + 2, 0]) + params
        return sts.HEADER + body + bytes([sts.checksum(body)])

    def _present(self, motor: int, reading: dict) -> bytes:
        block = bytearray(sts.PRESENT_LENGTH)
        block[0:2] = (2048).to_bytes(2, "little")
        block[6] = round(reading["volts"] * 10)
        block[7] = reading["temp"][motor - 1]
        block[9] = reading["status"][motor - 1]
        return bytes(block)

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        instruction, params = packet[4], packet[5:-1]
        if instruction == sts.SYNC_WRITE:
            return []
        if instruction != sts.SYNC_READ:
            raise AssertionError(f"unexpected instruction {instruction}")
        motors = list(params[2:])
        if params[1] != sts.PRESENT_LENGTH:
            return [self._status(m, (2048).to_bytes(params[1], "little")) for m in motors]
        reading = self.readings[self.at]
        self.at += 1
        return [self._status(m, self._present(m, reading)) for m in motors]


class Still:
    def hold(self) -> None:
        pass


class UnsteadyArm(Still):
    def __init__(self, readings: list[dict]):
        self.readings = iter(readings)

    def read_radians(self) -> np.ndarray:
        return np.zeros(6)

    def hold_pose(self, radians: np.ndarray) -> None:
        pass

    def read_health(self) -> Health:
        return raw(next(self.readings))


def raw(reading: dict) -> Health:
    return Health(temperature_c=[float(t) for t in reading["temp"]], voltage_v=[reading["volts"]] * 6, current_a=[0.0] * 6, load_pct=[0.0] * 6, status_bits=list(reading["status"]))


def replayed(readings: list[dict]) -> tuple[Arm, ReplayedMotors]:
    motors = ReplayedMotors(readings)
    return Arm(StsBus(motors), Calibration.centered()), motors


def heat_plan(stop_at_c: float) -> HeatPlan:
    return HeatPlan(cube_kg=0.2, pose=(0.0,) * 6, stop_at_c=stop_at_c, cuts_at_c=70.0, shoulder_share=0.5, cool_s=600, max_warm_s=10**6, rest=(0.0,) * 6, folded=so101.FOLDED)


def watched(stop_at_c: float) -> tuple[guard.Watchdog, list[guard.Trip]]:
    trips: list[guard.Trip] = []
    watch = guard.Watchdog(Still(), on_trip=trips.append, stop_at_c=stop_at_c)
    watch.arm_run()
    return watch, trips


def rising(base: list[dict], start: int, temp_c: int | None = None, volts: float | None = None, length: int = 6) -> list[dict]:
    series = [dict(r) for r in base[:start]]
    for reading in base[start : start + length]:
        changed = dict(reading, temp=list(reading["temp"]))
        if temp_c is not None:
            changed["temp"][GRIPPER] = temp_c
        if volts is not None:
            changed["volts"] = volts
        series.append(changed)
    return series


def test_the_real_log_has_one_reading_spikes_that_would_stop_a_run():
    temps = np.array([r["temp"] for r in READINGS], float)
    volts = np.array([r["volts"] for r in READINGS])
    assert len(READINGS) == 1053
    assert temps[:, GRIPPER].max() == 43 and np.median(temps[:, GRIPPER]) == 36
    assert volts.min() == pytest.approx(10.6) and np.median(volts) == pytest.approx(11.8)
    watch, trips = watched(stop_at_c=40.0)
    for reading in READINGS:
        watch.on_health(raw(reading))
    assert [trip.reason for trip in trips] == ["heat"]
    assert trips[0].detail == "Motor 6 reached 43 °C"


def test_one_reading_spikes_no_longer_reach_the_watchdog():
    arm, motors = replayed(READINGS)
    watch, trips = watched(stop_at_c=40.0)
    seen = []
    for _ in READINGS:
        health = arm.read_health()
        seen.append(health)
        watch.on_health(health)
    assert motors.at == len(READINGS)
    assert trips == []
    assert max(max(h.temperature_c) for h in seen) <= 38.0
    assert min(min(h.voltage_v) for h in seen) == pytest.approx(11.8)


def test_one_reading_spikes_no_longer_fold_the_heat_calibration():
    arm, _ = replayed(READINGS)
    heat = HeatTest(arm, heat_plan(stop_at_c=40.0))
    for _ in READINGS:
        heat.tick(0.1)
    assert heat.phase == "warm" and heat.log.trip is None and heat.log.stopped_s is None
    assert max(max(t) for t in heat.log.temps_c) <= 38.0
    assert min(heat.log.voltage_v) == pytest.approx(11.8)


def test_without_the_steady_reading_the_same_log_folds_the_heat_calibration():
    heat = HeatTest(UnsteadyArm(READINGS), heat_plan(stop_at_c=40.0))
    while heat.phase == "warm" and heat.log.trip is None:
        heat.tick(0.1)
    assert len(heat.log.temps_c) == 41
    assert heat.log.temps_c[-1][GRIPPER] == 43.0


@pytest.mark.parametrize("start", [3, 40, 600])
def test_a_real_rise_to_the_stop_temperature_still_folds_within_three_readings(start):
    series = rising(READINGS, start, temp_c=41)
    arm, _ = replayed(series)
    heat = HeatTest(arm, heat_plan(stop_at_c=40.0))
    for _ in series:
        if heat.phase != "warm":
            break
        heat.tick(0.1)
    assert heat.phase == "cool"
    folded_at = len(heat.log.temps_c) - 1
    assert start <= folded_at < start + 3
    assert heat.log.temps_c[folded_at][GRIPPER] == 41.0


@pytest.mark.parametrize("start", [3, 181, 900])
def test_a_real_drop_in_the_supply_still_stops_the_run_within_three_readings(start):
    series = rising(READINGS, start, volts=10.2)
    arm, _ = replayed(series)
    watch, trips = watched(stop_at_c=60.0)
    for index in range(len(series)):
        watch.on_health(arm.read_health())
        if trips:
            break
    assert [trip.reason for trip in trips] == ["voltage"]
    assert start <= index < start + 3


def test_a_single_deep_dip_does_not_stop_the_run():
    series = [dict(r) for r in READINGS[:60]]
    series[30] = dict(series[30], volts=9.0)
    arm, _ = replayed(series)
    watch, trips = watched(stop_at_c=60.0)
    for _ in series:
        watch.on_health(arm.read_health())
    assert trips == []
