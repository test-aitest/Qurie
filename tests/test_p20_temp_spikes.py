import json
from pathlib import Path

import numpy as np
import pytest

from qurie.arm import sts
from qurie.arm.arm import Arm, PlausibleTemps
from qurie.arm.bus import BusError, StsBus
from qurie.arm.calibration import Calibration
from qurie.arm.families import FEETECH_STS
from qurie.arm.guard import HOT_S, Trip, Watchdog
from qurie.arm.types import Health

ROWS = [json.loads(line) for line in (Path(__file__).parent / "data" / "real_swing_temps.jsonl").read_text().splitlines()]
SHOULDER = 1
STOP_C = 55.0
READ_S = 0.1


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class ReplayedBus:
    def __init__(self, rows: list[dict], clock: Clock):
        self.rows = rows
        self.clock = clock
        self.at = 0

    def _status(self, motor: int, params: bytes) -> bytes:
        body = bytes([motor, len(params) + 2, 0]) + params
        return sts.HEADER + body + bytes([sts.checksum(body)])

    def _present(self, motor: int, row: dict) -> bytes:
        block = bytearray(sts.PRESENT_LENGTH)
        block[0:2] = (2048).to_bytes(2, "little")
        block[6] = round(row["volts"] * 10)
        block[7] = row["temp"][motor - 1]
        return bytes(block)

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        instruction, params = packet[4], packet[5:-1]
        if instruction == sts.SYNC_WRITE:
            return []
        motors = list(params[2:])
        row = self.rows[self.at]
        self.at += 1
        self.clock.now = row["t"]
        return [self._status(m, self._present(m, row)) for m in motors]

    def close(self) -> None:
        pass


class Still:
    def hold(self) -> None:
        pass


def replay(rows: list[dict], hot_s: float) -> tuple[list[list[float]], list[Trip], list[float]]:
    clock = Clock()
    arm = Arm(StsBus(ReplayedBus(rows, clock)), Calibration.centered(), clock=clock)
    trips: list[Trip] = []
    watch = Watchdog(Still(), trips.append, stop_at_c=STOP_C, clock=clock, hot_s=hot_s)
    watch.arm_run()
    seen, when = [], []
    for _ in rows:
        health = arm.read_health()
        seen.append(health.temperature_c)
        when.append(clock.now)
        watch.on_health(health)
        if trips:
            break
    return seen, trips, when


def trend(rows: list[dict], joint: int, half_s: float = 15.0) -> np.ndarray:
    times = np.array([row["t"] for row in rows])
    temps = np.array([row["temp"][joint] for row in rows], float)
    return np.array([np.median(temps[(times >= t - half_s) & (times <= t + half_s)]) for t in times])


def test_the_real_log_has_spikes_on_motors_two_to_six_that_a_median_of_three_let_through():
    temps = np.array([row["temp"] for row in ROWS], float)
    base = np.array([np.median(temps[max(0, i - 10) : i + 11], axis=0) for i in range(len(temps))])
    spikes = (temps - base >= 3).sum(axis=0)
    assert spikes[0] == 0 and spikes[1:].min() >= 25
    last = temps[-3:, SHOULDER]
    assert last.tolist() == [54.0, 66.0, 83.0] and np.median(last) > STOP_C


def test_replaying_the_real_log_through_the_arm_never_stops_at_55_and_keeps_the_shoulder_on_its_trend():
    seen, trips, _ = replay(ROWS, HOT_S)
    assert trips == []
    shoulder = np.array(seen)[:, SHOULDER]
    truth = trend(ROWS, SHOULDER)
    assert truth.max() == 54.0
    assert truth.max() - 1.0 <= shoulder.max() <= truth.max() + 1.0
    assert np.abs(shoulder - truth).max() <= 2.0
    filtered = np.array(seen)
    raw = np.array([row["temp"] for row in ROWS], float)
    assert (raw - filtered).max() >= 25.0
    assert np.abs(filtered[100:] - np.array([trend(ROWS, j) for j in range(6)]).T[100:]).max() <= 2.0


def rising(rate_c_per_s: float, start_c: float = 50.0, seconds: float = 60.0, spike_every: int = 37) -> list[dict]:
    rows = []
    for index in range(round(seconds / READ_S)):
        t = index * READ_S
        temp = [30, int(np.floor(start_c + rate_c_per_s * t)), 35, 30, 30, 30]
        if index % spike_every == spike_every - 1:
            temp[SHOULDER] += 40
            temp[4] += 25
        rows.append({"t": t, "temp": temp, "volts": 12.0})
    return rows


@pytest.mark.parametrize("rate", [FEETECH_STS.max_rise_c_per_s, 0.05])
def test_a_true_rise_past_the_stop_still_stops_within_the_stated_delay(rate):
    crossed = (STOP_C - 50.0) / rate
    rows = rising(rate, seconds=crossed + 10.0)
    _, trips, when = replay(rows, HOT_S)
    assert [trip.reason for trip in trips] == ["heat"]
    assert trips[0].detail.startswith("Motor 2 reached 5")
    assert crossed + HOT_S - READ_S <= when[-1] <= crossed + HOT_S + 2 * READ_S


def test_a_jump_the_motor_cannot_make_is_held_until_it_repeats():
    clock = Clock()
    temps = PlausibleTemps(1, FEETECH_STS.sensor_step_c, FEETECH_STS.max_rise_c_per_s, clock)

    def read(value: float) -> float:
        clock.now += READ_S
        return temps.add([value])[0]

    assert [read(v) for v in (29, 29, 29)] == [29, 29, 29]
    assert [read(v) for v in (90, 29, 30, 67, 30)] == [29, 29, 30, 30, 30]
    assert [read(v) for v in (54, 54, 54, 66, 83, 54)] == [30, 30, 54, 54, 54, 54]


def test_the_fastest_plausible_rise_comes_from_the_motor_model():
    assert 0.5 <= FEETECH_STS.max_rise_c_per_s <= 1.0
    assert FEETECH_STS.sensor_step_c == 1.0


def test_the_watchdog_waits_for_the_stop_temperature_to_last():
    clock = Clock()
    trips: list[Trip] = []
    watch = Watchdog(Still(), trips.append, stop_at_c=STOP_C, clock=clock, hot_s=HOT_S)
    watch.arm_run()
    hot = Health(temperature_c=[30.0, 56.0, 30, 30, 30, 30], voltage_v=[12.0] * 6, current_a=[0.0] * 6, load_pct=[0.0] * 6, status_bits=[0] * 6)
    cool = Health(temperature_c=[30.0, 54.0, 30, 30, 30, 30], voltage_v=[12.0] * 6, current_a=[0.0] * 6, load_pct=[0.0] * 6, status_bits=[0] * 6)
    for health in (hot, cool, hot):
        clock.now += 1.5
        watch.on_health(health)
    assert trips == []
    clock.now += HOT_S
    watch.on_health(hot)
    assert [trip.reason for trip in trips] == ["heat"]


class StrayBus:
    def __init__(self, reply_id: int, length: int):
        self.reply_id = reply_id
        self.length = length

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        body = bytes([self.reply_id, self.length + 2, 0]) + bytes(self.length)
        return [sts.HEADER + body + bytes([sts.checksum(body)])]

    def close(self) -> None:
        pass


@pytest.mark.parametrize(("reply_id", "length"), [(2, 2), (1, 3)])
def test_a_reply_from_the_wrong_motor_or_of_the_wrong_length_is_refused(reply_id, length):
    with pytest.raises(BusError):
        StsBus(StrayBus(reply_id, length)).sync_read([1], sts.PRESENT, 2)
