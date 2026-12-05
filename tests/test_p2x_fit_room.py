import json

import numpy as np
import pytest

from qurie.heat import fit
from qurie.heat.run import HeatLog

ROOM_C, RTH, CTH = 31.0, 11.0, 66.0


def ten_hertz_log(spikes: bool = True, cool_s: float = 1200.0) -> HeatLog:
    rng = np.random.default_rng(0)
    times = np.arange(0, 1200 + cool_s, 0.1)
    amps = np.where(times < 1200, 1.0 + 0.3 * np.sin(times * 3), 0.02)
    shoulder = fit.simulate(RTH, CTH, amps, ROOM_C, ROOM_C + 2.0, dt=0.1)
    log = HeatLog()
    for at, temp, current in zip(times, shoulder, amps, strict=True):
        read = float(np.round(temp)) + (5.0 if spikes and rng.random() < 0.002 else 0.0)
        log.times_s.append(float(at))
        log.temps_c.append([ROOM_C + 2, read, ROOM_C + 1, ROOM_C, ROOM_C, ROOM_C])
        log.current_a.append([0.0, float(current), 0.0, 0.0, 0.0, 0.0])
        log.voltage_v.append(12.0)
        log.phase.append("move" if at < 30 else "warm" if at < 1200 else "cool")
    return log


def test_the_room_temperature_is_fitted_from_the_cooling_when_nobody_measured_it():
    cert = fit.certify(ten_hertz_log())
    shoulder = cert.motors[1]
    assert cert.passed
    assert cert.room_c == pytest.approx(ROOM_C, abs=0.3)
    assert shoulder.rth == pytest.approx(RTH, rel=0.03)
    assert shoulder.cth == pytest.approx(CTH, rel=0.03)


def test_a_wrong_fixed_room_guess_would_have_failed_the_same_log():
    assert not fit.certify(ten_hertz_log(), room_c=25.0).passed


def test_motors_that_barely_warmed_keep_the_typical_values_and_are_named():
    cert = fit.certify(ten_hertz_log())
    assert cert.generic == ["shoulder_pan", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    assert [m.fitted for m in cert.motors] == [False, True, False, False, False, False]


def test_moves_are_kept_and_the_seconds_are_binned():
    log = ten_hertz_log(spikes=False)
    times, _, current, phase = fit.per_second(log)
    assert len(times) == 2400 and times[1] - times[0] == 1.0
    assert "move" in set(phase)
    assert current[100, 1] == pytest.approx(np.sqrt(np.mean(np.array(log.current_a[1000:1010])[:, 1] ** 2)))


def test_a_one_second_spike_is_left_out_of_the_fit():
    temps = np.full((10, 6), 40.0)
    temps[4, 1] = 46.0
    assert list(np.flatnonzero(fit.outliers(temps))) == [4]


def test_fit_motor_also_fits_the_room_when_its_window_holds_enough_cooling():
    t = np.arange(0, 3000.0)
    current = np.where(t < 900, 1.0, 0.02)
    temps = fit.simulate(RTH, CTH, current, ROOM_C, ROOM_C)
    found = fit.fit_motor(t, temps, current, share=0.6)
    assert found.room_c == pytest.approx(ROOM_C, abs=0.2)
    assert found.rth == pytest.approx(RTH, rel=0.03)


def test_saved_heat_values_say_where_they_came_from(tmp_path):
    cert = fit.certify(ten_hertz_log())
    path = tmp_path / "thermal.json"
    fit.save_thermal(path, cert, source="real", port="/dev/cu.usbmodem1")
    saved = json.loads(path.read_text())
    assert saved["source"] == "real" and saved["port"] == "/dev/cu.usbmodem1"
    assert saved["saved_at"] and saved["room_c"] == cert.room_c
