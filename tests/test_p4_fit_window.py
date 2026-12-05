import numpy as np

from qurie.heat import fit
from qurie.heat.run import HeatLog


def short_warm_log(warm_s=300, cool_s=1200, rth=11.0, cth=66.0, room=25.0, amps=1.2):
    times = np.arange(warm_s + cool_s, dtype=float)
    current = np.where(times < warm_s, amps, 0.05)
    shoulder = fit.simulate(rth, cth, current, room, room)
    log = HeatLog()
    for t, c, a in zip(times, shoulder, current):
        log.times_s.append(float(t))
        log.temps_c.append([room, float(np.round(c)), room, room, room, room])
        log.current_a.append([0.0, float(a), 0.0, 0.0, 0.0, 0.0])
        log.voltage_v.append(12.0)
        log.phase.append("warm" if t < warm_s else "cool")
    log.stopped_s = float(warm_s)
    return log


def test_fit_keeps_part_of_a_short_warm_up_to_check_against():
    log = short_warm_log()
    cert = fit.certify(log, room_c=25.0)
    assert cert.fit_until_s < log.stopped_s
    assert cert.warm_samples > 0 and cert.cool_samples > 0
    assert cert.passed


def test_nothing_left_to_check_against_does_not_pass():
    log = short_warm_log(warm_s=8)
    cert = fit.certify(log, room_c=25.0)
    assert not cert.passed
