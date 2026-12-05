import numpy as np
import pytest

from qurie.arm.sim_arm import SimArm
from qurie.crew import reader
from qurie.heat import fit, plan, run
from qurie.sim import so101


def test_reader_turns_the_sentence_into_a_spec():
    spec = reader.read("Lift a 200 g weight 6 times a minute for an hour. It must not overheat.", cuts_at_c=70)
    assert spec.cube_kg == pytest.approx(0.2)
    assert spec.cycle_s == pytest.approx(10.0)
    assert spec.minutes == pytest.approx(60.0)
    assert spec.stop_at_c == pytest.approx(60.0)


@pytest.mark.parametrize(
    "text,grams,cycle,minutes",
    [
        ("lift 300g 4 times per minute for 30 minutes", 300, 15.0, 30),
        ("Pick up a 0.25 kg cube every 12 seconds for 2 hours", 250, 12.0, 120),
        ("lift 150 grams ten times a minute for 45 min", 150, 6.0, 45),
    ],
)
def test_reader_handles_common_wordings(text, grams, cycle, minutes):
    spec = reader.read(text, cuts_at_c=70)
    assert spec.cube_kg == pytest.approx(grams / 1000)
    assert spec.cycle_s == pytest.approx(cycle)
    assert spec.minutes == pytest.approx(minutes)


def test_reader_refuses_what_it_cannot_read():
    with pytest.raises(reader.NotUnderstood):
        reader.read("make it nice", cuts_at_c=70)


def test_heat_plan_stops_ten_below_the_cut_and_loads_the_shoulder_near_half():
    heat = plan.make(cube_kg=0.203, cuts_at_c=70)
    assert heat.stop_at_c == 60
    assert 0.4 <= heat.shoulder_share <= 0.6
    assert heat.cool_s == 20 * 60


def test_fit_recovers_known_values_from_a_clean_log():
    truth_rth, truth_cth = 11.0, 66.0
    t = np.arange(0, 3000.0)
    current = np.where(t < 1800, 1.0, 0.02)
    temps = fit.simulate(truth_rth, truth_cth, current, room_c=25.0, start_c=25.0)
    result = fit.fit_motor(t, temps, current, room_c=25.0, share=0.4)
    assert result.rth == pytest.approx(truth_rth, rel=0.03)
    assert result.cth == pytest.approx(truth_cth, rel=0.03)
    assert result.rmse_c < 0.2


@pytest.fixture(scope="module")
def sim_log():
    arm = SimArm(seed=3)
    heat = plan.make(cube_kg=0.203, cuts_at_c=70, max_warm_s=40 * 60)
    log = run.HeatTest(arm, heat).run_all()
    arm.close()
    return arm, heat, log


def test_heat_test_on_the_sim_arm_warms_to_the_stop_then_cools(sim_log):
    arm, heat, log = sim_log
    peak = max(max(row) for row in log.temps_c)
    assert heat.stop_at_c <= peak <= heat.stop_at_c + 1
    assert log.phase[-1] == "cool"
    assert log.temps_c[-1][1] < peak - 10
    assert all(float(v).is_integer() for v in log.temps_c[5])


def test_certificate_passes_and_finds_the_sim_arms_true_values(sim_log):
    arm, heat, log = sim_log
    cert = fit.certify(log, room_c=arm.room_c)
    assert cert.passed
    shoulder = cert.motors[1]
    assert shoulder.fitted
    truth = arm.servos[1]
    assert shoulder.rth == pytest.approx(truth.rth_k_per_w, rel=0.1)
    assert cert.warm_rmse_c <= 1.0 and cert.warm_max_c <= 2.0
    servos = cert.servos(so101.DEFAULT_SERVOS)
    assert servos[1].rth_k_per_w == pytest.approx(shoulder.rth)
