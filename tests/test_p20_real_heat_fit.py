import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from qurie.heat import fit, lab_import
from qurie.sim import so101

DATA = Path(__file__).parent / "data" / "real_swing60_200g.jsonl.gz"
SHOULDER, ELBOW = so101.JOINTS.index("shoulder_lift"), so101.JOINTS.index("elbow_flex")


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    folder = tmp_path_factory.mktemp("heat-lab") / "real-swing60-200g-1205"
    folder.mkdir()
    with gzip.open(DATA, "rt") as rows:
        (folder / lab_import.SAMPLES_FILE).write_text(rows.read())
    (folder / lab_import.SUMMARY_FILE).write_text(json.dumps({"program": "amplitude-60deg-200g"}) + "\n")
    thermal = folder.parent / "thermal.json"
    return lab_import.import_runs([folder], thermal), thermal


def replayed(found: lab_import.Imported, servos: tuple[so101.ServoThermal, ...], joint: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, temps, current, phase = fit.per_second(found.runs[0].log)
    motor = found.cert.motors[joint]
    servo = servos[joint]
    start = np.array(motor.start_c)
    predicted = fit.simulate_segments(servo.rth_k_per_w, servo.cth_j_per_k, current[:, joint], motor.room_c, [0], start)
    clean = ~fit.outliers(temps)
    return predicted[clean], temps[clean, joint], phase[clean]


def test_the_real_swing_fits_on_the_model_current_and_passes(imported):
    found, thermal = imported
    cert = found.cert
    assert cert.passed and found.saved == thermal
    assert {m.joint for m in cert.motors if m.fitted} == {"shoulder_lift", "elbow_flex"}
    for joint in (SHOULDER, ELBOW):
        assert not fit.at_bound(cert.motors[joint])
    saved = json.loads(thermal.read_text())
    assert saved["source"] == "real" and saved["current"] == "model" and saved["identified"] == list(fit.IDENTIFIED)


def test_the_values_loaded_for_the_twin_reproduce_the_whole_run_within_a_degree(imported):
    found, thermal = imported
    servos = fit.load_servos(thermal, so101.DEFAULT_SERVOS)
    for joint in (SHOULDER, ELBOW):
        predicted, measured, _ = replayed(found, servos, joint)
        rmse = float(np.sqrt(np.mean((predicted - measured) ** 2)))
        assert rmse < 1.0, (so101.JOINTS[joint], rmse)
        assert abs(predicted.max() - measured.max()) <= 1.5


def test_the_cooling_alone_gives_the_same_time_constant(imported):
    found, _ = imported
    _, temps, _, phase = fit.per_second(found.runs[0].log)
    cool = phase == "cool"
    for joint in (SHOULDER, ELBOW):
        motor = found.cert.motors[joint]
        alone = fit.fit_on(temps[cool, joint], np.zeros(int(cool.sum())), motor.room_c, np.ones(int(cool.sum()), bool), [0], motor.joint)
        assert alone.tau_s == pytest.approx(motor.tau_s, rel=0.15)


def test_the_heating_current_comes_from_the_motion_not_the_current_register(imported):
    found, _ = imported
    log = found.runs[0].log
    warm = np.array(log.phase) == "warm"
    model = np.sqrt(np.mean(np.array(log.current_a)[warm] ** 2, axis=0))
    assert model[SHOULDER] > 0.8 and model[ELBOW] > 0.5
    assert found.runs[0].load_kg == 0.2 and found.runs[0].room_c == 23.0
