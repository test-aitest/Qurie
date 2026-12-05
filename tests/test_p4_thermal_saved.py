import json
from dataclasses import replace

import pytest

from qurie.arm.sim_arm import SimArm
from qurie.heat import fit, plan, run
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import so101


@pytest.fixture(scope="module")
def checked():
    arm = SimArm(seed=3)
    heat = plan.make(cube_kg=0.203, cuts_at_c=70, max_warm_s=40 * 60)
    log = run.HeatTest(arm, heat).run_all()
    arm.close()
    cert = fit.certify(log, room_c=arm.room_c)
    assert cert.passed
    return cert, log


def test_a_passed_check_is_saved_and_loads_back(checked, tmp_path):
    cert, _ = checked
    path = tmp_path / "robot" / fit.THERMAL_FILE
    fit.save_thermal(path, cert)
    servos = fit.load_servos(path, so101.DEFAULT_SERVOS)
    assert servos[1].rth_k_per_w == pytest.approx(cert.motors[1].rth)
    assert servos[1].cth_j_per_k == pytest.approx(cert.motors[1].cth)
    assert servos == cert.servos(so101.DEFAULT_SERVOS)


def test_without_a_saved_check_the_defaults_stand(tmp_path):
    assert fit.load_servos(tmp_path / "missing.json", so101.DEFAULT_SERVOS) == so101.DEFAULT_SERVOS


def test_a_failed_check_is_never_saved_for_the_arm(checked, tmp_path):
    cert, _ = checked
    failed = replace(cert, passed=False)
    with pytest.raises(ValueError):
        fit.save_thermal(tmp_path / fit.THERMAL_FILE, failed)
    assert not (tmp_path / fit.THERMAL_FILE).exists()


def test_the_job_keeps_the_whole_check(checked, tmp_path):
    cert, log = checked
    path = tmp_path / "jobs" / "abc" / fit.HEAT_FILE
    fit.save_check(path, cert, log)
    data = json.loads(path.read_text())
    assert data["cert"]["passed"] is True
    assert len(data["log"]["times_s"]) == len(log.times_s)


def test_a_new_session_uses_the_saved_values(checked, settings):
    cert, _ = checked
    fit.save_thermal(settings.path("robot", fit.THERMAL_FILE), cert)
    session = Session(settings, Hub())
    try:
        assert session.servos == cert.servos(so101.DEFAULT_SERVOS)
        session.act("new", {})
        assert session.servos == cert.servos(so101.DEFAULT_SERVOS)
    finally:
        session.close()
