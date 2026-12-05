from dataclasses import replace

import pytest

from qurie import doctor
from qurie.learn.cloud import CloudCoach
from qurie.learn.coach import Coach
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.settings import Settings
from qurie.sim import task


def test_compute_comes_from_qurie_compute(tmp_path, monkeypatch):
    monkeypatch.delenv("QURIE_COMPUTE", raising=False)
    assert Settings.from_env(tmp_path).compute == "mac"
    monkeypatch.setenv("QURIE_COMPUTE", "gpu")
    assert Settings.from_env(tmp_path).compute == "gpu"
    monkeypatch.setenv("QURIE_COMPUTE", "tpu")
    with pytest.raises(ValueError, match="QURIE_COMPUTE"):
        Settings.from_env(tmp_path)


@pytest.mark.parametrize(("compute", "kind", "worlds"), [("mac", Coach, 64), ("gpu", CloudCoach, 8192)])
def test_session_learns_where_the_setting_says(settings, compute, kind, worlds):
    session = Session(replace(settings, compute=compute), Hub())
    session.spec = task.Spec()
    coach = session._new_coach(lambda kind, data: None, lambda: False)
    assert type(coach) is kind
    assert coach.plan.worlds == worlds
    learn = session.snapshot()["learn"]
    assert learn["where"] == compute
    assert learn["worlds"] == worlds
    coach.close()
    session.close()


def test_doctor_says_where_learning_runs(settings, monkeypatch):
    row = doctor._cloud(settings)
    assert row.status == "ok"
    assert "this Mac" in row.detail
    monkeypatch.setattr(doctor, "_modal_signed_in", lambda: False)
    row = doctor._cloud(replace(settings, compute="gpu"))
    assert row.status == "fail"
    assert "modal setup" in row.detail
    monkeypatch.setattr(doctor, "_modal_signed_in", lambda: True)
    row = doctor._cloud(replace(settings, compute="gpu"))
    assert row.status == "ok"
    assert "L40S" in row.detail
