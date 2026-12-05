import json

import pytest

from qurie.learn import gate
from qurie.learn.ppo import PPOConfig, Trainer
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

SHORT = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=5.0, stop_at_c=60.0)
SMALL = gate.GatePlan(worlds=24, batch=8, seed=3)


@pytest.fixture(scope="module")
def policy():
    return Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy


@pytest.mark.parametrize(
    ("held", "of", "reached", "passed"),
    [(1000, 1000, False, True), (990, 1000, False, True), (989, 1000, False, False), (1000, 1000, True, False), (24, 24, False, True), (23, 24, False, False)],
)
def test_the_verdict_needs_99_percent_and_no_world_at_the_stop(held, of, reached, passed):
    assert gate.verdict(held, of, reached) is passed


def test_the_gate_counts_every_world_and_is_repeatable(policy):
    seen = []
    first = gate.run(policy, SHORT, so101.DEFAULT_SERVOS, SMALL, on_progress=lambda done, of: seen.append((done, of)))
    second = gate.run(policy, SHORT, so101.DEFAULT_SERVOS, SMALL)
    assert first.of == 24
    assert first.held + first.stopped + first.missed == first.of
    assert seen == [(8, 24), (16, 24), (24, 24)]
    assert (first.held, first.stopped, first.missed, first.peak_c) == (second.held, second.stopped, second.missed, second.peak_c)
    assert 20.0 <= first.hottest_room_c <= 32.0
    assert first.passed == gate.verdict(first.held, first.of, first.peak_c >= SHORT.stop_at_c)


def test_stopping_the_gate_returns_nothing(policy):
    assert gate.run(policy, SHORT, so101.DEFAULT_SERVOS, SMALL, should_stop=lambda: True) is None


def test_the_prediction_follows_the_nominal_world(policy):
    prediction = gate.predict(policy, SHORT, so101.DEFAULT_SERVOS, room_c=25.0)
    assert len(prediction.times_s) == len(prediction.shoulder_c) == SHORT.cycles + 1
    assert prediction.times_s[0] == 0.0 and prediction.times_s[-1] == pytest.approx(SHORT.minutes * 60.0)
    assert prediction.shoulder_c[0] == pytest.approx(25.0, abs=0.01)
    assert prediction.peak_c == pytest.approx(max(prediction.shoulder_c))
    assert prediction.band_c == gate.BAND_C


def test_the_prediction_is_sealed_before_the_run(policy, tmp_path):
    prediction = gate.predict(policy, SHORT, so101.DEFAULT_SERVOS, room_c=25.0)
    path = tmp_path / "jobs" / "abc" / gate.PREDICTION_FILE
    sealed = gate.seal(path, prediction)
    assert len(sealed) == 64
    assert gate.open_sealed(path) == prediction
    data = json.loads(path.read_text())
    data["prediction"]["peak_c"] = 10.0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        gate.open_sealed(path)


def test_the_session_gates_seals_and_gets_ready(policy, settings, monkeypatch):
    from dataclasses import replace

    from qurie.robots import store
    from qurie.server.hub import Hub
    from qurie.server.session import Session

    quiet = replace(settings, agent="none")
    store.add(quiet, "so101")
    monkeypatch.setattr(gate, "GatePlan", lambda: SMALL)
    session = Session(quiet, Hub())
    try:
        session.spec = SHORT
        session._gate(session.job, policy)
        state = session.snapshot()
        assert state["stage"] == "ready"
        assert state["gate"]["done"] == state["gate"]["of"] == 24
        result = state["gate"]["result"]
        assert result["held"] + result["stopped"] + result["missed"] == 24
        prediction = state["gate"]["prediction"]
        assert prediction["band_c"] == gate.BAND_C
        assert prediction["series"][0][0] == 0.0
        folder = quiet.path("jobs", session.job)
        assert gate.open_sealed(folder / gate.PREDICTION_FILE).peak_c == prediction["peak_c"]
        assert json.loads((folder / gate.GATE_FILE).read_text())["held"] == result["held"]
        assert len(state["gate"]["sha256"]) == 64
    finally:
        session.close()
