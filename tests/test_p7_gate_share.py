import pytest

from qurie.learn import gate
from qurie.learn.ppo import PPOConfig, Trainer
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

SHORT = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=1.0, stop_at_c=60.0)
SMALL = gate.GatePlan(worlds=12, batch=6, seed=3)


@pytest.fixture(scope="module")
def policy():
    return Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy


def test_the_gate_says_how_far_it_is_between_batches(policy):
    shares = []
    gate.run(policy, SHORT, so101.DEFAULT_SERVOS, SMALL, on_share=shares.append)
    assert len(shares) == 2 * SHORT.cycles
    assert shares == sorted(shares)
    assert shares[0] == pytest.approx(1 / (2 * SHORT.cycles))
    assert shares[SHORT.cycles - 1] == pytest.approx(0.5)
    assert shares[-1] == pytest.approx(1.0)


def test_the_session_shows_the_share(policy, settings, monkeypatch):
    from dataclasses import replace

    from qurie.robots import store
    from qurie.server.hub import Hub
    from qurie.server.session import Session

    quiet = replace(settings, agent="none")
    store.add(quiet, "so101")
    monkeypatch.setattr(gate, "GatePlan", lambda: SMALL)
    session = Session(quiet, Hub())
    seen = []
    original = session.changed

    def changed():
        seen.append(session.gate.get("share"))
        original()

    session.changed = changed
    try:
        session.spec = SHORT
        session._gate(session.job, policy)
        shares = [s for s in seen if s is not None]
        assert any(0.0 < s < 0.5 for s in shares)
        assert session.snapshot()["gate"]["share"] == pytest.approx(1.0)
    finally:
        session.close()
