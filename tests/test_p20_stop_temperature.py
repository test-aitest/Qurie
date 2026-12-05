from dataclasses import replace

import numpy as np
import pytest
from conftest import TASK

from qurie import live
from qurie.arm import preflight, quirks
from qurie.arm.families import FEETECH_STS
from qurie.heat.run import HeatTest
from qurie.learn import gate
from qurie.learn.ppo import PPOConfig, Trainer
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

LOSS = quirks.SO101_REAL.torque_loss_per_c
CUTS_C = 70.0
START_C = 29.0


def stop_for(kg: float, carry: bool, loss: float = LOSS) -> preflight.Stop:
    facts = preflight.TaskFacts(task.Spec(cube_kg=kg, carry=carry), FEETECH_STS)
    paths = [(preflight.task_path(facts), preflight.TASK_STEP_S)]
    return preflight.choose_stop(paths, kg, CUTS_C, loss, START_C, FEETECH_STS.rated_nm)


def test_200_g_carried_in_the_air_stops_near_55_degrees_because_the_shoulder_weakens():
    found = stop_for(0.2, carry=True)
    assert found.stop_c == 54.0 and not found.refused
    assert found.reason == "Stops at 54 °C: above that the shoulder gets too weak to carry 200 g"
    assert found.share == pytest.approx(0.443, abs=0.005)
    assert found.share / preflight.available_share(found.stop_c, LOSS) <= preflight.FORCE_SHARE
    assert found.share / preflight.available_share(found.stop_c + 1, LOSS) > preflight.FORCE_SHARE


def test_200_g_on_the_desk_gets_its_own_lower_stop():
    found = stop_for(0.2, carry=False)
    assert found.stop_c == 40.0 and found.share == pytest.approx(0.581, abs=0.005)
    assert found.reason == "Stops at 40 °C: above that the shoulder gets too weak to carry 200 g"


def test_a_light_task_keeps_ten_degrees_under_the_cut_off():
    found = stop_for(0.1, carry=True)
    assert found.stop_c == CUTS_C - 10.0
    assert found.reason == "Stops at 60 °C, 10 °C under the motors' own 70 °C cut-off"
    assert stop_for(0.2, carry=False, loss=0.0).stop_c == CUTS_C - 10.0


def test_a_task_too_heavy_to_warm_up_is_refused_with_a_lighter_suggestion():
    found = stop_for(0.5, carry=True)
    assert found.refused == "The 500 g weight needs 76% of the shoulder's torque even when cool, so the motors cannot warm at all. Try 340 g or a closer reach"
    near = stop_for(0.3, carry=False)
    assert near.refused.startswith("The 300 g weight needs 69% of the shoulder's torque even when cool, so the motors could only warm to 30 °C, less than 10 °C above their 29 °C start.")


@pytest.fixture
def session(settings, monkeypatch):
    made = Session(replace(settings, agent="none"), Hub())
    monkeypatch.setattr(made, "_stop_loss", lambda: LOSS)
    yield made
    made.close()


def test_every_consumer_reads_the_one_stop_set_at_planning(session):
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    session.act("attach", {"grams": 200})
    session.act("not_now", {})
    session.worker.join(timeout=120)
    state = session.snapshot()
    stop = session.spec.stop_at_c
    assert session.spec.carry and stop == 54.0
    assert state["spec"]["stop_at_c"] == stop and state["spec"]["stop_reason"] == "Stops at 54 °C: above that the shoulder gets too weak to carry 200 g"
    assert "stop" not in {line["key"] for line in state["setup"]["lines"]}
    assert state["heat_plan"]["stop_reason"] == state["spec"]["stop_reason"]
    assert session.heat_plan.stop_at_c == stop and state["heat_plan"]["stop_at_c"] == stop
    assert HeatTest(session.arm, session.heat_plan).watchdog.stop_at_c == stop
    cutoff = preflight.run(preflight.Facts(session.arm, stop_at_c=session.spec.stop_at_c), (preflight.RUN,), (preflight.CUTOFF,)).checks[0]
    assert cutoff.reason == "The 54 °C stop leaves 16 °C below the motors' own 70 °C cut-off"
    policy = Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy
    short = replace(session.spec, minutes=1.0)
    prediction = gate.predict(policy, short, so101.DEFAULT_SERVOS, room_c=25.0)
    run = live.LiveRun(session.arm, policy, short, so101.DEFAULT_SERVOS, prediction)
    try:
        assert run.watchdog.stop_at_c == stop and run.spec.stop_at_c == stop
        obs = run.twin.observe()
        assert np.isfinite(obs).all()
    finally:
        run.close()
