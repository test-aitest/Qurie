import time
from dataclasses import replace

import pytest
from conftest import TASK

from qurie.server.hub import Hub
from qurie.server.session import Session

HOT_RISE_C = 35.0


@pytest.fixture
def session(settings):
    made = Session(replace(settings, agent="none"), Hub())
    yield made
    made.close()


def wait_for(check, seconds: float = 60.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


def warm(session: Session) -> None:
    arm = session.arm
    with arm.lock:
        arm.data.act[arm.handles.temp] = HOT_RISE_C
    for _ in range(4):
        with session.lock:
            session._read_health()


def planned_warm(session: Session) -> dict:
    session.act("send", {"text": TASK})
    session.act("pick", {"robot": "so101"})
    warm(session)
    session.act("not_now", {})
    session.worker.join(timeout=120)
    return session.snapshot()


def test_a_warm_arm_does_not_make_a_feasible_task_refused(session):
    state = planned_warm(session)
    assert not state["error"] and state["crew"]["done"]
    assert max(session.arm_temps) >= 55.0
    assert state["spec"]["stop_at_c"] == 60.0
    assert state["spec"]["stop_reason"] == "Stops at 60 °C, 10 °C under the motors' own 70 °C cut-off"
    assert state["heat_plan"]["stop_reason"] == state["spec"]["stop_reason"]


def test_the_stop_line_stays_out_of_the_chat_before_heat_calibration(session):
    state = planned_warm(session)
    assert not any("°C" in line["text"] for line in state["setup"]["lines"])
    assert "stop" not in {line["key"] for line in state["setup"]["lines"]}


def test_heat_calibration_waits_for_the_arm_to_cool_then_starts(session):
    planned_warm(session)
    session.act("start_test", {})
    assert wait_for(lambda: session.snapshot()["cooling"] is not None, 20.0)
    cooling = session.snapshot()["cooling"]
    assert cooling["target_c"] == 50.0 and cooling["now_c"] > 50.0 and cooling["before"] == "heat calibration"
    assert cooling["text"].startswith("Waiting for the ") and cooling["text"].endswith(" to cool to 50 °C before heat calibration")
    assert session.heat is not None and not session.heat.started
    assert wait_for(lambda: session.heat is not None and session.heat.started, 90.0)
    assert session.snapshot()["cooling"] is None
    session.act("stop", {})
    session.worker.join(timeout=30)


def test_stop_interrupts_the_cooling_wait(session):
    planned_warm(session)
    session.act("start_test", {})
    assert wait_for(lambda: session.snapshot()["cooling"] is not None, 20.0)
    session.act("stop", {})
    session.worker.join(timeout=30)
    state = session.snapshot()
    assert state["stage"] == "tstopped" and state["cooling"] is None and session.heat is None


def test_the_sim_arm_cools_at_its_own_thermal_rate_while_resting(session):
    session._connect_arm()
    arm = session.arm
    with arm.lock:
        arm.data.act[arm.handles.temp] = HOT_RISE_C
    tau = float(arm.model.actuator_dynprm[arm.handles.actuators[1], 2] * arm.model.actuator_dynprm[arm.handles.actuators[1], 3])
    arm.cool(tau)
    assert arm.winding_c()[1] - arm.room_c == pytest.approx(HOT_RISE_C / 2.718281828, rel=0.01)
    assert not any(arm.torque_on)


def test_an_arm_still_held_by_its_motors_is_not_left_waiting_to_cool(session):
    planned_warm(session)
    session.arm.hold_pose(session.arm.read_radians())
    session.act("start_test", {})
    assert wait_for(lambda: session.heat is not None and session.heat.started, 30.0)
    session.act("stop", {})
    session.worker.join(timeout=30)
