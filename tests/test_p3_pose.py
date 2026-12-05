import time

import numpy as np

from qurie.server.session import MATCH_POSE, Session


class QuietHub:
    def __init__(self):
        self.states = []

    def publish(self, message):
        if message.get("type") == "state":
            self.states.append(message["state"])

    def publish_bytes(self, blob):
        pass


def wait_for(check, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return False


def test_session_publishes_its_first_state_without_any_action(settings):
    hub = QuietHub()
    Session(settings, hub)
    assert hub.states and hub.states[0]["stage"] == "home"


def test_sim_arm_glides_into_the_picture_pose_when_brought_in(settings):
    hub = QuietHub()
    session = Session(settings, hub)
    session.act("send", {"text": "Lift a 200 g weight 6 times a minute for an hour."})
    session.act("pick", {"robot": "so101"})
    start = session.arm.read_radians()
    session.act("bring_in", {})
    assert session.stage == "pose"
    halfway = []
    assert wait_for(lambda: halfway.append(session.arm.read_radians()) or np.max(np.abs(halfway[-1][:5] - MATCH_POSE[:5])) < 0.05, 6.0)
    moved = [np.max(np.abs(q[:5] - start[:5])) for q in halfway]
    assert any(0.05 < m < np.max(np.abs(MATCH_POSE[:5] - start[:5])) - 0.05 for m in moved)


def test_found_arm_reports_its_supply_and_temperature(settings):
    hub = QuietHub()
    session = Session(settings, hub)
    session.act("send", {"text": "Lift a 200 g weight 6 times a minute for an hour."})
    session.act("pick", {"robot": "so101"})
    arm = session.snapshot()["arm"]
    assert arm["motors"] == 6
    assert 11.4 <= arm["volts"] <= 12.6
    assert 15 <= arm["temp_c"] <= 40


def test_not_now_skips_bringing_the_arm_in_and_plans_in_the_sim(settings):
    hub = QuietHub()
    session = Session(settings, hub)
    session.act("send", {"text": "Lift a 200 g weight 6 times a minute for an hour."})
    session.act("pick", {"robot": "so101"})
    session.act("not_now", {})
    assert wait_for(lambda: session.snapshot()["heat_plan"] is not None, 10.0)
    assert session.snapshot()["stage"] == "plan"
