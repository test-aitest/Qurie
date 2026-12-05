from dataclasses import replace

from test_p3_pose import QuietHub

from qurie.server.session import Session


def brought_in(settings):
    session = Session(replace(settings, agent="none"), QuietHub())
    session.act("send", {"text": "Lift a 200 g weight 6 times a minute for an hour."})
    session.act("pick", {"robot": "so101"})
    session.act("bring_in", {})
    return session


def test_a_matched_pose_keeps_how_close_it_was(settings):
    session = brought_in(settings)
    try:
        session.act("use_arm", {"within_deg": 0.84})
        state = session.snapshot()
        assert state["stage"] == "mirror"
        assert state["pose_deg"] == 0.8
    finally:
        session.close()


def test_skipping_the_pose_says_nothing_was_matched(settings):
    session = brought_in(settings)
    try:
        session.act("use_arm", {})
        assert session.snapshot()["pose_deg"] is None
        session.act("use_arm", {"within_deg": "a lot"})
        assert session.snapshot()["pose_deg"] is None
    finally:
        session.close()


def test_a_new_task_forgets_the_pose(settings):
    session = brought_in(settings)
    try:
        session.act("use_arm", {"within_deg": 1.2})
        session.act("new", {})
        assert session.snapshot()["pose_deg"] is None
    finally:
        session.close()
