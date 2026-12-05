from dataclasses import replace

import pytest

from qurie.robots import catalog, store
from qurie.server.hub import Hub
from qurie.server.session import Session


@pytest.mark.parametrize(
    ("words", "named"),
    [
        ("Make the Unitree Go2 lift a 200 g weight 6 times a minute for an hour.", "go2"),
        ("Have the G1 humanoid swing 200 g 20 times a minute for an hour.", "g1"),
        ("Use both ALOHA arms to lift 200 g 6 times a minute for an hour.", "aloha"),
        ("Lift a 200 g weight 6 times a minute for an hour.", None),
        ("Lift 200 g with the SO-101 6 times a minute for an hour.", None),
        ("Go 2 cm higher and lift 200 g in g10 mode.", None),
    ],
)
def test_requests_that_name_a_robot_other_than_the_so101_are_found(words, named):
    found = catalog.elsewhere(words)
    assert (found.id if found else None) == named


@pytest.mark.parametrize("agree", [True, False])
def test_a_request_for_another_robot_gets_a_plain_answer_that_only_the_so101_works(settings, agree):
    chosen = replace(settings, agent="none", agree_motion=agree)
    store.add(chosen, "so101")
    made = Session(chosen, Hub())
    try:
        made.act("send", {"text": "Make the Unitree Go2 lift a 200 g weight 6 times a minute for an hour."})
        made.worker.join(timeout=120)
        state = made.snapshot()
        assert state["error"] == "Only the SO-101 arm works today. Unitree Go2 has no motor or heat data in Qurie yet, so I can't plan or prove a task for it"
        assert state["heat_plan"] is None and made.spec is None
    finally:
        made.close()
