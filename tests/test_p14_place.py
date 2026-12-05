from dataclasses import replace

from qurie.server.hub import Hub
from qurie.server.session import Session


def _snapshot(settings):
    session = Session(settings, Hub())
    try:
        return session.snapshot()
    finally:
        session.close()


def test_a_qurie_on_this_computer_says_mac(settings):
    state = _snapshot(replace(settings, agent="none"))
    assert state["host"] == "mac"
    assert state["learn"]["where"] == "mac" and state["learn"]["worlds"] == 64


def test_a_served_qurie_says_cloud_and_how_many_arms_learn(settings):
    for login in ("open", "workos"):
        state = _snapshot(replace(settings, agent="none", login=login, compute="gpu"))
        assert state["host"] == "cloud"
        assert state["learn"]["where"] == "gpu" and state["learn"]["worlds"] == 8192
