from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session


def test_a_saved_robot_shows_as_soon_as_the_workspace_opens(settings):
    store.add(settings, "so101")
    made = Session(settings, Hub())
    try:
        assert made.snapshot()["robot"]["name"]
    finally:
        made.close()


def test_with_no_robot_saved_there_is_none(settings):
    made = Session(settings, Hub())
    try:
        assert made.snapshot()["robot"] is None
    finally:
        made.close()
