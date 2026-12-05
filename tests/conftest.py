import pytest

from qurie.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(home=tmp_path / ".qurie", arm="sim", host="127.0.0.1", port=0, agree_motion=False)


TASK = "Lift a 200 g weight 6 times a minute for an hour. It must not overheat."


def free_port() -> int:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def running(settings, monkeypatch):
    import threading
    import time

    import uvicorn

    from qurie import client
    from qurie.robots import store
    from qurie.server.app import create_app

    monkeypatch.setenv("QURIE_HOME", str(settings.home))
    monkeypatch.setenv("QURIE_ARM", "sim")
    monkeypatch.setenv("QURIE_AGENT", "none")
    store.add(settings, "so101")
    port = free_port()
    token = "test-token-for-the-cli"
    server = uvicorn.Server(uvicorn.Config(create_app(settings, token), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    client.announce(settings, f"http://127.0.0.1:{port}", token)
    yield settings
    server.should_exit = True
    thread.join(timeout=10)
    client.forget(settings)
