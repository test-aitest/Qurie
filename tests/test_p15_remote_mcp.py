import threading
import time
from dataclasses import replace

import anyio
import httpx2
import pytest
import uvicorn
from conftest import TASK, free_port
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from test_p9_mcp import text_of

from qurie.mcp_server import STATUS_WAIT_S
from qurie.robots import store
from qurie.server.app import create_app

TOKEN = "launch-token-for-remote-mcp"


@pytest.fixture
def serve(settings):
    servers = []

    def start(login: str) -> tuple[str, object]:
        chosen = replace(settings, login=login, agent="none")
        store.add(chosen, "so101")
        app = create_app(chosen, TOKEN)
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        servers.append((server, thread))
        return f"http://127.0.0.1:{port}", app

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=10)


async def session_calls(url: str, calls: list[tuple[str, dict]], headers: dict | None = None):
    async with (
        httpx2.AsyncClient(headers=headers or {}, timeout=httpx2.Timeout(120.0)) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        names = {tool.name for tool in (await session.list_tools()).tools}
        results = [await session.call_tool(name, arguments) for name, arguments in calls]
        return names, results


def test_the_cloud_url_serves_mcp_with_no_key_in_open_mode(serve):
    url, _ = serve("open")
    names, (status,) = anyio.run(session_calls, url, [("qurie_status", {})])
    assert {"qurie_status", "qurie_task", "qurie_memory", "qurie_try_fix"} <= names
    assert not status.is_error, text_of(status)
    assert "Nothing planned yet." in text_of(status)


def test_each_remote_agent_gets_its_own_work_and_keeps_it_for_the_session(serve):
    url, app = serve("open")
    _, (task, again) = anyio.run(session_calls, url, [("qurie_task", {"text": TASK, "wait": True}), ("qurie_status", {})])
    assert not task.is_error, text_of(task)
    assert "200 g" in text_of(task) and "200 g" in text_of(again)
    _, (other,) = anyio.run(session_calls, url, [("qurie_status", {})])
    assert "Nothing planned yet." in text_of(other)
    browser = TestClient(app)
    browser.get("/")
    assert browser.get("/api/state").json()["request"] == ""
    homes = {room.session.settings.home for room in app.state.rooms.rooms.values()}
    assert len(homes) == 3


def test_status_can_wait_a_little_for_something_new(serve):
    url, _ = serve("open")
    started = time.monotonic()
    _, (status,) = anyio.run(session_calls, url, [("qurie_status", {"wait_s": 1.0})])
    assert not status.is_error
    assert 0.9 <= time.monotonic() - started < STATUS_WAIT_S
    _, (capped,) = anyio.run(session_calls, url, [("qurie_status", {"wait_s": 500})])
    assert capped.is_error


def test_on_this_computer_mcp_needs_the_launch_token_and_shares_the_screen_work(serve):
    url, _ = serve("local")
    refused = httpx2.post(f"{url}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Accept": "application/json, text/event-stream"})
    assert refused.status_code == 401
    wrong = httpx2.post(f"{url}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Authorization": "Bearer nope", "Accept": "application/json, text/event-stream"})
    assert wrong.status_code == 401
    _, (task,) = anyio.run(session_calls, url, [("qurie_task", {"text": TASK, "wait": True})], {"Authorization": f"Bearer {TOKEN}"})
    assert not task.is_error, text_of(task)
    state = httpx2.get(f"{url}/api/state", headers={"Authorization": f"Bearer {TOKEN}"}).json()
    assert state["spec"]["cube_g"] == 200
    assert state["busy"] in (True, False)


def test_memory_answers_over_http_for_the_room(serve):
    url, _ = serve("local")
    memory = httpx2.get(f"{url}/api/memory", headers={"Authorization": f"Bearer {TOKEN}"})
    assert memory.status_code == 200
    assert memory.json()["lines"] == ["Qurie remembers nothing about the sim arm yet. It starts with the first heat calibration."]
    assert httpx2.get(f"{url}/api/memory").status_code == 401


def test_with_workos_sign_in_there_is_no_mcp_yet(settings):
    app = create_app(replace(settings, login="workos"), TOKEN)
    assert not any(getattr(route, "path", "") == "/mcp" for route in app.router.routes)
