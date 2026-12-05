import time

from fastapi.testclient import TestClient

from qurie import doctor
from qurie.server.app import create_app


def test_doctor_runs_every_check_in_table_order_within_a_second(settings):
    started = time.perf_counter()
    rows = doctor.run(settings)
    elapsed = time.perf_counter() - started
    assert [row.name for row in rows] == [name for name, _ in doctor.CHECKS]
    assert elapsed < 1.0
    by_name = {row.name: row for row in rows}
    assert by_name["Python"].status == "ok"
    assert by_name["MuJoCo"].status == "ok"
    assert all(row.status in {"ok", "warn", "fail"} for row in rows)
    assert all(row.detail for row in rows)


def test_health_is_open_but_every_api_call_needs_the_launch_token(settings):
    app = create_app(settings, token="t0k")
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/doctor").status_code == 401
    assert client.get("/api/doctor", headers={"Authorization": "Bearer wrong"}).status_code == 401
    response = client.get("/api/doctor", headers={"Authorization": "Bearer t0k"})
    assert response.status_code == 200
    assert {row["name"] for row in response.json()["checks"]} >= {"Python", "MuJoCo"}


def test_stream_refuses_a_socket_without_the_token(settings):
    app = create_app(settings, token="t0k")
    client = TestClient(app)
    try:
        with client.websocket_connect("/api/stream"):
            raise AssertionError("socket without token was accepted")
    except Exception as error:
        assert "1008" in str(error) or "403" in str(error) or "WebSocketDisconnect" in type(error).__name__
