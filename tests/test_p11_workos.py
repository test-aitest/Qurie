import json
import time
from dataclasses import replace
from urllib.parse import parse_qs, urlparse

import httpx2
import jwt
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from qurie.limits import Limits
from qurie.server import workos_login
from qurie.server.app import create_app

CLIENT = "client_01TEST"
BASE = "https://qurie.example"
PRIVATE = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def token(sub: str = "user_01A", sid: str = "session_01A", exp_in: float = 300, client_id: str = CLIENT) -> str:
    now = int(time.time())
    return jwt.encode({"sub": sub, "sid": sid, "iat": now, "exp": now + int(exp_in), "client_id": client_id}, PRIVATE, algorithm="RS256", headers={"kid": "k1"})


class Keys:
    def get_signing_key_from_jwt(self, value):
        return type("Key", (), {"key": PRIVATE.public_key()})()


class WorkOS:
    def __init__(self):
        self.calls = []
        self.refresh_answer = None
        self.down = False

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content or b"{}")
        self.calls.append((request.url.path, body))
        if self.down:
            raise httpx2.ConnectError("down")
        assert request.url.path == "/user_management/authenticate"
        assert body["client_id"] == CLIENT and body["client_secret"] == "sk_test_secret"
        if body["grant_type"] == "authorization_code":
            assert body["code"] == "good-code" and body["code_verifier"]
            return httpx2.Response(200, json={"access_token": token(), "refresh_token": "refresh-1", "user": {"id": "user_01A", "email": "a@example.com", "first_name": "Ada"}})
        if body["grant_type"] == "refresh_token":
            return self.refresh_answer or httpx2.Response(200, json={"access_token": token(sid="session_01B"), "refresh_token": "refresh-2", "user": {"id": "user_01A", "email": "a@example.com"}})
        return httpx2.Response(400, json={"error": "unsupported_grant_type"})


def config() -> workos_login.Config:
    return workos_login.Config(client_id=CLIENT, api_key="sk_test_secret", cookie_key=Fernet.generate_key().decode(), base_url=BASE)


@pytest.fixture
def workos():
    return WorkOS()


@pytest.fixture
def app(settings, workos):
    made = create_app(replace(settings, login="workos", compute="gpu"), token="unused")
    workos_login.mount(made, config(), http=httpx2.Client(transport=httpx2.MockTransport(workos), base_url=workos_login.API), keys=Keys())
    return made


def sign_in(client: TestClient) -> None:
    start = client.get("/auth/login", follow_redirects=False)
    assert start.status_code == 302
    url = urlparse(start.headers["location"])
    query = parse_qs(url.query)
    assert f"{url.scheme}://{url.netloc}{url.path}" == f"{workos_login.API}/user_management/authorize"
    assert query["client_id"] == [CLIENT] and query["provider"] == ["authkit"] and query["response_type"] == ["code"]
    assert query["redirect_uri"] == [f"{BASE}/auth/callback"]
    assert query["code_challenge_method"] == ["S256"] and query["code_challenge"][0]
    done = client.get("/auth/callback", params={"code": "good-code", "state": query["state"][0]}, follow_redirects=False)
    assert done.status_code == 302 and done.headers["location"] == "/"


def test_config_comes_from_the_environment_and_names_what_is_missing(monkeypatch):
    for name in ("WORKOS_CLIENT_ID", "WORKOS_API_KEY", "WORKOS_COOKIE_PASSWORD", "QURIE_PUBLIC_URL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="WORKOS_CLIENT_ID, WORKOS_API_KEY, WORKOS_COOKIE_PASSWORD, QURIE_PUBLIC_URL"):
        workos_login.Config.from_env()
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("WORKOS_CLIENT_ID", CLIENT)
    monkeypatch.setenv("WORKOS_API_KEY", "sk_test_secret")
    monkeypatch.setenv("WORKOS_COOKIE_PASSWORD", key)
    monkeypatch.setenv("QURIE_PUBLIC_URL", BASE + "/")
    made = workos_login.Config.from_env()
    assert (made.client_id, made.base_url) == (CLIENT, BASE)
    assert "sk_test_secret" not in repr(made) and key not in repr(made)


def test_a_stranger_is_sent_to_sign_in_and_the_api_refuses_them(app):
    client = TestClient(app)
    home = client.get("/", follow_redirects=False)
    assert home.status_code == 302 and home.headers["location"] == "/auth/login"
    assert client.get("/api/state").status_code == 401
    assert client.get("/api/health").status_code == 200


def test_a_refusal_tells_the_page_where_to_sign_in(app):
    refused = TestClient(app).get("/api/state")
    assert refused.status_code == 401
    assert refused.headers["qurie-sign-in"] == "/auth/login"


def test_signing_in_opens_the_app_with_a_sealed_cookie(app, workos):
    client = TestClient(app, base_url=BASE)
    sign_in(client)
    cookie = client.cookies.get(workos_login.COOKIE)
    assert cookie and "refresh-1" not in cookie
    assert client.get("/", follow_redirects=False).status_code == 200
    assert client.get("/api/state").status_code == 200
    (room_id,) = app.state.rooms.rooms
    assert room_id == "user_01A"


def test_a_wrong_state_or_code_does_not_sign_in(app):
    client = TestClient(app, base_url=BASE)
    client.get("/auth/login", follow_redirects=False)
    assert client.get("/auth/callback", params={"code": "good-code", "state": "forged"}, follow_redirects=False).status_code == 400
    assert client.get("/api/state").status_code == 401


def test_a_tampered_cookie_is_refused(app):
    client = TestClient(app, base_url=BASE)
    sign_in(client)
    value = client.cookies.get(workos_login.COOKIE)
    client.cookies.set(workos_login.COOKIE, value[:-4] + "AAAA", domain="qurie.example")
    assert client.get("/api/state").status_code == 401


def test_an_expired_token_is_refreshed_and_the_new_cookie_is_kept(app, workos):
    client = TestClient(app, base_url=BASE)
    sign_in(client)
    sealed = app.state.access.seal({"access_token": token(exp_in=-60), "refresh_token": "refresh-1", "user": {"id": "user_01A"}})
    client.cookies.set(workos_login.COOKIE, sealed, domain="qurie.example")
    response = client.get("/api/state")
    assert response.status_code == 200
    assert workos.calls[-1][1]["grant_type"] == "refresh_token" and workos.calls[-1][1]["refresh_token"] == "refresh-1"
    renewed = app.state.access.unseal(client.cookies.get(workos_login.COOKIE))
    assert renewed["refresh_token"] == "refresh-2"


def test_a_refused_refresh_signs_out_but_a_network_error_keeps_the_session(app, workos):
    client = TestClient(app, base_url=BASE)
    sign_in(client)
    expired = app.state.access.seal({"access_token": token(exp_in=-60), "refresh_token": "refresh-1", "user": {"id": "user_01A"}})
    client.cookies.set(workos_login.COOKIE, expired, domain="qurie.example")
    workos.down = True
    assert client.get("/api/state").status_code == 503
    assert client.cookies.get(workos_login.COOKIE) == expired
    workos.down = False
    workos.refresh_answer = httpx2.Response(400, json={"error": "invalid_grant"})
    assert client.get("/api/state").status_code == 401


def test_a_token_for_another_client_is_refused(app):
    client = TestClient(app, base_url=BASE)
    sealed = app.state.access.seal({"access_token": token(client_id="client_OTHER"), "refresh_token": "r", "user": {"id": "user_01A"}})
    client.cookies.set(workos_login.COOKIE, sealed, domain="qurie.example")
    assert client.get("/api/state").status_code == 401


def test_signing_out_clears_the_cookie_and_ends_the_workos_session(app):
    client = TestClient(app, base_url=BASE)
    sign_in(client)
    out = client.get("/auth/logout", follow_redirects=False)
    assert out.status_code == 302
    url = urlparse(out.headers["location"])
    assert url.path == "/user_management/sessions/logout"
    assert parse_qs(url.query) == {"session_id": ["session_01A"], "return_to": [f"{BASE}/"]}
    assert not client.cookies.get(workos_login.COOKIE)
    assert client.get("/api/state").status_code == 401


def test_the_stream_needs_a_signed_in_person(app):
    client = TestClient(app, base_url=BASE)
    with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect("/api/stream") as socket:
        socket.receive_text()
    assert refused.value.code == 1008
    sign_in(client)
    signed = {"cookie": f"{workos_login.COOKIE}={client.cookies.get(workos_login.COOKIE)}"}
    with client.websocket_connect("/api/stream", headers=signed) as socket:
        assert socket.receive_text()


def test_a_signed_in_person_gets_5_dollars_once_and_every_browser_of_the_account_shares_them(app, settings, workos):
    first, second = TestClient(app, base_url=BASE), TestClient(app, base_url=BASE)
    sign_in(first)
    first.get("/api/state")
    (room,) = app.state.rooms.rooms.values()
    assert room.session.quota.limits == Limits(budget_usd=5.0, month_usd=25.0)
    assert first.get("/api/doctor").json()["usage"]["left_usd"] == 5.0
    room.session.quota.spent(3600, "learn")
    left = room.session.quota.left()
    assert 0 < left < 5.0
    sign_in(second)
    assert second.get("/api/doctor").json()["usage"]["left_usd"] == pytest.approx(left, abs=1e-4)
    assert len(app.state.rooms.rooms) == 1
    later = create_app(replace(settings, login="workos", compute="gpu"), token="unused")
    workos_login.mount(later, config(), http=httpx2.Client(transport=httpx2.MockTransport(workos), base_url=workos_login.API), keys=Keys())
    again = TestClient(later, base_url=BASE)
    sign_in(again)
    assert again.get("/api/doctor").json()["usage"]["left_usd"] == pytest.approx(left, abs=1e-4)
