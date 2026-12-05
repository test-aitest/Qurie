import base64
import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass, field
from importlib import resources
from urllib.parse import urlencode

import httpx2
import jwt
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

API = "https://api.workos.com"
COOKIE = "qurie_session"
STATE_COOKIE = "qurie_sign_in"
STATE_S = 600
SESSION_S = 30 * 24 * 3600
ENV = ("WORKOS_CLIENT_ID", "WORKOS_API_KEY", "WORKOS_COOKIE_PASSWORD", "QURIE_PUBLIC_URL")
SIGN_IN_HEADER = "Qurie-Sign-In"
FAILED_PAGE = '<!DOCTYPE html><title>Qurie</title><p>Sign-in did not finish. <a href="/auth/login">Try again</a></p>'


@dataclass(frozen=True)
class Config:
    client_id: str
    api_key: str = field(repr=False)
    cookie_key: str = field(repr=False)
    base_url: str

    @classmethod
    def from_env(cls) -> "Config":
        missing = [name for name in ENV if not os.environ.get(name)]
        if missing:
            raise ValueError(f"Signing in with WorkOS needs {', '.join(missing)}")
        values = [os.environ[name] for name in ENV]
        return cls(client_id=values[0], api_key=values[1], cookie_key=values[2], base_url=values[3].rstrip("/"))


class Unreachable(Exception):
    pass


def _challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


class WorkosAccess:
    def __init__(self, config: Config, http: httpx2.Client | None = None, keys: jwt.PyJWKClient | None = None):
        self.config = config
        self.http = http or httpx2.Client(base_url=API, timeout=10)
        self.keys = keys or jwt.PyJWKClient(f"{API}/sso/jwks/{config.client_id}")
        self.box = Fernet(config.cookie_key.encode())
        self.secure = config.base_url.startswith("https://")

    def seal(self, body: dict) -> str:
        return self.box.encrypt(json.dumps(body).encode()).decode().rstrip("=")

    def unseal(self, value: str | None) -> dict | None:
        if not value:
            return None
        try:
            return json.loads(self.box.decrypt((value + "=" * (-len(value) % 4)).encode(), ttl=SESSION_S))
        except (InvalidToken, ValueError):
            return None

    def check(self, access_token: str) -> tuple[dict | None, bool]:
        try:
            key = self.keys.get_signing_key_from_jwt(access_token).key
            found = jwt.decode(access_token, key, algorithms=["RS256", "ES256"], options={"require": ["exp", "sub"], "verify_aud": False})
        except jwt.ExpiredSignatureError:
            return None, True
        except jwt.PyJWTError:
            return None, False
        return (found, False) if found.get("client_id") == self.config.client_id else (None, False)

    def claims(self, access_token: str) -> dict | None:
        return self.check(access_token)[0]

    def _authenticate(self, grant: dict) -> dict | None:
        try:
            answer = self.http.post("/user_management/authenticate", json={"client_id": self.config.client_id, "client_secret": self.config.api_key, **grant})
        except httpx2.HTTPError as error:
            raise Unreachable from error
        if answer.status_code >= 500 or answer.status_code in (408, 429):
            raise Unreachable
        if answer.status_code != 200:
            return None
        return answer.json()

    def _kept(self, tokens: dict) -> dict:
        user = tokens.get("user") or {}
        return {"access_token": tokens["access_token"], "refresh_token": tokens["refresh_token"], "user": {"id": user.get("id", ""), "email": user.get("email", "")}}

    def signed_in(self, cookie: str | None) -> tuple[dict, dict | None] | None:
        session = self.unseal(cookie)
        if session is None:
            return None
        found, expired = self.check(session["access_token"])
        if found is not None:
            return found, None
        if not expired:
            return None
        renewed = self._authenticate({"grant_type": "refresh_token", "refresh_token": session["refresh_token"]})
        if renewed is None:
            return None
        found = self.claims(renewed["access_token"])
        return (found, self._kept(renewed)) if found is not None else None

    def keep(self, response: Response, session: dict) -> None:
        response.set_cookie(COOKIE, self.seal(session), max_age=SESSION_S, httponly=True, samesite="lax", secure=self.secure)

    def person(self, request: Request, response: Response) -> str:
        try:
            found = self.signed_in(request.cookies.get(COOKIE))
        except Unreachable as error:
            raise HTTPException(status_code=503, detail="The sign-in service did not answer. Try again in a moment.") from error
        if found is None:
            raise HTTPException(status_code=401, detail="Sign in to use Qurie", headers={SIGN_IN_HEADER: "/auth/login"})
        claims, renewed = found
        if renewed is not None:
            self.keep(response, renewed)
        return claims["sub"]

    def socket_person(self, socket: WebSocket) -> str | None:
        try:
            found = self.signed_in(socket.cookies.get(COOKIE))
        except Unreachable:
            return None
        return None if found is None else found[0]["sub"]

    def sign_in(self) -> Response:
        state = secrets.token_urlsafe(24)
        verifier = secrets.token_urlsafe(48)
        query = {
            "client_id": self.config.client_id,
            "redirect_uri": f"{self.config.base_url}/auth/callback",
            "response_type": "code",
            "provider": "authkit",
            "state": state,
            "code_challenge": _challenge(verifier),
            "code_challenge_method": "S256",
        }
        response = RedirectResponse(f"{API}/user_management/authorize?{urlencode(query)}", status_code=302)
        response.set_cookie(STATE_COOKIE, self.seal({"state": state, "verifier": verifier}), max_age=STATE_S, httponly=True, samesite="lax", secure=self.secure)
        return response

    def finish(self, request: Request) -> Response:
        pending = self.unseal(request.cookies.get(STATE_COOKIE))
        state = request.query_params.get("state", "")
        code = request.query_params.get("code", "")
        if pending is None or not code or not hmac.compare_digest(pending["state"].encode(), state.encode()):
            return HTMLResponse(FAILED_PAGE, status_code=400)
        try:
            tokens = self._authenticate({"grant_type": "authorization_code", "code": code, "code_verifier": pending["verifier"]})
        except Unreachable:
            return HTMLResponse(FAILED_PAGE, status_code=503)
        if tokens is None or self.claims(tokens["access_token"]) is None:
            return HTMLResponse(FAILED_PAGE, status_code=400)
        response = RedirectResponse("/", status_code=302)
        self.keep(response, self._kept(tokens))
        response.delete_cookie(STATE_COOKIE)
        return response

    def sign_out(self, request: Request) -> Response:
        session = self.unseal(request.cookies.get(COOKIE))
        session_id = ""
        if session is not None:
            try:
                session_id = jwt.decode(session["access_token"], options={"verify_signature": False}).get("sid", "")
            except jwt.PyJWTError:
                session_id = ""
        target = f"{API}/user_management/sessions/logout?{urlencode({'session_id': session_id, 'return_to': self.config.base_url + '/'})}" if session_id else "/"
        response = RedirectResponse(target, status_code=302)
        response.delete_cookie(COOKIE)
        return response


def mount(app: FastAPI, config: Config, http: httpx2.Client | None = None, keys: jwt.PyJWKClient | None = None) -> None:
    access = WorkosAccess(config, http, keys)
    app.state.access = access
    router = APIRouter()
    webui = resources.files("qurie").joinpath("webui")

    @router.get("/auth/login", include_in_schema=False)
    def login() -> Response:
        return access.sign_in()

    @router.get("/auth/callback", include_in_schema=False)
    def callback(request: Request) -> Response:
        return access.finish(request)

    @router.get("/auth/logout", include_in_schema=False)
    def logout(request: Request) -> Response:
        return access.sign_out(request)

    @router.get("/", include_in_schema=False)
    def home(request: Request) -> Response:
        try:
            found = access.signed_in(request.cookies.get(COOKIE))
        except Unreachable:
            return HTMLResponse(FAILED_PAGE, status_code=503)
        if found is None:
            return RedirectResponse("/auth/login", status_code=302)
        index = webui.joinpath("index.html")
        page = FileResponse(str(index)) if index.is_file() else HTMLResponse("<!DOCTYPE html><title>Qurie</title>")
        if found[1] is not None:
            access.keep(page, found[1])
        return page

    app.router.routes[0:0] = router.routes
