import hmac
import re
import secrets

from fastapi import Header, HTTPException, Request, Response, WebSocket

from qurie.server.rooms import LOCAL

BROWSER_COOKIE = "qurie_browser"
BROWSER_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")


def _matches(expected: str, given: str | None) -> bool:
    return bool(given) and hmac.compare_digest(expected.encode(), given.encode())


def new_browser() -> str:
    return secrets.token_urlsafe(18)


def browser_of(cookies) -> str:
    value = cookies.get(BROWSER_COOKIE, "")
    return value if BROWSER_ID.fullmatch(value) else "anyone"


def person_of(request: Request, response: Response, authorization: str | None = Header(default=None)) -> str:
    access = getattr(request.app.state, "access", None)
    if access is not None:
        return access.person(request, response)
    settings = request.app.state.settings
    keyed = getattr(request.app.state, "keyed", False)
    if settings.login == "open" and not keyed:
        return browser_of(request.cookies)
    given = authorization.removeprefix("Bearer ").strip() if authorization else None
    if not _matches(request.app.state.token, given):
        raise HTTPException(status_code=401, detail="Missing or wrong launch token")
    return browser_of(request.cookies) if settings.login == "open" else LOCAL


def socket_person(socket: WebSocket) -> str | None:
    access = getattr(socket.app.state, "access", None)
    if access is not None:
        return access.socket_person(socket)
    if not getattr(socket.app.state, "keyed", False) and socket.app.state.settings.login == "open":
        return browser_of(socket.cookies)
    if not _matches(socket.app.state.token, socket.query_params.get("token")):
        return None
    return browser_of(socket.cookies) if socket.app.state.settings.login == "open" else LOCAL
