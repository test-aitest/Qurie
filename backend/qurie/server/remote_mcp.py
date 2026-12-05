from collections.abc import Callable
from dataclasses import dataclass

from fastapi import FastAPI
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.streamable_http import MCP_SESSION_ID_HEADER
from starlette.requests import Request
from starlette.responses import JSONResponse

from qurie import client, mcp_server
from qurie.brain import memory, notes
from qurie.robots import catalog, store
from qurie.server.auth import _matches
from qurie.server.rooms import LOCAL, Full, Rooms
from qurie.settings import Settings

PATH = "/mcp"


@dataclass(frozen=True)
class RoomLink:
    rooms: Rooms
    person: str

    def _room(self):
        try:
            return self.rooms.get(self.person)
        except Full as error:
            raise client.Refused(str(error)) from error

    def state(self) -> dict:
        room = self._room()
        return {**room.session.snapshot(), "busy": room.busy()}

    def act(self, action: str, **payload: object) -> None:
        session = self._room().session
        try:
            session.act(action, dict(payload))
            if action == "send" and session.stage == "pick" and session.settings.arm == "sim" and session.settings.login == "open":
                session.act("pick", {"robot": catalog.ROBOTS[0].id})
                session.act("not_now", {})
        except (ValueError, store.StoreError) as error:
            raise client.Refused(str(error)) from error

    def wait(self, done: Callable[[dict], bool], timeout_s: float = 3600.0, every_s: float = 0.5) -> dict:
        return client.wait_for(self.state, done, timeout_s, every_s)

    def memory(self) -> list[str]:
        session = self._room().session
        return memory.lines(session.brain, notes.robot_slug(session.arm_mode))


class Guard:
    def __init__(self, inner, settings: Settings, token: str, keyed: bool = False):
        self.inner = inner
        self.settings = settings
        self.token = token
        self.keyed = keyed

    async def __call__(self, scope, receive, send) -> None:
        if (self.settings.login == "local" or self.keyed) and scope["type"] == "http":
            given = Request(scope).headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not _matches(self.token, given):
                await JSONResponse({"detail": "Missing or wrong launch token"}, status_code=401)(scope, receive, send)
                return
        await self.inner(scope, receive, send)


def mount(app: FastAPI, settings: Settings, token: str) -> MCPServer:
    rooms: Rooms = app.state.rooms

    def link_of(ctx: Context) -> RoomLink:
        if settings.login == "local":
            return RoomLink(rooms, LOCAL)
        session_id = (ctx.headers or {}).get(MCP_SESSION_ID_HEADER, "")
        if not session_id:
            raise ToolError("Qurie needs an MCP session to keep your work")
        return RoomLink(rooms, f"mcp-{session_id}")

    server = mcp_server.build(settings, link_of, cap_s=mcp_server.STATUS_WAIT_S)
    built = server.streamable_http_app(streamable_http_path=PATH, host=settings.host)
    endpoint = next(route.endpoint for route in built.routes if getattr(route, "path", "") == PATH)
    app.add_route(PATH, Guard(endpoint, settings, token, app.state.keyed), include_in_schema=False)
    return server
