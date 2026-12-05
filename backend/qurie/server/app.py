import asyncio
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from importlib import resources
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from qurie import doctor, jobs
from qurie.brain import memory, notes
from qurie.crew import video
from qurie.robots import catalog, model_view, store
from qurie.server import remote_mcp
from qurie.server.auth import BROWSER_COOKIE, BROWSER_ID, new_browser, person_of, socket_person
from qurie.server.rooms import LOCAL, Full, Room, Rooms
from qurie.settings import Settings


def _robot_payload(robot: store.Robot) -> dict:
    return {
        "id": robot.entry.id,
        "name": robot.entry.display_name,
        "motor": robot.entry.motor,
        "joints": robot.joints,
        "source": {k: robot.lock[k] for k in ("menagerie", "commit", "sha256", "license")},
    }


def create_app(settings: Settings, token: str, keyed: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rooms.bind(asyncio.get_running_loop())
        async with app.state.mcp.session_manager.run() if app.state.mcp else nullcontext():
            yield
        app.state.rooms.bind(None)
        app.state.rooms.close()

    app = FastAPI(title="Qurie", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.settings = settings
    app.state.token = token
    app.state.keyed = keyed
    app.state.rooms = Rooms(settings)
    app.state.mcp = None
    if settings.login == "local":
        app.state.session = app.state.rooms.get(LOCAL).session
    api = APIRouter(prefix="/api")

    def current_room(person: Annotated[str, Depends(person_of)]) -> Room:
        try:
            return app.state.rooms.get(person)
        except Full as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    RoomOf = Annotated[Room, Depends(current_room)]

    def current_robot(room: RoomOf) -> store.Robot:
        if room.robot is None:
            try:
                room.robot = store.load(room.session.settings)
            except store.StoreError as error:
                raise HTTPException(status_code=404, detail=str(error)) from error
        return room.robot

    RobotOf = Annotated[store.Robot, Depends(current_robot)]

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @api.get("/doctor")
    def run_doctor(room: RoomOf) -> dict:
        chosen = room.session.settings
        if chosen.login == "local":
            return {"checks": [asdict(row) for row in doctor.run(chosen)]}
        return {"checks": [asdict(row) for row in doctor.served(chosen)], "usage": room.session.quota.summary() if chosen.compute == "gpu" else None}

    @api.get("/robots", dependencies=[Depends(person_of)])
    def robots() -> dict:
        return {"robots": [{"id": r.id, "name": r.display_name, "connects": r.connects} for r in catalog.ROBOTS]}

    @api.get("/robot")
    def robot(chosen: RobotOf) -> dict:
        return _robot_payload(chosen)

    @api.post("/robot/{name}")
    def add_robot(name: str, room: RoomOf) -> dict:
        try:
            room.robot = store.add(room.session.settings, name)
        except store.StoreError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return _robot_payload(room.robot)

    @api.get("/robot/model")
    def robot_model(chosen: RobotOf) -> dict:
        return model_view.describe(chosen.model)

    @api.get("/robot/mesh/{mesh}")
    def robot_mesh(mesh: int, chosen: RobotOf) -> Response:
        model = chosen.model
        if not 0 <= mesh < model.nmesh:
            raise HTTPException(status_code=404, detail="No such mesh")
        return Response(model_view.mesh_bytes(model, mesh), media_type="application/octet-stream", headers={"Cache-Control": "max-age=31536000, immutable"})

    @api.get("/state")
    def state(room: RoomOf) -> dict:
        return {**room.session.snapshot(), "busy": room.busy()}

    @api.get("/memory")
    def remembered(room: RoomOf) -> dict:
        session = room.session
        return {"lines": memory.lines(session.brain, notes.robot_slug(session.arm_mode))}

    @api.get("/jobs")
    def earlier_jobs(room: RoomOf) -> dict:
        return {"jobs": jobs.recent(room.session.settings.home, skip=room.session.job)}

    @api.post("/act/{action}")
    async def act(action: str, request: Request, room: RoomOf) -> dict:
        payload = await request.json() if (await request.body()) else {}
        try:
            await run_in_threadpool(room.session.act, action, payload)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"ok": True}

    @api.post("/upload")
    async def upload(request: Request, room: RoomOf, name: str = "") -> dict:
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > video.MAX_BYTES:
            raise HTTPException(status_code=413, detail=f"The video is over {video.MAX_BYTES // (1024 * 1024)} MB")
        try:
            path = video.target(room.session.media(), request.headers.get("content-type", ""), name)
        except video.VideoRefused as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        size = 0
        with path.open("wb") as out:
            async for chunk in request.stream():
                size += len(chunk)
                if size > video.MAX_BYTES:
                    break
                out.write(chunk)
        if size > video.MAX_BYTES:
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail=f"The video is over {video.MAX_BYTES // (1024 * 1024)} MB")
        try:
            return await run_in_threadpool(video.accept, path, name)
        except video.VideoRefused as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @api.get("/scene", dependencies=[Depends(person_of)])
    def scene() -> dict:
        from qurie.sim import task as task_module

        layout = task_module.build()
        return model_view.describe(layout.model, kinematics=True)

    @api.get("/scene/mesh/{mesh}", dependencies=[Depends(person_of)])
    def scene_mesh(mesh: int) -> Response:
        from qurie.sim import task as task_module

        model = task_module.build().model
        if not 0 <= mesh < model.nmesh:
            raise HTTPException(status_code=404, detail="No such mesh")
        return Response(model_view.mesh_bytes(model, mesh), media_type="application/octet-stream", headers={"Cache-Control": "max-age=31536000, immutable"})

    app.include_router(api)
    if settings.login in ("local", "open"):
        app.state.mcp = remote_mcp.mount(app, settings, token)

    @app.websocket("/api/stream")
    async def stream(socket: WebSocket) -> None:
        person = socket_person(socket)
        if person is None:
            await socket.close(code=1008)
            return
        try:
            room = await run_in_threadpool(app.state.rooms.get, person)
        except Full:
            await socket.close(code=1013)
            return
        await socket.accept()
        await room.hub.serve(socket)

    webui = resources.files("qurie").joinpath("webui")
    if settings.login == "open":

        @app.get("/", include_in_schema=False)
        def home(request: Request) -> Response:
            index = webui.joinpath("index.html")
            page = FileResponse(str(index)) if index.is_file() else HTMLResponse("<!DOCTYPE html><title>Qurie</title>")
            if not BROWSER_ID.fullmatch(request.cookies.get(BROWSER_COOKIE, "")):
                page.set_cookie(BROWSER_COOKIE, new_browser(), max_age=30 * 24 * 3600, httponly=True, samesite="lax", secure=request.url.scheme == "https")
            return page

    if webui.joinpath("index.html").is_file():
        app.mount("/", StaticFiles(directory=str(webui), html=True), name="webui")
    return app
