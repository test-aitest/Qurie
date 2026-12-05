from collections.abc import Callable
from typing import Annotated, Protocol

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from qurie import client
from qurie.settings import Settings

STATUS_WAIT_S = 45.0
MCP_NEXT = {
    "task": "qurie_task with what the robot should do",
    "heat": "qurie_heat_test",
    "resume": "qurie_resume",
    "stop": "qurie_stop",
    "run": "qurie_run",
    "fold": "qurie_fold",
    "try_fix": "qurie_try_fix",
    "motion_ok": "qurie_motion_ok",
    "motion_change": "qurie_motion_change with what to change",
    "motion_choose": "qurie_motion_choose with the person's pick",
}
STILL = f"Still working. Call qurie_status with wait_s {STATUS_WAIT_S:g} to keep waiting."
INSTRUCTIONS = (
    "Qurie measures how fast a robot arm's motors heat up, learns in a MuJoCo sim how to do a task without overheating, and proves it. "
    "Start with qurie_status: its last line says what to do next. "
    "A task is one sentence with the weight, how often and how long, for example: Lift a 200 g weight 6 times a minute for an hour. "
    "When learning stalls or the 1,000-world check fails, Qurie suggests a lighter task with its sources; qurie_try_fix learns and checks it. "
    "qurie_memory tells what Qurie remembers about this arm. "
    "Before heat calibration, Qurie proposes one motion and plays it on the sim arm, or asks for a short video when the task is too vague; show it to the person. When Qurie asks a question about the motion, show the person its choices and answer with qurie_motion_choose. qurie_motion_change revises the motion and qurie_motion_ok fixes it once they say yes. "
    "Moving a real arm needs the person's yes and the arm clamped to the desk; ask them before qurie_heat_test and qurie_run when the status says Your arm."
)


class Link(Protocol):
    def state(self) -> dict: ...

    def act(self, action: str, **payload: object) -> None: ...

    def wait(self, done: Callable[[dict], bool], timeout_s: float = 3600.0, every_s: float = 0.5) -> dict: ...

    def memory(self) -> list[str]: ...


def _next(state: dict) -> str:
    lines = client.describe(state, MCP_NEXT)
    return next((line for line in reversed(lines) if line.startswith("Next: ")), "")


def _run(link: Link, action: str | None, payload: dict, done: Callable[[dict], bool] | None, timeout_s: float, cap_s: float | None) -> str:
    still = False
    try:
        if action:
            link.act(action, **payload)
        if done is None:
            state = link.state()
        else:
            try:
                state = link.wait(done, min(timeout_s, cap_s) if cap_s else timeout_s)
            except TimeoutError:
                if not cap_s:
                    raise
                state, still = link.state(), True
    except (client.NotRunning, client.Refused, TimeoutError) as error:
        raise ToolError(str(error)) from error
    text = "\n".join([*client.describe(state, MCP_NEXT), *([STILL] if still else [])])
    if state["error"]:
        raise ToolError(text)
    return text


def _watch(link: Link, wait_s: float) -> str:
    try:
        first = link.state()
        if wait_s > 0 and not first["error"]:
            marker = _next(first)
            try:
                link.wait(lambda state: bool(state["error"]) or _next(state) != marker, wait_s)
            except TimeoutError:
                pass
        state = link.state()
    except (client.NotRunning, client.Refused) as error:
        raise ToolError(str(error)) from error
    text = "\n".join(client.describe(state, MCP_NEXT))
    if state["error"]:
        raise ToolError(text)
    return text


def _memory(link: Link) -> str:
    try:
        return "\n".join(link.memory())
    except (client.NotRunning, client.Refused) as error:
        raise ToolError(str(error)) from error


def build(settings: Settings, link_of: Callable[[Context], Link] | None = None, cap_s: float | None = None) -> MCPServer:
    server = MCPServer(name="qurie", title="Qurie", instructions=INSTRUCTIONS)

    def connect(ctx: Context) -> Link:
        if link_of is not None:
            return link_of(ctx)
        try:
            return client.Client.connect(settings)
        except client.NotRunning as error:
            raise ToolError(str(error)) from error

    async def run(ctx: Context, action: str | None, payload: dict, done: Callable[[dict], bool] | None) -> str:
        link = connect(ctx)
        timeout_s = client.RUN_WAIT_S if done is client.ran else 3600.0
        return await anyio.to_thread.run_sync(_run, link, action, payload, done, timeout_s, cap_s)

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True),
        description=f"What Qurie is doing now and what to do next. With wait_s (up to {STATUS_WAIT_S:g}), waits that long or until the next step changes.",
    )
    async def qurie_status(ctx: Context, wait_s: Annotated[float, Field(ge=0, le=STATUS_WAIT_S)] = 0.0) -> str:
        return await anyio.to_thread.run_sync(_watch, connect(ctx), wait_s)

    @server.tool(description="Tell Qurie what the robot should do in one sentence with the weight, how often and how long. With wait, returns once the task is read and heat calibration is planned.")
    async def qurie_task(ctx: Context, text: str, wait: bool = True) -> str:
        return await run(ctx, "send", {"text": text}, client.planned if wait else None)

    @server.tool(description="Fix the proposed motion once the person says yes; learning may then change only the speed and the rests. With wait, returns once heat calibration is planned.")
    async def qurie_motion_ok(ctx: Context, wait: bool = True) -> str:
        return await run(ctx, "motion_ok", {}, client.planned if wait else None)

    @server.tool(description="Answer Qurie's open question about the motion with the id of the choice the person picked. With wait, returns once the motion is proposed again.")
    async def qurie_motion_choose(ctx: Context, choice: str, wait: bool = True) -> str:
        return await run(ctx, "motion_choose", {"choice": choice}, client.planned if wait else None)

    @server.tool(
        description="Change the proposed motion: in words (text, read by Qurie's agent) or with numbers. A swing has shoulder_deg, elbow_deg, wrist_deg and every_s; a lift has reach_cm, height_cm, lift_cm and wrist_deg. Also answers Qurie when it asks for more about the task. With wait, returns once the changed motion is proposed."
    )
    async def qurie_motion_change(
        ctx: Context,
        text: str = "",
        shoulder_deg: float | None = None,
        elbow_deg: float | None = None,
        wrist_deg: float | None = None,
        every_s: float | None = None,
        reach_cm: float | None = None,
        height_cm: float | None = None,
        lift_cm: float | None = None,
        wait: bool = True,
    ) -> str:
        numbers = {"shoulder_deg": shoulder_deg, "elbow_deg": elbow_deg, "wrist_deg": wrist_deg, "every_s": every_s, "reach_cm": reach_cm, "height_cm": height_cm, "lift_cm": lift_cm}
        values = {key: value for key, value in numbers.items() if value is not None}
        return await run(ctx, "motion_change", {"text": text, **({"values": values} if values else {})}, client.planned if wait else None)

    @server.tool(
        description="Run the planned heat calibration: repeat the agreed motion with the weight until a motor reaches the stop temperature, then fold and cool, measuring how all 6 motors heat and cool. About two minutes on the sim arm. With wait, returns once heat calibration is done."
    )
    async def qurie_heat_test(ctx: Context, wait: bool = False) -> str:
        return await run(ctx, "start_test", {}, client.tested if wait else None)

    @server.tool(description="Start learning in the sim with the measured heat. With wait, returns once learning finishes or pauses, with Qurie's suggested fix when it stalls.")
    async def qurie_learn(ctx: Context, wait: bool = False) -> str:
        return await run(ctx, "learn", {}, client.learned if wait else None)

    @server.tool(
        description="Take the lighter task Qurie suggested after learning stalled or the 1,000-world check failed: learn it, then check it in 1,000 sim worlds. With wait, returns once that is done or stalls again."
    )
    async def qurie_try_fix(ctx: Context, wait: bool = False) -> str:
        return await run(ctx, "try_fix", {}, client.learned if wait else None)

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True),
        description="What Qurie remembers about this arm: each joint's heat from heat calibration, recent jobs and how they ended, and the fixes that held or did not, each with its date and kind.",
    )
    async def qurie_memory(ctx: Context) -> str:
        return await anyio.to_thread.run_sync(_memory, connect(ctx))

    @server.tool(
        annotations=ToolAnnotations(destructive_hint=False),
        description="Stop heat calibration, the learning or the run and hold the arm where it is.",
    )
    async def qurie_stop(ctx: Context) -> str:
        return await run(ctx, "stop", {}, None)

    @server.tool(description="Resume the stopped heat calibration, the paused learning or the stopped run.")
    async def qurie_resume(ctx: Context) -> str:
        return await run(ctx, "resume", {}, None)

    @server.tool(
        description="Run the learned task on the arm after it passed the 1,000-world sim test. Qurie compares every move with the sim and stops by itself at the stop temperature, under 10.5 V, if a motor stops answering, or 10 degrees off the sim. With wait, returns once it finishes or stops by itself."
    )
    async def qurie_run(ctx: Context, wait: bool = False) -> str:
        return await run(ctx, "run_live", {}, client.ran if wait else None)

    @server.tool(description="Fold the stopped arm and turn the motors off. With wait, returns once it is folded.")
    async def qurie_fold(ctx: Context, wait: bool = False) -> str:
        return await run(ctx, "fold", {}, client.ran if wait else None)

    return server
