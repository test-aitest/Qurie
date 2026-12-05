import os
import sys

import anyio
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from qurie import client
from conftest import TASK

EXPECTED_TOOLS = {"qurie_status", "qurie_task", "qurie_heat_test", "qurie_learn", "qurie_stop", "qurie_resume"}


def params(settings) -> StdioServerParameters:
    env = {**os.environ, "QURIE_HOME": str(settings.home), "QURIE_ARM": "sim", "QURIE_AGENT": "none"}
    return StdioServerParameters(command=sys.executable, args=["-m", "qurie", "mcp"], env=env)


async def call(settings, name: str, arguments: dict | None = None):
    async with stdio_client(params(settings)) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        result = await session.call_tool(name, arguments or {})
        return {tool.name for tool in tools.tools}, result


def text_of(result) -> str:
    return "\n".join(part.text for part in result.content if getattr(part, "type", "") == "text")


def test_lists_the_tools_and_explains_a_missing_server(settings):
    names, result = anyio.run(call, settings, "qurie_status")
    assert EXPECTED_TOOLS <= names
    assert result.is_error
    assert "qurie serve" in text_of(result)


def test_status_and_task_work_through_mcp(running):
    _, status = anyio.run(call, running, "qurie_status")
    assert not status.is_error
    assert "qurie_task" in text_of(status)
    _, done = anyio.run(call, running, "qurie_task", {"text": TASK, "wait": True})
    assert not done.is_error, text_of(done)
    assert "200 g" in text_of(done)
    assert client.Client.connect(running).state()["spec"]["cube_g"] == 200


def test_errors_come_back_as_tool_errors(running):
    _, result = anyio.run(call, running, "qurie_task", {"text": " "})
    assert result.is_error
    assert "Type what the robot should do" in text_of(result)
