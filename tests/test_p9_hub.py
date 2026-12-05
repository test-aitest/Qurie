import asyncio
import json

from fastapi import WebSocketDisconnect

from qurie.server.hub import QUEUE_LIMIT, Hub


class SlowSocket:
    def __init__(self):
        self.sent: list = []
        self.open = asyncio.Event()
        self.gone = asyncio.Event()

    async def send_text(self, text: str) -> None:
        await self.open.wait()
        self.sent.append(text)

    async def send_bytes(self, blob: bytes) -> None:
        await self.open.wait()
        self.sent.append(blob)

    async def receive_text(self) -> str:
        await self.gone.wait()
        raise WebSocketDisconnect()


def states(sent: list) -> list[dict]:
    return [message for message in (json.loads(item) for item in sent if isinstance(item, str)) if message["type"] == "state"]


async def scenario() -> list:
    hub = Hub()
    hub.bind(asyncio.get_running_loop())
    socket = SlowSocket()
    serving = asyncio.create_task(hub.serve(socket))
    await asyncio.sleep(0.01)
    hub.publish({"type": "state", "state": {"stage": "plan"}})
    for frame in range(QUEUE_LIMIT * 3):
        hub.publish({"type": "arm", "q": [frame]})
        hub.publish_bytes(b"field")
    await asyncio.sleep(0.01)
    socket.open.set()
    await asyncio.sleep(0.05)
    socket.gone.set()
    await serving
    return socket.sent


def test_a_slow_screen_never_misses_the_latest_state():
    sent = asyncio.run(scenario())
    assert states(sent)[-1]["state"]["stage"] == "plan"
    arms = [item for item in sent if isinstance(item, str) and json.loads(item)["type"] == "arm"]
    assert 0 < len(arms) <= QUEUE_LIMIT + 1
    assert json.loads(arms[-1])["q"] == [QUEUE_LIMIT * 3 - 1]
