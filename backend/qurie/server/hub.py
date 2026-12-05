import asyncio
import json
from collections import deque

from fastapi import WebSocket, WebSocketDisconnect

QUEUE_LIMIT = 64


class Subscriber:
    def __init__(self):
        self.state: str | None = None
        self.frames: deque[str | bytes] = deque(maxlen=QUEUE_LIMIT)
        self.wake = asyncio.Event()

    def put_state(self, text: str) -> None:
        self.state = text
        self.wake.set()

    def put_frame(self, item: str | bytes) -> None:
        self.frames.append(item)
        self.wake.set()

    def take(self) -> list[str | bytes]:
        items: list[str | bytes] = []
        if self.state is not None:
            items.append(self.state)
            self.state = None
        items.extend(self.frames)
        self.frames.clear()
        self.wake.clear()
        return items


class Hub:
    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[Subscriber] = set()
        self.latest_state: str | None = None
        self.latest_field: bytes | None = None
        self.heartbeat = lambda: None

    def bind(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self.loop = loop

    def _put_state(self, text: str) -> None:
        for client in list(self.clients):
            client.put_state(text)

    def _put_frame(self, item: str | bytes) -> None:
        for client in list(self.clients):
            client.put_frame(item)

    def publish(self, message: dict) -> None:
        text = json.dumps(message, separators=(",", ":"))
        is_state = message.get("type") == "state"
        if is_state:
            self.latest_state = text
        loop = self.loop
        if loop is not None:
            loop.call_soon_threadsafe(self._put_state if is_state else self._put_frame, text)

    def publish_bytes(self, blob: bytes) -> None:
        self.latest_field = blob
        loop = self.loop
        if loop is not None:
            loop.call_soon_threadsafe(self._put_frame, blob)

    async def serve(self, socket: WebSocket) -> None:
        client = Subscriber()
        self.clients.add(client)
        if self.latest_state:
            client.put_state(self.latest_state)
        if self.latest_field:
            client.put_frame(self.latest_field)

        async def pump() -> None:
            while True:
                await client.wake.wait()
                for item in client.take():
                    if isinstance(item, bytes):
                        await socket.send_bytes(item)
                    else:
                        await socket.send_text(item)

        sender = asyncio.create_task(pump())
        try:
            while True:
                text = await socket.receive_text()
                if text == "beat":
                    self.heartbeat()
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            self.clients.discard(client)
