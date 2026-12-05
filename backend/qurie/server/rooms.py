import asyncio
import hashlib
import threading
import time
from dataclasses import dataclass, field, replace

from qurie.learn.cloud import RATES
from qurie.limits import Quota, Usage, open_limits
from qurie.robots import store
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.settings import Settings

LOCAL = "local"
IDLE_S = 30 * 60
MAX_ROOMS = 32


class Full(Exception):
    pass


@dataclass
class Room:
    session: Session
    hub: Hub
    seen: float = field(default_factory=time.monotonic)
    robot: store.Robot | None = None

    def busy(self) -> bool:
        worker = self.session.worker
        return worker is not None and worker.is_alive()

    def idle(self, now: float) -> bool:
        return not self.busy() and not self.hub.clients and now - self.seen > IDLE_S


class Rooms:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.Lock()
        self.rooms: dict[str, Room] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self.usage = Usage(None) if settings.login == "local" else Usage(settings.path("usage.json"))

    def bind(self, loop: asyncio.AbstractEventLoop | None) -> None:
        with self.lock:
            self.loop = loop
            for room in self.rooms.values():
                room.hub.bind(loop)

    def _open(self, person: str) -> Room:
        if person == LOCAL:
            settings, quota = self.settings, Quota.unlimited()
        else:
            folder = hashlib.sha256(person.encode()).hexdigest()[:16]
            settings = replace(self.settings, home=self.settings.home / "people" / folder)
            quota = Quota(folder, open_limits(self.settings.budget_usd, self.settings.month_usd), self.usage, RATES)
        hub = Hub()
        hub.bind(self.loop)
        return Room(Session(settings, hub, quota=quota), hub)

    def _make_space(self, now: float) -> None:
        idle = sorted((room.seen, key) for key, room in self.rooms.items() if room.idle(now))
        for _, key in idle:
            self.rooms.pop(key).session.close()
        if len(self.rooms) >= MAX_ROOMS:
            raise Full("Qurie is busy right now. Try again in a few minutes.")

    def get(self, person: str) -> Room:
        now = time.monotonic()
        with self.lock:
            room = self.rooms.get(person)
            if room is None:
                if len(self.rooms) >= MAX_ROOMS:
                    self._make_space(now)
                room = self.rooms[person] = self._open(person)
            room.seen = now
            return room

    def close(self) -> None:
        with self.lock:
            for room in self.rooms.values():
                room.session.close()
            self.rooms.clear()
