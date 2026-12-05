from typing import Protocol

from qurie.arm import sts


class Transport(Protocol):
    def exchange(self, packet: bytes, replies: int) -> list[bytes]: ...

    def close(self) -> None: ...


class BusError(Exception):
    pass


class NoReply(BusError):
    pass


class BadReply(BusError):
    pass


def _status(reply: bytes) -> sts.Status:
    try:
        return sts.parse_status(reply)
    except sts.PacketError as error:
        raise BadReply(str(error)) from error


class StsBus:
    def __init__(self, transport: Transport):
        self.transport = transport

    def _one(self, packet: bytes, motor: int) -> bytes:
        replies = self.transport.exchange(packet, 1)
        if not replies:
            raise NoReply(f"Motor {motor} did not answer")
        status = _status(replies[0])
        if status.id != motor:
            raise BusError(f"Asked motor {motor}, motor {status.id} answered")
        return status.params

    def ping(self, motor: int) -> bool:
        try:
            self._one(sts.ping_packet(motor), motor)
        except NoReply:
            return False
        return True

    def read(self, motor: int, address: int, length: int) -> bytes:
        params = self._one(sts.read_packet(motor, address, length), motor)
        if len(params) != length:
            raise BusError(f"Motor {motor} sent {len(params)} bytes, expected {length}")
        return params

    def write(self, motor: int, address: int, data: bytes) -> None:
        self._one(sts.write_packet(motor, address, data), motor)

    def sync_read(self, motors: list[int], address: int, length: int) -> dict[int, bytes]:
        replies = self.transport.exchange(sts.sync_read_packet(motors, address, length), len(motors))
        found = {}
        for reply in replies:
            status = _status(reply)
            if status.id not in motors or status.id in found:
                raise BusError(f"Motor {status.id} answered a read it was not asked for")
            if len(status.params) != length:
                raise BusError(f"Motor {status.id} sent {len(status.params)} bytes, expected {length}")
            found[status.id] = status.params
        missing = [m for m in motors if m not in found]
        if missing:
            raise NoReply(f"No reply from motor {', '.join(map(str, missing))}")
        return found

    def sync_write(self, address: int, rows: dict[int, bytes]) -> None:
        self.transport.exchange(sts.sync_write_packet(address, rows), 0)

    def close(self) -> None:
        self.transport.close()
