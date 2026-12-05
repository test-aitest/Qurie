import threading

import serial

from qurie.arm import sts

BAUDRATE = 1_000_000


class SerialTransport:
    def __init__(self, port: str, baudrate: int = BAUDRATE, timeout_s: float = 0.02):
        self.port = serial.Serial(port, baudrate=baudrate, timeout=timeout_s)
        self.lock = threading.Lock()

    def _read_packet(self) -> bytes | None:
        window = b""
        while window != sts.HEADER:
            byte = self.port.read(1)
            if not byte:
                return None
            window = (window + byte)[-2:]
        head = self.port.read(2)
        if len(head) < 2:
            return None
        rest = self.port.read(head[1])
        if len(rest) < head[1]:
            return None
        return sts.HEADER + head + rest

    def exchange(self, packet: bytes, replies: int) -> list[bytes]:
        with self.lock:
            self.port.reset_input_buffer()
            self.port.write(packet)
            self.port.flush()
            found = []
            for _ in range(replies):
                reply = self._read_packet()
                if reply is None:
                    break
                found.append(reply)
            return found

    def close(self) -> None:
        self.port.close()
