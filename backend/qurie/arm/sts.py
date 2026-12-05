from dataclasses import dataclass

HEADER = b"\xff\xff"
BROADCAST = 0xFE
PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83

MODEL_NUMBER = 3
MIN_POSITION = 9
MAX_POSITION = 11
MAX_TEMPERATURE = 13
UNLOADING_CONDITION = 19
TORQUE_ENABLE = 40
GOAL_POSITION = 42
GOAL_SPEED = 46
GOAL_BLOCK = 6
MAX_SPEED_TICKS = 3400
LOCK = 55
PRESENT = 56
PRESENT_LENGTH = 15


class PacketError(Exception):
    pass


@dataclass(frozen=True)
class Status:
    id: int
    error: int
    params: bytes


@dataclass(frozen=True)
class Present:
    position: int
    speed: int
    load_pct: float
    voltage_v: float
    temperature_c: int
    status_bits: int
    moving: bool
    current_a: float


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def _packet(motor: int, instruction: int, params: bytes) -> bytes:
    body = bytes([motor, len(params) + 2, instruction]) + params
    return HEADER + body + bytes([checksum(body)])


def ping_packet(motor: int) -> bytes:
    return _packet(motor, PING, b"")


def read_packet(motor: int, address: int, length: int) -> bytes:
    return _packet(motor, READ, bytes([address, length]))


def write_packet(motor: int, address: int, data: bytes) -> bytes:
    return _packet(motor, WRITE, bytes([address]) + data)


def sync_read_packet(motors: list[int], address: int, length: int) -> bytes:
    return _packet(BROADCAST, SYNC_READ, bytes([address, length]) + bytes(motors))


def sync_write_packet(address: int, rows: dict[int, bytes]) -> bytes:
    lengths = {len(data) for data in rows.values()}
    if len(lengths) != 1:
        raise PacketError("Every motor needs the same data length")
    params = bytes([address, lengths.pop()])
    for motor, data in rows.items():
        params += bytes([motor]) + data
    return _packet(BROADCAST, SYNC_WRITE, params)


def parse_status(packet: bytes) -> Status:
    if len(packet) < 6 or packet[:2] != HEADER:
        raise PacketError("Not a status packet")
    motor, length, error = packet[2], packet[3], packet[4]
    if len(packet) != length + 4:
        raise PacketError("Status packet length does not match")
    if checksum(packet[2:-1]) != packet[-1]:
        raise PacketError(f"Bad checksum from motor {motor}")
    return Status(id=motor, error=error, params=bytes(packet[5:-1]))


def decode_signed(raw: int, sign_bit: int) -> int:
    magnitude = raw & ((1 << sign_bit) - 1)
    return -magnitude if raw & (1 << sign_bit) else magnitude


def encode_position(raw: int) -> bytes:
    return max(0, min(4095, int(raw))).to_bytes(2, "little")


def decode_present(block: bytes) -> Present:
    if len(block) != PRESENT_LENGTH:
        raise PacketError("Present block must be 15 bytes")
    word = lambda at: int.from_bytes(block[at : at + 2], "little")
    return Present(
        position=decode_signed(word(0), 15),
        speed=decode_signed(word(2), 15),
        load_pct=decode_signed(word(4), 10) / 10.0,
        voltage_v=block[6] / 10.0,
        temperature_c=block[7],
        status_bits=block[9],
        moving=bool(block[10]),
        current_a=decode_signed(word(13), 15) * 0.0065,
    )
