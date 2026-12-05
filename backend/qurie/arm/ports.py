from serial.tools import list_ports

ADAPTER_IDS = {(0x1A86, 0x55D3), (0x1A86, 0x7523), (0x2E8A, 0x000A), (0x2886, 0x0058), (0x303A, 0x1001)}


def find() -> list[str]:
    found = []
    for port in list_ports.comports():
        if (port.vid, port.pid) in ADAPTER_IDS or "usbmodem" in port.device or "usbserial" in port.device:
            found.append(port.device.replace("/dev/tty.", "/dev/cu."))
    return sorted(set(found))
