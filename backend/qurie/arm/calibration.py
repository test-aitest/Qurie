import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from qurie.sim.so101 import JOINTS

TICKS_PER_TURN = 4096
RAD_PER_TICK = 2 * math.pi / TICKS_PER_TURN


@dataclass(frozen=True)
class Calibration:
    zero_ticks: tuple[float, ...]
    sign: tuple[int, ...]

    @classmethod
    def centered(cls) -> "Calibration":
        return cls(zero_ticks=(2048.0,) * len(JOINTS), sign=(1,) * len(JOINTS))

    @classmethod
    def from_lerobot(cls, path: Path) -> "Calibration":
        data = json.loads(path.read_text())
        zero, sign = [], []
        for joint in JOINTS:
            row = data[joint]
            zero.append((row["range_min"] + row["range_max"]) / 2.0)
            sign.append(-1 if row.get("drive_mode", 0) else 1)
        return cls(zero_ticks=tuple(zero), sign=tuple(sign))

    @classmethod
    def from_ranges(cls, ticks: list[tuple[int, int]], radians: list[tuple[float, float]]) -> "Calibration":
        zero = [(low + high) / 2.0 - (lo + hi) / 2.0 / RAD_PER_TICK for (low, high), (lo, hi) in zip(ticks, radians, strict=True)]
        return cls(zero_ticks=tuple(zero), sign=(1,) * len(zero))

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        data = json.loads(path.read_text())
        return cls(zero_ticks=tuple(data["zero_ticks"]), sign=tuple(data["sign"]))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    def to_radians(self, ticks: np.ndarray) -> np.ndarray:
        return (np.asarray(ticks, float) - np.asarray(self.zero_ticks)) * RAD_PER_TICK * np.asarray(self.sign)

    def to_ticks(self, radians: np.ndarray) -> np.ndarray:
        return np.asarray(self.zero_ticks) + np.asarray(radians, float) * np.asarray(self.sign) / RAD_PER_TICK

    def shifted(self, radians: np.ndarray) -> "Calibration":
        zero = np.asarray(self.zero_ticks) + np.asarray(radians, float) * np.asarray(self.sign) / RAD_PER_TICK
        return Calibration(zero_ticks=tuple(float(z) for z in zero), sign=self.sign)
