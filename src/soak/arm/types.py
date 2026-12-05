from dataclasses import dataclass, field

MOTOR_IDS = (1, 2, 3, 4, 5, 6)
STS3215_MODEL = 777


@dataclass(frozen=True)
class Health:
    temperature_c: list[float]
    voltage_v: list[float]
    current_a: list[float]
    load_pct: list[float]
    status_bits: list[int]
    max_temperature_c: list[int] = field(default_factory=lambda: [70] * 6)


@dataclass(frozen=True)
class MotorSettings:
    model: int
    max_temperature_c: int
    unloading_condition: int

    @property
    def cuts_power_when_hot(self) -> bool:
        return bool(self.unloading_condition & 0b100)
