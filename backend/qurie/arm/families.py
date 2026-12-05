import math
from dataclasses import dataclass

from qurie.arm import sts
from qurie.arm.sim_servos import DEFAULT_MAX_TEMPERATURE_C
from qurie.arm.types import STS3215_MODEL
from qurie.sim.so101 import STALL_CURRENT_A, TORQUE_LIMIT_NM, ServoThermal


@dataclass(frozen=True)
class Register:
    name: str
    address: int
    length: int
    scale: float


@dataclass(frozen=True)
class FamilyProfile:
    bus: str
    models: tuple[tuple[int, str], ...]
    ticks_per_turn: int
    center_tick: int
    model_address: int
    min_address: int
    max_address: int
    sram_start: int
    torque_limit_address: int | None
    torque_limit_full: int
    full_load_pct: float
    load_sign: int
    contact_share: float
    rated_nm: float
    sensor_step_c: float
    max_rise_c_per_s: float
    protection: tuple[Register, ...] = ()

    @property
    def rad_per_tick(self) -> float:
        return 2 * math.pi / self.ticks_per_turn

    def motor_name(self, number: int) -> str:
        return dict(self.models).get(number, f"model {number}")

    def unset(self, low: int, high: int) -> bool:
        return high <= low

    def unbounded(self, low: int, high: int) -> bool:
        return self.unset(low, high) or (low <= 0 and high >= self.ticks_per_turn - 1)

    def middle(self, low: int, high: int) -> float:
        return float(self.center_tick) if self.unset(low, high) else (low + high) / 2.0


def fastest_rise_c_per_s(stall_a: float, servo: ServoThermal, hottest_c: float) -> float:
    return stall_a**2 * servo.resistance_ohm * (1.0 + servo.alpha_per_k * (hottest_c - servo.tref_c)) / servo.cth_j_per_k


FEETECH_STS = FamilyProfile(
    bus="feetech_sts",
    models=((STS3215_MODEL, "STS3215"),),
    ticks_per_turn=4096,
    center_tick=2048,
    model_address=sts.MODEL_NUMBER,
    min_address=sts.MIN_POSITION,
    max_address=sts.MAX_POSITION,
    sram_start=sts.TORQUE_ENABLE,
    torque_limit_address=None,
    torque_limit_full=1000,
    full_load_pct=100.0,
    load_sign=-1,
    contact_share=0.3,
    rated_nm=TORQUE_LIMIT_NM,
    sensor_step_c=1.0,
    max_rise_c_per_s=fastest_rise_c_per_s(STALL_CURRENT_A, ServoThermal(), DEFAULT_MAX_TEMPERATURE_C),
    protection=(
        Register("max_torque_limit_pct", 16, 2, 0.1),
        Register("protect_switch", 19, 1, 1.0),
        Register("p_gain", 21, 1, 1.0),
        Register("d_gain", 22, 1, 1.0),
        Register("i_gain", 23, 1, 1.0),
        Register("protection_current_a", 28, 2, 0.0065),
        Register("protective_torque_pct", 34, 1, 1.0),
        Register("protection_time_s", 35, 1, 0.01),
        Register("overload_torque_pct", 36, 1, 1.0),
        Register("torque_limit_pct", 48, 2, 0.1),
    ),
)
FAMILIES = (FEETECH_STS,)


def by_bus(bus: str) -> FamilyProfile | None:
    return next((family for family in FAMILIES if family.bus == bus), None)
