import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from qurie.sim import so101

LIFT_FAIL_DEG = 25.0
SCAN_C = (30.0, 90.0)
SCAN_STEP_C = 1.0
LOSS_BOUNDS = (0.0, 0.03)
LOSS_TOLERANCE = 2e-4
LOAD_SHARE = 0.95


@dataclass(frozen=True)
class Motion:
    times_s: tuple[float, ...]
    goals: tuple[tuple[float, ...], ...]
    period_s: float
    load_kg: float
    room_c: float
    temps_c: tuple[float, ...]
    joint: int
    failed_c: float
    loads: tuple[tuple[float, float], ...] = ()

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "Motion":
        return cls(
            tuple(data["times_s"]),
            tuple(tuple(row) for row in data["goals"]),
            data["period_s"],
            data["load_kg"],
            data["room_c"],
            tuple(data["temps_c"]),
            data["joint"],
            data["failed_c"],
            tuple(tuple(row) for row in data.get("loads", ())),
        )


def read_log(path: Path, cycles: int = 2) -> Motion:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    start = next(row for row in rows if row["kind"] == "start")
    limit = math.radians(start.get("lag_deg", LIFT_FAIL_DEG))
    period = float(start["params"]["period_s"])
    stop = next(row for row in rows if row["kind"] == "event" and row.get("event") == "stop" and row.get("reason") == "lag")
    moving = [row for row in rows if row["kind"] == "sample" and row.get("goal") and row["phase"] == "heat" and row["t"] <= stop["t"]]
    joint = int(np.argmax([abs(g - q) for g, q in zip(moving[-1]["goal"], moving[-1]["q"], strict=True)]))
    failed = moving[-1]
    for row in reversed(moving):
        if abs(row["goal"][joint] - row["q"][joint]) <= limit:
            break
        failed = row
    began = moving[0]["t"] + period
    window = [row for row in moving if began <= row["t"] < began + cycles * period]
    loads = defaultdict(list)
    for row in moving:
        if row["t"] < failed["t"] - period:
            loads[row["temp"][joint]].append(abs(row["load"][joint]))
    trend = tuple((float(temp), float(np.quantile(values, LOAD_SHARE))) for temp, values in sorted(loads.items()) if len(values) >= 50)
    return Motion(
        times_s=tuple(round(row["t"] - began, 3) for row in window),
        goals=tuple(tuple(row["goal"]) for row in window),
        period_s=period,
        load_kg=float(start["params"].get("carry_kg", 0.0)),
        room_c=float(start["room_c"]),
        temps_c=tuple(float(v) for v in failed["temp"]),
        joint=joint,
        failed_c=float(failed["temp"][joint]),
        loads=trend,
    )


def worst_lag_deg(motion: Motion, temp_c: float, loss_per_c: float, servos: tuple[so101.ServoThermal, ...] = so101.DEFAULT_SERVOS) -> float:
    nominal = so101.build(servos, room_c=motion.room_c, held_load_kg=motion.load_kg, scene=False)
    model = so101.build(servos, room_c=motion.room_c, held_load_kg=motion.load_kg, scene=False)
    temps = np.array(motion.temps_c, float)
    temps[motion.joint] = temp_c
    so101.derate(model, nominal, temps, loss_per_c)
    actuators = [model.actuator(name).id for name in so101.JOINTS]
    columns = [int(model.jnt_qposadr[model.joint(name).id]) for name in so101.JOINTS]
    heat = [int(model.actuator_actadr[a]) for a in actuators]
    times, goals = np.array(motion.times_s), np.array(motion.goals)
    grid = np.arange(0.0, times[-1], model.opt.timestep)
    reference = np.stack([np.interp(grid, times, goals[:, j]) for j in range(goals.shape[1])], axis=1)
    data = mujoco.MjData(model)
    data.qpos[columns] = reference[0]
    worst = 0.0
    for at, goal in zip(grid, reference, strict=True):
        data.act[heat] = temps - motion.room_c
        data.ctrl[actuators] = goal
        mujoco.mj_step(model, data)
        if at >= motion.period_s:
            worst = max(worst, abs(goal[motion.joint] - data.qpos[columns[motion.joint]]))
    return math.degrees(worst)


def failure_c(motion: Motion, loss_per_c: float, scan: tuple[float, float] = SCAN_C, step: float = SCAN_STEP_C) -> float | None:
    for temp in np.arange(scan[0], scan[1] + step / 2, step):
        if worst_lag_deg(motion, float(temp), loss_per_c) > LIFT_FAIL_DEG:
            return float(temp)
    return None


def fit_failure(motion: Motion, bounds: tuple[float, float] = LOSS_BOUNDS, tolerance: float = LOSS_TOLERANCE) -> float:
    low, high = bounds
    while high - low > tolerance:
        middle = (low + high) / 2.0
        found = failure_c(motion, middle)
        if found is None or found > motion.failed_c:
            low = middle
        else:
            high = middle
    return round(high, 4)


def trend_loss(motion: Motion, alpha_per_k: float = so101.ServoThermal().alpha_per_k, tref_c: float = so101.ServoThermal().tref_c) -> float:
    temps, loads = np.array(motion.loads).T

    def miss(params: np.ndarray) -> np.ndarray:
        level, loss = params
        above = temps - tref_c
        return level * (1.0 + alpha_per_k * above) / (1.0 - loss * above) - loads

    found = least_squares(miss, x0=[float(loads[0]), 0.005], bounds=([0.0, 0.0], [200.0, 0.02]))
    return round(float(found.x[1]), 4)
