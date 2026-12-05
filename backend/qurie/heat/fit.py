import json
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from qurie.heat.run import HeatLog
from qurie.sim import so101

R0 = so101.ServoThermal().resistance_ohm
ALPHA = so101.ServoThermal().alpha_per_k
TREF = so101.ServoThermal().tref_c
FIT_SHARE = 0.4
WARM_FIT_SHARE = 0.5
SENSOR_STEP_C = 1.0
COOL_FIT_S = 300.0
MIN_RISE_K = 5.0
PASS_RMSE_C = 1.0
PASS_MAX_C = 2.0
MIN_COOL_FOR_ROOM_S = 300
ROOM_BELOW_C = 3.0
ROOM_ABOVE_C = 15.0
TAU_BOUNDS = (5.0, 4 * 3600.0)
GAIN_BOUNDS = (1e-2, 1e5)
BOUND_SHARE = 0.02
IDENTIFIED = ("tau_s", "gain_k_per_a2", "room_c")
SMOOTH_READS = 5
WARMING = ("move", "warm")
THERMAL_FILE = "thermal.json"
HEAT_FILE = "heat.json"


@dataclass(frozen=True)
class MotorFit:
    joint: str
    fitted: bool
    rth: float
    cth: float
    rmse_c: float
    max_c: float
    rise_k: float
    start_c: list[float] | None = None
    room_c: float | None = None

    @property
    def tau_s(self) -> float:
        return self.rth * self.cth

    @property
    def gain(self) -> float:
        return self.rth * R0


@dataclass(frozen=True)
class Certificate:
    motors: list[MotorFit]
    hottest: int
    fit_until_s: float
    warm_rmse_c: float
    warm_max_c: float
    cool_rmse_c: float
    cool_max_c: float
    warm_samples: int
    cool_samples: int
    fit_spans: list[tuple[float, float]]
    predicted_times: list[float]
    passed: bool
    predicted: list[float]
    room_c: float | None = None
    generic: list[str] = field(default_factory=list)

    def servos(self, base: tuple[so101.ServoThermal, ...]) -> tuple[so101.ServoThermal, ...]:
        return tuple(replace(servo, rth_k_per_w=m.rth, cth_j_per_k=m.cth) if m.fitted else servo for servo, m in zip(base, self.motors))


def model_current(angles: np.ndarray, speeds: np.ndarray, times: np.ndarray, on: np.ndarray, load_kg: float, servos: tuple[so101.ServoThermal, ...] = so101.DEFAULT_SERVOS) -> np.ndarray:
    model = so101.build(held_load_kg=load_kg, scene=False)
    data = mujoco.MjData(model)
    angles, speeds, times = np.asarray(angles, float), np.asarray(speeds, float), np.asarray(times, float)
    kernel = np.ones(SMOOTH_READS) / SMOOTH_READS
    smooth = np.column_stack([np.convolve(speeds[:, j], kernel, mode="same") for j in range(speeds.shape[1])])
    accel = np.gradient(smooth, times, axis=0) if len(times) > 1 else np.zeros_like(smooth)
    kt = np.array([servo.kt_nm_per_a for servo in servos])
    count = angles.shape[1]
    current = np.zeros_like(angles)
    for index in range(len(times)):
        data.qpos[:count], data.qvel[:count], data.qacc[:count] = angles[index], smooth[index], accel[index]
        mujoco.mj_inverse(model, data)
        current[index] = np.minimum(np.abs(data.qfrc_inverse[:count]), so101.TORQUE_LIMIT_NM) / kt
    return np.where(np.asarray(on, bool)[:, None], current, 0.0)


def with_model_current(log: HeatLog, load_kg: float) -> HeatLog:
    on = np.isin(log.phase, (*WARMING, "return"))
    current = model_current(np.array(log.angles_rad, float), np.array(log.speed_rad_s, float), np.array(log.times_s, float), on, load_kg)
    return replace(log, current_a=current.tolist())


def simulate(rth: float, cth: float, current: np.ndarray, room_c: float, start_c: float, dt: float = 1.0) -> np.ndarray:
    temps = np.empty(len(current))
    temp = start_c
    for i, amps in enumerate(current):
        temps[i] = temp
        power = amps * amps * R0 * (1.0 + ALPHA * (temp - TREF))
        temp += dt * (power - (temp - room_c) / rth) / cth
    return temps


def room_bounds(temps: np.ndarray, cooling: np.ndarray, guess_c: float) -> tuple[float, float]:
    low = min(guess_c, float(np.min(temps))) - ROOM_BELOW_C
    falling = cooling[-1] < cooling[0]
    high = float(np.min(cooling)) + 1.0 if falling else float(np.max(temps)) + ROOM_ABOVE_C
    return low, max(high, low + 1.0)


def _cooling(temps: np.ndarray, current: np.ndarray) -> np.ndarray:
    peak = int(np.argmax(temps))
    after = np.arange(len(temps)) > peak
    return after & (current <= np.max(current[: peak + 1]) / 2)


def fit_motor(times: np.ndarray, temps: np.ndarray, current: np.ndarray, room_c: float | None = None, share: float = FIT_SHARE, joint: str = "") -> MotorFit:
    cut = max(10, int(len(times) * share))
    used = np.arange(len(times)) < cut
    guess = float(temps[0]) if room_c is None else room_c
    cooling = _cooling(temps[:cut], current[:cut])
    bounds = room_bounds(temps[:cut], temps[:cut][cooling], guess) if room_c is None and cooling.sum() >= MIN_COOL_FOR_ROOM_S else None
    found = fit_on(temps, current, guess, used, [0], joint, room_range=bounds)
    return replace(found, rise_k=float(temps.max() - temps[0]))


def simulate_segments(rth: float, cth: float, current: np.ndarray, room_c: float, starts: list[int], start_c: np.ndarray) -> np.ndarray:
    temps = np.empty(len(current))
    bounds = [*starts, len(current)]
    for k, (begin, end) in enumerate(pairwise(bounds)):
        temps[begin:end] = simulate(rth, cth, current[begin:end], room_c, float(start_c[k]))
    return temps


def fit_on(temps: np.ndarray, current: np.ndarray, room_c: float, used: np.ndarray, starts: list[int], joint: str = "", room_range: tuple[float, float] | None = None) -> MotorFit:
    readings = temps[starts].astype(float)
    count = len(starts)
    rooms = 0 if room_range is None else 1

    def parts(params: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        tau, gain = np.exp(params[:2])
        rth = gain / R0
        room = float(params[2]) if rooms else room_c
        return rth, tau / rth, room, readings + params[2 + rooms :]

    def residual(params: np.ndarray) -> np.ndarray:
        rth, cth, room, start_c = parts(params)
        return (simulate_segments(rth, cth, current, room, starts, start_c) - temps)[used]

    low = [np.log(TAU_BOUNDS[0]), np.log(GAIN_BOUNDS[0]), *([room_range[0]] if rooms else []), *[-SENSOR_STEP_C / 2] * count]
    high = [np.log(TAU_BOUNDS[1]), np.log(GAIN_BOUNDS[1]), *([room_range[1]] if rooms else []), *[SENSOR_STEP_C / 2] * count]
    start_room = [float(np.clip(room_c, *room_range))] if rooms else []
    best = least_squares(residual, x0=[np.log(600.0), np.log(gain_guess(temps, current, room_c, used)), *start_room, *[0.0] * count], bounds=(low, high))
    rth, cth, room, start_c = parts(best.x)
    rth, cth = float(rth), float(cth)
    error = (simulate_segments(rth, cth, current, room, starts, start_c) - temps)[~used]
    return MotorFit(
        joint=joint,
        fitted=True,
        rth=rth,
        cth=cth,
        rmse_c=float(np.sqrt(np.mean(error**2))) if len(error) else 0.0,
        max_c=float(np.max(np.abs(error))) if len(error) else 0.0,
        rise_k=float(temps.max() - temps[0]),
        start_c=[float(v) for v in start_c],
        room_c=float(room),
    )


def gain_guess(temps: np.ndarray, current: np.ndarray, room_c: float, used: np.ndarray) -> float:
    power = float(np.mean(current[used] ** 2)) if used.any() else 0.0
    rise = max(float(np.max(temps) - room_c), 1.0)
    return float(np.clip(rise / power if power > 0 else 10.0 * R0, GAIN_BOUNDS[0] * 2, GAIN_BOUNDS[1] / 2))


def at_bound(found: MotorFit) -> bool:
    return any(value <= low * (1 + BOUND_SHARE) or value >= high * (1 - BOUND_SHARE) for value, (low, high) in ((found.tau_s, TAU_BOUNDS), (found.gain, GAIN_BOUNDS)))


def per_second(log: HeatLog) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times = np.array(log.times_s, float)
    temps = np.array(log.temps_c, float)
    current = np.array(log.current_a, float)
    phase = np.array(log.phase)
    index = np.floor(times - times[0] + 1e-6).astype(int)
    count = int(index[-1]) + 1
    edges = np.searchsorted(index, np.arange(count + 1))
    binned_t = np.full((count, temps.shape[1]), np.nan)
    binned_a = np.full((count, temps.shape[1]), np.nan)
    binned_p = np.full(count, "", dtype=object)
    for second in range(count):
        low, high = edges[second], edges[second + 1]
        if high > low:
            binned_t[second] = np.median(temps[low:high], axis=0)
            binned_a[second] = np.sqrt(np.mean(current[low:high] ** 2, axis=0))
            binned_p[second] = phase[high - 1]
    for second in range(1, count):
        if not binned_p[second]:
            binned_t[second], binned_a[second], binned_p[second] = binned_t[second - 1], binned_a[second - 1], binned_p[second - 1]
    return times[0] + np.arange(count, dtype=float), binned_t, binned_a, binned_p.astype(str)


def outliers(temps: np.ndarray) -> np.ndarray:
    padded = np.concatenate([temps[:1], temps, temps[-1:]])
    middle = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    return np.any(np.abs(temps - middle) > SENSOR_STEP_C, axis=1)


def certify(log: HeatLog, room_c: float | None = None, warm_share: float = WARM_FIT_SHARE, cool_fit_s: float = COOL_FIT_S) -> Certificate:
    return certify_runs([log], room_c, warm_share, cool_fit_s)


def _windows(times: np.ndarray, temps: np.ndarray, phase: np.ndarray, warm_share: float, cool_fit_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]]:
    warming = np.isin(phase, WARMING)
    cut = min(max(10, int(int(warming.sum()) * warm_share)), len(times))
    cool_start = float(times[~warming][0]) if (~warming).any() else float(times[-1])
    cooling = ~warming & (times < cool_start + cool_fit_s)
    used = ((np.arange(len(times)) < cut) | cooling) & ~outliers(temps)
    return warming, cooling, used, (float(times[0]), float(times[cut - 1])), (cool_start, min(cool_start + cool_fit_s, float(times[-1])))


def certify_runs(logs: list[HeatLog], room_c: float | None = None, warm_share: float = WARM_FIT_SHARE, cool_fit_s: float = COOL_FIT_S, room_hint: float | None = None) -> Certificate:
    pieces, starts, spans, offset = [], [], [], 0.0
    for log in logs:
        times, temps, current, phase = per_second(log)
        times = times - times[0] + offset
        warming, cooling, used, warm_span, cool_span = _windows(times, temps, phase, warm_share, cool_fit_s)
        starts.append(sum(len(piece[0]) for piece in pieces))
        pieces.append((times, temps, current, warming, cooling, used))
        spans.extend([warm_span, cool_span])
        offset = float(times[-1]) + 1.0
    times, temps, current, warming, cooling, used = (np.concatenate([piece[k] for piece in pieces]) for k in range(6))
    firsts = temps[starts]
    guess = (float(np.min(firsts[0])) if room_hint is None else min(room_hint, float(np.min(firsts[0])))) if room_c is None else room_c
    motors = []
    defaults = so101.DEFAULT_SERVOS
    for index, joint in enumerate(so101.JOINTS):
        rise = max(float(piece[1][:, index].max() - piece[1][0, index]) for piece in pieces)
        bounds = room_bounds(temps[:, index], temps[cooling & used, index], guess) if room_c is None and (cooling & used).sum() >= MIN_COOL_FOR_ROOM_S else None
        found = fit_on(temps[:, index], current[:, index], guess, used, starts, joint, room_range=bounds) if rise >= MIN_RISE_K else None
        if found is None or at_bound(found):
            found = MotorFit(joint=joint, fitted=False, rth=defaults[index].rth_k_per_w, cth=defaults[index].cth_j_per_k, rmse_c=0.0, max_c=0.0, rise_k=rise, room_c=guess)
        motors.append(found)
    hottest = int(np.argmax(temps.max(axis=0)))
    best = motors[hottest]
    room = best.room_c if best.room_c is not None else guess
    start = np.array(best.start_c) if best.start_c is not None else firsts[:, hottest].astype(float)
    predicted = simulate_segments(best.rth, best.cth, current[:, hottest], room, starts, start)
    error = predicted - temps[:, hottest]
    clean = np.concatenate([~outliers(piece[1]) for piece in pieces])
    warm = warming & ~used & clean
    cool = ~warming & ~used & clean

    def stats(mask: np.ndarray) -> tuple[float, float]:
        if not mask.any():
            return 0.0, 0.0
        return float(np.sqrt(np.mean(error[mask] ** 2))), float(np.max(np.abs(error[mask])))

    warm_rmse, warm_max = stats(warm)
    cool_rmse, cool_max = stats(cool)
    passed = best.fitted and bool(warm.any()) and bool(cool.any()) and warm_rmse <= PASS_RMSE_C and warm_max <= PASS_MAX_C and cool_rmse <= PASS_RMSE_C and cool_max <= PASS_MAX_C
    return Certificate(
        motors=motors,
        hottest=hottest,
        fit_until_s=spans[0][1],
        warm_rmse_c=warm_rmse,
        warm_max_c=warm_max,
        cool_rmse_c=cool_rmse,
        cool_max_c=cool_max,
        warm_samples=int(warm.sum()),
        cool_samples=int(cool.sum()),
        fit_spans=spans,
        predicted_times=[float(t) for t in times],
        passed=passed,
        predicted=[round(float(v), 2) for v in predicted],
        room_c=round(float(room), 2),
        generic=[m.joint for m in motors if not m.fitted],
    )


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def save_thermal(path: Path, cert: Certificate, source: str = "sim", port: str | None = None, fingerprint: dict | None = None, runs: list[str] | None = None, current: str | None = None) -> None:
    if not cert.passed:
        raise ValueError("Only a passed heat calibration is saved for the arm")
    extra = {key: value for key, value in (("fingerprint", fingerprint), ("runs", runs), ("current", current)) if value is not None}
    _write(
        path,
        {
            "source": source,
            "port": port,
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "room_c": cert.room_c,
            **extra,
            "identified": list(IDENTIFIED),
            "motors": [
                {"joint": m.joint, "fitted": m.fitted, "tau_s": round(m.tau_s, 2), "gain_k_per_a2": round(m.gain, 4), "room_c": m.room_c, "rth_k_per_w": m.rth, "cth_j_per_k": m.cth}
                for m in cert.motors
            ],
        },
    )


def load_servos(path: Path, base: tuple[so101.ServoThermal, ...], torque_loss_per_c: float | None = None) -> tuple[so101.ServoThermal, ...]:
    if torque_loss_per_c is not None:
        base = tuple(replace(servo, torque_loss_per_c=torque_loss_per_c) for servo in base)
    if not path.is_file():
        return base
    measured = {m["joint"]: m for m in json.loads(path.read_text())["motors"] if m["fitted"]}
    return tuple(
        replace(servo, rth_k_per_w=measured[name]["rth_k_per_w"], cth_j_per_k=measured[name]["cth_j_per_k"]) if name in measured else servo for name, servo in zip(so101.JOINTS, base, strict=True)
    )


def save_check(path: Path, cert: Certificate, log: HeatLog) -> None:
    _write(path, {"cert": asdict(cert), "log": asdict(log)})
