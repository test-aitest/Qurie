import json
import re
from dataclasses import dataclass
from pathlib import Path

from qurie.arm import body
from qurie.heat import fit
from qurie.heat.run import HeatLog

SAMPLES_FILE = "samples.jsonl"
SUMMARY_FILE = "summary.json"
PHASES = {"rise": "move", "heat": "warm", "fold": "return", "cool": "cool", "idle": "cool"}
PORT = re.compile(r"(/dev/[^\s,]+)")


class ImportRefused(ValueError):
    pass


@dataclass(frozen=True)
class LabRun:
    folder: Path
    port: str | None
    log: HeatLog
    load_kg: float = 0.0
    room_c: float | None = None


@dataclass(frozen=True)
class Imported:
    cert: fit.Certificate
    runs: tuple[LabRun, ...]
    port: str | None
    saved: Path | None


def read_run(folder: Path) -> LabRun:
    folder = Path(folder)
    samples, summary = folder / SAMPLES_FILE, folder / SUMMARY_FILE
    if not samples.is_file():
        raise ImportRefused(f"{folder} has no {SAMPLES_FILE}")
    if not summary.is_file():
        raise ImportRefused(f"{folder} has no {SUMMARY_FILE}, so the run has not finished")
    header, log = None, HeatLog()
    for line in samples.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("kind") == "start":
            header = row
        elif row.get("kind") == "sample" and row.get("phase") in PHASES:
            log.times_s.append(float(row["t"]))
            log.temps_c.append([float(v) for v in row["temp"]])
            log.current_a.append([float(v) for v in row["amps"]])
            log.voltage_v.append(min(float(v) for v in row["volts"]))
            log.phase.append(PHASES[row["phase"]])
            log.load_pct.append([float(v) for v in row.get("load", [])])
            log.angles_rad.append([float(v) for v in row.get("q", [])])
            log.speed_rad_s.append([float(v) for v in row.get("speed", [])])
    if header is None:
        raise ImportRefused(f"{folder} has no start row")
    if header.get("arm") != "real":
        raise ImportRefused(f"{folder} was recorded on the {header.get('arm', 'unknown')} arm, not the real one")
    if len(log.times_s) < 2:
        raise ImportRefused(f"{folder} has no samples")
    found = PORT.search(str(header.get("arm_note", "")))
    params = header.get("params") or {}
    load = float(params.get("carry_kg") or params.get("cube_kg") or 0.0)
    room = header.get("room_c")
    return LabRun(folder, found.group(1) if found else None, fit.with_model_current(log, load), load, None if room is None else float(room))


def import_runs(folders: list[Path], thermal: Path, record: Path | None = None, port: str | None = None) -> Imported:
    runs = tuple(read_run(folder) for folder in folders)
    ports = {run.port for run in runs if run.port}
    if port is None and len(ports) > 1:
        raise ImportRefused(f"The runs came from different ports: {', '.join(sorted(ports))}")
    port = port or next(iter(ports), None)
    rooms = [run.room_c for run in runs if run.room_c is not None]
    cert = fit.certify_runs([run.log for run in runs], room_hint=min(rooms) if rooms else None)
    if not cert.passed:
        return Imported(cert, runs, port, None)
    fingerprint = body.section(record, "fingerprint") if record is not None else None
    fit.save_thermal(thermal, cert, source="real", port=port, fingerprint=fingerprint, runs=[run.folder.name for run in runs], current="model")
    return Imported(cert, runs, port, thermal)


def knobs(found: Imported) -> dict:
    headers = [json.loads((run.folder / SAMPLES_FILE).read_text().splitlines()[0]) for run in found.runs]
    periods = [float((h.get("params") or {}).get("period_s") or 0.0) for h in headers]
    paces = [60.0 / period for period in periods if period > 0]
    minutes = [log_minutes(run.log) for run in found.runs]
    return {"weight_g": round(max(run.load_kg for run in found.runs) * 1000.0), "per_minute": round(max(paces), 1) if paces else 0.0, "minutes": round(max(minutes), 1)}


def log_minutes(log) -> float:
    return (log.times_s[-1] - log.times_s[0]) / 60.0 if log.times_s else 0.0


def lines(found: Imported) -> list[str]:
    cert = found.cert
    said = [f"Read {len(found.runs)} run{'s' if len(found.runs) > 1 else ''}: {', '.join(run.folder.name for run in found.runs)}"]
    for motor in cert.motors:
        said.append(
            f"{motor.joint}: τ {motor.tau_s / 60:.1f} min, {motor.gain:.1f} °C per A², room {motor.room_c:.1f} °C (Rth {motor.rth:.2f} K/W, Cth {motor.cth:.1f} J/K at {fit.R0:g} Ω)"
            if motor.fitted
            else f"{motor.joint}: warmed {motor.rise_k:.1f} °C, kept the typical values"
        )
    verdict = "passed" if cert.passed else "failed"
    said.append(
        f"The fit {verdict}: warming off by {cert.warm_rmse_c:.2f} °C (worst {cert.warm_max_c:.2f}), cooling off by {cert.cool_rmse_c:.2f} °C (worst {cert.cool_max_c:.2f}), room {cert.room_c:.1f} °C"
    )
    said.append(f"Saved {found.saved} for the arm on {found.port}" if found.saved else "Nothing was saved, because the fit did not pass")
    return said
