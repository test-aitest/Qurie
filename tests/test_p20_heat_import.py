import json
from pathlib import Path

import numpy as np
import pytest

from qurie import cli
from qurie.arm import body
from qurie.heat import fit, lab_import
from qurie.settings import Settings
from qurie.sim import so101

ROOM_C, RTH, CTH = 24.0, 11.0, 66.0
PORT = "/dev/cu.usbmodem1"
SECONDS = (("rise", 30.0), ("heat", 1200.0), ("fold", 40.0), ("cool", 1200.0))


SWING = np.array([0.0, 1.0, 0.5, -0.5, 0.0, 0.0]) * np.radians(60.0)
UPRIGHT = np.array([0.0, -0.25, -1.21, 0.0, 0.0, 0.286])
PERIOD_S = 4.0
WEIGHT_KG = 0.2


def motion(times: np.ndarray, phases: list[str]) -> tuple[np.ndarray, np.ndarray]:
    moving = np.isin(phases, ("rise", "heat"))[:, None]
    share = (1.0 - np.cos(2.0 * np.pi * times / PERIOD_S)) / 2.0
    rate = np.pi / PERIOD_S * np.sin(2.0 * np.pi * times / PERIOD_S)
    return np.where(moving, UPRIGHT + SWING * share[:, None], UPRIGHT), np.where(moving, SWING * rate[:, None], 0.0)


def lab_run(folder: Path, start_c: float, arm: str = "real", finished: bool = True, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    times, phases = [], []
    clock = 0.0
    for phase, span in SECONDS:
        for at in np.arange(clock, clock + span, 0.1):
            times.append(float(at))
            phases.append(phase)
        clock += span
    times = np.array(times)
    angles, speeds = motion(times, phases)
    on = np.isin(phases, ("rise", "heat", "fold"))
    current = fit.model_current(angles, speeds, times, on, WEIGHT_KG)
    shoulder = fit.simulate(RTH, CTH, current[:, 1], ROOM_C, start_c, dt=0.1)
    rows = [
        {
            "kind": "start",
            "program": "amplitude-60deg-200g",
            "params": {"carry_kg": WEIGHT_KG},
            "arm": arm,
            "arm_note": f"{PORT}, calibration from the motors' range registers",
            "room_c": ROOM_C,
            "joints": list(so101.JOINTS),
        }
    ]
    for index, (at, phase, temp) in enumerate(zip(times, phases, shoulder, strict=True)):
        read = float(np.round(temp)) + (30.0 if rng.random() < 0.005 else 0.0)
        rows.append(
            {
                "kind": "sample",
                "t": round(float(at), 3),
                "phase": phase,
                "q": [round(float(v), 5) for v in angles[index]],
                "speed": [round(float(v), 4) for v in speeds[index]],
                "load": [0.0] * 6,
                "amps": [0.0, 0.03, 0.0, 0.0, 0.0, 0.0],
                "volts": [12.0] * 6,
                "temp": [start_c, read, start_c, start_c, start_c, start_c],
                "status": [0] * 6,
            }
        )
    (folder / lab_import.SAMPLES_FILE).write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    if finished:
        (folder / lab_import.SUMMARY_FILE).write_text(json.dumps({"program": "amplitude-60deg-200g"}) + "\n")
    return folder


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("QURIE_HOME", str(tmp_path / ".qurie"))
    monkeypatch.delenv("QURIE_ARM", raising=False)
    return Settings.from_env()


def test_two_runs_are_fitted_together_and_saved_as_this_arms_heat_values(home, tmp_path, capsys):
    record = body.path_for(home)
    body.write(record, "fingerprint", body.fingerprint("feetech_sts", {m: 777 for m in range(1, 7)}, [(0, 4095)] * 6, (1, 2, 3, 4, 5, 6)), "probe", PORT)
    first = lab_run(tmp_path / "runs" / "swing-a", start_c=ROOM_C + 2.0, seed=1)
    second = lab_run(tmp_path / "runs" / "swing-b", start_c=ROOM_C + 6.0, seed=2)
    assert cli.main(["heat", "import", str(first), str(second)]) == 0
    saved = json.loads(home.path("robot", fit.THERMAL_FILE).read_text())
    assert saved["source"] == "real" and saved["port"] == PORT and saved["saved_at"]
    assert saved["fingerprint"] == body.section(record, "fingerprint")
    assert saved["runs"] == ["swing-a", "swing-b"]
    shoulder = next(m for m in saved["motors"] if m["joint"] == "shoulder_lift")
    assert shoulder["fitted"] and shoulder["rth_k_per_w"] == pytest.approx(RTH, rel=0.05) and shoulder["cth_j_per_k"] == pytest.approx(CTH, rel=0.05)
    assert saved["room_c"] == pytest.approx(ROOM_C, abs=0.5)
    out = capsys.readouterr().out
    assert "Read 2 runs: swing-a, swing-b" in out and "The fit passed" in out
    assert saved["current"] == "model" and saved["identified"] == ["tau_s", "gain_k_per_a2", "room_c"]
    assert shoulder["tau_s"] == pytest.approx(RTH * CTH, rel=0.05)
    assert fit.load_servos(home.path("robot", fit.THERMAL_FILE), so101.DEFAULT_SERVOS)[1].rth_k_per_w == pytest.approx(RTH, rel=0.05)


def test_the_combined_fit_matches_each_run_on_its_own(tmp_path):
    runs = [lab_import.read_run(lab_run(tmp_path / name, start_c=start, seed=seed)) for name, start, seed in (("a", 26.0, 1), ("b", 30.0, 2))]
    together = fit.certify_runs([run.log for run in runs])
    alone = fit.certify(runs[0].log)
    assert together.passed and alone.passed
    assert together.motors[1].rth == pytest.approx(alone.motors[1].rth, rel=0.03)
    assert len(together.fit_spans) == 4 and together.warm_samples > alone.warm_samples


def test_an_unfinished_or_simulated_run_is_refused(home, tmp_path, capsys):
    running = lab_run(tmp_path / "running", start_c=26.0, finished=False)
    assert cli.main(["heat", "import", str(running)]) == 1
    assert "has no summary.json" in capsys.readouterr().err
    sim = lab_run(tmp_path / "sim", start_c=26.0, arm="sim")
    assert cli.main(["heat", "import", str(sim)]) == 1
    assert "recorded on the sim arm" in capsys.readouterr().err
    assert not home.path("robot", fit.THERMAL_FILE).exists()


def test_a_fit_that_does_not_pass_saves_nothing(home, tmp_path, capsys):
    folder = lab_run(tmp_path / "flat", start_c=26.0)
    rows = [json.loads(line) for line in (folder / lab_import.SAMPLES_FILE).read_text().splitlines()]
    for index, row in enumerate(rows):
        if row["kind"] == "sample":
            row["temp"][1] = 26.0 + (8.0 if (index // 600) % 2 else 0.0)
    (folder / lab_import.SAMPLES_FILE).write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert cli.main(["heat", "import", str(folder)]) == 1
    assert "Nothing was saved" in capsys.readouterr().out
    assert not home.path("robot", fit.THERMAL_FILE).exists()


def test_the_plain_heat_command_still_starts_heat_calibration():
    args = cli.build_parser().parse_args(["heat", "--wait"])
    assert args.what is None and args.folders == [] and args.wait
