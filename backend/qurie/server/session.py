import functools
import hashlib
import json
import logging
import math
import os
import struct
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from qurie import ledger, live
from qurie.arm import body, home, home_pose, ports, preflight, quirks, sentinel
from qurie.arm import setup as harness
from qurie.arm.bus import BusError
from qurie.arm.calibration import Calibration
from qurie.arm.guard import Leash, measured_window, servo_window
from qurie.arm.home import REST_RAD, STEP_S, FoldBack, Trail, rest_pose
from qurie.arm.limits import model_limits
from qurie.arm.sim_arm import SimArm
from qurie.brain import advise, memory, notes, pages, recall
from qurie.crew import agent, motion, reader, video
from qurie.heat import fit, plan
from qurie.heat.run import STEP_S as TEST_STEP_S
from qurie.heat.run import HeatTest
from qurie.learn import cloud, gate, realistic, tune
from qurie.learn.cloud import GPU_PLAN, CloudCoach
from qurie.learn.coach import Coach, LearnPlan
from qurie.limits import HEAD, Meter, Quota, dollars, task_cap
from qurie.robots import catalog, store
from qurie.settings import Settings, env
from qurie.sim import so101, task

SIM_SPEED = float(env("SIM_SPEED", "30"))
FRAME_HZ = 30.0
REAL_FRAME_EVERY = 3
FIELD_MAGIC = b"SKF1"
MATCH_POSE = np.array([0.0, -0.243787, 0.282315, -0.038528, 0.0, 0.35])
GLIDE_S = 2.5
STOPPED_BY_YOU = "Stopped by you"
BEAT_S = sentinel.STALE_S / 4
COOL_STEP_S = 1.0
CONNECT_PATH = ["pick", "found", "pose", "mirror", "plan", "test", "cert", "learn", "ready", "live", "done"]
PLAIN_PATH = ["home", "plan", "test", "cert", "learn", "ready", "live", "done"]
ROUNDS = 8
SIDE = "measured"
CHECK = realistic.RealCheck()
PLACES = {"local": "mac", "cloud": "gpu"}
YOU = "you"
CHOICE_IDS = "ABC"
AGREED = ("by", "model", "summary", "how", "why", "asked", "video", "measured")


def field_frame(at: float, cycle: int, joints: np.ndarray, cubes: np.ndarray, temps: np.ndarray, alive: np.ndarray, stop_at_c: float) -> bytes:
    arms, frames, _ = joints.shape
    head = FIELD_MAGIC + struct.pack("<HHHHff", arms, frames, cycle, 0, at, stop_at_c)
    return head + joints.astype("<f4").tobytes() + cubes.astype("<f4").tobytes() + temps.astype("<f4").tobytes() + alive.astype("u1").tobytes()


log = logging.getLogger("qurie.session")


@contextmanager
def awake(real: bool):
    keeper = None
    if real:
        try:
            keeper = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        except OSError:
            log.warning("caffeinate is not available, so the Mac may sleep while the arm moves")
    try:
        yield
    finally:
        if keeper is not None:
            keeper.terminate()
            keeper.wait()


def _cited(line, sources: dict[str, str]) -> str:
    return f"{line.text} ({', '.join(sorted({sources[cite] for cite in line.cites}))})"


class Superseded(RuntimeError):
    pass


def fresh_gate() -> dict:
    return {"done": 0, "of": 0, "share": 0.0, "result": None, "prediction": None, "sha256": "", "commit": ""}


def fresh_motion() -> dict:
    return {
        "state": "",
        "ask": "",
        "wants": "",
        "by": "",
        "model": "",
        "values": None,
        "summary": "",
        "labels": {},
        "how": "",
        "why": {},
        "asked": "",
        "note": "",
        "video": None,
        "measured": None,
        "path": None,
        "per_minute": None,
        "blocked": "",
        "warned": "",
        "question": None,
        "left": 0,
    }


def fresh_metered() -> dict:
    return {"learn": 0.0, "check": 0.0}


def fresh_learn(compute: str = "mac") -> dict:
    worlds = GPU_PLAN.worlds if compute == "gpu" else LearnPlan().worlds
    return {"progress": 0.0, "tests": [], "iteration": 0, "of": 0, "paused": "", "finished": False, "elapsed_s": 0.0, "per_iteration_s": 0.0, "round_sim_s": 0.0, "where": compute, "worlds": worlds}


def fresh_rounds() -> dict:
    return {"round": 0, "of": 0, "where": "", "final": False, "status": "", "change": "", "progress": 0.0, "best": None, "history": [], "done": False, "stopped": "", "note": ""}


AWAY = "The arm is away. Connect it, then open this plan again to run it"


class Session:
    def __init__(self, settings: Settings, hub, quota: Quota | None = None):
        self.settings = settings
        self.hub = hub
        self.quota = quota or Quota.unlimited()
        self.lock = threading.RLock()
        self.job = uuid.uuid4().hex[:8]
        self.stage = "home"
        self.connected = False
        self.pose_deg: float | None = None
        self.skipped: set[str] = set()
        self.arm = None
        self.arm_mode = "none"
        self.away = False
        self.port: str | None = None
        self.check: dict | None = None
        self.start_c: list[float] | None = None
        self.trail: Trail | None = None
        self.fold: FoldBack | None = None
        self.harness: harness.Setup | None = None
        self.stop_reason = ""
        self.cooling: dict | None = None
        self.setup_paused = False
        self.beats: sentinel.Heartbeat | None = None
        self.sentry = None
        self.sentry_window = 0.0
        self.last_beat = 0.0
        self.attached_kg = 0.0
        self.attached_size_m: float | None = None
        self.robot = self._saved_robot()
        self.request = ""
        self.spec: task.Spec | None = None
        self.cuts_at_c = 70.0
        self.crew: list[dict] = []
        self.crew_started = 0.0
        self.crew_done = False
        self.crew_ended = 0.0
        self.heat_plan = None
        self.heat: HeatTest | None = None
        self.cert = None
        self.servos = self._measured_servos()
        self.coach: Coach | None = None
        self.learn = fresh_learn(self.settings.compute)
        self._fresh_rounds()
        self.recalled: dict | None = None
        self.metered = fresh_metered()
        self.gate = fresh_gate()
        self.policy = None
        self.live: live.LiveRun | None = None
        self.run_commit = ""
        self.error = ""
        self.limit: dict | None = None
        self.brain = pages.Brain(settings.path("brain"))
        self.fix = ""
        self.advice: dict | None = None
        self._fresh_motion()
        self.host = "mac" if settings.login == "local" else "cloud"
        self.halt = threading.Event()
        self.worker: threading.Thread | None = None
        self.last_publish = 0.0
        self.streaming = threading.Event()
        self.closing = threading.Event()
        self.driven = threading.Event()
        self.glide: tuple[np.ndarray, np.ndarray, float] | None = None
        self.health: dict = {}
        self.arm_temps: list[float] = []
        threading.Thread(target=self._stream_arm, daemon=True).start()
        self.changed()

    def _fresh_motion(self) -> None:
        self.motion_flow = self.settings.agree_motion
        self.motion: dict | None = None
        self.video: dict | None = None
        self.reading: video.Reading | None = None
        self.proposal: motion.Proposal | None = None
        self.paced = True

    def _measured_servos(self) -> tuple[so101.ServoThermal, ...]:
        loss = live.torque_loss(self.arm, body.path_for(self.settings)) if self.arm_mode == "real" else None
        return fit.load_servos(self.settings.path("robot", fit.THERMAL_FILE), so101.DEFAULT_SERVOS, torque_loss_per_c=loss)

    def _torque_loss(self) -> float:
        return live.torque_loss(self.arm, self._record()) if self.arm is not None else 0.0

    def _overload_fits(self, stop_at_c: float, load_kg: float):
        def fits(path: list[np.ndarray], path_s: float) -> bool:
            facts = preflight.Facts(self.arm, stop_at_c=stop_at_c, path=path, path_s=path_s, load_kg=load_kg, torque_loss_per_c=self._stop_loss())
            if not preflight.run(facts, (preflight.RUN,), (preflight.OVERLOAD,)).passed:
                return False
            shares = preflight.peak_shares([(path, path_s)], load_kg, self.arm.family.rated_nm)
            return float(np.max(shares)) / preflight.available_share(stop_at_c, self._stop_loss()) <= preflight.FORCE_SHARE + 1e-9

        return fits

    def _stop_loss(self) -> float:
        if self.arm_mode == "real":
            return quirks.measured(body.path_for(self.settings)).torque_loss_per_c
        profile = getattr(self.arm, "profile", None)
        return quirks.measured(body.path_for(self.settings), profile).torque_loss_per_c if profile is not None else 0.0

    def _choose_stop(self, spec: task.Spec) -> tuple[task.Spec, plan.HeatPlan, str]:
        loss, start = self._stop_loss(), self._room_c()
        rated = self.arm.family.rated_nm
        paths = [(preflight.task_path(preflight.TaskFacts(spec, self.arm.family)), preflight.TASK_STEP_S)]

        def overload_ok(stop_c: float) -> bool:
            facts = [preflight.Facts(self.arm, stop_at_c=stop_c, path=path, path_s=path_s, held_kg=spec.cube_kg, torque_loss_per_c=loss) for path, path_s in paths]
            return all(preflight.run(found, (preflight.RUN,), (preflight.OVERLOAD,)).passed for found in facts)

        choice = preflight.choose_stop(paths, spec.cube_kg, self.cuts_at_c, loss, start, rated, overload_ok)
        if choice.refused:
            raise reader.NotUnderstood(choice.refused)
        stop = choice.stop_c
        while True:
            try:
                heat_plan = plan.for_task(replace(spec, stop_at_c=stop), self.cuts_at_c, fits=self._overload_fits(stop, spec.cube_kg))
                break
            except ValueError as error:
                stop -= 1.0
                if stop < start + preflight.MIN_WARM_C:
                    raise reader.NotUnderstood(f"{error}, even with a stop as low as {stop + 1:.0f} °C. Try a lighter weight or a closer reach") from error
        reason = choice.reason if stop == choice.stop_c else f"Stops at {stop:.0f} °C: above that heat calibration with {spec.cube_kg * 1000:.0f} g would ask too much of the weakened motors"
        return replace(spec, stop_at_c=stop), heat_plan, reason

    def path(self) -> list[str]:
        stages = CONNECT_PATH if self.connected else PLAIN_PATH
        if self.motion_flow:
            at = stages.index("plan")
            stages = [*stages[:at], "motion", *stages[at:]]
        return [stage for stage in stages if stage not in self.skipped]

    def snapshot(self) -> dict:
        with self.lock:
            spec = self.spec
            heat = self.heat
            test = None
            if heat is not None and heat.log.times_s:
                log = heat.log
                hot = int(np.argmax(np.max(np.array(log.temps_c), axis=0)))
                every = max(1, len(log.times_s) // 240)
                test = {
                    "clock_s": heat.clock,
                    "phase": heat.phase,
                    "hot_joint": so101.JOINTS[hot],
                    "hot_c": log.temps_c[-1][hot],
                    "shoulder_c": log.temps_c[-1][1],
                    "temps_c": log.temps_c[-1],
                    "stopped_s": log.stopped_s,
                    "series": [[log.times_s[i], log.temps_c[i][hot]] for i in range(0, len(log.times_s), every)],
                    "trip": asdict(log.trip) if log.trip else None,
                }
            return {
                "job": self.job,
                "stage": self.stage,
                "path": self.path(),
                "connected": self.connected,
                "pose_deg": self.pose_deg,
                "arm": {"mode": self.arm_mode, "speed": SIM_SPEED if self.arm_mode == "sim" else 1.0, **self.health},
                "robot": None
                if self.robot is None
                else {"id": self.robot.entry.id, "name": self.robot.entry.display_name, "motor": self.robot.entry.motor, "commit": self.robot.lock["commit"], "license": self.robot.lock["license"]},
                "request": self.request,
                "spec": None
                if spec is None
                else {
                    "cube_g": round(spec.cube_kg * 1000),
                    "lift_cm": round(spec.lift_m * 100),
                    "per_minute": round(60.0 / spec.cycle_s, 2),
                    "minutes": spec.minutes,
                    "stop_at_c": spec.stop_at_c,
                    "stop_reason": self.stop_reason,
                    "cuts_at_c": self.cuts_at_c,
                },
                "crew": {"steps": self.crew, "done": self.crew_done, "worked_s": max(1, round((self.crew_ended or time.monotonic()) - self.crew_started)) if self.crew_started else 0},
                "heat_plan": None
                if self.heat_plan is None
                else {
                    "cube_g": round(self.heat_plan.cube_kg * 1000),
                    "stop_at_c": self.heat_plan.stop_at_c,
                    "cool_min": self.heat_plan.cool_s // 60,
                    "per_minute": round(self.heat_plan.per_minute, 1),
                    "keyframes": [[round(float(v), 4) for v in pose] for pose in self.heat_plan.cycle],
                    "agreed": self.heat_plan.agreed,
                    "stop_reason": self.stop_reason,
                },
                "test": test,
                "cert": self._cert_view(),
                "learn": dict(self.learn),
                "rounds": {**self.rounds, "history": list(self.rounds["history"])},
                "memory": self.recalled,
                "gate": dict(self.gate),
                "live": self._live_view(),
                "fold": self._fold_view(),
                "error": self.error,
                "limit": self.limit,
                "check": self.check,
                "advice": self.advice,
                "motion": self.motion,
                "video": self.video,
                "host": self.host,
                "setup": self._setup_view(),
                "cooling": self.cooling,
            }

    def _setup_view(self) -> dict | None:
        if self.harness is None:
            return None
        clearance = plan.clearance_for(self.attached_size_m) if self.attached_kg > 0 else None
        return {**self.harness.view(), "attached_g": round(self.attached_kg * 1000), "clearance_cm": None if clearance is None else round(clearance * 100, 1), "press": self._press()}

    def _press(self) -> str | None:
        if self.error or (self.harness is not None and (self.harness.asks or self.harness.moving)):
            return None
        if self.stage == "plan" and self.crew_done and self.heat_plan is not None:
            return "move"
        if self.stage == "tstopped" and self.setup_paused and self.heat is None and self.heat_plan is not None and self._held_or_resting():
            return "move"
        result = self.gate.get("result")
        if self.stage == "ready" and self.policy is not None and result and result.get("passed"):
            return "run"
        return None

    def _held_or_resting(self) -> bool:
        if self.arm is None:
            return False
        if getattr(self.arm, "powered", False):
            return True
        rest = self._rest() if self.arm_mode == "real" else (self.trail.start if self.trail is not None else None)
        return rest is not None and float(np.max(np.abs(np.asarray(self.arm.read_radians(), float) - rest))) <= REST_RAD

    def _cert_view(self) -> dict | None:
        cert = self.cert
        if cert is None:
            return None
        motor = cert.motors[cert.hottest]
        return {
            "passed": cert.passed,
            "joint": motor.joint,
            "rth": round(motor.rth, 2),
            "cth": round(motor.cth, 1),
            "warm_rmse_c": round(cert.warm_rmse_c, 2),
            "warm_max_c": round(cert.warm_max_c, 2),
            "cool_rmse_c": round(cert.cool_rmse_c, 2),
            "cool_max_c": round(cert.cool_max_c, 2),
            "fit_until_s": cert.fit_until_s,
            "fit_spans": [list(span) for span in cert.fit_spans],
            "generic": list(cert.generic),
            "predicted": [[t, c] for t, c in zip(cert.predicted_times, cert.predicted)][:: max(1, len(cert.predicted) // 240)],
        }

    def _fold_view(self) -> dict | None:
        fold = self.fold
        if fold is None:
            return None
        return {"state": fold.state, "detail": fold.detail, "done_share": round(fold.done_share, 3), "left_s": fold.left_s}

    def changed(self, force: bool = True) -> None:
        now = time.monotonic()
        if not force and now - self.last_publish < 0.1:
            return
        self.last_publish = now
        self.hub.publish({"type": "state", "state": self.snapshot()})

    def _go(self, stage: str) -> None:
        with self.lock:
            self.stage = stage
        self.changed()

    def _settled(self) -> bool:
        worker = self.worker
        if worker is None or not worker.is_alive():
            return True
        if not self.halt.is_set():
            return False
        worker.join(timeout=60)
        return not worker.is_alive()

    def _spawn(self, target) -> None:
        self.halt.clear()
        self.worker = threading.Thread(target=self._guarded(target, self.job), daemon=True)
        self.worker.start()

    def _guarded(self, target, job: str):
        def run() -> None:
            try:
                target()
            except Superseded:
                return
            except reader.NotUnderstood as error:
                self._fail(job, str(error))
            except Exception as error:
                log.exception("Work for job %s failed", job)
                self._fail(job, f"{type(error).__name__}: {error}")
                self._hold_after_fault(job)

        return run

    def _hold_after_fault(self, job: str) -> None:
        if self.job != job or self.arm is None or not getattr(self.arm, "powered", False):
            return
        try:
            self._act_stop({})
        except Exception:
            log.exception("Holding the arm after the failure did not work")
        self._beat(force=True)

    def _fail(self, job: str, message: str) -> None:
        with self.lock:
            if self.job != job:
                return
            self.error = message
        self.changed()

    def _current(self, job: str) -> None:
        if self.job != job:
            raise Superseded(job)

    def _act_new(self, payload: dict) -> None:
        self.halt.set()
        if self.arm is not None and getattr(self.arm, "powered", False):
            self.arm.hold()
        with self.lock:
            self.job = uuid.uuid4().hex[:8]
            self.stage = "home"
            self.connected = False
            self.pose_deg = None
            self.skipped = set()
            self.request = ""
            self.spec = None
            self.crew = []
            self.crew_started = 0.0
            self.crew_done = False
            self.heat_plan = None
            self.heat = None
            self.cert = None
            self.servos = self._measured_servos()
            self.coach = None
            self.learn = fresh_learn(self.settings.compute)
            self._fresh_rounds()
            self.recalled = None
            self.metered = fresh_metered()
            self.gate = fresh_gate()
            self.policy = None
            self.run_commit = ""
            if self.live is not None:
                self.live.close()
            self.live = None
            self.error = ""
            self.limit = None
            self.check = None
            self.glide = None
            self.fold = None
            self.fix = ""
            self.advice = None
            self._fresh_motion()
            self.setup_paused = False
            if self.harness is not None:
                self.harness.fresh()
            if not store.lock_path(self.settings).exists():
                self.robot = None
        self.changed()

    def _connect_arm(self) -> None:
        if self.arm is not None:
            return
        found = ports.find()
        calibration_path = self.settings.path("robot", store.CALIBRATION_FILE)
        if self.settings.arm == "away":
            self._connect_away(calibration_path)
            return
        if self.settings.arm == "real" or (self.settings.arm == "auto" and found):
            from qurie.arm.arm import Arm
            from qurie.arm.bus import StsBus
            from qurie.arm.calibration import Calibration
            from qurie.arm.serial_transport import SerialTransport

            arm = Arm(StsBus(SerialTransport(found[0])), Calibration.centered())
            arm.calibration = Calibration.load(calibration_path) if calibration_path.exists() else Calibration.from_ranges(arm.read_ranges(), so101.joint_ranges())
            self.arm = arm
            self.arm_mode = "real"
            self.port = found[0]
        else:
            self.arm = SimArm(seed=int(uuid.uuid4().int % 1000))
            self.arm_mode = "sim"
        self.harness = harness.Setup(self.arm, plan.carry_model(0.0), self._record(), calibration_path if self.arm_mode == "real" else None, self.port, on_change=lambda: self.changed(force=False))
        self.harness.identify()
        self.servos = self._measured_servos()
        load = body.section(self._record(), "load") or {}
        self._set_load(float(load.get("kg", 0.0)), load.get("size_m"), None)
        self._gate_arm()
        here = self.arm.read_radians()
        rest = self._rest()
        self.trail = Trail(here if rest is None else rest)
        self.trail.mark(here)
        hooks = getattr(self.arm, "recalibrated", None)
        if hooks is not None:
            hooks.append(self._recalibrated)
        if self.arm_mode == "real":
            self.beats = sentinel.Heartbeat(self.settings.path("robot", "sentinel"))
            self.beats.start_trail(self.trail.start)
            for point in self.trail.points[1:]:
                self.beats.marked(point)
        settings = self.arm.read_settings()
        self.cuts_at_c = float(min(s.max_temperature_c for s in settings.values()))
        self._read_health()

    def _connect_away(self, calibration_path: Path) -> None:
        if not calibration_path.exists() or not body.section(body.path_for(self.settings), "fingerprint"):
            raise ValueError("Connect the arm once before learning with it away")
        stand_in = SimArm(seed=int(uuid.uuid4().int % 1000))
        stand_in.calibration = Calibration.load(calibration_path)
        self.arm_mode = "real"
        self.away = True
        self.arm = stand_in
        self.port = None
        self.harness = harness.Setup(self.arm, plan.carry_model(0.0), self._record(), calibration_path, None, on_change=lambda: self.changed(force=False))
        self.servos = self._measured_servos()
        load = body.section(self._record(), "load") or {}
        self._set_load(float(load.get("kg", 0.0)), load.get("size_m"), None)
        self._gate_arm()
        self.trail = Trail(self.arm.read_radians())
        self.cuts_at_c = float(min(s.max_temperature_c for s in self.arm.read_settings().values()))
        self._read_health()

    def _recalibrated(self, before, found) -> None:
        with self.lock:
            trail = self.trail
            if trail is None:
                return
            trail.rebase(lambda pose: found.to_radians(before.to_ticks(pose)))
            if self.beats is not None:
                self.beats.start_trail(trail.start)
                for index, point in enumerate(trail.points[1:], 1):
                    (self.beats.anchored if index == trail.anchor_at else self.beats.marked)(point)

    def _record(self) -> Path:
        return body.path_for(self.settings) if self.arm_mode == "real" else self.settings.path("robot", "sim", body.BODY_FILE)

    def _carrying(self) -> plan.Carrying | None:
        return plan.Carrying(self.attached_kg, self.attached_size_m) if self.attached_kg > 0 else None

    def _set_load(self, kg: float, size_m: float | None, source: str | None) -> None:
        self.attached_kg, self.attached_size_m = kg, size_m
        if source is not None:
            body.write(self._record(), "load", {"kg": kg, "size_m": size_m}, source, self.port)
        if self.harness is not None:
            self.harness.carry = self._carrying()

    def _gate_arm(self) -> None:
        if self.arm_mode == "real" and self.harness is not None:
            self.arm.gate = self.harness.limits().gate

    def _plugged_in(self) -> bool:
        return self.settings.arm == "real" or (self.settings.arm == "auto" and bool(ports.find()))

    def _look(self) -> None:
        if self.harness is None or self.harness.entry is None:
            return
        self.harness.look(self.halt.wait if self.arm_mode == "real" else lambda seconds: None)
        self._gate_arm()

    def _sim_wait(self, seconds: float) -> None:
        self.arm.advance(seconds)
        self.halt.wait(seconds / SIM_SPEED)

    def _setup_motion(self, job: str) -> bool:
        found = self.harness
        if found is None or found.entry is None or not found.needs_motion():
            return True
        sim = self.arm_mode == "sim"
        leash = Leash(self.arm, lambda: self.halt.is_set() or self.job != job, self.lock)
        found.stop_at_c = self.heat_plan.stop_at_c if self.heat_plan is not None else math.inf
        found.torque_loss_per_c = self._torque_loss()
        self.glide = None
        self.driven.set()
        try:
            state = found.move(leash, self._sim_wait if sim else self.halt.wait, None if sim else time.monotonic)
        finally:
            self.driven.clear()
        self._gate_arm()
        if state == harness.OK:
            self.setup_paused = False
            return True
        with self.lock:
            if self.job == job:
                self.heat = None
                if state == harness.STOPPED:
                    self.setup_paused = True
                    found.after_stop()
                else:
                    self.check = {"state": "fail", "text": next((line.text for line in reversed(found.lines) if line.state == harness.FAIL), found.lines[-1].text)}
        self.changed()
        return False

    def _carry_clear(self, path: list[np.ndarray], load_kg: float, stop_at_c: float, path_s: float | None = None) -> bool:
        facts = preflight.Facts(self.arm, stop_at_c=stop_at_c, path=path, load_kg=load_kg, path_s=path_s, torque_loss_per_c=self._torque_loss())
        failed = preflight.run(facts, (preflight.RUN,), (preflight.CARRY, preflight.CUTOFF, preflight.OVERLOAD)).failed
        if failed is not None:
            with self.lock:
                self.check = {"state": "fail", "text": failed.reason}
            self.changed()
        return failed is None

    @contextmanager
    def _guarding(self):
        real = self.arm_mode == "real"
        with awake(real):
            if real:
                self._watch_arm()
            try:
                yield
            finally:
                if real:
                    self._unwatch_if_off()

    def _beat(self, force: bool = False) -> None:
        if self.beats is None or self.arm is None or (self.sentry is None and not force):
            return
        now = time.monotonic()
        if not force and now - self.last_beat < BEAT_S:
            return
        if not self.lock.acquire(timeout=sentinel.STALE_S / 4):
            return
        try:
            self.beats.beat(self.stage, getattr(self.arm, "powered", False), self.port, self.arm.calibration, self._record(), self.sentry_window, so101.JOINTS, self.attached_kg, self.attached_size_m)
            self.last_beat = now
        finally:
            self.lock.release()

    def _watch_arm(self) -> None:
        if self.beats is None:
            return
        if self.sentry is not None and self.sentry.poll() is None:
            return
        self.sentry_window = self._window() or 0.0
        self._beat(force=True)
        self.sentry = sentinel.start(self.beats.path)

    def _unwatch_if_off(self) -> None:
        if self.sentry is None or getattr(self.arm, "powered", False):
            return
        with self.lock:
            self.beats.end()
            sentry, self.sentry = self.sentry, None
        sentry.terminate()
        sentry.wait(timeout=5)

    def _heat_test(self) -> HeatTest:
        if self.arm_mode != "real":
            return HeatTest(self.arm, self.heat_plan, carry=self._carrying())
        return HeatTest(self.arm, self.heat_plan, limits=self.harness.limits() if self.harness else None, record=self._record(), window_s=self._window() or 0.0, carry=self._carrying())

    def _rest(self) -> np.ndarray | None:
        if self.arm_mode != "real":
            return None
        return rest_pose(body.path_for(self.settings), self.arm.calibration)

    def _window(self) -> float | None:
        if self.arm_mode == "real":
            return measured_window(body.path_for(self.settings))
        profile = getattr(self.arm, "profile", None)
        return 0.0 if profile is None else servo_window(profile.delay_s, profile.lag_s)

    def _preflight(self, stages: tuple[str, ...], stop_at_c: float, **extra) -> bool:
        if self.arm_mode != "real":
            return True
        with self.lock:
            self.check = {"state": "run", "text": "Checking the arm before it moves"}
        self.changed()
        facts = preflight.Facts(
            self.arm,
            stop_at_c=stop_at_c,
            port=self.port,
            calibration=self.settings.path("robot", store.CALIBRATION_FILE),
            rest=self._rest(),
            joint_ranges=so101.joint_ranges(),
            window_s=self._window(),
            thermal=self.settings.path("robot", fit.THERMAL_FILE),
            wait=self.halt.wait,
            seconds=preflight.WATCH_S,
            **extra,
        )
        result = preflight.run(facts, stages)
        with self.lock:
            self.check = None if result.passed else {"state": "fail", "text": result.failed.reason}
            if result.start_c is not None:
                self.start_c = result.start_c
        if self.harness is not None and preflight.ARM in stages:
            self.harness.say("checks", harness.OK if result.passed else harness.FAIL, self._checked(result) if result.passed else result.failed.reason)
        self.changed()
        return result.passed and not self.halt.is_set()

    def _checked(self, result: preflight.Result | None = None) -> str:
        names = {check.name for check in result.checks if check.passed} if result is not None else set()
        said = [f"{self.health.get('motors', len(self.arm.ids))} motors", f"{self.health.get('volts', 0.0):.1f} V"]
        said += ["motors off"] if ("torque" in names if result is not None else not any(self.arm.read_torque())) else ["motors on"]
        said += ["at rest"] if result is not None and "rest" in names else []
        warmest = max(result.start_c) if result is not None and result.start_c else self.health.get("temp_c")
        steady = result is not None and "steady" in names
        tail = f"{warmest:.0f} °C and steady" if steady else f"{warmest:.0f} °C"
        return "Checked: " + ", ".join([*said, tail])

    def _read_health(self) -> None:
        health = self.arm.read_health()
        self.arm_temps = [float(t) for t in health.temperature_c]
        reading = {"motors": len(health.temperature_c), "volts": round(float(np.mean(health.voltage_v)), 1), "temp_c": round(float(np.max(health.temperature_c)))}
        if reading != self.health:
            self.health = reading
            self.changed(force=False)

    def _stream_arm(self) -> None:
        frame = 0
        while not self.closing.wait(1.0 / FRAME_HZ):
            frame += 1
            arm = self.arm
            if arm is None or not self.streaming.is_set():
                continue
            if not isinstance(arm, SimArm):
                self._beat()
                if frame % REAL_FRAME_EVERY == 0:
                    self._stream_real_arm(arm, frame)
                continue
            if not self.driven.is_set():
                self._idle_step(arm)
            self._beat()
            if frame % int(FRAME_HZ) == 0:
                with self.lock:
                    self._read_health()
            with arm.lock:
                q = arm.data.qpos[arm.handles.qpos].tolist()
                load = arm.data.xpos[arm.handles.load_body].tolist()
                held = float(arm.model.body_mass[arm.handles.load_body]) > 1e-3
                temps = arm.handles.winding_c(arm.data)
            self._mark(q)
            self.hub.publish({"type": "arm", "q": q, "load": load if held else None, "temps": temps})

    def _stream_real_arm(self, arm, frame: int) -> None:
        try:
            if frame % int(FRAME_HZ) == 0:
                with self.lock:
                    self._read_health()
            q = arm.read_radians().tolist()
        except BusError:
            return
        self._mark(q)
        self.hub.publish({"type": "arm", "q": q, "load": None, "temps": self.arm_temps})

    def _cycle_anchor(self) -> np.ndarray | None:
        heat, run = self.heat, self.live
        if heat is not None and heat.trail is not None and heat.trail.anchor is not None and heat.step in ("unloaded", "warm"):
            return heat.trail.anchor
        if run is not None and run.trail is not None and run.trail.anchor is not None and run.phase == "run":
            return run.trail.anchor
        return None

    def _mark(self, q: list[float]) -> None:
        trail = self.trail
        if trail is not None:
            with self.lock:
                anchor = self._cycle_anchor()
                if anchor is not None and trail.anchor_at is None:
                    trail.hold_at(anchor)
                    if self.beats is not None:
                        self.beats.anchored(anchor)
                elif anchor is None and trail.anchor_at is not None and (self.fold is None or self.fold.state != "run"):
                    trail.go_on()
                    if self.beats is not None:
                        self.beats.went_on()
                before = (len(trail.points), id(trail.points[-1]))
                trail.mark(np.array(q))
                if self.beats is not None and (len(trail.points), id(trail.points[-1])) != before:
                    self.beats.marked(q)

    def _idle_step(self, arm: SimArm) -> None:
        glide = self.glide
        if glide is not None:
            start, target, began = glide
            t = min(1.0, (time.monotonic() - began) / GLIDE_S)
            eased = t * t * (3.0 - 2.0 * t)
            arm.hold_pose(start + (target - start) * eased)
            if t >= 1.0:
                self.glide = None
        if any(arm.torque_on):
            arm.advance(1.0 / FRAME_HZ)

    def _glide_to(self, target: np.ndarray) -> None:
        self.glide = (self.arm.read_radians(), np.asarray(target, float), time.monotonic())

    def act(self, action: str, payload: dict) -> None:
        handler = getattr(self, f"_act_{action}", None)
        if handler is None:
            raise ValueError(f"Unknown action {action}")
        handler(payload)

    def _act_send(self, payload: dict) -> None:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("Type what the robot should do")
        if self.stage != "home":
            self._act_new({})
        facts = None
        if payload.get("video"):
            try:
                facts = video.find(self.media(), payload["video"])[1]
            except video.VideoRefused as error:
                raise ValueError(str(error)) from error
        with self.lock:
            self._fresh_motion()
            self.video = facts
            self.motion_flow = self.motion_flow or facts is not None
            self.request = text
            self.error = ""
            self.limit = None
            self.spec = None
            self.heat_plan = None
            self.crew = []
            self.crew_done = False
            self.setup_paused = False
            if self.harness is not None:
                self.harness.fresh()
        self.robot = self._saved_robot()
        if self.robot is None and self._plugged_in():
            self._connect_arm()
            self.streaming.set()
            found = self.harness.found
            if found is not None and found.status == "match":
                self.robot = store.pinned(found.robot)
                with self.lock:
                    self.connected = True
                    self.skipped |= {"pick", "found", "pose", "mirror"}
                self._finish_setup()
                self._spawn(self._plan)
                return
        if self.robot is None:
            with self.lock:
                self.connected = True
            self._go("pick")
            return
        self._spawn(self._plan)

    def _act_pick(self, payload: dict) -> None:
        if self.stage != "pick":
            return
        entry = catalog.find(str(payload.get("robot", "so101")))
        if entry is None or not entry.connects:
            raise ValueError("Pick a robot this version can connect")
        self.robot = store.pinned(entry.id)
        self._connect_arm()
        if self.harness is not None and self.harness.entry is None:
            self.harness.choose(entry)
        self.streaming.set()
        if self.arm_mode == "real":
            with self.lock:
                self.skipped |= {"pose", "mirror"}
            self._finish_setup()
            self._spawn(self._plan)
            return
        self._go("found")

    def _act_not_now(self, payload: dict) -> None:
        if self.stage != "found" or not self._settled():
            return
        with self.lock:
            self.skipped |= {"pose", "mirror"}
        self._finish_setup()
        self._spawn(self._plan)

    def _act_bring_in(self, payload: dict) -> None:
        if self.stage != "found":
            return
        self._go("pose")
        if isinstance(self.arm, SimArm):
            self._glide_to(MATCH_POSE)

    def _act_use_arm(self, payload: dict) -> None:
        if self.stage not in ("pose", "mirror"):
            return
        within = payload.get("within_deg")
        with self.lock:
            self.pose_deg = round(float(within), 1) if isinstance(within, int | float) and not isinstance(within, bool) else None
        self._finish_setup()
        self._go("mirror")

    def _act_plan(self, payload: dict) -> None:
        if self.stage != "mirror" or not self._settled():
            return
        self._spawn(self._plan)

    def _finish_setup(self) -> None:
        if self.arm_mode == "real":
            calibration_path = self.settings.path("robot", store.CALIBRATION_FILE)
            if not calibration_path.exists():
                self.arm.calibration.save(calibration_path)
        store.save_setup(self.settings, brought_in="pose" not in self.skipped, pose_deg=self.pose_deg)
        store.keep(self.settings, self.robot)

    def _step(self, job: str, role: str, name: str, work) -> None:
        row = {"role": role, "name": name, "detail": "", "state": "run", "seconds": 0}
        with self.lock:
            self._current(job)
            self.crew.append(row)
        self.changed()
        began = time.monotonic()
        try:
            result = work()
        except Exception:
            row["state"] = "fail"
            self.crew_ended = time.monotonic()
            self.changed()
            raise
        self._current(job)
        if isinstance(result, tuple):
            row["name"], row["detail"] = result
        else:
            row["detail"] = result
        row["seconds"] = max(1, round(time.monotonic() - began))
        row["state"] = "ok"
        self.changed()

    def _lock_task(self) -> str:
        folder = self.settings.path("jobs", self.job)
        folder.mkdir(parents=True, exist_ok=True)
        agreed = {"agreed": {key: self.motion[key] for key in AGREED}} if self.motion is not None and self.motion.get("state") == "approved" else {}
        (folder / "spec.json").write_text(json.dumps({"request": self.request, "spec": asdict(self.spec), "cuts_at_c": self.cuts_at_c, **agreed}, indent=2) + "\n")
        return f"{self.spec.minutes:g} min"

    def _plan(self) -> None:
        job = self.job
        with self.lock:
            self.crew = []
            self.crew_done = False
            self.crew_ended = 0.0
            self.crew_started = time.monotonic()
            self.stage = "motion" if self.motion_flow else "plan"
        self.changed()
        step = functools.partial(self._step, job)

        def setup() -> str:
            began = time.monotonic()
            task.build()
            return f"{max(1, round(time.monotonic() - began))} s"

        def robot() -> str:
            self._connect_arm()
            self.streaming.set()
            self._look()
            return f"{self.health['motors']} of {len(so101.JOINTS)} motors"

        read: dict[str, task.Spec] = {}

        def ask(found: agent.Agent) -> tuple[str, str]:
            began = time.monotonic()
            read["spec"] = agent.read_spec(found, self.request, self.cuts_at_c)
            return f"Read by {found.name}", f"{max(1, round(time.monotonic() - began))} s"

        def read_task() -> tuple[str, str]:
            self._only_working_robot()
            spec = read.get("spec") or reader.read(self.request, self.cuts_at_c)
            spec = replace(spec, carry=reader.carries(self.request) or self.attached_kg > 0)
            judged = preflight.run(preflight.TaskFacts(spec, self.arm.family), (preflight.TASK,))
            if not judged.passed:
                raise reader.NotUnderstood(judged.failed.reason)
            warned = judged.warned
            with self.lock:
                self.check = None if warned is None else {"state": "warn", "text": warned.reason}
            spec, heat_plan, reason = self._choose_stop(spec)
            with self.lock:
                self._current(job)
                self.spec, self.heat_plan, self.stop_reason = spec, heat_plan, reason
            return f"Desk and a {spec.cube_kg * 1000:.0f} g weight", f"{60 / spec.cycle_s:g} a minute"

        import mujoco

        step("Setup", f"MuJoCo {'.'.join(mujoco.__version__.split('.')[:2])} on {'this Mac' if self.host == 'mac' else 'the Qurie server'}", setup)
        step("Robot", "Your arm, desk-arm" if self.arm_mode == "real" else "Sim arm, desk-arm", robot)
        found = agent.find(self.settings.agent)
        if self.motion_flow:
            self._agree(job, found)
            return
        try:
            read["spec"] = reader.read(self.request, self.cuts_at_c)
        except reader.NotUnderstood:
            if found is not None:
                step("Gate", f"Reading it with {found.name}", lambda: ask(found))
        step("Scene", "Desk and the weight", read_task)
        step("Gate", "The task, locked", self._lock_task)
        self._crew_done(job)

    def _only_working_robot(self) -> None:
        other = catalog.elsewhere(self.request)
        if other is not None:
            raise reader.NotUnderstood(f"Only the SO-101 arm works today. {other.display_name} has no motor or heat data in Qurie yet, so I can't plan or prove a task for it")

    def _crew_done(self, job: str) -> None:
        with self.lock:
            self._current(job)
            self.crew_done = True
            self.crew_ended = time.monotonic()
        self.changed()

    def media(self) -> Path:
        return self.settings.path("jobs", self.job, "media")

    def _wait_for_person(self, job: str, shown: dict) -> None:
        with self.lock:
            self._current(job)
            self.motion = shown
            self.crew_ended = time.monotonic()
        self.changed()

    def _agree(self, job: str, found: agent.Agent | None) -> None:
        step = functools.partial(self._step, job)
        got: dict = {}

        def scene() -> tuple[str, str]:
            self._only_working_robot()
            got["read"] = read = motion.read(self.request, self.cuts_at_c, found, self.video is not None)
            if read.spec is None:
                return "Not enough to pick a motion yet", "asked you"
            spec = replace(read.spec, carry=read.spec.carry or self.attached_kg > 0)
            with self.lock:
                self._current(job)
                self.spec = spec
                self.paced = read.paced
            return f"Desk and a {spec.cube_kg * 1000:.0f} g weight", f"{60 / spec.cycle_s:g} a minute" if self.paced else "pace from the video"

        step("Scene", "Desk and the weight", scene)
        asked = got["read"].ask(self.video is not None)
        if asked is not None:
            self._wait_for_person(job, {**fresh_motion(), "state": "ask", "ask": asked[0], "wants": asked[1]})
            return
        kinds = motion.KINDS if self.video is not None else (got["read"].kind or "lift",)
        step("Motion", f"Reading the video with {agent.title(found)}" if self.video is not None and found is not None else "Reading the video" if self.video is not None else "Proposing a motion", lambda: self._propose(job, found, kinds))

    def _propose(self, job: str, found: agent.Agent | None, kinds: tuple[str, ...]) -> tuple[str, str]:
        try:
            return self._proposed(job, found, kinds)
        except (video.VideoRefused, motion.NoMotion) as error:
            raise reader.NotUnderstood(str(error)) from error

    def _proposed(self, job: str, found: agent.Agent | None, kinds: tuple[str, ...]) -> tuple[str, str]:
        spec, reading = self.spec, self.reading
        if self.video is not None and reading is None:
            path, _ = video.find(self.media(), self.video["id"])
            reading = video.read(path, self.media() / f"{path.stem}-{video.SHEET_NAME}")
            with self.lock:
                self._current(job)
                self.reading = reading
        if reading is not None and not self.paced and reading.timing.period_s is not None:
            spec = replace(spec, cycle_s=round(reading.timing.period_s, 2))
        note = ""
        if found is None:
            proposal = motion.measured(spec, reading) if reading is not None else motion.default(spec, kinds[0])
        else:
            try:
                proposal = motion.propose(found, self.request, spec, kinds, reading=reading)
            except motion.NoMotion as error:
                log.warning("No motion from %s for job %s: %s", found.name, job, error)
                note = f"No motion from {agent.title(found)}: {error}"
                proposal = motion.measured(spec, reading, note) if reading is not None else motion.default(spec, kinds[0])
        with self.lock:
            self._current(job)
            self.spec = spec
        self._show(job, proposal, "", note)
        return f"Proposed by {proposal.by}", f"a {proposal.motion.kind}"

    def _asked(self, spec: task.Spec, proposal: motion.Proposal) -> tuple[motion.Proposal, dict | None]:
        waiting = list(proposal.questions)
        while waiting:
            first = waiting[0]
            choices = []
            for option in first.options:
                try:
                    chosen = motion.merged(spec, proposal.motion, option)
                except motion.NoMotion:
                    continue
                fixed = task.fixed(spec, chosen)
                choices.append({"id": CHOICE_IDS[len(choices)], "label": option.label, "values": chosen.view(), "summary": motion.summary(fixed, chosen), "path": motion.preview(spec, chosen, self.servos)})
            if len(choices) >= 2:
                bases = [task.motion_from(choice["values"]) for choice in choices]
                kept = [first, *(later for later in waiting[1:] if all(self._viable(spec, base, later) for base in bases))]
                return replace(proposal, questions=tuple(kept)), {"text": first.text, "choices": choices}
            waiting.pop(0)
        return replace(proposal, questions=()), None

    def _viable(self, spec: task.Spec, base, question: motion.Question) -> bool:
        seen = []
        for option in question.options:
            try:
                chosen = motion.merged(spec, base, option).view()
            except motion.NoMotion:
                continue
            if chosen not in seen:
                seen.append(chosen)
        return len(seen) >= 2

    def _show(self, job: str, proposal: motion.Proposal, change: str, note: str) -> None:
        spec = self.spec
        fixed = task.fixed(spec, proposal.motion)
        path = motion.preview(spec, proposal.motion, self.servos)
        proposal, asked = self._asked(spec, proposal)
        judged = preflight.run(preflight.TaskFacts(fixed, self.arm.family), (preflight.TASK,))
        reading = self.reading
        shown = {
            **fresh_motion(),
            "state": "proposed",
            "by": proposal.by,
            "model": proposal.model,
            "values": proposal.motion.view(),
            "summary": motion.summary(fixed, proposal.motion),
            "labels": motion.labels(fixed, proposal.motion),
            "how": proposal.how,
            "why": dict(proposal.why),
            "asked": change,
            "note": note or proposal.note,
            "video": None if reading is None or self.video is None else {key: self.video.get(key) for key in ("id", "name", "duration_s")},
            "measured": None if reading is None else reading.timing.view(),
            "path": path,
            "per_minute": round(60.0 / fixed.cycle_s, 2),
            "blocked": "" if judged.passed else judged.failed.reason,
            "warned": "" if judged.warned is None else judged.warned.reason,
            "question": asked,
            "left": max(0, len(proposal.questions) - 1),
        }
        with self.lock:
            self._current(job)
            self.proposal = proposal
        self._wait_for_person(job, shown)

    def _act_motion_choose(self, payload: dict) -> None:
        if not self._settled():
            return
        shown = self.motion
        asked = shown.get("question") if shown is not None else None
        if self.stage != "motion" or not asked or shown.get("state") != "proposed":
            raise ValueError("There is no question about the motion to answer")
        picked = next((choice for choice in asked["choices"] if choice["id"] == str(payload.get("choice", "")).strip().upper()), None)
        if picked is None:
            raise ValueError("Pick one of the choices: " + ", ".join(choice["id"] for choice in asked["choices"]))
        before = self.proposal.motion.view()
        chosen = task.motion_from(picked["values"])
        why = {key: text for key, text in self.proposal.why.items() if key in chosen.view()}
        why |= {key: f"You chose: {picked['label']}" for key, value in chosen.view().items() if key != "kind" and before.get(key) != value}
        proposal = replace(self.proposal, motion=chosen, why=why, questions=self.proposal.questions[1:])
        job = self.job
        with self.lock:
            self.motion = {**shown, "state": "thinking", "asked": picked["label"]}
        self.changed()
        self._spawn(lambda: self._show(job, proposal, picked["label"], ""))

    def _revise(self, job: str, found: agent.Agent, change: str) -> None:
        note = ""
        try:
            proposal = motion.propose(found, self.request, self.spec, motion.KINDS, self.proposal.motion, change, self.reading)
        except motion.NoMotion as error:
            log.warning("No change from %s for job %s: %s", found.name, job, error)
            proposal, note = self.proposal, f"{agent.title(found)} could not change it: {error}"
        self._show(job, proposal, change, note)

    def _act_motion_change(self, payload: dict) -> None:
        if not self._settled():
            return
        shown = self.motion
        if self.stage != "motion" or shown is None or shown.get("state") not in ("ask", "proposed"):
            raise ValueError("There is no motion to change yet")
        text = str(payload.get("text", "")).strip()
        values = payload.get("values")
        chosen = payload.get("video")
        facts = None
        if chosen:
            try:
                facts = video.find(self.media(), chosen)[1]
            except video.VideoRefused as error:
                raise ValueError(str(error)) from error
        job = self.job
        found = agent.find(self.settings.agent)
        if facts is not None or shown["state"] == "ask":
            if not text and facts is None:
                raise ValueError("Tell me more about the task, or add a video")
            with self.lock:
                if text:
                    self.request = f"{self.request} {text}".strip()
                if facts is not None:
                    self.video, self.reading, self.proposal = facts, None, None
                self.crew = [row for row in self.crew if row["role"] in ("Setup", "Robot")]
                self.motion = {**fresh_motion(), "state": "thinking", "by": agent.title(found) if found else motion.BY_QURIE, "asked": text, "video": facts}
                self.crew_ended = 0.0
            self.changed()
            self._spawn(lambda: self._agree(job, found))
            return
        if isinstance(values, dict) and values:
            merged = {**self.proposal.motion.view(), **values}
            try:
                chosen_motion = motion.validate(self.spec, task.motion_from(merged))
            except (motion.NoMotion, task.MotionRefused, TypeError) as error:
                raise ValueError(str(error)) from error
            kept = self.proposal.why if chosen_motion.kind == self.proposal.motion.kind else {}
            why = {key: "Set by you." if key in values else kept.get(key, "Set by you.") for key in chosen_motion.view() if key != "kind"}
            proposal = motion.Proposal(chosen_motion, why, self.proposal.how, by=YOU)
            with self.lock:
                self.motion = {**shown, "state": "thinking", "by": YOU, "asked": text}
            self.changed()
            self._spawn(lambda: self._show(job, proposal, text, ""))
            return
        if not text:
            raise ValueError("Say what to change in the motion")
        if found is None:
            raise ValueError("No agent is set up to read a change in words. Give the numbers instead")
        with self.lock:
            self.motion = {**shown, "state": "thinking", "by": agent.title(found), "asked": text}
        self.changed()
        self._spawn(lambda: self._revise(job, found, text))

    def _act_motion_ok(self, payload: dict) -> None:
        if not self._settled():
            return
        shown = self.motion
        if self.stage != "motion" or shown is None or shown.get("state") != "proposed" or self.proposal is None:
            raise ValueError("There is no proposed motion to agree on")
        if shown["question"]:
            raise ValueError(f"Answer this first: {shown['question']['text']}")
        if shown["blocked"]:
            raise ValueError(shown["blocked"])
        if not shown["path"]["lifted"]:
            raise ValueError("In the sim this motion does not finish the lift. Change it first")
        with self.lock:
            self.spec = task.fixed(self.spec, self.proposal.motion)
            self.motion = {**shown, "state": "approved"}
            self.check = {"state": "warn", "text": shown["warned"]} if shown["warned"] else None
            self.stage = "plan"
            self.crew_ended = 0.0
        self.changed()
        self._spawn(self._finish_plan)

    def _finish_plan(self) -> None:
        job = self.job
        step = functools.partial(self._step, job)

        def heat() -> tuple[str, str]:
            spec, heat_plan, reason = self._choose_stop(self.spec)
            with self.lock:
                self._current(job)
                self.spec, self.heat_plan, self.stop_reason = spec, heat_plan, reason
            return "Heat calibration planned", "the agreed motion" if heat_plan.agreed else "the task motion"

        step("Motion", "Fixing the motion", lambda: ("Motion fixed with you", f"{self.motion['per_minute']:g} a minute"))
        step("Scene", "Planning heat calibration", heat)
        step("Gate", "The task, locked", self._lock_task)
        self._crew_done(job)

    def _act_start_test(self, payload: dict) -> None:
        if not self._settled():
            return
        if self.heat_plan is None:
            raise ValueError("Plan the task first")
        fresh = self.heat is None or self.stage != "tstopped" or self.fold is not None
        before = self.stage
        if fresh and self.arm_mode == "real" and self._heat_reuse().plan != "full":
            job = self.job
            self._spawn(lambda: self._reuse_heat(job))
            return
        if self.away:
            raise ValueError(AWAY)
        if fresh:
            self.heat = self._heat_test()
        else:
            if self.heat.log.trip is not None and self.heat.log.trip.reason == "weight":
                self._set_load(self.heat_plan.cube_kg, self.attached_size_m, "you")
            self.heat.resume()
        with self.lock:
            self.fold = None
        self._go("test")
        self._spawn(lambda: self._run_test(checked=not fresh, before=before))

    def _cool_down(self, job: str, stop_at_c: float, before: str) -> bool:
        target = stop_at_c - preflight.MIN_WARM_C
        sim = self.arm_mode == "sim"
        try:
            while not self.halt.is_set() and self.job == job:
                with self.lock:
                    self._read_health()
                    held = any(self.arm.read_torque())
                if held:
                    return True
                temps = self.arm_temps
                hottest = int(np.argmax(temps)) if temps else 0
                if not temps or temps[hottest] <= target:
                    return True
                word = home.JOINT_WORDS[hottest] if hottest < len(home.JOINT_WORDS) else f"joint {hottest + 1}"
                with self.lock:
                    self.cooling = {
                        "joint": so101.JOINTS[hottest] if hottest < len(so101.JOINTS) else str(hottest),
                        "now_c": round(float(temps[hottest]), 1),
                        "target_c": target,
                        "before": before,
                        "text": f"Waiting for the {word} to cool to {target:.0f} °C before {before}",
                    }
                self.changed(force=False)
                if sim:
                    with self.lock:
                        self.arm.cool(COOL_STEP_S * SIM_SPEED)
                if self.halt.wait(COOL_STEP_S):
                    return False
            return False
        finally:
            with self.lock:
                self.cooling = None
            self.changed()

    def _run_test(self, checked: bool = True, before: str = "plan") -> None:
        job = self.job
        heat = self.heat
        sim = self.arm_mode == "sim"
        cycle = plan.timed_cycle([np.array(pose) for pose in self.heat_plan.cycle], self.heat_plan.speed_rad_s) if self.heat_plan.cycle else None
        if not checked and sim and self.harness is not None:
            self.harness.say("checks", harness.OK, self._checked())
        paused = self.setup_paused
        if not checked and not self._cool_down(job, self.heat_plan.stop_at_c, "heat calibration"):
            with self.lock:
                if self.job == job:
                    self.heat = None
            return
        if not checked and (
            (not paused and not self._preflight((preflight.ARM,), self.heat_plan.stop_at_c)) or not self._carry_clear(cycle, self.heat_plan.cube_kg, self.heat_plan.stop_at_c, plan.TIMED_STEP_S)
        ):
            with self.lock:
                if self.job == job:
                    self.heat = None
            self._go(before)
            return
        with self._guarding():
            if not checked and not self._setup_motion(job):
                if getattr(self.arm, "powered", False) and self.job == job:
                    self._act_stop({})
                elif self.stage == "test":
                    self._go(before)
                return
            self._drive_test(job, heat, sim)
        if self.halt.is_set() or self.job != job:
            return
        if heat.log.trip is not None:
            self._go("tstopped")
            return
        if heat.plan.cube_kg > 0 and self.attached_kg != heat.plan.cube_kg:
            self._set_load(heat.plan.cube_kg, self.attached_size_m, "heat calibration")
        measured = heat.log if sim else fit.with_model_current(heat.log, heat.plan.cube_kg)
        cert = fit.certify(measured, room_c=getattr(self.arm, "room_c", None))
        fit.save_check(self.settings.path("jobs", job, fit.HEAT_FILE), cert, heat.log)
        if cert.passed:
            fit.save_thermal(self.settings.path("robot", fit.THERMAL_FILE), cert, source="sim" if sim else "real", port=self.port)
            self._remember_heat(job, cert)
        with self.lock:
            self._current(job)
            self.cert = cert
            self.servos = cert.servos(so101.DEFAULT_SERVOS)
        self._go("cert")
        if cert.passed and not self.halt.wait(3.0):
            self._current(job)
            self._start_learning()

    def _drive_test(self, job: str, heat: HeatTest, sim: bool) -> None:
        interval = min(1.0 / SIM_SPEED, 1.0 / FRAME_HZ) if sim else TEST_STEP_S
        self.glide = None
        self.driven.set()
        try:
            last = time.monotonic()
            owed = 0.0
            while not heat.finished and not self.halt.is_set() and self.job == job:
                time.sleep(max(0.0, interval - (time.monotonic() - last)))
                now = time.monotonic()
                with self.lock:
                    if self.halt.is_set():
                        break
                    if sim:
                        owed = min(owed + (now - last) * SIM_SPEED, 1.0)
                        steps = int(owed / TEST_STEP_S + 1e-9)
                        owed -= steps * TEST_STEP_S
                        if steps:
                            heat.tick(steps * TEST_STEP_S)
                    else:
                        heat.tick(now - last)
                last = now
                self.changed(force=False)
        finally:
            self.driven.clear()

    def _ready_jobs(self) -> list[str]:
        jobs = self.settings.path("jobs")
        found = []
        for folder in jobs.iterdir() if jobs.is_dir() else []:
            kept, checked = folder / gate.POLICY_FILE, folder / gate.GATE_FILE
            if kept.is_file() and checked.is_file() and json.loads(checked.read_text()).get("passed"):
                found.append((kept.stat().st_mtime, folder.name))
        return [name for _, name in sorted(found, reverse=True)]

    def _act_reopen(self, payload: dict) -> None:
        if not self._settled():
            return
        ready = self._ready_jobs()
        job = str(payload.get("job") or (ready[0] if ready else ""))
        if job not in ready:
            raise ValueError("There is no plan that passed the 1,000-world check to open")
        folder = self.settings.path("jobs", job)
        kept = json.loads((folder / gate.POLICY_FILE).read_text())
        path = Path(kept["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != kept["sha256"]:
            raise ValueError("The learned plan's file is missing or changed, so it cannot be opened")
        result = json.loads((folder / gate.GATE_FILE).read_text())
        saved = json.loads((folder / "spec.json").read_text())
        sealed = json.loads((folder / gate.PREDICTION_FILE).read_text())
        ahead = sealed["prediction"]
        every = max(1, len(ahead["times_s"]) // 240)
        policy = realistic.load_policy(path)
        self._connect_arm()
        self._act_new({})
        with self.lock:
            self.job = job
            self.request = saved.get("request", "")
            self.spec = task.Spec(**saved["spec"])
            self.cuts_at_c = float(saved.get("cuts_at_c", self.cuts_at_c))
            if self.spec.motion is not None:
                self.motion_flow = True
                self.motion = {**fresh_motion(), **saved.get("agreed", {}), "state": "approved", "values": self.spec.motion.view()}
            self.crew_done = True
            self.policy = policy
            self.learn.update(finished=True, paused="", policy=str(path), sha256=kept["sha256"])
            self.gate = {
                **fresh_gate(),
                "of": result["of"],
                "done": result["of"],
                "share": 1.0,
                "result": result,
                "prediction": {"peak_c": ahead["peak_c"], "band_c": ahead["band_c"], "room_c": ahead["room_c"], "series": [[t, c] for t, c in zip(ahead["times_s"], ahead["shoulder_c"], strict=True)][::every]},
                "sha256": sealed["sha256"],
            }
        self._go("ready")

    def _act_stop(self, payload: dict) -> None:
        self.halt.set()
        if self.arm is not None and getattr(self.arm, "powered", False):
            with self.lock:
                if self.fold is None or self.fold.state not in ("done", "off"):
                    self.arm.hold()
        if self.stage in ("test", "tstopped"):
            self._go("tstopped")
        elif self.stage == "learn":
            with self.lock:
                self.learn["paused"] = STOPPED_BY_YOU
            self.changed()
        else:
            if self.live is not None:
                self.live.mark("stop")
            self._go("stopped")

    def _act_resume(self, payload: dict) -> None:
        if not self._settled():
            return
        if self.stage == "stopped" and self.live is not None and not self.live.halted:
            with self.lock:
                self.live.note("You stopped it, then resumed.")
            self._go("live")
            self._spawn(self._run_live)
        elif self.stage == "tstopped":
            self._act_start_test(payload)
        elif self.stage == "learn":
            with self.lock:
                self.advice = None
            self._spawn(self._resume_learning)

    def _act_fold_back(self, payload: dict) -> None:
        if not self._settled():
            return
        if self.stage != "tstopped" or self.trail is None:
            raise ValueError("Stop heat calibration first")
        with self.lock:
            if self.fold is not None and self.fold.state == "run":
                return
            here = self.arm.read_radians()
            record = self._record() if self.arm_mode == "real" else None
            model = self.harness.model if self.harness is not None else plan.carry_model(0.0)
            limits = self.harness.limits() if self.harness is not None and self.arm_mode == "real" else model_limits(model, so101.JOINTS)
            route, reason = self.trail.route_back(here, home_pose.anchored(model, limits, self._carrying()))
            names = tuple(so101.JOINTS)
            if route is None:
                self.arm.hold()
                self.fold = FoldBack(self.arm, [], self.trail.start, state="stuck", detail=reason, release=False, names=names)
            else:
                allowance = home_pose.allowance_for(self.arm, max(self.attached_kg, self.heat_plan.cube_kg if self.heat_plan else 0.0), names, record)
                self.fold = FoldBack(self.arm, route, self.trail.start, window_s=self._window() or 0.0, record=record, names=names, allowance=allowance)
        self.changed()
        self._spawn(self._run_fold)

    def _run_fold(self) -> None:
        with self._guarding():
            self._drive_fold()

    def _drive_fold(self) -> None:
        job = self.job
        fold = self.fold
        interval = STEP_S / SIM_SPEED if self.arm_mode == "sim" else STEP_S
        self.glide = None
        self.driven.set()
        try:
            while fold.state == "run" and not self.halt.is_set() and self.job == job:
                began = time.monotonic()
                with self.lock:
                    if self.halt.is_set():
                        break
                    fold.tick()
                self.changed(force=False)
                self.halt.wait(max(0.0, interval - (time.monotonic() - began)))
        finally:
            self.driven.clear()
            with self.lock:
                if fold.state == "run":
                    fold.state = "stopped"
            self.changed()

    def _act_answer(self, payload: dict) -> None:
        if self.harness is None:
            raise ValueError("Connect the arm first")
        self.harness.answer(str(payload.get("joint", "")), bool(payload.get("same", True)))
        self._gate_arm()
        self.changed()

    def _act_attach(self, payload: dict) -> None:
        grams = payload.get("grams")
        if not isinstance(grams, int | float) or isinstance(grams, bool) or grams <= 0:
            raise ValueError("Say how many grams are fixed to the gripper")
        size = payload.get("size_cm")
        with self.lock:
            self._set_load(float(grams) / 1000.0, float(size) / 100.0 if isinstance(size, int | float) and not isinstance(size, bool) else None, "you")
        self.changed()

    def _act_unload(self, payload: dict) -> None:
        with self.lock:
            self._set_load(0.0, None, "you")
            if self.check is not None and self.check.get("state") == "fail":
                self.check = None
        self.changed()

    def _act_release_arm(self, payload: dict) -> None:
        with self.lock:
            fold = self.fold
            if self.arm is None or self.stage != "tstopped" or (fold is not None and fold.state == "run"):
                raise ValueError("Stop the arm first")
            if fold is not None and fold.state in ("done", "off"):
                return
            if fold is None or fold.state != "stuck":
                fold = FoldBack(self.arm, [], self.trail.start, state="held")
        fold.let_go(self.halt.wait)
        with self.lock:
            self.fold = fold
        self._unwatch_if_off()
        self.changed()

    def _may_learn(self, learned: float) -> bool:
        refused = self.quota.check(learned) if self.settings.compute == "gpu" else None
        cap = self.settings.task_budget_usd
        if refused is None and self.settings.compute == "gpu" and cap is not None:
            rates = cloud.RATES
            refused = task_cap(cap, self._task_spent(), rates.usd(rates.learn_s * (1.0 - min(1.0, max(0.0, learned))), rates.check_s))
        with self.lock:
            self.limit = {"kind": refused.kind, "text": refused.text} if refused else None
        if refused:
            log.warning("%s %s %s", HEAD, refused.text, refused.why)
            self.changed()
        return refused is None

    def _start_learning(self) -> None:
        if not self._may_learn(0.0):
            return
        self._remember_job(self.job, "learning")
        self._go("learn")
        self._begin_rounds()
        self._learn_loop(resume=False)

    def _resume_learning(self) -> None:
        if self._may_learn(1.0 if self.learn["finished"] else self.learn["progress"]):
            self._learn_loop(resume=True)

    def _act_learn(self, payload: dict) -> None:
        if not self._settled():
            return
        if self.cert is None or not self.cert.passed:
            raise ValueError("Pass heat calibration first")
        if self.stage == "learn" and (self.coach is not None or self.tuner is not None):
            self._spawn(self._resume_learning)
        elif self.stage == "cert":
            self._spawn(self._start_learning)

    def _on_learn(self, job: str, kind: str, data: dict) -> None:
        if kind == "learn.arms":
            spec = self.spec
            if self.job == job:
                self.hub.publish_bytes(field_frame(data["at"], data["cycle"], data["joints"], data["cubes"], data["temps"], data["alive"], spec.stop_at_c))
            return
        with self.lock:
            if self.job != job:
                return
            if kind == "learn.progress":
                self.learn.update(
                    progress=data["progress"],
                    iteration=data["iteration"],
                    of=data["of"],
                    elapsed_s=data["elapsed_s"],
                    per_iteration_s=data["seconds"],
                    round_sim_s=data["round_sim_s"],
                    lift_rate=data["lift_rate"],
                )
                if self.round is not None:
                    self._round_progress(tune.LEARN_SHARE * data["progress"])
            elif kind == "learn.test":
                stops = sorted(at for at in data["stopped_at"] if at >= 0)
                stopped = len(stops)
                self.learn["tests"] = self.learn["tests"] + [
                    {
                        "at": data["at"],
                        "held": data["held"],
                        "of": data["of"],
                        "peak_c": data["peak_c"],
                        "lift_rate": data["lift_rate"],
                        "stopped": stopped,
                        "missed": data["of"] - data["held"] - stopped,
                        "stop_minutes": round(stops[len(stops) // 2] * self.spec.cycle_s / 60.0, 1) if stops else None,
                    }
                ]
            elif kind == "learn.paused":
                self.learn["paused"] = data["reason"]
            elif kind == "learn.done":
                self.learn.update(policy=data["policy"], sha256=data["sha256"], elapsed_s=data["elapsed_s"])
            elif kind == "learn.start":
                self.learn.update(of=data["plan"]["iterations"], tests=[], paused="", finished=False, where=data.get("where", "mac"), worlds=data["plan"]["worlds"])
        self.changed()

    def _meter(self, part: str) -> Meter | None:
        return Meter(self.quota, part) if self.settings.compute == "gpu" else None

    def _run_meter(self, meter: Meter | None, part: str, running: bool) -> Meter | None:
        if meter is not None:
            meter.tick(final=True)
            self.metered[part] += meter.seconds
        return self._meter(part) if running else None

    def _learn_loop(self, resume: bool) -> None:
        job = self.job
        meter: Meter | None = None
        with self.lock:
            tuner, plan, coach, unchecked = self.tuner, self.round, self.coach, self.unchecked

        def on_event(kind: str, data: dict) -> None:
            nonlocal meter
            if kind == "learn.box":
                meter = self._run_meter(meter, "learn", data["running"])
                return
            if meter is not None:
                meter.tick()
            self._on_learn(job, kind, data)

        def should_stop() -> bool:
            return self.halt.is_set() or self.job != job

        def keep(**state) -> None:
            with self.lock:
                self._current(job)
                for name, value in state.items():
                    setattr(self, name, value)

        while True:
            if tuner is not None and coach is None and unchecked is None:
                if should_stop():
                    return
                plan = self._next_round(tuner)
                keep(round=plan)
                if plan is None:
                    self._end_rounds(job, tuner)
                    return
                tuner.begin(plan)
                resume = False
            if unchecked is None:
                if coach is None:
                    coach = self._new_coach(on_event, should_stop) if tuner is None else self._round_coach(tuner, plan, on_event, should_stop)
                    try:
                        keep(coach=coach)
                    except Superseded:
                        coach.close()
                        raise
                coach.on_event, coach.should_stop = on_event, should_stop
                with self.lock:
                    if self.job == job:
                        self.learn["paused"] = ""
                try:
                    state = coach.run(resume=resume)
                finally:
                    meter = self._run_meter(meter, "learn", False)
                if self.job != job:
                    coach.close()
                    return
                if not (state.finished or (state.paused and state.paused != STOPPED_BY_YOU)):
                    return
                unchecked = tune.outcome(coach, state)
                keep(unchecked=unchecked)
            if tuner.learned(plan, *unchecked) is None:
                if self.job != job:
                    coach.close()
                return
            coach.close()
            coach, plan, unchecked = None, None, None
            keep(coach=None, round=None, unchecked=None)
            resume = False

    def _new_coach(self, on_event, should_stop) -> Coach:
        if self.settings.compute == "gpu":
            return CloudCoach(self.spec, self.settings.home, GPU_PLAN, servos=self.servos, on_event=on_event, should_stop=should_stop, box_tests=self.settings.login != "local")
        return Coach(self.spec, self.settings.home, LearnPlan(), servos=self.servos, on_event=on_event, should_stop=should_stop)

    def _round_coach(self, tuner: tune.Tuner, plan: tune.Plan, on_event, should_stop) -> Coach:
        chosen = tuner.learning(plan)
        servos = tuner.heat.servos
        if plan.where == "cloud":
            coach = CloudCoach(tuner.spec, self.settings.home, chosen.plan, servos, chosen.ppo, on_event, should_stop, box_tests=self.settings.login != "local", ranges=chosen.ranges)
        else:
            coach = Coach(tuner.spec, self.settings.home, chosen.plan, servos, chosen.ppo, on_event, should_stop, chosen.ranges)
        warm = tuner.warm(plan)
        if warm is not None:
            coach.trainer.policy.load_state_dict(warm)
        return coach

    def _fresh_rounds(self) -> None:
        self.tuner: tune.Tuner | None = None
        self.round: tune.Plan | None = None
        self.unchecked: tuple | None = None
        self.rounds = fresh_rounds()

    def _real_arm(self) -> realistic.RealArm:
        record = body.path_for(self.settings)
        return realistic.real_arm(quirks.measured(record), thermal=self.settings.path("robot", fit.THERMAL_FILE), robot=self._robot_slug(), fingerprint=memory.arm_key(record))

    def _prior(self, arm: realistic.RealArm) -> tune.Prior | None:
        return tune.recall_prior(self.brain, self._robot_slug(), self.spec, SIDE, arm.heat_source, arm.fingerprint)

    def _where(self) -> str:
        return "cloud" if self.settings.compute == "gpu" else "local"

    def _final_slot(self) -> int:
        return 1 if self.settings.compute == "gpu" and self.settings.final_round else 0

    def _task_spent(self) -> float:
        return cloud.RATES.usd(self.metered["learn"], self.metered["check"])

    def _money_left(self) -> float:
        spent = self._task_spent()
        left = [cap - spent for cap in (self.settings.task_budget_usd,) if cap is not None]
        if self.quota.left() is not None:
            left.append(self.quota.left())
        return min(left) if left else math.inf

    def _rounds_usd(self, where: str) -> float | None:
        left = self._money_left()
        if where != "cloud" or left == math.inf:
            return None
        return max(0.0, left - tune.cloud_cost(tune.cloud_settings(tune.Settings())))

    def _begin_rounds(self) -> None:
        job = self.job
        arm = self._real_arm()
        prior = self._prior(arm)
        where = self._where()
        rounds = self.settings.rounds or ROUNDS
        check = CHECK if self.settings.check_worlds is None else replace(CHECK, worlds=self.settings.check_worlds)
        tuner = tune.Tuner(
            self.spec,
            self.settings.home,
            arm,
            arm,
            tune.Budget(rounds=rounds, usd=self._rounds_usd(where)),
            SIDE,
            job,
            self.brain,
            self._day(),
            prior=prior,
            check=check,
            on_event=lambda kind, data: self._on_tune(job, kind, data),
            should_stop=lambda: self.halt.is_set() or self.job != job,
            where=where,
            spent=self._task_spent,
        )
        heat = (self.recalled or {}).get("heat")
        checked = (self.recalled or {}).get("check")
        view = self._memory_view(None if heat is None else memory.HeatReuse(**heat), None if checked is None else memory.ShortCheck(**checked), prior)
        with self.lock:
            self._current(job)
            self.tuner = tuner
            self.rounds = {**fresh_rounds(), "of": rounds + self._final_slot(), "where": PLACES[where]}
            self.recalled = view
        tuner.start()
        self.changed()

    def _next_round(self, tuner: tune.Tuner) -> tune.Plan | None:
        if tuner.search.stopped:
            return None
        found = tuner.plan()
        if found is not None:
            return found
        tuner.finish(tuner.reason)
        if not self._final_slot() or tuner.search.best is None:
            return None
        return tuner.final_plan(self._money_left())

    def _end_rounds(self, job: str, tuner: tune.Tuner) -> None:
        best = tuner.search.best
        path = Path(best.policy_path)
        policy = realistic.load_policy(path)
        with self.lock:
            self._current(job)
            self.learn.update(finished=True, paused="", policy=best.policy_path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            self.rounds.update(done=True, progress=1.0)
            self.rounds["status"] = self._round_status()
        self.changed()
        self._gate(job, policy)

    def _per_hour(self, cycles: float) -> float:
        return round(cycles * 60.0 / self.spec.minutes, 1)

    def _round_status(self) -> str:
        view, best = self.rounds, self.rounds["best"]
        if view["done"]:
            rounds = len(view["history"])
            return f"Done after {rounds} round{'s' if rounds != 1 else ''} · best {best['cycles_per_hour']:.0f} cycles an hour"
        head = "Final round on the GPU" if view["final"] else f"Round {view['round']}"
        return head if best is None else f"{head} · best so far {best['cycles_per_hour']:.0f} cycles an hour"

    def _round_progress(self, inside: float) -> None:
        view = self.rounds
        view["progress"] = round(min(1.0, (len(self.tuner.search.rounds) + inside) / max(1, view["of"])), 4)

    def _on_tune(self, job: str, kind: str, data: dict) -> None:
        with self.lock:
            if self.job != job or kind == "tune.start":
                return
            view = self.rounds
            done = self.tuner.search.rounds
            if kind == "tune.round":
                view.update(round=data["round"], where=PLACES[data["where"]], final=data["final"], change=f"{data['change']}, {data['why']}")
                if data["final"]:
                    view["of"] = len(done) + 1
            elif kind == "tune.progress":
                self._round_progress(data["inside"])
            elif kind == "tune.result":
                score = data["score"]
                view["history"] = view["history"] + [
                    {
                        "round": data["round"],
                        "where": PLACES[data["where"]],
                        "change": data["change"],
                        "cycles_per_hour": self._per_hour(score["cycles"]),
                        "peak_c": score["peak_c"],
                        "gain": round(data["gain"], 4),
                        "best": data["best"],
                    }
                ]
                best = self.tuner.search.best
                view["best"] = {"round": best.number, "cycles_per_hour": self._per_hour(best.score.cycles), "peak_c": best.score.peak_c, "passed": best.score.passed}
            elif kind == "tune.done":
                view.update(stopped=data["reason"], of=len(done) + self._final_slot())
                if data["reason"] == tune.MONEY:
                    spent = self._task_spent()
                    view["note"] = f"Stopped before round {len(done) + 1}: another round would go past this task's cloud budget, {dollars(spent)} of {dollars(spent + self._money_left())} spent."
                self._round_progress(0.0)
            elif kind == "tune.refused":
                view.update(note=f"{view['note']} {data['line']}".strip(), of=len(done))
                self._round_progress(0.0)
            view["status"] = self._round_status()
        self.changed()

    def _memory_view(self, heat: memory.HeatReuse | None, check: memory.ShortCheck | None, prior: tune.Prior | None) -> dict:
        return {
            "line": memory.pickup(heat, prior.round if prior else 0, check),
            "heat": None if heat is None else asdict(heat),
            "check": None if check is None else asdict(check),
            "prior": None if prior is None else {"job": prior.job, "round": prior.round, "day": prior.day},
        }

    def _heat_reuse(self) -> memory.HeatReuse:
        found = memory.heat_reuse(self.brain, self._robot_slug(), self.settings.path("robot", fit.THERMAL_FILE), body.path_for(self.settings), self.spec)
        view = self._memory_view(found, None, self._prior(self._real_arm()))
        with self.lock:
            self.recalled = view
        self.changed()
        return found

    def _reuse_heat(self, job: str) -> None:
        with self.lock:
            self._current(job)
            self.heat = None
            self.servos = self._measured_servos()
        self._start_learning()

    def _heat_checked(self, measured_c, predicted_c) -> memory.ShortCheck:
        found = memory.short_check(measured_c, predicted_c)
        with self.lock:
            view = self.recalled
            heat = memory.HeatReuse(**view["heat"])
            self.recalled = {**view, "line": memory.pickup(heat, view["prior"]["round"] if view["prior"] else 0, found), "check": asdict(found)}
        self.changed()
        return found

    def _room_c(self) -> float:
        room = getattr(self.arm, "room_c", None)
        if room is None and self.cert is not None:
            room = self.cert.room_c
        thermal = self.settings.path("robot", fit.THERMAL_FILE)
        if room is None and thermal.is_file():
            room = json.loads(thermal.read_text()).get("room_c")
        if room is None and self.arm_temps:
            room = min(self.arm_temps)
        return 25.0 if room is None else float(room)

    def _gate(self, job: str, policy) -> None:
        plan = gate.GatePlan()
        meter: Meter | None = None
        with self.lock:
            self._current(job)
            self.gate = {**fresh_gate(), "of": plan.worlds}
        self.changed()

        def on_box(running: bool) -> None:
            nonlocal meter
            meter = self._run_meter(meter, "check", running)

        def progress(done: int, of: int) -> None:
            if meter is not None:
                meter.tick()
            with self.lock:
                if self.job == job:
                    self.gate["done"] = done
            self.changed()

        def share(value: float) -> None:
            with self.lock:
                if self.job == job:
                    self.gate["share"] = value
            self.changed()

        def should_stop() -> bool:
            return self.halt.is_set() or self.job != job

        in_cloud = self.settings.compute == "gpu"
        runner = cloud.run_gate if in_cloud else gate.run
        try:
            result = runner(policy, self.spec, self.servos, plan, on_progress=progress, should_stop=should_stop, on_share=share, **({"on_box": on_box} if in_cloud else {}))
        finally:
            on_box(False)
        if result is None:
            self._current(job)
            with self.lock:
                self.learn["paused"] = STOPPED_BY_YOU
            self.changed()
            return
        if in_cloud:
            self.quota.measured(self.metered["learn"], self.metered["check"])
        self._remember_job(job, "passed" if result.passed else "failed", gate=asdict(result))
        self._settle(job, held=result.passed)
        prediction = gate.predict(policy, self.spec, self.servos, self._room_c())
        folder = self.settings.path("jobs", job)
        digest = gate.seal(folder / gate.PREDICTION_FILE, prediction)
        (folder / gate.GATE_FILE).write_text(json.dumps(asdict(result), indent=2) + "\n")
        (folder / gate.POLICY_FILE).write_text(json.dumps({"path": self.learn.get("policy", ""), "sha256": self.learn.get("sha256", "")}, indent=2) + "\n")
        sealed = ledger.commit(self.settings.home, job, f"Seal the prediction for job {job}")
        every = max(1, len(prediction.times_s) // 240)
        series = [[t, c] for t, c in zip(prediction.times_s, prediction.shoulder_c, strict=True)][::every]
        with self.lock:
            self._current(job)
            self.gate.update(result=asdict(result), prediction={"peak_c": prediction.peak_c, "band_c": prediction.band_c, "room_c": prediction.room_c, "series": series}, sha256=digest, commit=sealed)
            self.policy = policy
        self._go("ready")
        if not result.passed:
            self._advise(job)

    def _day(self) -> str:
        return time.strftime("%Y-%m-%d")

    def _robot_slug(self) -> str:
        return notes.robot_slug(self.arm_mode)

    def _job_slug(self, job: str) -> str:
        return notes.job_slug(self._day(), job)

    def _remember_heat(self, job: str, cert) -> None:
        notes.heat(self.brain, self._robot_slug(), cert, job, self._day())
        memory.remember_heat(self.brain, self._robot_slug(), self.settings.path("robot", fit.THERMAL_FILE), body.path_for(self.settings), notes.numbers(self.spec), self._job_slug(job))

    def _remember_job(self, job: str, outcome: str, gate: dict | None = None) -> None:
        with self.lock:
            tests = list(self.learn.get("tests", []))
            spec = self.spec
        notes.job(self.brain, self._robot_slug(), spec, job, self._day(), outcome, tests=tests, gate=gate, fix=self.fix)

    def _settle(self, job: str, held: bool) -> None:
        if self.fix:
            notes.settle(self.brain, self.fix, self._job_slug(job), held=held, day=self._day())

    def _advise(self, job: str) -> None:
        found = agent.find(self.settings.agent)
        if found is None:
            return
        by = agent.title(found)
        with self.lock:
            self._current(job)
            self.advice = {"state": "thinking", "by": by}
            tests = list(self.learn.get("tests", []))
            result = self.gate.get("result")
            spec, cert = self.spec, self.cert
        self.changed()
        robot, slug, day = self._robot_slug(), self._job_slug(job), self._day()
        was = notes.numbers(spec)
        evidence = recall.bundle(self.brain, robot, spec, slug, cert=cert, tests=tests, gate=result)
        tried = [{key: page.meta[key] for key in notes.KNOBS} for page in recall.near(self.brain, robot, was)[1]]
        try:
            found_advice = advise.ask(found, evidence, was, tried, **({"fixed": ("weight_g",)} if self.attached_kg > 0 else {}))
        except advise.NoAdvice as error:
            log.warning("No fix for job %s: %s", job, error)
            with self.lock:
                self._current(job)
                self.advice = {"state": "none", "by": by, "reason": str(error)}
            self.changed()
            return
        sources = {line.id: line.source for line in evidence}
        labels, cites = recall.numbered(evidence, [line.cites for line in found_advice.cause + found_advice.why])
        told = len(found_advice.cause)
        joint = f"joints/{robot.split('/', 1)[1]}/{cert.motors[cert.hottest].joint}" if cert is not None else ""
        finding = notes.finding(self.brain, slug, joint, [_cited(line, sources) for line in found_advice.cause], by, day)
        fix = notes.fix(self.brain, finding, was, found_advice.change, [_cited(line, sources) for line in found_advice.why], by, day)
        view = {
            "state": "ready",
            "by": by,
            "model": found_advice.model,
            "tests": sum(1 for line in evidence if line.at is not None),
            "past": sum(1 for line in evidence if line.source.startswith("fixes/")),
            "checked": result is not None,
            "labels": labels,
            "cause": [{"text": line.text, "sources": sorted({sources[cite] for cite in line.cites}), "cites": cites[n]} for n, line in enumerate(found_advice.cause)],
            "why": [{"text": line.text, "sources": sorted({sources[cite] for cite in line.cites}), "cites": cites[told + n]} for n, line in enumerate(found_advice.why)],
            "differences": found_advice.differences(),
            "was": found_advice.was,
            "change": found_advice.change,
            "job": slug,
            "finding": finding,
            "fix": fix,
        }
        with self.lock:
            self._current(job)
            self.advice = view
        self.changed()

    def _saved_robot(self) -> store.Robot | None:
        if not store.lock_path(self.settings).exists():
            return None
        try:
            return store.load(self.settings)
        except store.StoreError:
            return None

    def _act_try_fix(self, payload: dict) -> None:
        if not self._settled():
            return
        advice = self.advice
        if not advice or advice.get("state") != "ready" or self.spec is None:
            raise ValueError("There is no fix to try")
        change = advice["change"]
        spec = replace(self.spec, cube_kg=change["weight_g"] / 1000.0, cycle_s=60.0 / change["per_minute"], minutes=change["minutes"])
        if isinstance(spec.motion, task.Swing):
            spec = replace(spec, motion=replace(spec.motion, every_s=spec.cycle_s))
        if self.coach is not None:
            self.coach.close()
        with self.lock:
            self.job = uuid.uuid4().hex[:8]
            self.spec = spec
            self.fix = advice["fix"]
            self.advice = None
            self.coach = None
            self.learn = fresh_learn(self.settings.compute)
            self._fresh_rounds()
            self.metered = fresh_metered()
            self.gate = fresh_gate()
            self.policy = None
            self.error = ""
            self.limit = None
        folder = self.settings.path("jobs", self.job)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps({"request": self.request, "spec": asdict(spec), "cuts_at_c": self.cuts_at_c, "fix": self.fix}, indent=2) + "\n")
        self._go("learn")
        self._spawn(self._start_learning)

    def _live_view(self) -> dict | None:
        run = self.live
        if run is None:
            return None
        log = run.log
        every = max(1, len(log.times_s) // 240)
        return {
            "phase": run.phase,
            "clock_s": round(run.clock, 1),
            "total_s": self.spec.minutes * 60.0,
            "cycle": log.cycle,
            "of": self.spec.cycles,
            "series": [[log.times_s[i], log.shoulder_c[i]] for i in range(0, len(log.times_s), every)],
            "shoulder_c": log.shoulder_c[-1] if log.shoulder_c else None,
            "predicted_c": log.predicted_c[-1] if log.predicted_c else None,
            "now_deg": log.now_deg,
            "worst_deg": log.worst_deg,
            "notes": [[at, text] for at, text in log.notes],
            "peak_c": log.peak_c,
            "trip": asdict(log.trip) if log.trip else None,
            "folded": log.folded,
            "commit": self.run_commit,
        }

    def _act_run_live(self, payload: dict) -> None:
        if not self._settled():
            return
        result = self.gate.get("result")
        if self.stage != "ready" or self.policy is None or not result or not result.get("passed"):
            raise ValueError("Pass the sim test first")
        if self.away:
            raise ValueError(AWAY)
        prediction = gate.open_sealed(self.settings.path("jobs", self.job, gate.PREDICTION_FILE))
        if self.live is not None:
            self.live.close()
        self.run_commit = ""
        real = self.arm_mode == "real"
        extra = {"limits": self.harness.limits(), "record": self._record(), "carry": self._carrying()} if real and self.harness is not None else {}
        journal = self.settings.path("jobs", self.job, live.JOURNAL_FILE)
        self.live = live.LiveRun(self.arm, self.policy, self.spec, self.servos, prediction, rest=self._rest(), window_s=self._window() or 0.0, journal=journal, **extra)
        self._go("live")
        self._spawn(lambda: self._run_live(checked=False))

    def _run_live(self, checked: bool = True) -> None:
        if not checked and not self._cool_down(self.job, self.spec.stop_at_c, "the run"):
            return
        if not checked and self.arm_mode == "real":
            path, path_s = live.timed_path(self.policy, self.spec, self.servos, self._room_c(), self._torque_loss())
            extra = {"path": path, "path_s": path_s, "load_kg": self.attached_kg, "held_kg": self.spec.cube_kg, "load_size_m": self.attached_size_m, "torque_loss_per_c": self._torque_loss()}
            if not self._preflight((preflight.ARM, preflight.RUN), self.spec.stop_at_c, **extra):
                self._go("ready")
                return
        with self._guarding():
            self._drive_live()

    def _drive_live(self) -> None:
        job = self.job
        run = self.live
        speed = SIM_SPEED if self.arm_mode == "sim" else 1.0
        self.glide = None
        self.driven.set()
        try:
            began = time.monotonic()
            done = 0
            while not run.finished and not run.halted and not self.halt.is_set() and self.job == job:
                due = int((time.monotonic() - began) * speed / live.STEP_S)
                while done < due and not run.finished and not run.halted:
                    with self.lock:
                        if self.halt.is_set():
                            break
                        run.tick()
                    done += 1
                self.changed(force=False)
                time.sleep(1.0 / FRAME_HZ)
        except Exception as error:
            run.mark("fault", sync=True, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            self.driven.clear()
        if self.job != job:
            return
        if run.halted:
            self._go("stopped")
            return
        if not run.finished:
            return
        self._save_run(job, run)
        self._go("done")

    def _save_run(self, job: str, run: live.LiveRun) -> None:
        folder = self.settings.path("jobs", job)
        sealed = json.loads((folder / gate.PREDICTION_FILE).read_text())
        log = run.log
        body = {
            "spec": asdict(self.spec),
            "arm": self.arm_mode,
            "policy_sha256": self.learn.get("sha256", ""),
            "prediction_sha256": sealed["sha256"],
            "result": {
                "minutes": round(run.clock / 60.0, 2),
                "cycles": log.cycle,
                "peak_c": log.peak_c,
                "predicted_peak_c": run.prediction.peak_c,
                "band_c": run.prediction.band_c,
                "worst_deg": log.worst_deg,
                "folded": log.folded,
                "trip": asdict(log.trip) if log.trip else None,
            },
            "notes": log.notes,
            "times_s": log.times_s,
            "shoulder_c": log.shoulder_c,
            "predicted_c": log.predicted_c,
            "record": live.JOURNAL_FILE,
        }
        (folder / live.RUN_FILE).write_text(json.dumps(body, indent=2) + "\n")
        self.run_commit = ledger.commit(self.settings.home, job, f"Run result for job {job}")

    def _act_fold(self, payload: dict) -> None:
        if not self._settled():
            return
        if self.stage != "stopped" or self.live is None:
            raise ValueError("Nothing to fold")
        with self.lock:
            self.live.fold()
        self._go("live")
        self._spawn(self._run_live)

    def close(self) -> None:
        self.closing.set()
        self.halt.set()
        if self.live is not None:
            self.live.end_journal("closed")
        if self.sentry is not None:
            if getattr(self.arm, "powered", False):
                self._beat(force=True)
                self.beats.end(sentinel.CLOSED)
            else:
                self._unwatch_if_off()
        if self.coach is not None:
            self.coach.close()
        if self.arm is not None:
            self.arm.close()
