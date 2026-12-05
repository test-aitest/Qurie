import importlib.metadata
import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Protocol

import mujoco

from qurie.learn import gate
from qurie.learn.coach import Coach, Event, LearnPlan, LearnState, TestResult, unpack_arrays
from qurie.learn.ppo import Policy, PPOConfig, pack, unpack
from qurie.limits import Rates
from qurie.sim import so101, task
from qurie.sim.worlds import Ranges

APP = "qurie"
GPU = "L40S"
GPU_USD_HOUR = 1.99
GPU_PLAN = LearnPlan(worlds=8192, episode_cycles=8)
GPU_PPO = PPOConfig(minibatch=16_384)
BOX_HOURS = 3
CPU_BOX = 32
GPU_BOX_CPU = (4.0, 20.0)
CPU_USD_HOUR = 0.1419
TASK_LEARN_S = 22 * 60
TASK_CHECK_S = 9 * 60
RATES = Rates(
    gpu=GPU,
    cpus=CPU_BOX,
    learn_cpus=GPU_BOX_CPU[0],
    learn_usd_hour=GPU_USD_HOUR + GPU_BOX_CPU[0] * CPU_USD_HOUR,
    check_usd_hour=CPU_BOX * CPU_USD_HOUR,
    learn_s=TASK_LEARN_S,
    check_s=TASK_CHECK_S,
)
GATE_HOURS = 1
GATE_PLAN = gate.GatePlan()
WARP = "warp-lang==1.20.0"
MENAGERIE_DIR = "/opt/menagerie"
STOPPED = "Stopped by you"


class Box(Protocol):
    def lines(self) -> Iterator[dict]: ...

    def terminate(self) -> None: ...

    def close(self) -> None: ...


def _pinned(name: str) -> str:
    return f"{name}=={importlib.metadata.version(name).split('+')[0]}"


PROFILES = Path(__file__).resolve().parent.parent / "arm" / "profiles"
BRAIN_PACK = Path(__file__).resolve().parent.parent / "brain" / "pack.yaml"
AWAY_APP = "qurie-away"
AWAY_VOLUME = "qurie-away-plans"
AWAY_MOUNT = "/plans"
AWAY_RESULT = "result.json"
AWAY_PLAN = "plan.tar.gz"
AWAY_HOURS = 5
AWAY_CPU = 8.0
AWAY_PACKAGES = ("cryptography", "fastapi", "google-genai", "httpx2", "mcp", "modal", "pyjwt", "pyserial", "pyyaml", "uvicorn")


def _base():
    import modal

    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(_pinned("mujoco"), _pinned("mujoco-menagerie"), _pinned("numpy"), _pinned("torch"), f"mujoco-warp=={mujoco.__version__}", WARP)
        .env({"MENAGERIE_CACHE_DIR": MENAGERIE_DIR})
        .run_commands("python -c \"import mujoco_menagerie; mujoco_menagerie.get('robotstudio_so101').spec('scene')\"")
        .uv_pip_install(_pinned("scipy"))
    )


def _with_source(base):
    return base.add_local_python_source("qurie").add_local_dir(PROFILES, "/root/qurie/arm/profiles").add_local_file(BRAIN_PACK, "/root/qurie/brain/pack.yaml")


def image():
    return _with_source(_base())


def away_image():
    return _with_source(_base().apt_install("git").uv_pip_install(*[_pinned(name) for name in AWAY_PACKAGES]))


def _run_away(data: bytes, sentence: str, env: dict, run: str, motion: dict | None = None) -> dict:
    import os

    import modal

    from qurie.learn import away
    from qurie.settings import Settings

    home = Path("/tmp/home")
    away.unpack(data, home)
    os.environ.update(env)
    result = away.learn(replace(Settings.from_env(), home=home), sentence, say=lambda line: print(line, flush=True), motion=motion)
    out = Path(AWAY_MOUNT) / run
    out.mkdir(parents=True, exist_ok=True)
    if result.get("job") and (home / "jobs" / result["job"]).is_dir():
        (out / AWAY_PLAN).write_bytes(away.result_pack(home, result["job"]))
    (out / AWAY_RESULT).write_text(json.dumps(result, indent=2) + "\n")
    modal.Volume.from_name(AWAY_VOLUME).commit()
    return result


def start_away(home: Path, sentence: str, env: dict, motion: dict | None = None) -> str:
    import uuid

    import modal

    from qurie.learn import away

    app = modal.App(AWAY_APP)
    volume = modal.Volume.from_name(AWAY_VOLUME, create_if_missing=True)
    run = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    learn_there = app.function(image=away_image(), timeout=AWAY_HOURS * 3600, cpu=AWAY_CPU, volumes={AWAY_MOUNT: volume}, serialized=True)(_run_away)
    with app.run(detach=True):
        learn_there.spawn(away.pack(home), sentence, env, run, motion)
    return run


def fetch_away(home: Path, run: str) -> tuple[dict | None, list[str]]:
    import modal

    from qurie.learn import away

    volume = modal.Volume.from_name(AWAY_VOLUME, create_if_missing=True)
    try:
        result = json.loads(b"".join(volume.read_file(f"{run}/{AWAY_RESULT}")))
    except FileNotFoundError:
        return None, []
    try:
        data = b"".join(volume.read_file(f"{run}/{AWAY_PLAN}"))
    except FileNotFoundError:
        return result, []
    return result, away.take(data, home)


class ModalBox:
    def __init__(self, job: dict):
        import modal

        app = modal.App.lookup(APP, create_if_missing=True)
        if job.get("kind") == "gate":
            size = {"cpu": CPU_BOX, "timeout": GATE_HOURS * 3600}
        else:
            size = {"gpu": GPU, "timeout": BOX_HOURS * 3600, **({"cpu": GPU_BOX_CPU} if job.get("test") else {})}
        self.sandbox = modal.Sandbox.create("python", "-u", "-m", "qurie.learn.box", app=app, image=image(), block_network=True, **size)
        self.sandbox.stdin.write(json.dumps(job).encode())
        self.sandbox.stdin.write_eof()
        self.sandbox.stdin.drain()
        self.ended = False

    def lines(self) -> Iterator[dict]:
        for line in self.sandbox.stdout:
            if line.strip():
                yield json.loads(line)
        self.sandbox.wait(raise_on_termination=False)
        code = self.sandbox.returncode
        if code not in (0, None) and not self.ended:
            raise RuntimeError(f"The cloud box stopped: {self.sandbox.stderr.read().strip()[-400:]}")

    def terminate(self) -> None:
        self.ended = True
        self.sandbox.terminate()

    def close(self) -> None:
        if not self.ended:
            self.terminate()


def wire_spec(spec: task.Spec) -> dict:
    return {key: value for key, value in asdict(spec).items() if key not in ("carry", "motion") or value}


def gate_job(policy: Policy, spec: task.Spec, servos: tuple[so101.ServoThermal, ...], plan: gate.GatePlan) -> dict:
    return {
        "kind": "gate",
        "spec": wire_spec(spec),
        "servos": [{"rth_k_per_w": s.rth_k_per_w, "cth_j_per_k": s.cth_j_per_k} for s in servos],
        "plan": {**asdict(plan), "threads": CPU_BOX},
        "weights": pack(policy.weights()),
    }


def run_gate(
    policy: Policy,
    spec: task.Spec,
    servos: tuple[so101.ServoThermal, ...],
    plan: gate.GatePlan = GATE_PLAN,
    on_progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_share: Callable[[float], None] | None = None,
    open_box: Callable[[dict], Box] = ModalBox,
    on_box: Callable[[bool], None] | None = None,
) -> gate.GateResult | None:
    stop = should_stop or (lambda: False)
    running = on_box or (lambda on: None)
    box = open_box(gate_job(policy, spec, servos, plan))
    running(True)
    done = threading.Event()

    def watch() -> None:
        while not done.wait(0.5):
            if stop():
                box.terminate()
                return

    threading.Thread(target=watch, daemon=True).start()
    try:
        for line in box.lines():
            kind = line.pop("kind")
            if kind == "gate.progress" and on_progress is not None:
                on_progress(line["done"], line["of"])
            elif kind == "gate.share" and on_share is not None:
                on_share(line["share"])
            elif kind == "gate.result":
                return gate.GateResult(**line)
            if stop():
                box.terminate()
                return None
    finally:
        done.set()
        box.close()
        running(False)
    if stop():
        return None
    raise RuntimeError("The cloud box ended before it tried the 1,000 worlds")


class CloudCoach(Coach):
    def __init__(
        self,
        spec: task.Spec,
        home: Path,
        plan: LearnPlan = GPU_PLAN,
        servos: tuple[so101.ServoThermal, ...] = so101.DEFAULT_SERVOS,
        config: PPOConfig = GPU_PPO,
        on_event: Event | None = None,
        should_stop: Callable[[], bool] | None = None,
        open_box: Callable[[dict], Box] = ModalBox,
        box_tests: bool = False,
        ranges: Ranges = Ranges(),
    ):
        super().__init__(spec, home, plan, servos, config, on_event, should_stop, ranges)
        self.open_box = open_box
        self.box_tests = box_tests
        self.optimizer = ""

    def job(self) -> dict:
        job = {
            "spec": wire_spec(self.spec),
            "servos": [{"rth_k_per_w": s.rth_k_per_w, "cth_j_per_k": s.cth_j_per_k} for s in self.servos],
            "plan": asdict(self.plan),
            "ppo": asdict(self.config),
            "start": {"iteration": self.state.iteration, "weights": pack(self.trainer.policy.weights()), "optimizer": self.optimizer},
        }
        if self.ranges != Ranges():
            job["ranges"] = asdict(self.ranges)
        if self.box_tests:
            tested = self.state.tests[-1].at if self.state.tests else -1.0
            job["test"] = {"start": tested < round(self.state.progress, 3)}
        return job

    def _pause(self, state: LearnState, reason: str) -> LearnState:
        state.paused = reason
        self.on_event("learn.paused", {"reason": reason})
        return state

    def run(self, resume: bool = False) -> LearnState:
        state = self.state
        if not resume:
            state.started_s = time.monotonic()
            self.on_event("learn.start", {"plan": asdict(self.plan), "spec": asdict(self.spec), "where": "gpu"})
            if not self.box_tests:
                self.small_test(0.0)
        state.paused = ""
        if self.should_stop():
            return self._pause(state, STOPPED)
        box = self.open_box(self.job())
        self.on_event("learn.box", {"running": True})
        done = threading.Event()

        def watch() -> None:
            while not done.wait(0.5):
                if self.should_stop():
                    box.terminate()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        reason = ""
        try:
            for line in box.lines():
                kind = line.pop("kind")
                if kind == "learn.progress":
                    state.elapsed_s = time.monotonic() - state.started_s
                    self.on_event("learn.progress", {**line, "progress": line["iteration"] / self.plan.iterations, "elapsed_s": state.elapsed_s})
                elif kind == "learn.weights":
                    self.trainer.policy.load_state_dict(unpack(line["weights"]))
                    self.optimizer = line["optimizer"]
                    state.iteration = line["iteration"]
                    state.progress = state.iteration / self.plan.iterations
                    if not self.box_tests:
                        self.small_test(round(state.progress, 3))
                        if state.iteration >= self.plan.iterations:
                            break
                        reason = self._should_pause()
                        if reason:
                            box.terminate()
                            break
                elif kind == "learn.arms":
                    self.on_event("learn.arms", unpack_arrays(line))
                elif kind == "learn.test":
                    test = TestResult(**line)
                    state.tests.append(test)
                    self.on_event("learn.test", asdict(test))
                    if test.at >= 1.0:
                        break
                    reason = self._should_pause()
                    if reason:
                        box.terminate()
                        break
                if self.should_stop():
                    box.terminate()
                    break
        finally:
            done.set()
            box.close()
            self.on_event("learn.box", {"running": False})
        if self.should_stop():
            return self._pause(state, STOPPED)
        if reason:
            return self._pause(state, reason)
        if state.iteration < self.plan.iterations:
            raise RuntimeError("The GPU box ended before learning finished")
        state.policy_path, state.policy_sha256 = self.save()
        state.finished = True
        state.elapsed_s = time.monotonic() - state.started_s
        self.on_event("learn.done", {"policy": state.policy_path, "sha256": state.policy_sha256, "elapsed_s": state.elapsed_s, "where": "gpu"})
        return state
