import os
import platform
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources

from qurie.settings import Settings


@dataclass(frozen=True)
class Row:
    name: str
    status: str
    detail: str


def _python(settings: Settings) -> Row:
    version = platform.python_version()
    ok = version.startswith("3.12.")
    return Row("Python", "ok" if ok else "fail", version if ok else f"{version}, needs 3.12")


def _mujoco(settings: Settings) -> Row:
    import mujoco

    major, minor = (int(part) for part in mujoco.__version__.split(".")[:2])
    ok = (major, minor) >= (4, 1)
    return Row("MuJoCo", "ok" if ok else "fail", mujoco.__version__ if ok else f"{mujoco.__version__}, needs 4.1 or later")


def _robot(settings: Settings) -> Row:
    from qurie.robots import store

    if not store.lock_path(settings).exists():
        return Row("Robot model", "warn", "No robot added yet")
    started = time.perf_counter()
    try:
        robot = store.load(settings)
    except store.StoreError as error:
        return Row("Robot model", "fail", str(error))
    elapsed = (time.perf_counter() - started) * 1000
    return Row("Robot model", "ok", f"{robot.entry.display_name}, loaded in {elapsed:.0f} ms")


def _serial(settings: Settings) -> Row:
    from qurie.arm import ports

    found = ports.find()
    if settings.arm in ("sim", "sim-real"):
        return Row("Arm on USB", "ok", "Using the simulated arm")
    if not found:
        status = "fail" if settings.arm == "real" else "warn"
        return Row("Arm on USB", status, "No arm found on USB")
    return Row("Arm on USB", "ok", ", ".join(found))


def _disk(settings: Settings) -> Row:
    target = settings.home if settings.home.exists() else settings.home.parent
    while not target.exists():
        target = target.parent
    free_gb = shutil.disk_usage(target).free / 1e9
    status = "ok" if free_gb >= 5 else ("warn" if free_gb >= 1 else "fail")
    return Row("Free disk", status, f"{free_gb:.0f} GB free")


def _web(settings: Settings) -> Row:
    built = resources.files("qurie").joinpath("webui", "index.html")
    if built.is_file():
        return Row("Screens", "ok", "Built")
    return Row("Screens", "warn", "Not built, run the web build")


def _agents(settings: Settings) -> Row:
    from qurie.crew import agent

    if settings.agent == "none":
        return Row("Agent CLI", "ok", "Turned off, fixed-form reading only")
    if settings.agent == agent.VERTEX:
        chosen = agent.find(settings.agent)
        return Row("Agent CLI", "ok", f"Uses {chosen.name}, {chosen.path} on Vertex AI")
    found = [name for name in agent.NAMES if shutil.which(name)]
    chosen = agent.find(settings.agent)
    if chosen is None:
        return Row("Agent CLI", "warn", f"{settings.agent} not found on PATH" if settings.agent != "auto" else "None found on PATH")
    others = [name for name in found if name != chosen.name]
    return Row("Agent CLI", "ok", f"Uses {chosen.name}" + (f", also found {', '.join(others)}" if others else ""))


def _chip() -> str:
    if platform.system() == "Darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def _compute(settings: Settings) -> Row:
    cores = os.cpu_count() or 1
    status = "ok" if cores >= 4 else "warn"
    return Row("Compute", status, f"{cores} cores, {_chip()}")


def _modal_signed_in() -> bool:
    from modal.config import config

    return bool(config.get("token_id"))


def _cloud(settings: Settings) -> Row:
    if settings.compute != "gpu":
        return Row("Cloud GPU", "ok", "Not used, learning runs on this Mac. Set QURIE_COMPUTE=gpu to learn on Modal")
    if not _modal_signed_in():
        return Row("Cloud GPU", "fail", "Run modal setup to sign in to your Modal account")
    return Row("Cloud GPU", "ok", "Modal, L40S, billed per second to your Modal account")


def _served_mujoco(settings: Settings) -> Row:
    import mujoco

    major, minor = (int(part) for part in mujoco.__version__.split(".")[:2])
    ok = (major, minor) >= (4, 1)
    return Row("MuJoCo", "ok" if ok else "fail", f"{major}.{minor}, the physics sim" if ok else f"{major}.{minor}, needs 4.1 or later")


def _served_models(settings: Settings) -> Row:
    from qurie.robots import catalog

    return Row("Robot models", "ok", f"{len(catalog.ROBOTS)} robot models")


def _served_reader(settings: Settings) -> Row:
    from qurie.crew import agent

    if settings.agent == "none":
        return Row("Reading", "ok", "Qurie")
    chosen = agent.find(settings.agent)
    if chosen is None:
        return Row("Reading", "warn", "No agent found")
    return Row("Reading", "ok", agent.title(chosen))


def _served_arm(settings: Settings) -> Row:
    return Row("Arm on USB", "off", "Needs Qurie on your computer")


CHECKS: list[tuple[str, Callable[[Settings], Row]]] = [
    ("Python", _python),
    ("MuJoCo", _mujoco),
    ("Robot model", _robot),
    ("Arm on USB", _serial),
    ("Free disk", _disk),
    ("Screens", _web),
    ("Agent CLI", _agents),
    ("Compute", _compute),
    ("Cloud GPU", _cloud),
]

SERVED: list[tuple[str, Callable[[Settings], Row]]] = [
    ("MuJoCo", _served_mujoco),
    ("Robot models", _served_models),
    ("Reading", _served_reader),
    ("Arm on USB", _served_arm),
]


def _each(settings: Settings, checks: list[tuple[str, Callable[[Settings], Row]]], say_why: bool) -> list[Row]:
    rows = []
    for name, check in checks:
        try:
            rows.append(check(settings))
        except Exception as error:
            rows.append(Row(name, "fail", f"{type(error).__name__}: {error}" if say_why else "Could not check"))
    return rows


def run(settings: Settings) -> list[Row]:
    return _each(settings, CHECKS, say_why=True)


def served(settings: Settings) -> list[Row]:
    return _each(settings, SERVED, say_why=False)
