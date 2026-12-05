import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco_menagerie

from qurie.robots import catalog
from qurie.settings import Settings

SETUP_FILE = "setup.json"
CALIBRATION_FILE = "calibration.json"


class StoreError(Exception):
    pass


class ModelMismatch(StoreError):
    pass


@dataclass
class Robot:
    entry: catalog.RobotEntry
    lock: dict
    model: mujoco.MjModel
    xml: Path

    @property
    def joints(self) -> list[str]:
        return [self.model.joint(i).name for i in range(self.model.njnt)]


def lock_path(settings: Settings) -> Path:
    return settings.path("robot", "source.lock")


def check_joints(joints: list[str], entry: catalog.RobotEntry) -> None:
    if tuple(joints) != entry.joints:
        raise ModelMismatch(f"{entry.display_name} needs joints {', '.join(entry.joints)}, the model has {', '.join(joints) or 'none'}")


def _compile(xml: Path, entry: catalog.RobotEntry) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(xml))
    check_joints([model.joint(i).name for i in range(model.njnt)], entry)
    if model.nu != len(entry.joints):
        raise ModelMismatch(f"{entry.display_name} has {len(entry.joints)} motors, the model drives {model.nu}")
    return model


def pinned(name: str) -> Robot:
    entry = catalog.find(name)
    if entry is None:
        raise StoreError(f"Unknown robot: {name}")
    if not entry.connects:
        raise StoreError(f"{entry.display_name} runs in the sim only for now")
    meta = mujoco_menagerie.get(entry.menagerie)
    cache = mujoco_menagerie.Cache()
    cache.resolve(meta, progress=None)
    changed = cache.verify(meta)
    if changed:
        raise StoreError(f"Model files changed on disk: {', '.join(changed[:3])}")
    xml = meta.xml(meta.default_model, cache=cache)
    model = _compile(xml, entry)
    lock = {
        "robot": entry.id,
        "menagerie": entry.menagerie,
        "entry": meta.default_model,
        "commit": mujoco_menagerie.commit(),
        "oid": meta.oid,
        "sha256": meta.sha256,
        "license": meta.license,
        "xml": str(xml),
    }
    return Robot(entry=entry, lock=lock, model=model, xml=xml)


def keep(settings: Settings, robot: Robot) -> None:
    path = lock_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(robot.lock, indent=2) + "\n")


def add(settings: Settings, name: str) -> Robot:
    robot = pinned(name)
    keep(settings, robot)
    return robot


def setup_path(settings: Settings) -> Path:
    return settings.path("robot", SETUP_FILE)


def save_setup(settings: Settings, brought_in: bool, pose_deg: float | None) -> None:
    path = setup_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"brought_in": brought_in, "pose_deg": pose_deg}, indent=2) + "\n")


def load(settings: Settings) -> Robot:
    path = lock_path(settings)
    if not path.exists():
        raise StoreError("No robot added yet")
    lock = json.loads(path.read_text())
    entry = catalog.find(lock["robot"])
    if entry is None:
        raise StoreError(f"Unknown robot in lock: {lock['robot']}")
    meta = mujoco_menagerie.get(entry.menagerie)
    if meta.sha256 != lock["sha256"]:
        raise StoreError("The installed model package is a different version than the lock")
    cache = mujoco_menagerie.Cache()
    if not cache.is_cached(meta):
        raise StoreError("The pinned model is not on this computer, add the robot again")
    changed = cache.verify(meta)
    if changed:
        raise StoreError(f"Model files changed on disk: {', '.join(changed[:3])}")
    xml = Path(lock["xml"])
    if not xml.is_file():
        xml = meta.xml(lock.get("entry") or meta.default_model, cache=cache)
    return Robot(entry=entry, lock=lock, model=_compile(xml, entry), xml=xml)
