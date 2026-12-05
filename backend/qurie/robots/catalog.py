import re
from dataclasses import dataclass

from qurie.arm.families import FEETECH_STS
from qurie.arm.types import STS3215_MODEL


@dataclass(frozen=True)
class Signature:
    bus: str
    ids: tuple[int, ...]
    models: tuple[int, ...]
    phrase: str
    lerobot_type: str = ""


@dataclass(frozen=True)
class Convention:
    signs: tuple[int, ...]
    zero: str
    says: str


@dataclass(frozen=True)
class RobotEntry:
    id: str
    menagerie: str
    display_name: str
    joints: tuple[str, ...]
    motor: str
    aliases: tuple[str, ...]
    connects: bool
    signature: Signature | None = None
    docs: tuple[str, ...] = ()
    convention: Convention | None = None
    profile: str = ""
    poses: tuple[tuple[str, tuple[float, ...]], ...] = ()

    def pose(self, name: str) -> tuple[float, ...] | None:
        return dict(self.poses).get(name)


ROBOTS: tuple[RobotEntry, ...] = (
    RobotEntry(
        id="so101",
        menagerie="robotstudio_so101",
        display_name="SO-101 follower",
        joints=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
        motor="STS3215",
        aliases=("so-101", "so101", "so-arm101", "so_arm101", "so101_follower", "robotstudio_so101", "so101 follower"),
        connects=True,
        signature=Signature(bus=FEETECH_STS.bus, ids=(1, 2, 3, 4, 5, 6), models=(STS3215_MODEL,) * 6, phrase="an SO-101 arm", lerobot_type="so101_follower"),
        convention=Convention(signs=(1,) * 6, zero="middle", says="the SO-101 follower is assembled the LeRobot way"),
        profile="so101",
        poses=(("start", (0.0, -0.243787, 0.282315, -0.038528, 0.0, 0.35)), ("upright", (0.0, -0.25, -1.21, 0.0, 0.0, 0.286))),
    ),
    RobotEntry(
        id="go2",
        menagerie="unitree_go2",
        display_name="Unitree Go2",
        joints=(),
        motor="",
        aliases=("go2", "unitree go2", "unitree_go2"),
        connects=False,
    ),
    RobotEntry(
        id="g1",
        menagerie="unitree_g1",
        display_name="Unitree G1",
        joints=(),
        motor="",
        aliases=("g1", "unitree g1", "unitree_g1"),
        connects=False,
    ),
    RobotEntry(
        id="aloha",
        menagerie="aloha",
        display_name="ALOHA",
        joints=(),
        motor="",
        aliases=("aloha",),
        connects=False,
    ),
)


def find(name: str) -> RobotEntry | None:
    key = name.strip().lower().replace(" ", "")
    for robot in ROBOTS:
        if key == robot.id or key in {alias.replace(" ", "") for alias in robot.aliases}:
            return robot
    return None


def _plain(text: str) -> str:
    return " ".join(text.lower().replace("-", " ").replace("_", " ").split())


def elsewhere(text: str) -> RobotEntry | None:
    plain = _plain(text)
    for entry in ROBOTS:
        if entry.connects:
            continue
        if any(re.search(rf"\b{re.escape(_plain(alias))}\b", plain) for alias in entry.aliases):
            return entry
    return None
