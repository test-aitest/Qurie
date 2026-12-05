import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from qurie.arm import body, home, lerobot_calibration, preflight, quirks
from qurie.arm.calibration import Calibration
from qurie.arm.families import FEETECH_STS, FamilyProfile
from qurie.arm.guard import Stopped
from qurie.arm.home_pose import go_to_pose, path_to, plan_to
from qurie.arm.limits import SoftLimits, joint_specs
from qurie.arm.pose_check import check_pose
from qurie.arm.probe import probe
from qurie.heat.plan import Carrying
from qurie.robots import catalog, identify

CATALOG = "catalog"
OK, RUN, ASK, FAIL, STOPPED = "ok", "run", "ask", "fail", "stopped"
TRUSTED = ("ok", "registers")
SHOW_TURN_RAD = float(np.radians(20.0))
STILL_S = 1.0


@dataclass
class Line:
    key: str
    state: str
    text: str


@dataclass(frozen=True)
class Ask:
    joint: str
    index: int
    question: str
    start: tuple[float, ...]
    turned: tuple[float, ...]


def words(name: str) -> str:
    return name.replace("_", " ")


def _listed(names: Sequence[str]) -> str:
    spoken = [words(name) for name in names]
    return spoken[0] if len(spoken) == 1 else ", ".join(spoken[:-1]) + " and " + spoken[-1]


def calibration_from_record(record: Path, names: Sequence[str], current: Calibration, profile: FamilyProfile = FEETECH_STS) -> Calibration:
    rows = (body.section(record, "orientation") or {}).get("joints", {})
    zero, sign = list(current.zero_ticks), list(current.sign)
    for index, name in enumerate(names):
        row = rows.get(name)
        if row is None or row.get("status") not in TRUSTED:
            continue
        sign[index] = int(row["sign"])
        zero[index] = profile.center_tick - sign[index] * float(row["offset"]) / profile.rad_per_tick
    return Calibration(zero_ticks=tuple(float(z) for z in zero), sign=tuple(int(s) for s in sign))


def convention_rows(convention: catalog.Convention, specs, registers, profile: FamilyProfile = FEETECH_STS) -> dict[str, dict]:
    rows = {}
    for index, spec in enumerate(specs):
        sign = int(convention.signs[index])
        low, high = registers[index]
        unset = profile.unset(low, high)
        zero = profile.center_tick if unset else profile.middle(low, high) - sign * spec.middle / profile.rad_per_tick
        rows[spec.name] = {
            "sign": sign,
            "offset": round(sign * (profile.center_tick - zero) * profile.rad_per_tick, 6),
            "status": "ok",
            "reference": "convention",
            "sign_from": "convention",
            "evidence": [f"{convention.says[0].upper()}{convention.says[1:]}, so the {'registered middle is the model middle' if not unset else 'middle tick is the model zero'}"],
        }
    return rows


@dataclass
class Setup:
    arm: object
    model: mujoco.MjModel
    record: Path
    calibration_path: Path | None = None
    port: str | None = None
    on_change: Callable[[], None] = lambda: None
    profile: FamilyProfile = FEETECH_STS
    lines: list[Line] = field(default_factory=list)
    found: identify.Identification | None = None
    entry: catalog.RobotEntry | None = None
    covered: tuple[str, ...] = ()
    asks: list[Ask] = field(default_factory=list)
    moving: bool = False
    suspects: tuple[str, ...] = ()
    carry: Carrying | None = None
    stop_at_c: float = math.inf
    torque_loss_per_c: float = 0.0

    @property
    def names(self) -> list[str]:
        if self.entry is not None and self.entry.joints:
            return list(self.entry.joints)
        return [self.model.joint(int(self.model.actuator_trnid[a][0])).name for a in range(self.model.nu)]

    @property
    def specs(self):
        return joint_specs(self.model, self.names)

    @property
    def robot_profile(self) -> quirks.Profile | None:
        return quirks.load_profile(quirks.profile_file(self.entry.profile)) if self.entry is not None and self.entry.profile else None

    @property
    def timing(self) -> quirks.Timing:
        return quirks.timing(self.record, self.robot_profile)

    def limits(self) -> SoftLimits:
        return SoftLimits.from_body(self.record, self.specs, self.arm.read_ranges(), self.arm.calibration, self.profile)

    def say(self, key: str, state: str, text: str) -> None:
        line = next((line for line in self.lines if line.key == key), None)
        if line is None:
            self.lines.append(Line(key, state, text))
        else:
            line.state, line.text = state, text
        self.on_change()

    def view(self) -> dict:
        found = self.found
        return {
            "robot": None
            if found is None
            else {
                "status": found.status,
                "id": found.robot,
                "confidence": found.confidence,
                "description": found.description,
                "candidates": [{"robot": c.robot, "name": c.name, "score": c.score, "why": c.why} for c in found.candidates],
            },
            "lines": [asdict(line) for line in self.lines],
            "ask": asdict(self.asks[0]) | {"words": words(self.asks[0].joint)} if self.asks else None,
            "moving": self.moving,
        }

    def identify(self) -> identify.Identification:
        self.found = identify.identify(identify.scan(self.arm.bus, self.profile))
        self.entry = catalog.find(self.found.robot) if self.found.robot else None
        if self.found.status == "match":
            self.say("identify", OK, self.found.description)
        else:
            self.say("identify", ASK, f"{self.found.description}. Pick the robot to go on")
        return self.found

    def choose(self, entry: catalog.RobotEntry) -> None:
        self.entry = entry
        self.say("identify", OK, f"Using the {entry.display_name}")

    def fresh(self) -> None:
        self.lines = []
        self.asks = []
        if self.found is not None and self.found.status == "match":
            self.say("identify", OK, self.found.description)
        elif self.entry is not None:
            self.say("identify", OK, f"Using the {self.entry.display_name}")

    def after_stop(self) -> None:
        self.lines = [line for line in self.lines if line.state not in (ASK, FAIL, RUN)]
        self.asks = []
        self.on_change()

    def look(self, wait: Callable[[float], None] = time.sleep) -> preflight.Result:
        specs = self.specs
        registers = [tuple(r) for r in self.arm.read_ranges()]
        motors = self.arm.scan()
        lerobot_type = self.entry.signature.lerobot_type if self.entry is not None and self.entry.signature else ""
        imported = lerobot_calibration.import_into(self.record, lerobot_type, specs, self.arm.ids, motors, registers, self.profile, self.port)
        rows = (body.section(self.record, "orientation") or {}).get("joints", {})
        convention = self.entry.convention if self.entry is not None else None
        left = [spec for spec in specs if spec.name not in imported.covered and spec.name not in rows]
        if convention is not None and left:
            made = convention_rows(convention, specs, registers, self.profile)
            body.write_joints(self.record, "orientation", {spec.name: made[spec.name] for spec in left}, CATALOG, self.port)
            if not body.section(self.record, "fingerprint"):
                body.write(self.record, "fingerprint", body.fingerprint(self.profile.bus, motors, list(registers), tuple(self.arm.ids)), CATALOG, self.port)
            head = imported.line if imported.covered else f"No LeRobot calibration for {lerobot_type or 'this robot'}"
            self.say("lerobot", OK, f"{head}. Using the usual directions for {len(left)} joint{'s' if len(left) > 1 else ''}, because {convention.says}. A small nudge will check them")
        else:
            self.say("lerobot", OK, imported.line)
        rows = (body.section(self.record, "orientation") or {}).get("joints", {})
        self.covered = tuple(spec.name for spec in specs if spec.name in rows)
        if imported.covered and (self.calibration_path is None or not self.calibration_path.exists()):
            self.arm.calibration = calibration_from_record(self.record, self.names, self.arm.calibration, self.profile)
        if not body.section(self.record, "rest") and home.at_rest(self.arm, self.arm.read_radians(), wait):
            body.write(self.record, "rest", {"names": self.names, "ticks": [round(float(t), 1) for t in self.arm.read_ticks()]}, "connect", self.port)
        resting = bool(body.section(self.record, "rest")) and not any(self.arm.read_torque())
        report = check_pose(self.arm, self.model, self.limits(), self.record, self.profile, at_rest=resting, timing=self.timing)
        self.suspects = tuple(j.joint for j in report.joints if j.state == "suspect")
        self.say("look", OK if not self.suspects else ASK, report.line())
        return report.result

    def needs_motion(self) -> bool:
        return bool(self.suspects) or len(self.covered) < len(self.names) or "lag_s" not in self.timing.measured

    def move(self, arm, wait: Callable[[float], None], clock: Callable[[], float] | None = None, start: str = "start") -> str:
        self.moving = True
        try:
            return self._move(arm, wait, clock, start)
        except Stopped:
            self.say("stopped", STOPPED, "Stopped by you. The arm is held where it is")
            return STOPPED
        finally:
            self.moving = False
            self.on_change()

    def _move(self, arm, wait: Callable[[float], None], clock: Callable[[], float] | None, start: str) -> str:
        names = self.names
        saved = home.rest_pose(self.record, self.arm.calibration)
        rest_ticks = self.arm.calibration.to_ticks(np.asarray(arm.read_radians() if saved is None else saved, float))
        todo = [name for name in names if name not in self.covered or name in self.suspects]
        if todo:
            self.say("probe", RUN, f"Finding the limits of the {_listed(todo)} · {len(todo)} of {len(names)} joints")
            probed = self._probe(arm, todo, wait)
            if probed != OK:
                return self._back(arm, rest_ticks, wait, probed)
        arm.hold_pose(arm.read_radians())
        wait(3 * self.timing.lag_s)
        self.say("pose", RUN, "Nudging each joint 2° to check its direction, its pull against gravity and how fast it answers")
        report = check_pose(arm, self.model, self.limits(), self.record, self.profile, holding=True, may_move=True, wait=wait, timing=self.timing, clock=clock, carry=self.carry)
        wrong = [j.joint for j in report.joints if j.state == "suspect"]
        if wrong:
            self.say("pose", RUN, f"{report.line()}")
            probed = self._probe(arm, wrong, wait)
            if probed != OK:
                return self._back(arm, rest_ticks, wait, probed)
        motion = next(check for check in report.result.checks if check.name == "small_motion")
        self.say("pose", OK, motion.reason)
        self.arm.calibration = calibration_from_record(self.record, names, self.arm.calibration, self.profile)
        rest = self.arm.calibration.to_radians(rest_ticks)
        target = self.entry.pose(start) if self.entry is not None else None
        poses = {"rest": tuple(float(v) for v in rest)} | ({start: target} if target is not None else {})
        if target is not None:
            refused = self._overloads(arm, start, poses)
            if refused:
                self.say("start", FAIL, refused)
                return self._back(arm, rest_ticks, wait, FAIL)
            moving = int(np.sum(np.abs(np.asarray(target) - rest) > np.radians(2.0)))
            self.say("start", RUN, f"Moving the arm to its {start} pose · {moving} of {len(names)} joints")
            arrival = go_to_pose(arm, start, self.model, self.limits(), self.profile, poses=poses, wait=wait, timing=self.timing, record=self.record, carry=self.carry)
            if not arrival.reached:
                self.say("start", FAIL, arrival.reason)
                return self._back(arm, rest_ticks, wait, FAIL)
            self.say("start", OK, f"Reached the {start} pose within {arrival.off_deg:.1f}° on every joint")
        return self._back(arm, rest_ticks, wait, OK)

    def _overloads(self, arm, start: str, poses: dict) -> str:
        limits = self.limits()
        here = np.asarray(arm.read_radians(), float)
        planned = plan_to(here, start, self.model, limits, poses, carry=self.carry)
        if planned.goal is None:
            return ""
        step = limits.max_speed * self.timing.lag_s / 2.0
        path = [here, *path_to(here, planned, step)]
        held = self.carry.load_kg if self.carry is not None else 0.0
        facts = preflight.Facts(self.arm, stop_at_c=self.stop_at_c, path=path, path_s=step / limits.max_speed, held_kg=held, torque_loss_per_c=self.torque_loss_per_c)
        found = preflight.run(facts, (preflight.RUN,), (preflight.OVERLOAD,)).checks[0]
        return "" if found.passed else found.reason

    def _back(self, arm, rest_ticks: np.ndarray, wait: Callable[[float], None], state: str) -> str:
        self.say("record", RUN, "Taking the arm back to where it rests")
        rest = self.arm.calibration.to_radians(rest_ticks)
        arrival = go_to_pose(
            arm, "rest", self.model, self.limits(), self.profile, poses={"rest": tuple(float(v) for v in rest)}, release=True, record=self.record, wait=wait, timing=self.timing, carry=self.carry
        )
        if not arrival.reached:
            self.say("record", FAIL, arrival.reason)
            return FAIL
        if self.calibration_path is not None:
            self.arm.calibration.save(self.calibration_path)
        self.say("record", OK, "Back at rest with the motors off. Saved the rest pose and the calibration for this arm")
        return state

    def _probe(self, arm, todo: list[str], wait: Callable[[float], None]) -> str:
        convention = self.entry.convention.signs if self.entry is not None and self.entry.convention else None
        found = probe(arm, self.model, self.names, self.profile, source="probe", port=self.port, only=todo, wait=wait, timing=self.timing, convention=convention, carry=self.carry)
        if found.halted:
            self.say("probe", FAIL, found.line())
            return FAIL
        found.save(self.record)
        self.arm.calibration = calibration_from_record(self.record, self.names, self.arm.calibration, self.profile)
        self.covered = tuple(name for name in self.names if name in (body.section(self.record, "orientation") or {}).get("joints", {}))
        self.suspects = tuple(name for name in self.suspects if name not in todo)
        self.asks = [self._ask(name) for name in found.asks]
        self.say("probe", ASK if self.asks else OK, found.line())
        return ASK if self.asks else OK

    def _ask(self, joint: str) -> Ask:
        index = self.names.index(joint)
        here = np.asarray(self.arm.read_radians(), float)
        turned = here.copy()
        turned[index] += SHOW_TURN_RAD
        return Ask(joint, index, f"Does the {words(joint)} turn like this picture when it moves to a larger reading?", tuple(map(float, here)), tuple(map(float, turned)))

    def answer(self, joint: str, same: bool) -> None:
        ask = next((ask for ask in self.asks if ask.joint == joint), None)
        if ask is None:
            raise ValueError(f"There is no question about the {words(joint)}")
        row = (body.section(self.record, "orientation") or {}).get("joints", {}).get(joint, {})
        sign = int(row.get("sign", self.arm.calibration.sign[ask.index])) * (1 if same else -1)
        offset = float(row.get("offset", 0.0)) * (1 if same else -1)
        body.write_joints(self.record, "orientation", {joint: {**row, "sign": sign, "offset": offset, "status": "ok", "sign_from": "you"}}, "you", self.port)
        self.asks = [a for a in self.asks if a.joint != joint]
        self.arm.calibration = calibration_from_record(self.record, self.names, self.arm.calibration, self.profile)
        self.say("probe", ASK if self.asks else OK, f"Thanks. The {words(joint)} turns {'the way the picture shows' if same else 'the other way'}")
