import json
import sys
import threading
import time
import types
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from test_p17_brain import cert
from test_p19_tune import DAY, MEASURED, SPEC, Fakes

from qurie import limits
from qurie.arm import body
from qurie.brain import memory, pages
from qurie.heat import fit
from qurie.learn import box, cloud, realistic, tune
from qurie.learn.coach import LearnPlan, LearnState
from qurie.learn.gate import GateResult
from qurie.learn.ppo import Policy, PPOConfig
from qurie.limits import Limits, Quota, Usage
from qurie.robots import store
from qurie.server import session as module
from qurie.server.hub import Hub
from qurie.server.session import STOPPED_BY_YOU, Session
from qurie.settings import Settings
from qurie.sim import task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE, Ranges

TINY = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=1.0, stop_at_c=60.0)
PASSED = GateResult(held=1000, of=1000, stopped=0, missed=0, peak_c=50.0, hottest_room_c=30.0, hottest_peak_c=50.0, passed=True, seconds=1.0)
IDS = (1, 2, 3, 4, 5, 6)
LOAD = "Picking up from your last project on this arm: "


class TinyCoach:
    made: ClassVar[list] = []
    hold: ClassVar[threading.Event | None] = None
    where = "mac"

    def __init__(self, spec, home, plan, servos, config, on_event, should_stop, ranges, box_tests=False):
        self.spec, self.home, self.plan, self.config, self.ranges, self.box_tests = spec, home, plan, config, ranges, box_tests
        self.on_event = on_event
        self.should_stop = should_stop
        self.trainer = SimpleNamespace(policy=Policy(OBS_SIZE, ACTION_SIZE, config))
        self.runs: list[bool] = []
        self.started: dict = {}
        self.closed = False
        TinyCoach.made.append(self)

    def run(self, resume: bool = False) -> LearnState:
        self.runs.append(resume)
        self.started = {key: value.clone() for key, value in self.trainer.policy.weights().items()}
        if not resume:
            self.on_event("learn.start", {"plan": asdict(self.plan), "spec": asdict(self.spec), "where": self.where})
        for step in (1, 2):
            while TinyCoach.hold is not None and not TinyCoach.hold.is_set() and not self.should_stop():
                time.sleep(0.01)
            if self.should_stop():
                self.on_event("learn.paused", {"reason": STOPPED_BY_YOU})
                return LearnState(progress=step / 2, paused=STOPPED_BY_YOU)
            self.on_event("learn.progress", {"progress": step / 2, "iteration": step, "of": 2, "elapsed_s": 1.0, "seconds": 0.5, "round_sim_s": 10.0, "lift_rate": 0.5})
        path = self.save()[0]
        self.on_event("learn.done", {"policy": path, "sha256": "x", "elapsed_s": 1.0})
        return LearnState(progress=1.0, iteration=2, finished=True, policy_path=path)

    def save(self) -> tuple[str, str]:
        folder = self.home / "policies"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"policy-{len(TinyCoach.made):03d}-{len(self.runs)}.pt"
        torch.save({"state_dict": self.trainer.policy.weights()}, path)
        return str(path), "x"

    def close(self) -> None:
        self.closed = True


class TinyBox(TinyCoach):
    where = "gpu"
    usd: ClassVar[float] = 0.0
    clock: ClassVar[list[float] | None] = None

    def run(self, resume: bool = False) -> LearnState:
        if TinyBox.clock is not None:
            self.on_event("learn.box", {"running": True})
            TinyBox.clock[0] += TinyBox.usd * 3600.0 / cloud.RATES.learn_usd_hour
            self.on_event("learn.box", {"running": False})
        return super().run(resume)


class Recorder(Hub):
    def __init__(self):
        super().__init__()
        self.states: list[dict] = []

    def publish(self, message: dict) -> None:
        self.states.append(message["state"])


@pytest.fixture
def tiny(monkeypatch):
    TinyCoach.made = []
    TinyCoach.hold = None
    TinyBox.usd = 0.0
    TinyBox.clock = None
    monkeypatch.setattr(module, "Coach", TinyCoach)
    monkeypatch.setattr(module, "CloudCoach", TinyBox)
    monkeypatch.setattr(module, "CHECK", realistic.RealCheck(worlds=2, batch=2, threads=1))
    monkeypatch.setattr(module, "ROUNDS", 3)
    monkeypatch.setattr(module.gate, "run", lambda *args, **kwargs: PASSED)
    monkeypatch.setattr(module.cloud, "run_gate", lambda *args, **kwargs: PASSED)
    monkeypatch.setattr(module.gate, "predict", lambda *args: SimpleNamespace(times_s=[0.0], shoulder_c=[30.0], peak_c=50.0, band_c=2.0, room_c=25.0))
    monkeypatch.setattr(module.gate, "seal", lambda path, prediction: "sha")
    monkeypatch.setattr(module.ledger, "commit", lambda *args: "")
    monkeypatch.setattr(Session, "_cert_view", lambda self: None)


@pytest.fixture
def box_clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(limits.time, "monotonic", lambda: now[0])
    TinyBox.clock = now
    return now


def ready(settings, quota: Quota | None = None) -> Session:
    store.add(settings, "so101")
    made = Session(settings, Recorder(), quota=quota)
    made.spec = TINY
    made.cert = SimpleNamespace(passed=True, room_c=25.0)
    made.stage = "cert"
    made.settings.path("jobs", made.job).mkdir(parents=True)
    return made


def learn(made: Session, action: str = "learn") -> dict:
    made.act(action, {})
    made.worker.join(timeout=60)
    return made.snapshot()


def wait_for(check, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("It did not happen in time")


def test_learning_runs_in_rounds_on_this_mac_and_tells_each_round_in_one_line(settings, tiny):
    made = ready(replace(settings, agent="none"))
    try:
        state = learn(made)
        view = state["rounds"]
        assert state["error"] == "" and state["stage"] == "ready"
        assert view["done"] and view["progress"] == 1.0
        assert [row["round"] for row in view["history"]] == [1, 2, 3]
        assert view["stopped"] == "the budget of 3 rounds is used up"
        assert view["status"].startswith("Done after 3 rounds · best ") and view["status"].endswith(" cycles an hour")
        assert view["history"][0]["change"] == "first round" and view["history"][1]["change"] == "learning rate 0.001 → 0.002"
        assert all(row["where"] == "mac" for row in view["history"]) and view["where"] == "mac"
        assert view["best"]["round"] in (1, 2, 3) and set(view["best"]) == {"round", "cycles_per_hour", "peak_c", "passed"}
        seen = [shown["rounds"] for shown in made.hub.states if shown["stage"] == "learn"]
        bars = [shown["progress"] for shown in seen]
        assert bars == sorted(bars) and 0.0 < bars[-1] <= 1.0
        assert any(shown["status"].startswith("Round 2 · best so far ") for shown in seen)
        assert any(shown["change"] == "learning rate 0.001 → 0.002, next in the search order" for shown in seen)
        assert all("\n" not in shown["status"] + shown["change"] and "jobs/" not in shown["change"] for shown in seen)
        assert state["learn"]["finished"] and state["learn"]["policy"] == made.tuner.search.best.policy_path
        assert [type(coach) for coach in TinyCoach.made] == [TinyCoach] * 3
        assert all(coach.ranges.delay_s == made.tuner.heat.delay_s and coach.closed for coach in TinyCoach.made)
        brain = pages.Brain(made.settings.path("brain"))
        rounds = [page for page in brain.each("job") if "tune" in page.meta]
        assert len(rounds) == 3 and {page.meta["tune"]["run"] for page in rounds} == {made.job}
    finally:
        made.close()


def test_stop_inside_a_round_holds_it_and_resume_finishes_the_same_learning(settings, tiny):
    TinyCoach.hold = threading.Event()
    made = ready(replace(settings, agent="none"))
    try:
        made.act("learn", {})
        wait_for(lambda: TinyCoach.made and TinyCoach.made[0].runs == [False])
        made.act("stop", {})
        made.worker.join(timeout=30)
        state = made.snapshot()
        first = TinyCoach.made[0]
        assert state["stage"] == "learn" and state["learn"]["paused"] == STOPPED_BY_YOU
        assert made.coach is first and not first.closed and state["rounds"]["history"] == []
        TinyCoach.hold.set()
        state = learn(made, "resume")
        assert first.runs == [False, True]
        assert state["stage"] == "ready" and len(state["rounds"]["history"]) == 3
    finally:
        made.close()


def test_stop_during_the_check_keeps_what_was_learned_and_resume_checks_it_again(settings, tiny, monkeypatch):
    made = ready(replace(settings, agent="none"))
    judged = []
    original = realistic.evaluate

    def evaluate(policy, spec, arm, check, should_stop):
        judged.append(1)
        if len(judged) == 1:
            made.act("stop", {})
        return original(policy, spec, arm, check, should_stop)

    monkeypatch.setattr(realistic, "evaluate", evaluate)
    try:
        state = learn(made)
        first = TinyCoach.made[0]
        assert state["stage"] == "learn" and state["learn"]["paused"] == STOPPED_BY_YOU
        assert made.unchecked is not None and state["rounds"]["history"] == []
        state = learn(made, "resume")
        assert first.runs == [False]
        assert len(judged) == 4 and state["stage"] == "ready"
    finally:
        made.close()


def test_stop_between_rounds_starts_the_next_round_on_resume(settings, tiny, monkeypatch):
    made = ready(replace(settings, agent="none"))
    original = tune.Tuner.learned

    def learned(self, plan, policy, path, info):
        found = original(self, plan, policy, path, info)
        if len(self.search.rounds) == 1:
            made.act("stop", {})
        return found

    monkeypatch.setattr(tune.Tuner, "learned", learned)
    try:
        state = learn(made)
        assert state["stage"] == "learn" and len(state["rounds"]["history"]) == 1 and made.coach is None
        state = learn(made, "resume")
        assert [coach.runs for coach in TinyCoach.made] == [[False]] * 3
        assert state["stage"] == "ready"
    finally:
        made.close()


def test_local_gpu_rounds_run_on_the_box_and_end_with_a_gpu_final(settings, tiny):
    made = ready(replace(settings, agent="none", compute="gpu"))
    try:
        state = learn(made)
        view = state["rounds"]
        assert state["host"] == "mac" and state["stage"] == "ready" and view["done"]
        assert [row["where"] for row in view["history"]] == ["gpu"] * 4
        assert view["final"] and view["status"].startswith("Done after 4 rounds")
        assert all(type(coach) is TinyBox and coach.box_tests is False for coach in TinyCoach.made)
        assert [coach.plan.worlds for coach in TinyCoach.made] == [tune.Settings().plan.worlds] * 3 + [cloud.GPU_PLAN.worlds]
    finally:
        made.close()


def test_the_task_cap_stops_the_next_round_and_says_so_in_one_line(settings, tiny, box_clock):
    TinyBox.usd = 1.0
    made = ready(replace(settings, agent="none", compute="gpu", task_budget_usd=3.0))
    try:
        state = learn(made)
        view = state["rounds"]
        assert state["stage"] == "ready" and view["stopped"] == tune.MONEY
        assert view["note"] == "Stopped before round 2: another round would go past this task's cloud budget, $1.00 of $3.00 spent."
        assert [row["where"] for row in view["history"]] == ["gpu", "gpu"] and view["final"]
        assert made._task_spent() == pytest.approx(2.0) and made._task_spent() <= 3.0
    finally:
        made.close()


def test_the_final_round_is_skipped_when_it_would_pass_the_task_cap(settings, tiny, box_clock):
    TinyBox.usd = 1.5
    made = ready(replace(settings, agent="none", compute="gpu", task_budget_usd=3.0))
    try:
        state = learn(made)
        view = state["rounds"]
        assert state["stage"] == "ready" and view["done"] and view["progress"] == 1.0
        assert [row["where"] for row in view["history"]] == ["gpu"] and not view["final"]
        assert view["note"].endswith("The cloud round would cost about $1.62, more than the $1.50 left.")
        assert [coach.plan.worlds for coach in TinyCoach.made] == [tune.Settings().plan.worlds]
    finally:
        made.close()


def test_a_task_cap_below_one_task_keeps_learning_from_starting(settings, tiny):
    made = ready(replace(settings, agent="none", compute="gpu", task_budget_usd=1.0))
    try:
        made.act("learn", {})
        made.worker.join(timeout=10)
        state = made.snapshot()
        assert state["stage"] == "cert" and TinyCoach.made == []
        assert state["limit"] == {"kind": "task", "text": "This task needs about $1.62 of cloud time and $1.00 of its $1.00 is left."}
    finally:
        made.close()


def test_without_a_task_cap_learning_on_this_mac_spends_nothing(settings, tiny):
    made = ready(replace(settings, agent="none"))
    try:
        assert made._money_left() == float("inf") and made._rounds_usd(made._where()) is None
        assert made._may_learn(0.0) and made.limit is None
    finally:
        made.close()


def test_the_task_cap_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("QURIE_TASK_BUDGET_USD", raising=False)
    assert Settings.from_env(tmp_path).task_budget_usd is None
    monkeypatch.setenv("QURIE_TASK_BUDGET_USD", "20")
    assert Settings.from_env(tmp_path).task_budget_usd == 20.0
    monkeypatch.setenv("QURIE_TASK_BUDGET_USD", "-1")
    with pytest.raises(ValueError, match="QURIE_TASK_BUDGET_USD"):
        Settings.from_env(tmp_path)


def test_a_visitor_budget_too_small_for_the_final_skips_it(settings, tiny, box_clock):
    TinyBox.usd = 0.5
    made = ready(replace(settings, agent="none", compute="gpu"), Quota("a", Limits(budget_usd=2.0), Usage(None), cloud.RATES))
    try:
        state = learn(made)
        view = state["rounds"]
        assert state["stage"] == "ready" and view["done"] and view["progress"] == 1.0
        assert view["stopped"] == tune.MONEY and [row["where"] for row in view["history"]] == ["gpu"]
        assert view["note"].endswith("The cloud round would cost about $1.62, more than the $1.50 left.")
    finally:
        made.close()


def test_cloud_rounds_run_on_the_box_and_stop_when_the_task_budget_is_spent(settings, tiny, box_clock):
    TinyBox.usd = 1.5
    made = ready(replace(settings, agent="none", compute="gpu", login="open"), Quota("a", Limits(budget_usd=5.0), Usage(None), cloud.RATES))
    try:
        state = learn(made)
        view = state["rounds"]
        assert state["host"] == "cloud" and state["stage"] == "ready"
        assert view["stopped"] == tune.MONEY
        assert [row["where"] for row in view["history"]] == ["gpu"] * 3 and view["final"]
        assert all(type(coach) is TinyBox and coach.box_tests for coach in TinyCoach.made)
        assert TinyCoach.made[0].plan.worlds == tune.Settings().plan.worlds and TinyCoach.made[-1].plan.worlds == cloud.GPU_PLAN.worlds
    finally:
        made.close()


def test_a_new_task_on_the_same_arm_starts_from_the_best_settings_and_policy(settings, tiny):
    chosen = replace(settings, agent="none")
    first = ready(chosen)
    try:
        learn(first)
        best = first.tuner.search.best
    finally:
        first.close()
    TinyCoach.made = []
    again = ready(chosen)
    again.spec = replace(TINY, cube_kg=0.22)
    try:
        state = learn(again)
        assert state["memory"]["prior"]["round"] == best.number
        assert state["memory"]["line"] == f"{LOAD}best settings from round {best.number}."
        assert state["rounds"]["history"][0]["change"] == "first round"
        saved = torch.load(best.policy_path, map_location="cpu", weights_only=False)["state_dict"]
        assert all(torch.equal(saved[key], TinyCoach.made[0].started[key]) for key in saved)
        assert TinyCoach.made[0].config == best.settings.ppo
    finally:
        again.close()


def fingerprint(record, registers=((0, 4095),) * 6) -> None:
    body.write(record, "fingerprint", body.fingerprint("feetech_sts", {m: 777 for m in IDS}, [list(r) for r in registers], IDS), "real", "/dev/fake")


def measured(thermal, at: datetime, source: str = "real") -> None:
    thermal.parent.mkdir(parents=True, exist_ok=True)
    thermal.write_text(
        json.dumps({"source": source, "saved_at": at.isoformat(timespec="seconds"), "room_c": 23.0, "motors": [{"joint": "shoulder_lift", "fitted": True, "rth_k_per_w": 11.2, "cth_j_per_k": 65.4}]})
    )


def test_recent_heat_values_of_this_arm_skip_or_shorten_heat_calibration(settings, tiny):
    made = ready(replace(settings, agent="none"))
    record, thermal = body.path_for(made.settings), made.settings.path("robot", fit.THERMAL_FILE)
    saved = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    try:
        assert made._heat_reuse().plan == "full"
        fingerprint(record)
        measured(thermal, saved)
        assert made._heat_reuse().reason == "Qurie has no record of which arm the saved heat values came from"
        made._remember_heat(made.job, cert())
        brain, robot = made.brain, made._robot_slug()
        assert brain.read(robot).meta["heat"]["arm"] == memory.arm_key(record) != ""
        found = memory.heat_reuse(brain, robot, thermal, record, TINY, now=saved + timedelta(days=2))
        assert (found.plan, found.check_s) == ("skip", 0.0)
        made.recalled = made._memory_view(found, None, None)
        assert made.snapshot()["memory"]["line"] == f"{LOAD}heat values from Dec 5."
        heavier = memory.heat_reuse(brain, robot, thermal, record, replace(TINY, cube_kg=0.3), now=saved + timedelta(days=2))
        assert (heavier.plan, heavier.check_s, heavier.agree_c) == ("short", 300.0, 2.0)
        assert heavier.reason == "the heat values came from 200 g 6 times a minute and this task is 300 g 6 times a minute"
        assert memory.heat_reuse(brain, robot, thermal, record, TINY, now=saved + timedelta(days=8)).reason == "the saved heat values are 8 days old"
        made.recalled = made._memory_view(heavier, None, None)
        agreed = made._heat_checked([[25.0, 31.0, 30.0, 25.0, 25.0, 25.0]], [[25.0, 30.2, 30.5, 25.0, 25.0, 25.0]])
        assert agreed.agrees and made.recalled["line"] == f"{LOAD}heat values from Dec 5 (a 5-minute check agreed within 0.8 °C)."
        off = made._heat_checked([[25.0, 31.0, 33.0, 25.0, 25.0, 25.0]], [[25.0, 31.0, 30.5, 25.0, 25.0, 25.0]])
        assert not off.agrees and made.recalled["line"] == "The 5-minute check was 2.5 °C off at the elbow flex, so heat calibration runs in full."
        fingerprint(record, ((0, 4000),) * 6)
        assert memory.heat_reuse(brain, robot, thermal, record, TINY, now=saved).reason == "the saved heat values came from a different arm"
        measured(thermal, saved, source="sim")
        assert memory.heat_reuse(brain, robot, thermal, record, TINY, now=saved).plan == "full"
    finally:
        made.close()


def test_the_pickup_line_names_the_heat_values_and_the_best_round():
    heat = memory.HeatReuse("skip", "", "2026-12-05T12:00:00+00:00")
    assert memory.pickup(heat, 5) == "Picking up from your last project on this arm: heat values from Dec 5, best settings from round 5."
    assert memory.pickup(memory.HeatReuse("full", "no heat values are saved for this arm yet"), 0) == ""


def test_the_prior_comes_only_from_the_same_arm_fingerprint(tmp_path):
    fakes = Fakes(tmp_path)
    brain = pages.Brain(tmp_path / "brain")
    arm = replace(MEASURED, fingerprint="a1")
    first = tune.Tuner(SPEC, tmp_path, arm, arm, tune.Budget(rounds=2), make_coach=fakes.coach, judge=fakes.judge, brain=brain, run="r1", day=DAY).run()
    found = tune.recall_prior(brain, arm.robot, SPEC, "measured", arm.heat_source, "a1")
    assert found is not None and (found.round, found.day) == (first.best.number, DAY)
    assert tune.recall_prior(brain, arm.robot, SPEC, "measured", arm.heat_source, "b2") is None
    assert tune.recall_prior(brain, arm.robot, SPEC, "measured", arm.heat_source) == found


def test_the_gpu_box_learns_and_tests_in_the_ranges_it_was_sent(tmp_path, monkeypatch):
    ranges = Ranges(delay_s=(0.31, 0.32), ambient_c=(3.0, 3.0), sag_rad_per_nm=(0.01,) * 6)
    plan = LearnPlan(iterations=1, worlds=4, episode_cycles=2, test_worlds=1, tests=1)
    coach = cloud.CloudCoach(TINY, tmp_path, plan, config=PPOConfig(minibatch=8), ranges=ranges)
    job = json.loads(json.dumps(coach.job()))
    coach.close()
    seen = []

    class Built(Exception):
        pass

    def worlds(found, spec, servos):
        seen.extend(found)
        raise Built

    gpu = types.ModuleType("qurie.sim.gpu")
    gpu.GpuWorlds = worlds
    monkeypatch.setitem(sys.modules, "qurie.sim.gpu", gpu)
    with pytest.raises(Built):
        box._learn(job, lambda kind, **data: None)
    assert len(seen) == 4 and all(0.31 <= world.delay_s <= 0.32 and world.ambient_c == 3.0 for world in seen)
    assert box._ranges(job) == ranges and box._ranges({}) == Ranges()


def test_a_task_with_no_cloud_money_left_gets_one_round(tmp_path):
    fakes = Fakes(tmp_path)
    found = tune.Tuner(SPEC, tmp_path, MEASURED, MEASURED, tune.Budget(rounds=8, usd=0.0), make_coach=fakes.coach, judge=fakes.judge, day=DAY, spent=lambda: 0.4).run()
    assert len(found.rounds) == 1 and found.stopped == "the cloud budget for this task is used up"
    unlimited = tune.Tuner(SPEC, tmp_path, MEASURED, MEASURED, tune.Budget(rounds=2), make_coach=fakes.coach, judge=fakes.judge, day=DAY, spent=lambda: 99.0).run()
    assert len(unlimited.rounds) == 2


def test_the_round_count_and_check_size_come_from_settings(settings, tiny, monkeypatch):
    monkeypatch.setenv("QURIE_ROUNDS", "2")
    monkeypatch.setenv("QURIE_CHECK_WORLDS", "3")
    chosen = Settings.from_env(settings.home)
    assert (chosen.rounds, chosen.check_worlds) == (2, 3)
    monkeypatch.setenv("QURIE_ROUNDS", "0")
    with pytest.raises(ValueError, match="QURIE_ROUNDS"):
        Settings.from_env(settings.home)
    judged = []
    original = realistic.evaluate

    def evaluate(policy, spec, arm, check, should_stop):
        judged.append(check.worlds)
        return original(policy, spec, arm, check, should_stop)

    monkeypatch.setattr(realistic, "evaluate", evaluate)
    made = ready(replace(settings, agent="none", rounds=2, check_worlds=3))
    try:
        state = learn(made)
        assert state["stage"] == "ready" and len(state["rounds"]["history"]) == 2 and state["rounds"]["of"] == 2
        assert judged == [3, 3]
    finally:
        made.close()


def _clean_after_new(made: Session, caplog) -> None:
    made.worker.join(timeout=30)
    state = made.snapshot()
    assert not made.worker.is_alive()
    assert state["stage"] == "home" and state["error"] == "" and state["memory"] is None
    assert state["rounds"] == module.fresh_rounds() and state["learn"] == module.fresh_learn(made.settings.compute)
    assert (made.tuner, made.round, made.coach, made.unchecked) == (None, None, None, None)
    assert all(coach.closed for coach in TinyCoach.made)
    assert not [record for record in caplog.records if record.levelname == "ERROR"]


def test_a_new_task_right_after_a_round_is_planned_leaves_no_trace(settings, tiny, monkeypatch, caplog):
    made = ready(replace(settings, agent="none"))
    original = tune.Tuner.begin

    def begin(self, plan):
        original(self, plan)
        made.act("new", {})

    monkeypatch.setattr(tune.Tuner, "begin", begin)
    try:
        made.act("learn", {})
        _clean_after_new(made, caplog)
    finally:
        made.close()


def test_a_new_task_while_a_round_learns_leaves_no_trace(settings, tiny, caplog):
    TinyCoach.hold = threading.Event()
    made = ready(replace(settings, agent="none"))
    try:
        made.act("learn", {})
        wait_for(lambda: TinyCoach.made and TinyCoach.made[0].runs == [False])
        made.act("new", {})
        _clean_after_new(made, caplog)
        assert TinyCoach.made[0].runs == [False]
    finally:
        made.close()


def test_a_new_task_during_the_check_leaves_no_trace(settings, tiny, monkeypatch, caplog):
    made = ready(replace(settings, agent="none"))
    original = realistic.evaluate

    def evaluate(policy, spec, arm, check, should_stop):
        made.act("new", {})
        return original(policy, spec, arm, check, should_stop)

    monkeypatch.setattr(realistic, "evaluate", evaluate)
    try:
        made.act("learn", {})
        _clean_after_new(made, caplog)
    finally:
        made.close()
