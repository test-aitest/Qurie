import calendar
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from qurie import jobs, limits
from qurie.learn import cloud, gate
from qurie.learn.coach import LearnPlan
from qurie.learn.ppo import Policy, PPOConfig, Trainer
from qurie.limits import METER_S, PAUSED, Limits, Meter, Quota, Usage, dollars, open_limits
from qurie.robots import store
from qurie.server.app import create_app
from qurie.server.hub import Hub
from qurie.server.rooms import Rooms
from qurie.server.session import Session
from qurie.settings import Settings
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

SHORT = task.Spec(cube_kg=0.2, cycle_s=10.0, minutes=5.0, stop_at_c=60.0)
PASSED = gate.GateResult(held=998, of=1000, stopped=1, missed=1, peak_c=55.0, hottest_room_c=30.0, hottest_peak_c=56.0, passed=True, seconds=540.0)


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(limits.time, "monotonic", lambda: now[0])
    return now


def _quota(usage: Usage, budget: float | None = 5.0, month: float | None = 25.0, person: str = "a") -> Quota:
    return Quota(person, Limits(budget_usd=budget, month_usd=month), usage, cloud.RATES)


def _cloud_session(settings, quota: Quota) -> Session:
    return Session(replace(settings, agent="none", compute="gpu"), Hub(), quota=quota)


def _progress(iteration: int, of: int = 100) -> dict:
    return {"progress": iteration / of, "iteration": iteration, "of": of, "elapsed_s": float(iteration), "seconds": 1.0, "round_sim_s": 20.0, "lift_rate": 0.5}


def test_the_budget_and_the_monthly_cap_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("QURIE_HOME", str(tmp_path))
    monkeypatch.delenv("QURIE_BUDGET_USD", raising=False)
    monkeypatch.delenv("QURIE_MONTH_USD", raising=False)
    chosen = Settings.from_env()
    assert (chosen.budget_usd, chosen.month_usd) == (5.0, 25.0)
    assert open_limits(chosen.budget_usd, chosen.month_usd) == Limits(budget_usd=5.0, month_usd=25.0)
    monkeypatch.setenv("QURIE_BUDGET_USD", "2.5")
    monkeypatch.setenv("QURIE_MONTH_USD", "100")
    chosen = Settings.from_env()
    assert (chosen.budget_usd, chosen.month_usd) == (2.5, 100.0)
    monkeypatch.setenv("QURIE_BUDGET_USD", "0")
    monkeypatch.setenv("QURIE_MONTH_USD", "0")
    chosen = Settings.from_env()
    assert open_limits(chosen.budget_usd, chosen.month_usd) == Limits(budget_usd=0.0, month_usd=None)
    monkeypatch.setenv("QURIE_BUDGET_USD", "-1")
    with pytest.raises(ValueError, match="QURIE_BUDGET_USD"):
        Settings.from_env()


def test_the_rates_sit_next_to_the_cloud_boxes():
    assert cloud.RATES.gpu == cloud.GPU == "L40S"
    assert cloud.RATES.cpus == cloud.CPU_BOX == 32
    assert cloud.RATES.learn_usd_hour == pytest.approx(2.5576)
    assert cloud.RATES.check_usd_hour == pytest.approx(4.5408)
    assert (cloud.RATES.learn_s, cloud.RATES.check_s) == (22 * 60, 9 * 60)


def test_one_task_is_about_31_minutes_and_162_until_this_server_has_measured_tasks():
    usage = Usage(None)
    quota = _quota(usage)
    assert quota.estimate() == (1320, 540)
    assert dollars(quota.need()) == "$1.62"
    assert dollars(quota.need(0.6)) == "$1.06"
    assert dollars(quota.need(1.0)) == "$0.68"
    quota.measured(1800, 600)
    quota.measured(1200, 480)
    assert quota.estimate() == pytest.approx((1500, 540))
    assert quota.summary()["task_s"] == 2040
    assert quota.summary()["task_usd"] == pytest.approx((1500 * 2.5576 + 540 * 4.5408) / 3600, abs=1e-4)


def test_a_task_that_was_not_measured_in_full_does_not_change_the_estimate():
    usage = Usage(None)
    quota = _quota(usage)
    quota.measured(1200, 0)
    Quota.unlimited().measured(1200, 480)
    assert quota.estimate() == (1320, 540)


def test_usage_keeps_seconds_and_dollars_for_each_visitor_and_the_month_in_utc(tmp_path):
    path = tmp_path / "usage.json"
    usage = Usage(path)
    late = calendar.timegm((2026, 12, 31, 23, 30, 0))
    usage.charge("a", 600, 0.5, at=late)
    usage.charge("a", 60, 0.1, at=late + 3600)
    usage.measured(1300, 520)
    again = Usage(path)
    assert again.spent("a") == pytest.approx((660, 0.6))
    assert again.spent("b") == (0.0, 0.0)
    assert again.month(late) == pytest.approx(0.5)
    assert again.month(late + 3600) == pytest.approx(0.1)
    assert again.average() == (1300, 520)


def test_an_old_usage_file_starts_everyone_at_zero(tmp_path):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"events": [["a", "runs", 1, time.time()], ["a", "seconds", 600, time.time()]]}))
    usage = Usage(path)
    assert usage.spent("a") == (0.0, 0.0)
    assert usage.month() == 0.0


def test_metering_records_seconds_and_dollars_once_per_step(clock):
    usage = Usage(None)
    meter = Meter(_quota(usage), "learn")
    for _ in range(9):
        clock[0] += 1.0
        meter.tick()
    assert usage.spent("a") == pytest.approx((5.0, 5.0 * 2.5576 / 3600))
    clock[0] += 2.5
    meter.tick(final=True)
    assert usage.spent("a") == pytest.approx((11.5, 11.5 * 2.5576 / 3600))
    assert meter.seconds == pytest.approx(11.5)
    check = Meter(_quota(usage), "check")
    clock[0] += 60.0
    check.tick()
    assert usage.spent("a")[1] == pytest.approx(11.5 * 2.5576 / 3600 + 60 * 4.5408 / 3600)


def test_a_local_quota_meters_nothing_and_never_refuses_and_a_signed_in_one_has_5_dollars(settings, clock):
    quota = Quota.unlimited()
    meter = Meter(quota, "learn")
    clock[0] += 3600.0
    meter.tick()
    assert quota.usage.spent("local") == (0.0, 0.0)
    assert quota.check() is None
    assert quota.summary() is None
    rooms = Rooms(replace(settings, login="workos", agent="none"))
    try:
        signed_in = rooms.get("user_01A").session.quota
        assert signed_in.limits == Limits(budget_usd=5.0, month_usd=25.0)
        assert signed_in.rates == cloud.RATES
        assert signed_in.usage.path == settings.path("usage.json")
    finally:
        rooms.close()


def test_too_little_left_is_refused_with_both_amounts():
    usage = Usage(None)
    usage.charge("a", 3600, 4.20)
    refused = _quota(usage).check()
    assert (refused.kind, refused.text) == ("budget", "This task needs about $1.62 of cloud time and $0.80 is left.")
    assert "QURIE_BUDGET_USD" in refused.why
    assert _quota(Usage(None)).check() is None


def test_passing_the_monthly_cap_pauses_cloud_learning_without_showing_the_cap():
    usage = Usage(None)
    usage.charge("someone-else", 36_000, 24.0)
    refused = _quota(usage).check()
    assert refused.kind == "month"
    assert refused.text == PAUSED == "Cloud learning is paused for now."
    assert "$" not in refused.text and "25" not in refused.text
    assert "QURIE_MONTH_USD" in refused.why
    assert _quota(usage, month=None).check() is None


def test_others_spending_never_uses_up_this_visitors_budget():
    usage = Usage(None)
    usage.charge("someone-else", 3600, 4.99)
    assert _quota(usage, month=None).left() == 5.0
    assert _quota(usage, month=None).check() is None
    usage.charge("a", 3600, 5.0)
    assert _quota(usage, month=None).left() == 0.0
    assert _quota(usage, month=None).check().kind == "budget"
    assert _quota(Usage(None), month=0.0001).left() == 5.0
    capped = Usage(None)
    capped.charge("b", 100, 25.0)
    assert _quota(capped).check().text == PAUSED


def test_the_summary_has_what_the_budget_card_shows_and_nothing_about_the_month():
    usage = Usage(None)
    usage.charge("a", 2640, 1.42)
    usage.charge("someone-else", 600, 0.3)
    summary = _quota(usage).summary()
    assert summary == {
        "budget_usd": 5.0,
        "used_usd": 1.42,
        "used_s": 2640,
        "left_usd": 3.58,
        "task_usd": 1.6189,
        "task_s": 1860,
        "gpu": "L40S",
        "cpus": 32,
        "learn_cpus": 4.0,
        "learn_usd_hour": 2.5576,
        "check_usd_hour": 4.5408,
    }
    usage.charge("a", 60, 4.0)
    assert _quota(usage).summary()["left_usd"] == 0.0


def test_each_visitor_in_open_mode_has_their_own_budget_and_shares_the_month(settings):
    app = create_app(replace(settings, login="open", budget_usd=3.0, month_usd=40.0), token="unused")
    for client in (TestClient(app), TestClient(app)):
        client.get("/")
        client.get("/api/state")
    first, second = (room.session.quota for room in app.state.rooms.rooms.values())
    assert first.person != second.person
    assert first.limits == second.limits == Limits(budget_usd=3.0, month_usd=40.0)
    assert first.rates == cloud.RATES
    assert first.usage is second.usage


def test_too_little_left_keeps_cloud_learning_from_starting(settings):
    usage = Usage(None)
    usage.charge("a", 3600, 4.20)
    session = _cloud_session(settings, _quota(usage))
    try:
        session.cert = SimpleNamespace(passed=True)
        session._cert_view = lambda: None
        session.stage = "cert"
        session.act("learn", {})
        session.worker.join(timeout=10)
        shown = session.snapshot()
        assert shown["limit"] == {"kind": "budget", "text": "This task needs about $1.62 of cloud time and $0.80 is left."}
        assert shown["error"] == ""
        assert session.stage == "cert"
    finally:
        session.close()


def test_learning_on_this_computer_is_not_charged_or_refused(settings):
    usage = Usage(None)
    usage.charge("a", 36_000, 5.0)
    session = Session(replace(settings, agent="none", compute="mac"), Hub(), quota=_quota(usage))
    try:
        assert session._may_learn(0.0) is True
        assert session._meter("learn") is None
        assert session.limit is None
    finally:
        session.close()


def test_resuming_needs_only_what_is_left_of_the_task(settings):
    usage = Usage(None)
    usage.charge("a", 3600, 4.2)
    session = _cloud_session(settings, _quota(usage))
    started = []
    try:
        session._learn_loop = lambda resume: started.append(resume)
        session.learn["progress"] = 0.6
        session._resume_learning()
        assert started == []
        assert session.limit == {"kind": "budget", "text": "This task needs about $1.06 of cloud time and $0.80 is left."}
        session.learn["progress"] = 0.9
        session._resume_learning()
        assert started == [True]
        assert session.limit is None
    finally:
        session.close()


def test_a_started_learning_run_goes_on_past_the_budget_and_the_month_cap_and_the_next_task_is_refused(settings, clock):
    usage = Usage(None)
    usage.charge("someone-else", 0, 24.99)
    session = _cloud_session(settings, _quota(usage, budget=0.05))
    asked = []

    class Coach:
        trainer = SimpleNamespace(policy=None)

        def run(self, resume):
            self.on_event("learn.box", {"running": True})
            for iteration in range(1, 121):
                clock[0] += 10.0
                self.on_event("learn.progress", _progress(iteration, 120))
                asked.append(self.should_stop())
            self.on_event("learn.box", {"running": False})
            return SimpleNamespace(finished=False, paused="")

        def close(self):
            pass

    try:
        session._new_coach = lambda on_event, should_stop: Coach()
        session._learn_loop(resume=False)
        assert asked == [False] * 120
        assert (session.learn["iteration"], session.learn["paused"]) == (120, "")
        assert usage.spent("a") == pytest.approx((1200.0, 1200 * 2.5576 / 3600))
        assert usage.month() > 25.0
        assert session._may_learn(0.0) is False
        assert session.limit == {"kind": "budget", "text": "This task needs about $1.62 of cloud time and $0.00 is left."}
        assert _quota(usage, person="b").check().text == PAUSED
    finally:
        session.close()


def test_resumed_learning_is_not_charged_for_the_time_it_sat_paused(settings, clock):
    usage = Usage(None)
    session = _cloud_session(settings, _quota(usage))

    class Coach:
        trainer = SimpleNamespace(policy=None)

        def run(self, resume):
            self.on_event("learn.box", {"running": True})
            for _ in range(10):
                clock[0] += 1.0
                self.should_stop()
            self.on_event("learn.box", {"running": False})
            return SimpleNamespace(finished=False, paused="Stopped by you")

        def close(self):
            pass

    try:
        session._new_coach = lambda on_event, should_stop: Coach()
        session._learn_loop(resume=False)
        clock[0] += 7200.0
        session._learn_loop(resume=True)
        assert usage.spent("a")[0] == pytest.approx(20.0)
        assert session.metered["learn"] == pytest.approx(20.0)
    finally:
        session.close()


def test_the_cloud_check_is_metered_at_its_own_rate_and_counted_as_a_measured_task(settings, clock, monkeypatch):
    policy = Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy
    usage = Usage(None)
    quiet = replace(settings, agent="none", compute="gpu")
    store.add(quiet, "so101")
    result = gate.GateResult(held=998, of=1000, stopped=1, missed=1, peak_c=55.0, hottest_room_c=30.0, hottest_peak_c=56.0, passed=True, seconds=540.0)

    def checked(policy, spec, servos, plan, on_progress=None, should_stop=None, on_share=None, on_box=None):
        on_box(True)
        for _ in range(60):
            clock[0] += 9.0
            assert not should_stop()
        on_box(False)
        return result

    monkeypatch.setattr(cloud, "run_gate", checked)
    session = Session(quiet, Hub(), quota=_quota(usage))
    try:
        session.spec = SHORT
        session.metered["learn"] = 1200.0
        session._gate(session.job, policy)
        assert usage.spent("a") == pytest.approx((540.0, 540 * 4.5408 / 3600))
        assert usage.average() == pytest.approx((1200.0, 540.0))
        assert session.snapshot()["stage"] == "ready"
    finally:
        session.close()


def test_the_cloud_check_runs_to_the_end_past_the_budget_and_the_month_cap(settings, clock, monkeypatch):
    policy = Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy
    usage = Usage(None)
    usage.charge("a", 0, 4.99)
    usage.charge("someone-else", 0, 20.0)
    quiet = replace(settings, agent="none", compute="gpu")
    store.add(quiet, "so101")
    asked = []

    def checked(policy, spec, servos, plan, on_progress=None, should_stop=None, on_share=None, on_box=None):
        on_box(True)
        for step in range(1, 61):
            clock[0] += 9.0
            on_progress(step * 16, plan.worlds)
            asked.append(should_stop())
        on_box(False)
        return PASSED

    monkeypatch.setattr(cloud, "run_gate", checked)
    session = Session(quiet, Hub(), quota=_quota(usage))
    try:
        session.spec = SHORT
        session._gate(session.job, policy)
        assert asked == [False] * 60
        assert session.snapshot()["stage"] == "ready"
        assert session.learn["paused"] == ""
        assert usage.spent("a")[1] == pytest.approx(4.99 + 540 * 4.5408 / 3600)
        assert usage.month() > 25.0
        assert session._may_learn(0.0) is False
        assert session.limit["kind"] == "budget"
    finally:
        session.close()


def test_the_cloud_check_starts_after_learning_even_when_nothing_is_left_and_the_next_task_is_refused(settings, clock, monkeypatch):
    policy = Trainer(OBS_SIZE, ACTION_SIZE, PPOConfig(), seed=0).policy
    usage = Usage(None)
    usage.charge("a", 0, 5.0)
    usage.charge("someone-else", 0, 20.0)
    quiet = replace(settings, agent="none", compute="gpu")
    store.add(quiet, "so101")
    started = []

    def checked(policy, spec, servos, plan, on_progress=None, should_stop=None, on_share=None, on_box=None):
        on_box(True)
        started.append(plan.worlds)
        clock[0] += 60.0
        on_box(False)
        return PASSED

    monkeypatch.setattr(cloud, "run_gate", checked)
    session = Session(quiet, Hub(), quota=_quota(usage))
    try:
        session.spec = SHORT
        session._gate(session.job, policy)
        assert started == [1000]
        assert session.gate["of"] == 1000 and session.gate["result"]["held"] == 998
        assert session.snapshot()["stage"] == "ready"
        assert usage.spent("a")[1] == pytest.approx(5.0 + 60 * 4.5408 / 3600)
        assert session._may_learn(0.0) is False
        assert session.limit == {"kind": "budget", "text": "This task needs about $1.62 of cloud time and $0.00 is left."}
        assert _quota(usage, person="b").check().text == PAUSED
    finally:
        session.close()


def test_the_check_box_is_turned_off_between_lines_when_told_to_stop():
    class QuietBox:
        def __init__(self):
            self.terminated = False
            self.closed = False

        def lines(self):
            while not self.terminated:
                time.sleep(0.02)
            yield from ()

        def terminate(self):
            self.terminated = True

        def close(self):
            self.closed = True

    boxes = []

    def opener(job):
        boxes.append(QuietBox())
        return boxes[-1]

    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    began = time.monotonic()
    policy = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())
    assert cloud.run_gate(policy, SHORT, so101.DEFAULT_SERVOS, gate.GatePlan(worlds=6, batch=3), should_stop=stop.is_set, open_box=opener) is None
    assert time.monotonic() - began < 2.0
    assert boxes[0].terminated and boxes[0].closed


def test_earlier_jobs_say_how_many_worlds_held(settings):
    folder = settings.home / "jobs" / "checked1"
    folder.mkdir(parents=True)
    (folder / "spec.json").write_text(json.dumps({"request": "Lift", "spec": {"cube_kg": 0.2, "minutes": 60.0}}))
    (folder / "gate.json").write_text(json.dumps({"held": 998, "of": 1000, "passed": True}))
    plain = settings.home / "jobs" / "planned1"
    plain.mkdir(parents=True)
    (plain / "spec.json").write_text(json.dumps({"request": "Lift", "spec": {"cube_kg": 0.2, "minutes": 60.0}}))
    listed = {job["job"]: job for job in jobs.recent(settings.home)}
    assert (listed["checked1"]["held"], listed["checked1"]["of"], listed["checked1"]["sim"]) == (998, 1000, True)
    assert (listed["planned1"]["held"], listed["planned1"]["of"]) == (None, None)


def test_learning_pays_for_the_gpu_and_the_4_cpus_the_box_asks_for():
    assert cloud.RATES.learn_cpus == cloud.GPU_BOX_CPU[0] == 4.0
    assert cloud.RATES.learn_usd_hour == pytest.approx(cloud.GPU_USD_HOUR + 4 * cloud.CPU_USD_HOUR)
    usage = Usage(None)
    quota = _quota(usage)
    quota.spent(3600, "learn")
    assert usage.spent("a") == pytest.approx((3600, 1.99 + 4 * 0.1419))
    assert (quota.summary()["learn_cpus"], quota.summary()["learn_usd_hour"]) == (4.0, 2.5576)


def test_only_the_time_the_learning_box_runs_is_charged(settings, clock):
    usage = Usage(None)
    session = _cloud_session(settings, _quota(usage))
    charged = []

    class Coach:
        trainer = SimpleNamespace(policy=None)

        def run(self, resume):
            clock[0] += 300.0
            self.on_event("learn.box", {"running": True})
            for iteration in range(1, 7):
                clock[0] += 2 * METER_S
                self.on_event("learn.progress", _progress(iteration))
                charged.append(usage.spent("a")[0])
            clock[0] += 3.0
            self.on_event("learn.box", {"running": False})
            clock[0] += 100.0
            return SimpleNamespace(finished=False, paused="Stopped by you")

        def close(self):
            pass

    try:
        session._new_coach = lambda on_event, should_stop: Coach()
        session._learn_loop(resume=False)
        assert charged == pytest.approx([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        assert usage.spent("a") == pytest.approx((63.0, 63 * 2.5576 / 3600))
        assert session.metered["learn"] == pytest.approx(63.0)
    finally:
        session.close()


def test_the_boxes_say_when_they_start_and_stop(tmp_path):
    seen = []

    class Box:
        def lines(self):
            seen.append("lines")
            yield from ()

        def terminate(self):
            pass

        def close(self):
            seen.append("closed")

    def opener(job):
        seen.append("opened")
        return Box()

    plan = LearnPlan(iterations=4, worlds=8, episode_cycles=2, test_worlds=3, tests=2, seed=0)
    coach = cloud.CloudCoach(SHORT, tmp_path, plan, config=PPOConfig(), on_event=lambda kind, data: seen.append((kind, data)) if kind == "learn.box" else None, open_box=opener, box_tests=True)
    try:
        with pytest.raises(RuntimeError, match="GPU box ended"):
            coach.run()
    finally:
        coach.close()
    assert seen == ["opened", ("learn.box", {"running": True}), "lines", "closed", ("learn.box", {"running": False})]
    seen.clear()
    policy = Policy(OBS_SIZE, ACTION_SIZE, PPOConfig())
    with pytest.raises(RuntimeError, match="1,000 worlds"):
        cloud.run_gate(policy, SHORT, so101.DEFAULT_SERVOS, gate.GatePlan(worlds=6, batch=3), open_box=opener, on_box=lambda running: seen.append(("box", running)))
    assert seen == ["opened", ("box", True), "lines", "closed", ("box", False)]


def test_no_free_credit_refuses_cloud_learning_from_the_first_task(settings):
    app = create_app(replace(settings, login="open", agent="none", compute="gpu", budget_usd=0.0), token="unused")
    client = TestClient(app)
    client.get("/")
    try:
        usage = client.get("/api/doctor").json()["usage"]
        assert (usage["budget_usd"], usage["left_usd"]) == (0.0, 0.0)
        (room,) = app.state.rooms.rooms.values()
        assert room.session._may_learn(0.0) is False
        assert room.session.limit == {"kind": "budget", "text": "This task needs about $1.62 of cloud time and $0.00 is left."}
    finally:
        app.state.rooms.close()
