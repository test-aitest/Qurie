import json

import pytest

from qurie.brain import notes, pages, recall
from qurie.heat.fit import Certificate, MotorFit
from qurie.sim.task import LIFT_M, Spec

DAY = "2026-12-04"
LATER = "2026-12-06"


def spec(weight_g=200.0, per_minute=6.0, minutes=60.0) -> Spec:
    return Spec(cube_kg=weight_g / 1000.0, lift_m=LIFT_M, cycle_s=60.0 / per_minute, minutes=minutes, stop_at_c=60.0)


def cert(rth=4.1, cth=38.0) -> Certificate:
    motors = [
        MotorFit("shoulder_pan", False, 3.0, 30.0, 0.0, 0.0, 0.0),
        MotorFit("shoulder_lift", True, rth, cth, 0.2, 0.4, 12.0),
        MotorFit("elbow_flex", True, 3.2, 31.0, 0.2, 0.4, 6.0),
    ]
    return Certificate(
        motors=motors,
        hottest=1,
        fit_until_s=600.0,
        warm_rmse_c=0.2,
        warm_max_c=0.4,
        cool_rmse_c=0.2,
        cool_max_c=0.4,
        warm_samples=60,
        cool_samples=60,
        fit_spans=[],
        predicted_times=[],
        predicted=[],
        passed=True,
    )


def test_a_page_is_a_gbrain_page_and_reads_back_the_same(tmp_path):
    brain = pages.Brain(tmp_path)
    page = pages.Page(
        "joints/sim-arm/shoulder_lift",
        {"type": "joint", "title": "sim-arm shoulder_lift", "robot": ["robots/sim-arm"], "rth_k_per_w": 4.1},
        "Heats fastest.",
        [pages.Fact("Thermal resistance is 4.1 K/W", DAY, "jobs/2026-12-04-7f2a")],
        [(DAY, "Heat calibration (jobs/2026-12-04-7f2a)")],
    )
    brain.write(page)
    text = (tmp_path / "joints/sim-arm/shoulder_lift.md").read_text()
    assert text.startswith("---\ntype: ")
    assert "<!--- gbrain:facts:begin -->" in text and "<!--- gbrain:facts:end -->" in text
    assert "| # | claim | kind | confidence | visibility | notability | valid_from | valid_until | source | context |" in text
    assert "<!-- timeline -->\n## Timeline\n- **2026-12-04** | Heat calibration (jobs/2026-12-04-7f2a)" in text
    assert brain.read(page.slug) == page


def test_the_heat_check_writes_the_robot_and_each_fitted_joint_with_sources(tmp_path):
    brain = pages.Brain(tmp_path)
    notes.heat(brain, "robots/sim-arm", cert(), "7f2a", DAY)
    robot = brain.read("robots/sim-arm")
    assert robot.meta["type"] == "robot"
    shoulder = brain.read("joints/sim-arm/shoulder_lift")
    assert shoulder.meta["type"] == "joint"
    assert shoulder.meta["robot"] == ["robots/sim-arm"]
    assert shoulder.meta["rth_k_per_w"] == 4.1
    assert shoulder.meta["cth_j_per_k"] == 38.0
    assert [fact.source for fact in shoulder.facts] == ["jobs/2026-12-04-7f2a", "jobs/2026-12-04-7f2a"]
    assert brain.read("joints/sim-arm/shoulder_pan") is None
    assert brain.read("joints/sim-arm/elbow_flex") is not None


def test_measuring_again_closes_the_old_facts_and_adds_new_ones(tmp_path):
    brain = pages.Brain(tmp_path)
    notes.heat(brain, "robots/sim-arm", cert(), "7f2a", DAY)
    notes.heat(brain, "robots/sim-arm", cert(rth=4.6, cth=36.0), "9b1c", LATER)
    shoulder = brain.read("joints/sim-arm/shoulder_lift")
    assert shoulder.meta["rth_k_per_w"] == 4.6
    old = [fact for fact in shoulder.facts if fact.source == "jobs/2026-12-04-7f2a"]
    new = [fact for fact in shoulder.facts if fact.source == "jobs/2026-12-06-9b1c"]
    assert len(old) == 2 and all(fact.valid_until == LATER for fact in old)
    assert len(new) == 2 and all(fact.valid_until == "" for fact in new)


def test_a_job_links_its_robot_and_task_and_keeps_numbers_the_code_measured(tmp_path):
    brain = pages.Brain(tmp_path)
    tests = [{"at": 0.4, "held": 13, "of": 64, "stopped": 41, "missed": 10, "peak_c": 61.2, "stop_minutes": 39.5}]
    slug = notes.job(brain, "robots/sim-arm", spec(), "7f2a", DAY, "paused", tests=tests)
    assert slug == "jobs/2026-12-04-7f2a"
    page = brain.read(slug)
    assert page.meta["type"] == "job"
    assert page.meta["robot"] == ["robots/sim-arm"]
    assert page.meta["task"] == ["tasks/200g-6pm-60min"]
    assert (page.meta["weight_g"], page.meta["per_minute"], page.meta["minutes"]) == (200, 6, 60)
    assert page.meta["outcome"] == "paused"
    assert page.meta["held"] == 13 and page.meta["of"] == 64 and page.meta["heat_stops"] == 41
    task = brain.read("tasks/200g-6pm-60min")
    assert task.meta["type"] == "task"
    assert any(slug in text for _, text in task.timeline)


def test_a_fix_is_settled_by_the_job_that_tried_it(tmp_path):
    brain = pages.Brain(tmp_path)
    notes.heat(brain, "robots/sim-arm", cert(), "7f2a", DAY)
    stuck = notes.job(brain, "robots/sim-arm", spec(), "7f2a", DAY, "paused")
    finding = notes.finding(brain, stuck, "joints/sim-arm/shoulder_lift", ["The shoulder reaches the stop temperature near 40 min (jobs/2026-12-04-7f2a)."], "Gemini", DAY)
    fix = notes.fix(
        brain, finding, {"weight_g": 200, "per_minute": 6, "minutes": 60}, {"weight_g": 200, "per_minute": 5, "minutes": 60}, ["Fewer lifts give the shoulder time to cool."], "Gemini", DAY
    )
    assert brain.read(finding).meta["status"] == "proposed"
    assert brain.read(fix).meta["finding"] == [finding]
    tried = notes.job(brain, "robots/sim-arm", spec(per_minute=5), "8c3d", DAY, "passed", gate={"held": 998, "of": 1000, "stopped": 0, "missed": 2, "peak_c": 54.5, "passed": True}, fix=fix)
    notes.settle(brain, fix, tried, held=True, day=DAY)
    settled = brain.read(fix)
    assert settled.meta["status"] == "verified"
    assert settled.meta["verified_by"] == [tried]
    assert brain.read(finding).meta["status"] == "verified"
    assert fix in brain.read("joints/sim-arm/shoulder_lift").summary


def test_a_fix_that_did_not_hold_is_kept_as_refuted(tmp_path):
    brain = pages.Brain(tmp_path)
    stuck = notes.job(brain, "robots/sim-arm", spec(), "7f2a", DAY, "paused")
    finding = notes.finding(brain, stuck, "joints/sim-arm/shoulder_lift", ["Hot shoulder (jobs/2026-12-04-7f2a)."], "Gemini", DAY)
    fix = notes.fix(brain, finding, {"weight_g": 200, "per_minute": 6, "minutes": 60}, {"weight_g": 200, "per_minute": 5.5, "minutes": 60}, [], "Gemini", DAY)
    tried = notes.job(brain, "robots/sim-arm", spec(per_minute=5.5), "8c3d", DAY, "failed", gate={"held": 900, "of": 1000, "stopped": 90, "missed": 10, "peak_c": 60.1, "passed": False}, fix=fix)
    notes.settle(brain, fix, tried, held=False, day=DAY)
    assert brain.read(fix).meta["status"] == "refuted"
    assert brain.read(fix).meta["refuted_by"] == [tried]
    assert brain.read(finding).meta["status"] == "refuted"


def remember(brain, robot, job, was, change, held, day=DAY):
    stuck = notes.job(brain, robot, spec(*was), job, day, "paused", tests=[{"at": 0.4, "held": 13, "of": 64, "stopped": 41, "missed": 10, "peak_c": 61.2, "stop_minutes": 40.0}])
    joint = f"joints/{robot.split('/')[1]}/shoulder_lift"
    finding = notes.finding(brain, stuck, joint, [f"Hot shoulder ({stuck})."], "Gemini", day)
    fix = notes.fix(brain, finding, dict(zip(("weight_g", "per_minute", "minutes"), was, strict=True)), dict(zip(("weight_g", "per_minute", "minutes"), change, strict=True)), [], "Gemini", day)
    tried = notes.job(
        brain,
        robot,
        spec(*change),
        job + "x",
        day,
        "passed" if held else "failed",
        gate={"held": 998 if held else 900, "of": 1000, "stopped": 0 if held else 90, "missed": 2, "peak_c": 54.5, "passed": held},
        fix=fix,
    )
    notes.settle(brain, fix, tried, held=held, day=day)
    return fix


@pytest.fixture
def memory(tmp_path):
    brain = pages.Brain(tmp_path / "brain")
    notes.heat(brain, "robots/sim-arm", cert(), "aaaa", DAY)
    near_ok = remember(brain, "robots/sim-arm", "aaab", (300, 6, 60), (300, 5, 60), held=True)
    near_bad = remember(brain, "robots/sim-arm", "aaac", (300, 6, 60), (300, 5.5, 60), held=False)
    far_ok = remember(brain, "robots/sim-arm", "aaad", (900, 2, 30), (800, 2, 30), held=True)
    other_arm = remember(brain, "robots/desk-arm", "aaae", (300, 6, 60), (300, 4, 60), held=True)
    return brain, near_ok, near_bad, far_ok, other_arm


def test_the_bundle_brings_fixes_from_the_same_arm_on_near_tasks(memory):
    brain, near_ok, near_bad, far_ok, other_arm = memory
    tests = [{"at": 0.4, "held": 12, "of": 64, "stopped": 44, "missed": 8, "peak_c": 61.0, "stop_minutes": 41.0}]
    found = recall.bundle(brain, "robots/sim-arm", spec(280, 6, 60), "jobs/2026-12-06-bbbb", cert=cert(), tests=tests)
    sources = [line.source for line in found]
    assert near_ok in sources and near_bad in sources
    assert far_ok not in sources and other_arm not in sources
    assert sources.index(near_ok) < sources.index(near_bad)
    assert [line.id for line in found] == [f"E{n}" for n in range(1, len(found) + 1)]
    text = recall.render(found)
    assert "held" in text and "4.1 K/W" in text
    ok_line = next(line for line in found if line.source == near_ok)
    assert "held" in ok_line.text and "998 of 1,000" in ok_line.text


def test_the_bundle_stays_under_its_budget_by_dropping_the_farthest_past(memory):
    brain = memory[0]
    for n in range(40):
        remember(brain, "robots/sim-arm", f"c{n:03d}", (290 + n, 6, 60), (290 + n, 5, 60), held=True)
    found = recall.bundle(brain, "robots/sim-arm", spec(300, 6, 60), "jobs/2026-12-06-bbbb", cert=cert(), budget=600)
    assert recall.tokens(recall.render(found)) <= 600
    past = [line for line in found if line.source.startswith("fixes/")]
    assert 0 < len(past) <= recall.MAX_HELD + recall.MAX_FAILED


def test_reading_a_thousand_pages_is_quick(tmp_path):
    import time

    brain = pages.Brain(tmp_path)
    for n in range(300):
        remember(brain, "robots/sim-arm", f"d{n:03d}", (200 + n, 6, 60), (200 + n, 5, 60), held=n % 2 == 0)
    began = time.perf_counter()
    recall.bundle(brain, "robots/sim-arm", spec(300, 6, 60), "jobs/2026-12-06-bbbb", cert=cert())
    assert time.perf_counter() - began < 0.5


def test_frontmatter_values_are_plain_yaml(tmp_path):
    brain = pages.Brain(tmp_path)
    notes.job(brain, "robots/sim-arm", spec(), "7f2a", DAY, "learning")
    head = (tmp_path / "jobs/2026-12-04-7f2a.md").read_text().split("---")[1]
    for line in head.strip().splitlines():
        key, value = line.split(": ", 1)
        assert key.isidentifier()
        json.loads(value)
