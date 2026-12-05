import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from qurie.brain import memory, notes, recall
from qurie.brain.pages import Brain
from qurie.learn import realistic, tune
from qurie.learn.coach import LearnState
from qurie.learn.ppo import Policy, PPOConfig
from qurie.sim import so101, task
from qurie.sim.worlds import ACTION_SIZE, OBS_SIZE

DAY = "2026-12-04"
ROBOT = "robots/desk-arm"
SPEC = task.Spec()
MEASURED = replace(realistic.real_arm(robot=ROBOT), heat_source="placeholder", servos=so101.scaled(so101.DEFAULT_SERVOS, [12.0, 11.0, 13.0, 12.5, 12.0, 13.5], [60.0] * 6))


def cycles_for(settings: tune.Settings) -> float:
    return max(0.0, 360.0 - 60.0 * abs(math.log2(settings.ppo.lr / 2e-3)) - 0.5 * abs(settings.plan.iterations - 120))


def score(cycles: float, peak_c: float = 50.0) -> realistic.Score:
    return realistic.Score(
        worlds=64,
        cycles=cycles,
        cycles_low=cycles,
        cycles_high=cycles,
        of_cycles=360,
        held=64 if cycles >= 359 else 0,
        held_share=1.0 if cycles >= 359 else 0.0,
        passed=cycles >= 359,
        stopped=0,
        first_stop_min=None,
        median_stop_min=None,
        peak_c=peak_c,
        peak_joint="elbow_flex",
        stop_c=60.0,
        heat_source="placeholder",
        seconds=0.0,
    )


def fake_report() -> realistic.PairedReport:
    def trial(side, order, cycles):
        return realistic.Trial(side, order, 25.0, (25.0,) * 6, cycles, True, False, None, 2.0, 35.0, "elbow_flex", (0.0, 60.0, 120.0), tuple((25.0 + 5.0 * k,) * 6 for k in range(3)))

    return realistic.paired("sim", [trial("before", n, 300.0 + n) for n in range(3)], [trial("after", n, 330.0 + n) for n in range(3)])


class Fakes:
    def __init__(self, home):
        self.home = home
        self.built = []
        self.warm = []

    def coach(self, spec, home, settings, servos, on_event, should_stop):
        fakes = self

        class FakeCoach:
            def __init__(self):
                self.trainer = SimpleNamespace(policy=Policy(OBS_SIZE, ACTION_SIZE, PPOConfig()))
                self.trainer.policy.settings = settings
                self.loaded = False
                original = self.trainer.policy.load_state_dict

                def load(state, **kwargs):
                    self.loaded = True
                    return original(state, **kwargs)

                self.trainer.policy.load_state_dict = load

            def run(self):
                fakes.warm.append(self.loaded)
                on_event("learn.progress", {"progress": 0.5})
                on_event("learn.progress", {"progress": 1.0})
                path = self.save()[0]
                return LearnState(progress=1.0, iteration=settings.plan.iterations, finished=True, policy_path=path)

            def save(self):
                folder = fakes.home / "policies"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"policy-{len(fakes.built):03d}.pt"
                torch.save({"state_dict": self.trainer.policy.weights()}, path)
                return str(path), "sha"

            def close(self):
                pass

        self.built.append((settings, servos))
        return FakeCoach()

    @staticmethod
    def judge(policy):
        return score(cycles_for(policy.settings))


def tuner(tmp_path, fakes, budget=tune.Budget(rounds=12), **kwargs):
    return tune.Tuner(SPEC, tmp_path, MEASURED, MEASURED, budget, make_coach=fakes.coach, judge=fakes.judge, day=DAY, **kwargs)


def test_a_fresh_search_climbs_and_stops_after_three_small_rounds(tmp_path):
    fakes = Fakes(tmp_path)
    found = tuner(tmp_path, fakes).run()
    gains = [r.gain for r in found.rounds[1:]]
    assert found.best.score.cycles == 360.0
    assert found.best.settings.ppo.lr == 2e-3 and found.best.settings.plan.iterations == 120
    assert all(g < tune.MIN_GAIN for g in gains[-3:]) and gains[-4] >= tune.MIN_GAIN
    assert "3 rounds in a row" in found.stopped
    assert len({r.settings.key() for r in found.rounds}) == len(found.rounds)
    assert found.rounds[0].knob == "" and found.rounds[1].knob == "ppo.lr"


def test_the_round_budget_stops_the_search(tmp_path):
    fakes = Fakes(tmp_path)
    found = tuner(tmp_path, fakes, budget=tune.Budget(rounds=3)).run()
    assert len(found.rounds) == 3
    assert "budget of 3 rounds" in found.stopped
    assert found.best.number in (1, 2, 3)


def test_the_learning_budget_stops_the_search(tmp_path):
    fakes = Fakes(tmp_path)
    one = tune.Settings().learn_cycles
    found = tuner(tmp_path, fakes, budget=tune.Budget(rounds=12, learn_cycles=int(2.5 * one))).run()
    assert found.learn_cycles <= 2.5 * one
    assert "learning budget" in found.stopped


def test_comparison_gives_both_heat_sources_the_same_search_and_budget(tmp_path):
    fakes = Fakes(tmp_path)
    events = []
    budget = tune.Budget(rounds=5)
    result = tune.compare(SPEC, tmp_path, MEASURED, budget, make_coach=fakes.coach, judge=fakes.judge, on_event=lambda kind, data: events.append((kind, data)), day=DAY, report=lambda before, after: fake_report(), folder=tmp_path / "jobs" / "j1")
    generic, measured = result.sides["generic"], result.sides["measured"]
    assert generic.budget == measured.budget == budget
    assert [r.settings for r in generic.rounds] == [r.settings for r in measured.rounds]
    assert generic.heat_source == "generic" and measured.heat_source == "placeholder"
    servos = [s for _, s in fakes.built]
    half = len(servos) // 2
    assert all(s[2].rth_k_per_w == 12.0 for s in servos[:half])
    assert all(s[2].rth_k_per_w == 13.0 for s in servos[half:])
    assert [s.ranges.delay_s for s, _ in fakes.built[:half]] == [s.ranges.delay_s for s, _ in fakes.built[half:]]
    assert not any(kind == "tune.compare" for kind, _ in events)
    data = json.loads((tmp_path / "jobs" / "j1" / realistic.COMPARISON_FILE).read_text())
    assert data["format"] == realistic.COMPARISON_FORMAT
    assert data["search"]["generic"]["budget"] == data["search"]["measured"]["budget"]
    assert len(data["sim"]["trials"]) == 6 and data["sim"]["difference"]["cycles"]["mean"] == pytest.approx(30.0)
    assert data["sim"]["before"]["cycles"]["low"] is not None
    assert data["sim"]["curves"][0]["temps_c"] == [25.0, 30.0, 35.0]
    assert data["arm"]["heat_source"] == "placeholder"


def test_events_tell_each_round_in_one_short_line(tmp_path):
    fakes = Fakes(tmp_path)
    events = []
    tuner(tmp_path, fakes, budget=tune.Budget(rounds=4), on_event=lambda kind, data: events.append((kind, data))).run()
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "tune.start" and kinds[-1] == "tune.done"
    assert kinds.count("tune.round") == kinds.count("tune.result") == 4
    lines = [data["line"] for kind, data in events if kind.startswith("tune.") and kind != "tune.progress"]
    assert all("\n" not in line and len(line) <= 220 for line in lines)
    rounds = [data for kind, data in events if kind == "tune.round"]
    assert "learning rate 0.001 → 0.002" in rounds[1]["line"] and "next in the search order" in rounds[1]["line"]
    assert "because raising it helped in round 2" in rounds[2]["line"]
    progress = [data["progress"] for kind, data in events if kind == "tune.progress"]
    assert progress == sorted(progress) and 0.0 <= progress[0] and progress[-1] == pytest.approx(1.0)
    assert any(kind == "learn.progress" for kind in kinds)


def test_rounds_are_remembered_as_pages_and_stay_out_of_task_advice(tmp_path):
    fakes = Fakes(tmp_path)
    brain = Brain(tmp_path / "brain")
    found = tuner(tmp_path, fakes, brain=brain, run="r1").run()
    jobs = [page for page in brain.each("job") if "tune" in page.meta]
    assert len(jobs) == len(found.rounds)
    assert {page.meta["tune"]["heat_source"] for page in jobs} == {"placeholder"}
    assert all(page.meta["robot"] == [ROBOT] and "settings" in page.meta["tune"] and "cycles" in page.meta["tune"]["score"] for page in jobs)
    fixes = [page for page in brain.each("fix") if "tune" in page.meta]
    assert len(fixes) == len(found.rounds) - 1
    assert {page.meta["status"] for page in fixes} == {"verified", "refuted"}
    assert all(page.meta.get("verified_by") or page.meta.get("refuted_by") for page in fixes)
    assert all(brain.read(page.meta["finding"][0]).kind == "finding" for page in fixes)
    held, failed = recall.near(brain, ROBOT, notes.numbers(SPEC))
    assert held == [] and failed == []
    assert any("Tuning round" not in line for line in memory.lines(brain, ROBOT))


def test_a_reopened_project_starts_from_what_it_learned_and_stops_sooner(tmp_path):
    fresh = Fakes(tmp_path / "first")
    brain = Brain(tmp_path / "brain")
    first = tune.Tuner(SPEC, tmp_path / "first", MEASURED, MEASURED, tune.Budget(rounds=12), make_coach=fresh.coach, judge=fresh.judge, brain=brain, run="r1", day=DAY).run()
    similar = task.Spec(cube_kg=0.22)
    prior = tune.recall_prior(brain, ROBOT, similar, "measured")
    assert prior is not None and prior.settings == first.best.settings
    assert prior.policy_path == first.best.policy_path
    assert prior.verified and prior.refuted
    assert tune.recall_prior(brain, ROBOT, task.Spec(cube_kg=0.4), "measured") is None
    assert tune.recall_prior(brain, "robots/sim-arm", similar, "measured") is None
    assert tune.recall_prior(brain, ROBOT, similar, "generic") is None
    assert tune.recall_prior(brain, ROBOT, similar, "measured", "measured") is None
    assert tune.recall_prior(brain, ROBOT, similar, "measured", "placeholder") == prior
    again = Fakes(tmp_path / "again")
    events = []
    second = tune.Tuner(similar, tmp_path / "again", MEASURED, MEASURED, tune.Budget(rounds=12), make_coach=again.coach, judge=again.judge, prior=prior, on_event=lambda k, d: events.append((k, d)), day=DAY).run()
    assert second.rounds[0].settings == first.best.settings
    assert second.best.score.cycles >= first.best.score.cycles
    assert len(second.rounds) < len(first.rounds)
    assert all(again.warm)
    refuted = set(prior.refuted)
    assert not any((r.knob, tune._key(r.was), tune._key(r.now)) in refuted for r in second.rounds)
    assert prior.job in events[0][1]["line"]


def test_the_final_cloud_round_respects_the_budget(tmp_path):
    fakes = Fakes(tmp_path)
    events = []
    searcher = tuner(tmp_path, fakes, budget=tune.Budget(rounds=2), on_event=lambda kind, data: events.append((kind, data)))
    searcher.run()
    assert searcher.final(budget_usd=1.0, make_coach=fakes.coach) is None
    assert events[-1][0] == "tune.refused"
    done = searcher.final(budget_usd=20.0, make_coach=fakes.coach)
    assert done.where == "cloud"
    assert done.settings.plan.worlds == tune.GPU_PLAN.worlds and done.settings.ppo.minibatch == tune.GPU_PPO.minibatch
    assert done.settings.ppo.lr == searcher.search.best.settings.ppo.lr or done.best
    assert tune.cloud_cost(done.settings) == pytest.approx(1.62, abs=0.05)


def test_stop_ends_the_search_between_rounds(tmp_path):
    fakes = Fakes(tmp_path)
    asked = {"stop": False}

    def judge(policy):
        asked["stop"] = True
        return Fakes.judge(policy)

    found = tune.Tuner(SPEC, tmp_path, MEASURED, MEASURED, tune.Budget(rounds=8), make_coach=fakes.coach, judge=judge, should_stop=lambda: asked["stop"], day=DAY).run()
    assert found.stopped == "stopped by you"
    assert len(found.rounds) <= 1


def test_settings_survive_the_page_round_trip():
    settings = tune.Settings().with_value("ranges.thermal", (0.8, 1.2)).with_value("ppo.lr", 2e-3)
    assert tune.Settings.from_json(settings.to_json()) == settings
    assert tune.step(tune.SPACE[0], 1.5e-3, 1) == 2e-3
    assert tune.step(tune.SPACE[0], 4e-3, 1) is None


def test_when_the_cycles_tie_a_cooler_peak_is_the_gain_as_a_share_of_the_heat_budget():
    best = score(360.0, peak_c=59.4)
    assert tune.gain_over(score(360.0, peak_c=58.4), best, 25.0) == pytest.approx(1.0 / 35.0)
    assert tune.gain_over(score(360.0, peak_c=59.1), best, 25.0) < tune.MIN_GAIN
    assert tune.gain_over(score(360.0, peak_c=60.0), best, 25.0) < 0.0
    assert tune.gain_over(score(300.0, peak_c=40.0), best, 25.0) == pytest.approx(-60.0 / 360.0)
