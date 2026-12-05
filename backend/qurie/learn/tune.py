import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch

from qurie.brain import notes, recall
from qurie.brain.pages import Brain, Page
from qurie.learn import realistic
from qurie.learn.cloud import GPU_PLAN, GPU_PPO, RATES, CloudCoach
from qurie.learn.coach import Coach, Event, LearnPlan, LearnState
from qurie.learn.ppo import Policy, PPOConfig
from qurie.sim import so101, task
from qurie.sim.worlds import Ranges

MIN_GAIN = 0.02
STALL_ROUNDS = 3
TIE_CYCLES = 0.5
COOLER_C = 0.5
LEARN_SHARE = 0.9
BY = "Qurie tuner"
GROUPS = ("plan", "ppo", "ranges")
CLOUD_ROUND_USD = round(RATES.learn_usd_hour * RATES.learn_s / 3600 + RATES.check_usd_hour * RATES.check_s / 3600, 2)
SIDES = {"generic": "generic heat values", "measured": "measured heat values"}
FINAL = "final round on the cloud GPU"
MONEY = "the cloud budget for this task is used up"


def ranges_from(data: dict) -> Ranges:
    return Ranges(**{key: tuple(value) if isinstance(value, list | tuple) else value for key, value in data.items()})


@dataclass(frozen=True)
class Settings:
    plan: LearnPlan = LearnPlan()
    ppo: PPOConfig = PPOConfig()
    ranges: Ranges = Ranges()

    def get(self, name: str):
        group, key = name.split(".")
        return getattr(getattr(self, group), key)

    def with_value(self, name: str, value) -> "Settings":
        group, key = name.split(".")
        return replace(self, **{group: replace(getattr(self, group), **{key: value})})

    def to_json(self) -> dict:
        return {group: asdict(getattr(self, group)) for group in GROUPS}

    @classmethod
    def from_json(cls, data: dict) -> "Settings":
        return cls(LearnPlan(**data["plan"]), PPOConfig(**data["ppo"]), ranges_from(data["ranges"]))

    def key(self) -> str:
        return json.dumps(self.to_json(), sort_keys=True)

    @property
    def learn_cycles(self) -> int:
        return self.plan.iterations * self.plan.worlds * self.plan.episode_cycles


@dataclass(frozen=True)
class Knob:
    name: str
    label: str
    values: tuple


SPACE = (
    Knob("ppo.lr", "learning rate", (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3)),
    Knob("plan.iterations", "learning rounds", (30, 60, 90, 120, 180)),
    Knob("ppo.entropy_coef", "exploration bonus", (0.0, 0.001, 0.003, 0.01)),
    Knob("plan.episode_cycles", "cycles per episode", (15, 30, 60, 120)),
    Knob("plan.worlds", "worlds per round", (32, 64, 128, 256)),
    Knob("ppo.init_log_std", "starting spread", (-1.5, -1.0, -0.5, 0.0)),
    Knob("ranges.thermal", "heat value spread", ((1.0, 1.0), (0.95, 1.05), (0.9, 1.1), (0.8, 1.2), (0.7, 1.3))),
    Knob("ranges.warm_c", "start temperature spread", ((0.0, 0.0), (0.0, 7.5), (0.0, 15.0), (0.0, 20.0))),
    Knob("ranges.room_c", "room spread", ((22.0, 28.0), (20.0, 32.0), (16.0, 36.0))),
)


def rank(value) -> float:
    if isinstance(value, tuple | list):
        return float(value[-1]) - float(value[0])
    return float(value)


def step(knob: Knob, value, direction: int):
    here = rank(value)
    if direction > 0:
        found = [v for v in knob.values if rank(v) > here]
        return min(found, key=rank) if found else None
    found = [v for v in knob.values if rank(v) < here]
    return max(found, key=rank) if found else None


@dataclass(frozen=True)
class Move:
    knob: Knob
    direction: int


def _show(value) -> str:
    if isinstance(value, tuple | list):
        return "–".join(f"{float(v):g}" for v in value)
    return f"{value:g}"


@dataclass(frozen=True)
class Budget:
    rounds: int = 8
    learn_cycles: int = 0
    usd: float | None = None


@dataclass(frozen=True)
class Prior:
    settings: Settings
    job: str
    score: dict
    policy_path: str = ""
    verified: tuple[tuple[str, str, str], ...] = ()
    refuted: tuple[tuple[str, str, str], ...] = ()
    round: int = 0
    day: str = ""


@dataclass(frozen=True)
class Plan:
    settings: Settings
    change: str
    why: str
    knob: str = ""
    was: object = None
    now: object = None
    where: str = "local"
    move: Move | None = None
    final: bool = False


@dataclass
class Round:
    side: str
    number: int
    settings: Settings
    change: str
    why: str
    knob: str
    was: object
    now: object
    score: realistic.Score
    gain: float
    best: bool
    policy_path: str
    learned: dict
    where: str = "local"
    job: str = ""

    def to_json(self) -> dict:
        return {
            "side": self.side,
            "round": self.number,
            "where": self.where,
            "change": self.change,
            "why": self.why,
            "knob": self.knob,
            "was": self.was,
            "now": self.now,
            "gain": round(self.gain, 4),
            "best": self.best,
            "policy": self.policy_path,
            "learned": self.learned,
            "job": self.job,
            "settings": self.settings.to_json(),
            "score": asdict(self.score),
        }


@dataclass
class Search:
    side: str
    heat_source: str
    budget: Budget
    rounds: list[Round] = field(default_factory=list)
    best: Round | None = None
    stopped: str = ""
    prior: str = ""

    @property
    def learn_cycles(self) -> int:
        return sum(r.settings.learn_cycles for r in self.rounds)


MakeCoach = Callable[[task.Spec, Path, Settings, tuple[so101.ServoThermal, ...], Event, Callable[[], bool]], Coach]
Judge = Callable[[Policy], realistic.Score | None]


def local_coach(spec: task.Spec, home: Path, settings: Settings, servos: tuple[so101.ServoThermal, ...], on_event: Event, should_stop: Callable[[], bool]) -> Coach:
    return Coach(spec, home, settings.plan, servos, settings.ppo, on_event, should_stop, settings.ranges)


def cloud_coach(spec: task.Spec, home: Path, settings: Settings, servos: tuple[so101.ServoThermal, ...], on_event: Event, should_stop: Callable[[], bool]) -> Coach:
    return CloudCoach(spec, home, settings.plan, servos, settings.ppo, on_event, should_stop, ranges=settings.ranges)


def cloud_settings(settings: Settings) -> Settings:
    return replace(settings, plan=replace(settings.plan, worlds=GPU_PLAN.worlds, episode_cycles=GPU_PLAN.episode_cycles), ppo=replace(settings.ppo, minibatch=GPU_PPO.minibatch))


def cloud_cost(settings: Settings) -> float:
    return round(CLOUD_ROUND_USD * settings.plan.iterations / GPU_PLAN.iterations, 2)


def motion(spec: task.Spec) -> str:
    return "carry" if spec.carry else "pick"


def _job_name(slug: str) -> str:
    return slug.split("/", 1)[1]


def remember(brain: Brain, robot: str, spec: task.Spec, done: Round, run: str, heat_source: str, day: str, arm: str = "") -> str:
    score = done.score
    outcome = "passed" if score.passed else "failed"
    slug = notes.job(brain, robot, spec, f"{run}-{done.side}-{done.number}", day, outcome)
    page = brain.read(slug)
    page.meta["title"] = f"Tuning round {done.number}, {SIDES.get(done.side, done.side)}"
    page.meta["tune"] = {"run": run, "side": done.side, "round": done.number, "where": done.where, "heat_source": heat_source, "arm": arm, "motion": motion(spec), "settings": done.settings.to_json(), "score": asdict(score), "policy": done.policy_path, "best": done.best}
    page.summary = f"{notes.describe(notes.numbers(spec))}. Tuning round {done.number} with {SIDES.get(done.side, done.side)} ({heat_source}).\n{done.change}, {done.why}.\nRealistic check: {score.line()}."
    brain.write(page)
    if not done.knob:
        return slug
    name = _job_name(slug)
    finding = f"findings/{name}"
    joint = f"joints/{robot.split('/', 1)[1]}/{score.peak_joint}"
    helped = done.gain >= MIN_GAIN
    brain.write(
        Page(
            finding,
            {"type": "finding", "title": f"What tuning round {done.number} showed", "date": day, "job": [slug], "joint": [joint], "status": "proposed", "by": BY},
            f"{done.change} changed the realistic score by {done.gain:+.1%}: {score.line()}.",
        )
    )
    fix = f"fixes/{name}"
    brain.write(
        Page(
            fix,
            {
                "type": "fix",
                "title": done.change,
                "date": day,
                "finding": [finding],
                "joint": [],
                "status": "proposed",
                "by": BY,
                "tune": {"knob": done.knob, "was": done.was, "now": done.now, "side": done.side, "heat_source": heat_source, "robot": robot},
            },
            f"{done.change}, {done.why}.",
        )
    )
    notes.settle(brain, fix, slug, held=helped, day=day)
    return slug


def _key(value) -> str:
    return json.dumps(value, sort_keys=True)


def recall_prior(brain: Brain, robot: str, spec: task.Spec, side: str, heat_source: str | None = None, arm: str | None = None) -> Prior | None:
    now = notes.numbers(spec)
    near: list[tuple[float, float, Page]] = []
    for page in brain.each("job"):
        tune = page.meta.get("tune")
        if not tune or page.meta.get("robot") != [robot] or tune.get("side") != side or heat_source not in (None, tune.get("heat_source")) or arm not in (None, tune.get("arm", "")) or tune.get("motion", "pick") != motion(spec):
            continue
        distance = recall._distance(now, {knob: page.meta[knob] for knob in notes.KNOBS})
        if distance is not None:
            near.append((distance, -tune["score"]["cycles"], page))
    if not near:
        return None
    _, _, best = min(near, key=lambda item: (item[0], item[1], item[2].slug))
    jobs = {page.slug for _, _, page in near}
    verified, refuted = [], []
    for page in brain.each("fix"):
        tune = page.meta.get("tune")
        if not tune or tune.get("robot") != robot or tune.get("side") != side:
            continue
        line = (tune["knob"], _key(tune["was"]), _key(tune["now"]))
        if jobs & set(page.meta.get("verified_by", [])):
            verified.append(line)
        elif jobs & set(page.meta.get("refuted_by", [])):
            refuted.append(line)
    tune = best.meta["tune"]
    return Prior(Settings.from_json(tune["settings"]), best.slug, tune["score"], tune.get("policy", ""), tuple(sorted(set(verified))), tuple(sorted(set(refuted))), tune["round"], best.meta.get("date", ""))


class Tuner:
    def __init__(
        self,
        spec: task.Spec,
        home: Path,
        robot: realistic.RealArm,
        heat: realistic.RealArm,
        budget: Budget = Budget(),
        side: str = "measured",
        run: str = "tune",
        brain: Brain | None = None,
        day: str = "",
        base: Settings = Settings(),
        prior: Prior | None = None,
        space: tuple[Knob, ...] = SPACE,
        make_coach: MakeCoach = local_coach,
        judge: Judge | None = None,
        check: realistic.RealCheck = realistic.RealCheck(),
        on_event: Event | None = None,
        should_stop: Callable[[], bool] | None = None,
        share: tuple[int, int] = (0, 1),
        where: str = "local",
        spent: Callable[[], float] | None = None,
    ):
        self.spec = spec
        self.home = Path(home)
        self.robot = robot
        self.heat = heat
        self.budget = budget
        self.side = side
        self.run_id = run
        self.brain = brain
        self.day = day
        self.base = base
        self.prior = prior
        self.space = space
        self.make_coach = make_coach
        self.judge = judge or (lambda policy: realistic.evaluate(policy, spec, robot, check, self.should_stop))
        self.room_c = sum(check.room_c) / 2.0
        self.on_event = on_event or (lambda kind, data: None)
        self.should_stop = should_stop or (lambda: False)
        self.share = share
        self.where = where
        self.spent = spent or (lambda: 0.0)
        self.search = Search(side, heat.heat_source, budget, prior=prior.job if prior else "")
        self.tried: set[str] = set()
        self.helped: Move | None = None
        self.helped_in = 0
        self.reason = ""

    def _emit(self, kind: str, line: str, **data) -> None:
        self.on_event(kind, {"side": self.side, "line": line, **data})

    def progress(self, inside: float) -> None:
        done = len(self.search.rounds)
        side = min(1.0, (done + inside) / max(1, self.budget.rounds))
        index, count = self.share
        self.on_event("tune.progress", {"side": self.side, "round": done + 1, "inside": inside, "progress": round((index + side) / count, 4)})

    def _moves(self) -> list[tuple[Move, str]]:
        order: list[tuple[Move, str]] = []
        if self.helped is not None:
            word = "raising" if self.helped.direction > 0 else "lowering"
            order.append((self.helped, f"because {word} it helped in round {self.helped_in}"))
        if self.prior is not None:
            for name, was, now in self.prior.verified:
                knob = next((k for k in self.space if k.name == name), None)
                if knob is not None:
                    direction = 1 if rank(json.loads(now)) > rank(json.loads(was)) else -1
                    order.append((Move(knob, direction), "because it helped before on this arm"))
        order += [(Move(knob, direction), "next in the search order") for knob in self.space for direction in (1, -1)]
        return order

    def _next(self) -> tuple[Settings, Move, object, object, str] | None:
        best = self.search.best.settings
        refuted = set(self.prior.refuted) if self.prior else set()
        for move, why in self._moves():
            was = best.get(move.knob.name)
            now = step(move.knob, was, move.direction)
            if now is None:
                continue
            candidate = best.with_value(move.knob.name, now)
            if candidate.key() in self.tried or (move.knob.name, _key(was), _key(now)) in refuted:
                continue
            return candidate, move, was, now, why
        return None

    def _first(self) -> tuple[Settings, str]:
        if self.prior is not None:
            return self.prior.settings, "starting from the best settings on this arm before"
        return self.base, "starting from the default learning settings"

    def _budget_left(self, settings: Settings) -> str:
        if len(self.search.rounds) >= self.budget.rounds:
            return f"the budget of {self.budget.rounds} rounds is used up"
        if self.budget.learn_cycles and self.search.learn_cycles + settings.learn_cycles > self.budget.learn_cycles:
            return "the learning budget is used up"
        spent = self.spent()
        if self.budget.usd is not None and self.search.rounds and spent + spent / len(self.search.rounds) > self.budget.usd:
            return MONEY
        return ""

    def start(self) -> None:
        start = f"Tuning with {SIDES.get(self.side, self.side)} ({self.heat.heat_source}): up to {self.budget.rounds} rounds, stopping after {STALL_ROUNDS} rounds under {MIN_GAIN:.0%} better."
        if self.prior is not None:
            start += f" Starting from {self.prior.job}."
        self._emit("tune.start", start, budget=asdict(self.budget), prior=self.search.prior, heat_source=self.heat.heat_source)

    def plan(self) -> Plan | None:
        if not self.search.rounds:
            settings, why = self._first()
            self.reason = self._budget_left(settings)
            return None if self.reason else Plan(settings, "first round", why, where=self.where)
        if self._stalled():
            self.reason = f"{STALL_ROUNDS} rounds in a row improved by less than {MIN_GAIN:.0%}"
            return None
        found = self._next()
        if found is None:
            self.reason = "no untried change is left"
            return None
        settings, move, was, now, why = found
        self.reason = self._budget_left(settings)
        if self.reason:
            return None
        return Plan(settings, f"{move.knob.label} {_show(was)} → {_show(now)}", why, move.knob.name, was, now, self.where, move)

    def begin(self, plan: Plan) -> None:
        number = len(self.search.rounds) + 1
        head = f"Final round on the cloud GPU, {SIDES.get(self.side, self.side)}" if plan.final else f"Round {number} of {self.budget.rounds}, {SIDES.get(self.side, self.side)}"
        self._emit("tune.round", f"{head}: {plan.change}, {plan.why}.", round=number, change=plan.change, why=plan.why, knob=plan.knob, where=plan.where, final=plan.final, settings=plan.settings.to_json())
        self.progress(0.0)

    def learning(self, plan: Plan) -> Settings:
        return replace(plan.settings, ranges=self.heat.learn_ranges(plan.settings.ranges))

    def warm(self, plan: Plan) -> dict | None:
        if plan.final or self.prior is None or not self.prior.policy_path or not Path(self.prior.policy_path).is_file():
            return None
        return torch.load(self.prior.policy_path, map_location="cpu", weights_only=False)["state_dict"]

    def _learn(self, plan: Plan, make_coach: MakeCoach) -> tuple[Policy, str, dict] | None:
        def forward(kind: str, data: dict) -> None:
            if kind == "learn.progress":
                self.progress(LEARN_SHARE * float(data.get("progress", 0.0)))
            self.on_event(kind, data)

        coach = make_coach(self.spec, self.home, self.learning(plan), self.heat.servos, forward, self.should_stop)
        try:
            warm = self.warm(plan)
            if warm is not None:
                coach.trainer.policy.load_state_dict(warm)
            state: LearnState = coach.run()
            if self.should_stop():
                return None
            return outcome(coach, state)
        finally:
            coach.close()

    def learned(self, plan: Plan, policy: Policy, path: str, info: dict) -> Round | None:
        number = len(self.search.rounds) + 1
        self.progress(LEARN_SHARE)
        score = self.judge(policy)
        if score is None:
            return None
        best = self.search.best
        gain = 0.0 if best is None else gain_over(score, best.score, self.room_c)
        better = best is None or _better(score, best.score)
        done = Round(self.side, number, plan.settings, plan.change, plan.why, plan.knob, plan.was, plan.now, score, gain, better, path, info, plan.where)
        if self.brain is not None:
            done.job = remember(self.brain, self.robot.robot, self.spec, done, self.run_id, self.heat.heat_source, self.day, self.robot.fingerprint)
        self.search.rounds.append(done)
        self.tried.add(plan.settings.key())
        if better:
            self.search.best = done
        lead = self.search.best.score
        note = "new best" if better and best is not None else ("first result" if best is None else f"best stays round {self.search.best.number}")
        self._emit("tune.result", f"Round {number}: {score.line()} ({gain:+.1%}, {note}).", round=number, score=asdict(score), gain=gain, best=better, best_cycles=lead.cycles, job=done.job, policy=path, settings=plan.settings.to_json(), change=plan.change, where=plan.where, final=plan.final)
        self.progress(0.0)
        if plan.move is not None:
            if done.gain >= MIN_GAIN:
                self.helped, self.helped_in = plan.move, done.number
            elif self.helped == plan.move:
                self.helped = None
        return done

    def _round(self, plan: Plan, make_coach: MakeCoach) -> Round | None:
        self.begin(plan)
        learned = self._learn(plan, make_coach)
        return None if learned is None else self.learned(plan, *learned)

    def _stalled(self) -> bool:
        rounds = self.search.rounds[1:]
        return len(rounds) >= STALL_ROUNDS and all(r.gain < MIN_GAIN for r in rounds[-STALL_ROUNDS:])

    def finish(self, reason: str) -> Search:
        self.search.stopped = reason
        best = self.search.best
        tail = f" Best is round {best.number}: {best.score.line()}." if best else ""
        self._emit("tune.done", f"Stopped tuning with {SIDES.get(self.side, self.side)} after {len(self.search.rounds)} rounds: {reason}.{tail}", rounds=len(self.search.rounds), reason=reason, best=best.to_json() if best else None)
        return self.search

    def run(self) -> Search:
        self.start()
        while True:
            plan = self.plan()
            if plan is None:
                return self.finish(self.reason)
            if self.should_stop() or self._round(plan, self.make_coach) is None:
                return self.finish("stopped by you")

    def final_plan(self, budget_usd: float) -> Plan | None:
        best = self.search.best
        if best is None:
            raise ValueError("Tune locally before the final cloud round")
        settings = cloud_settings(best.settings)
        cost = cloud_cost(settings)
        if cost > budget_usd:
            self._emit("tune.refused", f"The cloud round would cost about ${cost:.2f}, more than the ${budget_usd:.2f} left.", cost_usd=cost, budget_usd=budget_usd)
            return None
        return Plan(settings, FINAL, f"with the best settings from round {best.number}, about ${cost:.2f}", where="cloud", final=True)

    def final(self, budget_usd: float, make_coach: MakeCoach = cloud_coach) -> Round | None:
        plan = self.final_plan(budget_usd)
        return None if plan is None else self._round(plan, make_coach)


def outcome(coach: Coach, state: LearnState) -> tuple[Policy, str, dict]:
    path = state.policy_path or coach.save()[0]
    return coach.trainer.policy, path, {"iterations": state.iteration, "paused": state.paused, "seconds": round(state.elapsed_s, 1)}


def gain_over(score: realistic.Score, best: realistic.Score, room_c: float) -> float:
    if abs(score.value - best.value) <= TIE_CYCLES:
        return (best.peak_c - score.peak_c) / max(score.stop_c - room_c, 1.0)
    if best.value <= 0:
        return 1.0 if score.value > 0 else 0.0
    return (score.value - best.value) / best.value


def _better(score: realistic.Score, best: realistic.Score) -> bool:
    if score.value > best.value + TIE_CYCLES:
        return True
    return abs(score.value - best.value) <= TIE_CYCLES and score.peak_c < best.peak_c - COOLER_C


@dataclass
class Comparison:
    budget: Budget
    sides: dict[str, Search]
    paired: realistic.PairedReport | None = None

    def line(self) -> str:
        parts = [f"{SIDES.get(side, side)}: {search.best.score.cycles:.0f} cycles, peak {search.best.score.peak_c:.1f} °C" for side, search in self.sides.items() if search.best]
        return "; ".join(parts) + "."


def compare(
    spec: task.Spec,
    home: Path,
    robot: realistic.RealArm,
    budget: Budget = Budget(),
    run: str = "compare",
    brain: Brain | None = None,
    day: str = "",
    base: Settings = Settings(),
    priors: dict[str, Prior | None] | None = None,
    make_coach: MakeCoach = local_coach,
    judge: Judge | None = None,
    check: realistic.RealCheck = realistic.RealCheck(),
    on_event: Event | None = None,
    should_stop: Callable[[], bool] | None = None,
    space: tuple[Knob, ...] = SPACE,
    report: Callable[[Search, Search], realistic.PairedReport | None] | None = None,
    folder: Path | None = None,
) -> Comparison:
    def matched(before: Search, after: Search) -> realistic.PairedReport | None:
        return realistic.compare_policies(realistic.load_policy(Path(before.best.policy_path)), realistic.load_policy(Path(after.best.policy_path)), spec, robot, check, should_stop)

    heats = {"generic": robot.generic(), "measured": robot}
    tuners = {
        side: Tuner(spec, home, robot, heat, budget, side, run, brain, day, base, (priors or {}).get(side), space, make_coach, judge, check, on_event, should_stop, (index, len(heats)))
        for index, (side, heat) in enumerate(heats.items())
    }
    result = Comparison(budget, {})
    for side, tuner in tuners.items():
        result.sides[side] = tuner.run()
        if should_stop is not None and should_stop():
            break
    if all(s.best is not None for s in result.sides.values()) and len(result.sides) == 2:
        result.paired = (report or matched)(result.sides["generic"], result.sides["measured"])
        if result.paired is not None and folder is not None:
            labels = {"before": f"generic heat values, round {result.sides['generic'].best.number}", "after": f"{robot.heat_source} heat values, round {result.sides['measured'].best.number}"}
            data = realistic.comparison_data(spec, robot, result.paired, labels)
            data["search"] = {side: {"budget": asdict(s.budget), "rounds": len(s.rounds), "stopped": s.stopped, "best": s.best.to_json()} for side, s in result.sides.items()}
            realistic.write_comparison(folder, data)
    return result
