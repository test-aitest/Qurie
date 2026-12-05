import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

HEAD = "Learning did not start."
PAUSED = "Cloud learning is paused for now."
METER_S = 5.0
HOUR_S = 3600.0


@dataclass(frozen=True)
class Rates:
    gpu: str
    cpus: int
    learn_cpus: float
    learn_usd_hour: float
    check_usd_hour: float
    learn_s: float
    check_s: float

    def hourly(self, part: str) -> float:
        return {"learn": self.learn_usd_hour, "check": self.check_usd_hour}[part]

    def usd(self, learn_s: float, check_s: float) -> float:
        return (learn_s * self.learn_usd_hour + check_s * self.check_usd_hour) / HOUR_S


@dataclass(frozen=True)
class Limits:
    budget_usd: float | None = None
    month_usd: float | None = None


def open_limits(budget_usd: float, month_usd: float) -> Limits:
    return Limits(budget_usd=budget_usd, month_usd=month_usd or None)


def month_of(at: float) -> str:
    return time.strftime("%Y-%m", time.gmtime(at))


class Usage:
    def __init__(self, path: Path | None):
        self.path = path
        self.lock = threading.Lock()
        self.people: dict[str, dict[str, float]] = {}
        self.months: dict[str, float] = {}
        self.tasks: list[list[float]] = []
        if path is not None and path.is_file():
            body = json.loads(path.read_text())
            self.people = body.get("people", {})
            self.months = body.get("months", {})
            self.tasks = body.get("tasks", [])

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        draft = self.path.with_suffix(".tmp")
        draft.write_text(json.dumps({"people": self.people, "months": self.months, "tasks": self.tasks}))
        os.replace(draft, self.path)

    def charge(self, person: str, seconds: float, usd: float, at: float | None = None) -> None:
        with self.lock:
            spent = self.people.setdefault(person, {"seconds": 0.0, "usd": 0.0})
            spent["seconds"] += seconds
            spent["usd"] += usd
            month = month_of(time.time() if at is None else at)
            self.months[month] = self.months.get(month, 0.0) + usd
            self._save()

    def measured(self, learn_s: float, check_s: float) -> None:
        with self.lock:
            self.tasks.append([learn_s, check_s])
            self._save()

    def spent(self, person: str) -> tuple[float, float]:
        with self.lock:
            spent = self.people.get(person, {})
            return spent.get("seconds", 0.0), spent.get("usd", 0.0)

    def month(self, at: float | None = None) -> float:
        with self.lock:
            return self.months.get(month_of(time.time() if at is None else at), 0.0)

    def average(self) -> tuple[float, float] | None:
        with self.lock:
            if not self.tasks:
                return None
            count = len(self.tasks)
            return sum(learn for learn, _ in self.tasks) / count, sum(check for _, check in self.tasks) / count


@dataclass(frozen=True)
class Refusal:
    kind: str
    text: str
    why: str


def dollars(value: float) -> str:
    return f"${value:,.2f}"


def _cents(value: float) -> int:
    return round(value * 100)


def task_cap(cap_usd: float, spent_usd: float, need_usd: float) -> Refusal | None:
    left = max(0.0, cap_usd - spent_usd)
    if _cents(left) >= _cents(need_usd):
        return None
    return Refusal("task", f"This task needs about {dollars(need_usd)} of cloud time and {dollars(left)} of its {dollars(cap_usd)} is left.", "The cap for each task, set with QURIE_TASK_BUDGET_USD.")


class Quota:
    def __init__(self, person: str, limits: Limits, usage: Usage, rates: Rates | None = None):
        self.person = person
        self.limits = limits
        self.usage = usage
        self.rates = rates

    @classmethod
    def unlimited(cls) -> "Quota":
        return cls("local", Limits(), Usage(None))

    def spent(self, seconds: float, part: str) -> None:
        if seconds > 0 and self.rates is not None:
            self.usage.charge(self.person, seconds, seconds * self.rates.hourly(part) / HOUR_S)

    def measured(self, learn_s: float, check_s: float) -> None:
        if self.rates is not None and learn_s > 0 and check_s > 0:
            self.usage.measured(learn_s, check_s)

    def estimate(self) -> tuple[float, float]:
        return self.usage.average() or (self.rates.learn_s, self.rates.check_s)

    def left(self) -> float | None:
        budget = self.limits.budget_usd
        return None if budget is None else max(0.0, budget - self.usage.spent(self.person)[1])

    def need(self, learned: float = 0.0) -> float:
        learn_s, check_s = self.estimate()
        return self.rates.usd(learn_s * (1.0 - min(1.0, max(0.0, learned))), check_s)

    def check(self, learned: float = 0.0) -> Refusal | None:
        if self.rates is None:
            return None
        need = self.need(learned)
        left = self.left()
        if left is not None and _cents(left) < _cents(need):
            text = f"This task needs about {dollars(need)} of cloud time and {dollars(left)} is left."
            return Refusal("budget", text, f"{dollars(self.limits.budget_usd)} for each visitor, set with QURIE_BUDGET_USD.")
        cap = self.limits.month_usd
        month = self.usage.month()
        if cap is not None and month + need > cap:
            return Refusal("month", PAUSED, f"{dollars(month)} of {dollars(cap)} used this month, set with QURIE_MONTH_USD.")
        return None

    def summary(self) -> dict | None:
        if self.rates is None or self.limits.budget_usd is None:
            return None
        seconds, usd = self.usage.spent(self.person)
        learn_s, check_s = self.estimate()
        return {
            "budget_usd": self.limits.budget_usd,
            "used_usd": round(usd, 4),
            "used_s": round(seconds),
            "left_usd": round(self.left(), 4),
            "task_usd": round(self.rates.usd(learn_s, check_s), 4),
            "task_s": round(learn_s + check_s),
            "gpu": self.rates.gpu,
            "cpus": self.rates.cpus,
            "learn_cpus": self.rates.learn_cpus,
            "learn_usd_hour": round(self.rates.learn_usd_hour, 4),
            "check_usd_hour": round(self.rates.check_usd_hour, 4),
        }


class Meter:
    def __init__(self, quota: Quota, part: str, step_s: float = METER_S):
        self.quota = quota
        self.part = part
        self.step_s = step_s
        self.lock = threading.Lock()
        self.last = time.monotonic()
        self.seconds = 0.0

    def tick(self, final: bool = False) -> None:
        with self.lock:
            now = time.monotonic()
            if final or now - self.last >= self.step_s:
                self.quota.spent(now - self.last, self.part)
                self.seconds += now - self.last
                self.last = now
