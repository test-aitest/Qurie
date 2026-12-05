import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

LEVEL = 0.95


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float | None
    high: float | None
    n: int

    @property
    def known(self) -> bool:
        return self.low is not None and self.high is not None

    def line(self, unit: str = "", digits: int = 1) -> str:
        if self.n == 0:
            return "no trials"
        body = f"{self.mean:.{digits}f}"
        spread = f" ± {(self.high - self.low) / 2:.{digits}f}" if self.known else " (one trial, no interval)"
        return f"{body}{spread}{unit} (n={self.n})"


def mean_ci(values) -> Interval:
    data = np.asarray(list(values), float)
    n = len(data)
    if n == 0:
        return Interval(math.nan, None, None, 0)
    mean = float(data.mean())
    if n == 1:
        return Interval(mean, None, None, 1)
    half = float(stats.t.ppf(0.5 + LEVEL / 2, n - 1)) * float(data.std(ddof=1)) / math.sqrt(n)
    return Interval(mean, mean - half, mean + half, n)


def share_ci(hits: int, n: int) -> Interval:
    if n == 0:
        return Interval(math.nan, None, None, 0)
    z = float(stats.norm.ppf(0.5 + LEVEL / 2))
    share = hits / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return Interval(share, max(0.0, centre - half), min(1.0, centre + half), n)


def paired_ci(before, after) -> Interval:
    one, two = np.asarray(list(before), float), np.asarray(list(after), float)
    if len(one) != len(two):
        raise ValueError("Paired trials need the same number of before and after trials")
    return mean_ci(two - one)


def kendall(first, second) -> float:
    a, b = list(first), list(second)
    pairs = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a))]
    if not pairs:
        return math.nan
    return sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i, j in pairs) / len(pairs)
