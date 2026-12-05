import threading
from types import SimpleNamespace

import pytest

from qurie.heat.run import STEP_S
from qurie.server import session


class FrameClock:
    def __init__(self, frame_s: float) -> None:
        self.now = 0.0
        self.frame_s = frame_s

    def monotonic(self) -> float:
        return self.now

    def sleep(self, _seconds: float) -> None:
        self.now += self.frame_s


class CountingHeat:
    def __init__(self, until_s: float) -> None:
        self.until_s = until_s
        self.ticks: list[float] = []

    @property
    def finished(self) -> bool:
        return sum(self.ticks) >= self.until_s

    def tick(self, seconds: float) -> None:
        self.ticks.append(seconds)


def drive(monkeypatch, speed: float, until_s: float) -> tuple[CountingHeat, FrameClock]:
    clock = FrameClock(1 / session.FRAME_HZ)
    monkeypatch.setattr(session, "SIM_SPEED", speed)
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep))
    heat = CountingHeat(until_s)
    room = SimpleNamespace(glide=None, driven=threading.Event(), halt=threading.Event(), job="job", lock=threading.Lock(), changed=lambda force=True: None)
    session.Session._drive_test(room, "job", heat, True)
    return heat, clock


def test_at_real_speed_the_sim_heat_test_moves_in_whole_physics_steps(monkeypatch):
    heat, _ = drive(monkeypatch, 1.0, 10.0)
    for seconds in heat.ticks:
        assert seconds / STEP_S == pytest.approx(round(seconds / STEP_S), abs=1e-6)


def test_at_real_speed_the_sim_heat_test_loses_no_time(monkeypatch):
    heat, clock = drive(monkeypatch, 1.0, 60.0)
    assert sum(heat.ticks) == pytest.approx(clock.now, abs=STEP_S)


def test_sped_up_the_sim_heat_test_still_keeps_pace(monkeypatch):
    heat, clock = drive(monkeypatch, 30.0, 600.0)
    assert sum(heat.ticks) == pytest.approx(clock.now * 30.0, abs=1.0)
