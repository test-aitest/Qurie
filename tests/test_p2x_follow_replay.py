import json
from pathlib import Path

import numpy as np
import pytest

from qurie.arm.guard import OFF_SIM_DEG, RUN, Follow, servo_window
from qurie.arm.sim_arm import PROFILES, load_profile

LOG = Path(__file__).parent / "data" / "live-201523.jsonl"
STEP_S = 0.02


@pytest.fixture(scope="module")
def motion():
    rows = [json.loads(line) for line in LOG.read_text().splitlines()]
    moving = [row for row in rows if "q" in row]
    times = np.array([row["t"] for row in moving])
    measured = np.radians([row["q"] for row in moving])
    expected = np.radians([row["expect"] for row in moving])
    return times, measured, expected


@pytest.fixture(scope="module")
def window():
    profile = load_profile(PROFILES / "so101.json")
    return servo_window(profile.delay_s, profile.lag_s)


def replay(times, measured, expected, window_s, begin=0, end=None):
    follow = Follow(RUN, window_s)
    worst = 0.0
    for index in range(begin, len(times) if end is None else end):
        follow.sent(times[index], expected[index])
        lapse = follow.check(times[index], measured(index))
        worst = max(worst, float(np.degrees(np.abs(follow.last_off)).max()))
        if lapse is not None:
            return worst, times[index], lapse
    return worst, None, None


def test_the_real_two_minutes_stay_under_the_off_sim_limit_once_aligned_to_the_servo_delay(motion, window):
    times, measured, expected = motion
    assert times[-1] - times[0] >= 119.0
    worst, tripped, _ = replay(times, lambda i: measured[i], expected, window)
    assert tripped is None
    assert worst < 3.0


def test_without_the_delay_the_same_run_would_have_tripped(motion):
    times, measured, expected = motion
    _, tripped, lapse = replay(times, lambda i: measured[i], expected, 0.0)
    assert tripped is not None and lapse.kind == "off"


def test_a_stuck_arm_trips_within_half_a_second_of_the_sim_moving_ten_degrees_away(motion, window):
    times, measured, expected = motion
    delays = []
    for stuck in range(0, len(times) - 200, 25):
        frozen = measured[stuck]
        away = next((j for j in range(stuck, stuck + 150) if np.degrees(np.abs(frozen - expected[j])).max() > OFF_SIM_DEG), None)
        if away is None:
            continue
        _, tripped, lapse = replay(times, lambda i, s=stuck, f=frozen: f if i >= s else measured[i], expected, window, begin=max(0, stuck - 20), end=stuck + 200)
        assert lapse is not None
        delays.append(tripped - times[away])
    assert len(delays) > 100
    assert max(delays) <= 0.5
