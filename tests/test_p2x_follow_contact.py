import numpy as np
import pytest

from qurie.arm.families import FEETECH_STS
from qurie.arm.guard import FOLD, RUN, Follow, Trip, Watchdog

STEP_S = 0.02
HELD = np.radians([0.0, -14.0, -69.0, 0.0, 0.0, 16.0])


def follow_for(context=RUN):
    return Follow(context, 0.236, push_share=FEETECH_STS.contact_share, full_load=FEETECH_STS.full_load_pct)


def hold(follow, seconds, measured, load):
    found = None
    for index in range(round(seconds / STEP_S)):
        at = index * STEP_S
        follow.sent(at, HELD)
        found = found or follow.check(at, measured, load)
    return found


def test_a_static_hold_at_four_percent_load_never_counts_as_contact():
    assert hold(follow_for(), 5.0, HELD + np.radians([0.3, 1.5, 0.8, 0.2, 0.0, 0.4]), np.array([1.0, 4.0, 4.0, 2.0, 0.5, 1.0])) is None


def test_the_highest_loads_seen_on_the_real_run_do_not_count_while_the_joints_keep_up():
    assert hold(follow_for(), 5.0, HELD + np.radians([0.0, 2.5, 2.7, 1.0, 0.0, 0.5]), np.array([3.6, 18.4, 43.6, 34.0, 2.8, 40.8])) is None


def test_a_joint_held_back_while_pushing_hard_is_contact_within_three_reads():
    follow = follow_for()
    blocked = HELD + np.radians([0, 0, 6.0, 0, 0, 0])
    found = None
    reads = 0
    while found is None:
        follow.sent(reads * STEP_S, HELD)
        found = follow.check(reads * STEP_S, blocked, np.array([2.0, 5.0, 60.0, 3.0, 0.0, 1.0]))
        reads += 1
    assert found.kind == "push" and found.joint == 2
    assert reads == 3


def test_a_joint_held_back_without_load_is_a_stall_after_point_three_seconds():
    follow = follow_for()
    found = None
    at = 0.0
    while found is None:
        follow.sent(at, HELD)
        found = follow.check(at, HELD + np.radians([0, 6.0, 0, 0, 0, 0]), np.full(6, 5.0))
        at += STEP_S
    assert found.kind == "stall" and found.joint == 1
    assert at - STEP_S == pytest.approx(0.3, abs=1e-9)


def test_the_fold_back_context_waits_two_seconds_before_calling_a_lag_stuck():
    follow = Follow(FOLD)
    assert hold(follow, 1.9, HELD + np.radians([0, 0, 9.0, 0, 0, 0]), None) is None
    found = None
    for index in range(round(1.9 / STEP_S), round(2.2 / STEP_S)):
        follow.sent(index * STEP_S, HELD)
        found = found or follow.check(index * STEP_S, HELD + np.radians([0, 0, 9.0, 0, 0, 0]))
    assert found is not None and found.joint == 2


class Arm:
    held = 0

    def hold(self):
        self.held += 1


@pytest.mark.parametrize(
    "kind,reason,words",
    [("off", "off_sim", "Joint 3 is 12° away from the sim"), ("push", "contact", "Joint 3 hit something and pushed at 60% load"), ("stall", "contact", "Joint 3 stalled 12° behind")],
)
def test_each_lapse_holds_the_arm_and_says_why(kind, reason, words):
    from qurie.arm.guard import Lapse

    trips: list[Trip] = []
    arm = Arm()
    watch = Watchdog(arm, trips.append, stop_at_c=60.0)
    watch.arm_run()
    watch.on_lapse(Lapse(kind, 2, 12.0, 0.6))
    assert arm.held == 1
    assert trips[0].reason == reason and trips[0].detail.startswith(words)
