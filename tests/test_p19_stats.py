import math

import pytest

from qurie.learn import realistic, stats


def test_a_mean_interval_uses_student_t():
    found = stats.mean_ci([1.0, 2.0, 3.0, 4.0])
    assert found.mean == 2.5
    assert found.high - 2.5 == pytest.approx(3.182446 * math.sqrt(5.0 / 3.0) / 2.0, rel=1e-5)
    assert stats.mean_ci([7.0]).known is False
    assert stats.mean_ci([]).n == 0
    assert stats.mean_ci([5.0] * 10).low == 5.0


def test_a_share_interval_is_wilson_and_honest_for_small_n():
    two = stats.share_ci(2, 2)
    assert two.mean == 1.0 and two.high == 1.0 and two.low == pytest.approx(0.342, abs=1e-3)
    many = stats.share_ci(990, 1000)
    assert many.low == pytest.approx(0.9817, abs=1e-3) and many.high == pytest.approx(0.9946, abs=1e-3)


def test_a_paired_interval_is_the_interval_of_the_differences():
    found = stats.paired_ci([10.0, 12.0, 11.0], [12.0, 15.0, 12.0])
    assert found.mean == pytest.approx(2.0)
    assert found == stats.mean_ci([2.0, 3.0, 1.0])
    with pytest.raises(ValueError):
        stats.paired_ci([1.0], [1.0, 2.0])


def test_kendall_tau_agrees_on_the_same_order():
    assert stats.kendall([0, 1], [0, 1]) == 1.0
    assert stats.kendall([0, 1], [1, 0]) == -1.0
    assert stats.kendall([3, 1, 2], [3, 1, 2]) == 1.0
    assert math.isnan(stats.kendall([1], [1]))


def test_the_same_numbers_give_the_same_report():
    trials = [realistic.Trial("before" if n % 2 else "after", n, 23.0, (23.0,) * 6, 300.0 + n, True, False, None, 60.0, 50.0 + n, "elbow_flex") for n in range(1, 9)]
    one = realistic.real_report(trials).to_json()
    two = realistic.real_report(list(reversed(trials))[::-1]).to_json()
    assert one == two
