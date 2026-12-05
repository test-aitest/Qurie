import numpy as np
import pytest

from qurie.sim import task


@pytest.fixture(scope="module")
def layout():
    return task.build()


def _cpu(layout, actions, spec, starts, delays):
    total = round(spec.cycle_s / layout.model.opt.timestep)
    ctrls, welds, marks = [], [], []
    for action, start, delay in zip(actions, starts, delays, strict=True):
        ctrl, weld, mark = task.plan_cycle(layout, task.Choice.from_action(action), spec, start)
        if delay:
            ctrl = np.concatenate([np.tile(start, (delay, 1)), ctrl[:-delay]])
            weld = np.concatenate([np.zeros(delay), weld[:-delay]])
        ctrls.append(ctrl)
        welds.append(weld)
        marks.append((min(mark["grasp"] + delay, total - 1), min(mark["top"] + delay, total - 1)))
    return np.stack(ctrls), np.stack(welds), np.array(marks)


def test_legs_match_plan_cycle_for_many_choices(layout):
    rng = np.random.default_rng(7)
    spec = task.Spec()
    count = 40
    actions = rng.uniform(-1.3, 1.3, (count, 6))
    starts = np.tile(task.UPRIGHT, (count, 1)) + rng.normal(0, 0.05, (count, 6))
    delays = rng.integers(0, 9, count)
    legs = task.plan_legs(layout, actions, spec, starts)
    total = round(spec.cycle_s / layout.model.opt.timestep)
    ctrl, weld = task.legs_control(legs, total, delays)
    want_ctrl, want_weld, want_marks = _cpu(layout, actions, spec, starts, delays)
    assert ctrl.shape == want_ctrl.shape
    np.testing.assert_allclose(ctrl, want_ctrl, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(weld, want_weld)
    np.testing.assert_array_equal(np.minimum(legs.grasp_at + delays, total - 1), want_marks[:, 0])
    np.testing.assert_array_equal(np.minimum(legs.top_at + delays, total - 1), want_marks[:, 1])


def test_legs_cover_the_whole_cycle_in_order(layout):
    spec = task.Spec()
    actions = np.zeros((3, 6))
    legs = task.plan_legs(layout, actions, spec, np.tile(task.UPRIGHT, (3, 1)))
    total = round(spec.cycle_s / layout.model.opt.timestep)
    assert legs.first.shape == (3, len(task.HELD))
    assert (np.diff(legs.first, axis=1) == legs.count[:, :-1]).all()
    assert (legs.first[:, -1] + legs.count[:, -1] <= total).all()
    assert (legs.grasp_at < legs.top_at).all()
