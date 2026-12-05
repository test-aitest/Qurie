import mujoco
import numpy as np
import pytest

mjw = pytest.importorskip("mujoco_warp")

from qurie.sim import gpu, so101, task
from qurie.sim.worlds import Ranges, sample_worlds

PRESS = np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
FAST = task.Spec(cycle_s=2.0, minutes=0.5)


def cpu_peak(action: np.ndarray, spec: task.Spec) -> tuple[int, int]:
    layout = task.build(so101.DEFAULT_SERVOS, task.World(cube_kg=spec.cube_kg))
    model = layout.model
    data = mujoco.MjData(model)
    data.qpos[layout.qpos] = task.UPRIGHT
    data.ctrl[:] = task.UPRIGHT
    mujoco.mj_forward(model, data)
    ctrl, weld, _ = task.plan_cycle(layout, task.Choice.from_action(action), spec, task.UPRIGHT)
    rows = contacts = 0
    for step in range(len(ctrl)):
        data.ctrl[:] = ctrl[step]
        data.eq_active[layout.weld] = weld[step]
        mujoco.mj_step(model, data)
        rows, contacts = max(rows, int(data.nefc)), max(contacts, int(data.ncon))
    return rows, contacts


def pressed(worlds: int) -> gpu.GpuWorlds:
    sim = gpu.GpuWorlds(sample_worlds(np.random.default_rng(3), worlds, Ranges(), FAST), FAST, device="cpu")
    sim.step(np.tile(PRESS, (worlds, 1)))
    return sim


def test_the_jaws_pressed_on_the_desk_need_more_rows_than_the_old_gpu_default():
    rows, contacts = cpu_peak(PRESS, FAST)
    assert 64 < rows <= gpu.NJMAX
    assert contacts < gpu.NCONMAX


def test_the_gpu_worlds_keep_every_desk_contact_row():
    sim = pressed(4)
    assert int(sim.d.njmax) == gpu.NJMAX
    assert int(sim.d.naconmax) == gpu.NCONMAX * 4
    assert not (sim.d.overflow.numpy() & int(mjw.OverflowType.NEFC)).any()


def test_the_old_default_drops_rows_in_the_same_worlds(monkeypatch):
    monkeypatch.setattr(gpu, "NJMAX", 64)
    sim = pressed(4)
    assert (sim.d.overflow.numpy() & int(mjw.OverflowType.NEFC)).any()
