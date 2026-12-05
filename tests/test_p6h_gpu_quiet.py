import numpy as np
import pytest

mjw = pytest.importorskip("mujoco_warp")

from qurie.sim import task
from qurie.sim.gpu import GpuWorlds
from qurie.sim.worlds import Ranges, sample_worlds

SOLVER_LIMITS = mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
BUFFERS = mjw.OverflowType.NEFC | mjw.OverflowType.NARROWPHASE | mjw.OverflowType.BROADPHASE


def test_gpu_keeps_buffer_warnings_and_stops_like_the_cpu_at_the_solver_limit():
    spec = task.Spec(minutes=0.5)
    gpu = GpuWorlds(sample_worlds(np.random.default_rng(0), 2, Ranges(), spec), spec, device="cpu")
    flags = int(gpu.m.opt.warn_overflow)
    assert flags & int(SOLVER_LIMITS) == 0
    assert flags & int(BUFFERS) == int(BUFFERS)
