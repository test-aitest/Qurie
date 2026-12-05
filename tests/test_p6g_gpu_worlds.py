import numpy as np
import pytest

pytest.importorskip("mujoco_warp")

from qurie.sim import task
from qurie.sim.gpu import GpuWorlds
from qurie.sim.worlds import Ranges, Worlds, sample_worlds


def test_gpu_worlds_match_cpu_worlds_over_two_cycles():
    spec = task.Spec()
    worlds = sample_worlds(np.random.default_rng(11), 3, Ranges(), spec)
    cpu = Worlds(worlds, spec, threads=3)
    gpu = GpuWorlds(worlds, spec, device="cpu")
    start = np.array([0, 40, 100])
    warm = np.array([[0.1, 8.0, 9.0, 4.0, 0.1, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.3, 14.0, 17.0, 7.0, 0.2, 9.0]])
    np.testing.assert_allclose(gpu.reset(start, warm), cpu.reset(start, warm), atol=1e-6)
    rng = np.random.default_rng(5)
    for _ in range(2):
        actions = rng.uniform(-0.6, 0.6, (3, 6))
        want = cpu.step(actions)
        got = gpu.step(actions)
        np.testing.assert_array_equal(got.lifted, want.lifted)
        np.testing.assert_array_equal(got.terminated, want.terminated)
        np.testing.assert_allclose(got.temps_c, want.temps_c, atol=0.01)
        np.testing.assert_allclose(got.reward, want.reward, atol=2e-3)
        np.testing.assert_allclose(got.obs, want.obs, atol=1e-3)
    np.testing.assert_allclose(gpu.peak_c, cpu.peak_c, atol=0.01)
    np.testing.assert_array_equal(gpu.cycle, cpu.cycle)
    cpu.close()


def test_gpu_worlds_stop_a_world_at_the_stop_temperature():
    spec = task.Spec(stop_at_c=30.0)
    worlds = sample_worlds(np.random.default_rng(2), 2, Ranges(room_c=(29.0, 29.0)), spec)
    gpu = GpuWorlds(worlds, spec, device="cpu")
    gpu.reset(warm_k=np.full((2, 6), 0.9))
    result = gpu.step(np.zeros((2, 6)))
    assert result.terminated.all()
    assert not gpu.alive.any()
    assert (result.reward < -10).all()
