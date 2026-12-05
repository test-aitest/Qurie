import ctypes
import sys

import numpy as np
import pytest

from qurie.sim import task
from qurie.sim.worlds import Ranges, Worlds, sample_worlds

SPEC = task.Spec(minutes=1.0)


def _footprint_bytes() -> int:
    if sys.platform == "darwin":
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        buffer = ctypes.create_string_buffer(512)
        lib.proc_pid_rusage(ctypes.c_int(__import__("os").getpid()), 2, buffer)
        return int.from_bytes(buffer.raw[72:80], "little")
    with open("/proc/self/statm") as file:
        return int(file.read().split()[1]) * 4096


def test_memory_does_not_grow_with_the_number_of_worlds():
    every = sample_worlds(np.random.default_rng(2), 40, Ranges(), SPEC)
    before = _footprint_bytes()
    worlds = Worlds(every, SPEC, threads=2)
    worlds.step(np.zeros((40, 6), np.float32))
    grown = _footprint_bytes() - before
    one_model = worlds.layout.model.nbuffer
    worlds.close()
    assert grown < 8 * one_model


def test_results_do_not_depend_on_the_number_of_threads():
    every = sample_worlds(np.random.default_rng(3), 9, Ranges(), SPEC)
    actions = np.random.default_rng(4).uniform(-1, 1, (2, 9, 6)).astype(np.float32)
    results = []
    for threads in (1, 4):
        worlds = Worlds(every, SPEC, threads=threads)
        worlds.reset()
        steps = [worlds.step(actions[i]) for i in range(2)]
        results.append((np.stack([s.temps_c for s in steps]), np.stack([s.reward for s in steps]), worlds.state.copy()))
        worlds.close()
    for a, b in zip(*results, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("count", [1, 3])
def test_fewer_worlds_than_threads(count):
    every = sample_worlds(np.random.default_rng(5), count, Ranges(), SPEC)
    worlds = Worlds(every, SPEC)
    result = worlds.step(np.zeros((count, 6), np.float32))
    assert result.temps_c.shape == (count, 6)
    worlds.close()
