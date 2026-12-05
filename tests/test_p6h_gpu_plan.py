import math

from qurie.learn import cloud
from qurie.learn.coach import LearnPlan
from qurie.learn.ppo import PPOConfig

L40S_CYCLE_S_8192 = 1.93


def test_gpu_plan_updates_like_the_mac_with_more_worlds():
    mac, gpu = LearnPlan(), cloud.GPU_PLAN
    mac_samples, gpu_samples = mac.worlds * mac.episode_cycles, gpu.worlds * gpu.episode_cycles
    assert math.ceil(gpu_samples / cloud.GPU_PPO.minibatch) == math.ceil(mac_samples / PPOConfig().minibatch)
    assert cloud.GPU_PPO.epochs == PPOConfig().epochs
    assert gpu_samples >= 10 * mac_samples
    assert gpu.iterations == mac.iterations and gpu.tests == mac.tests


def test_gpu_plan_fits_the_time_we_promise():
    gpu = cloud.GPU_PLAN
    minutes = gpu.iterations * gpu.episode_cycles * L40S_CYCLE_S_8192 * gpu.worlds / 8192 / 60
    assert 5 <= minutes <= 35
