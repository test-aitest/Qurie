import base64
import io
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class PPOConfig:
    hidden: int = 64
    lr: float = 1e-3
    gamma: float = 0.98
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch: int = 1024
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    init_log_std: float = -0.5
    reward_scale: float = 0.1


def _mlp(inputs: int, hidden: int, outputs: int, last_gain: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, outputs))
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, gain=last_gain)
    return net


class Policy(nn.Module):
    def __init__(self, obs_size: int, action_size: int, config: PPOConfig):
        super().__init__()
        self.mean = _mlp(obs_size, config.hidden, action_size, 0.01)
        self.value = _mlp(obs_size, config.hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((action_size,), config.init_log_std))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp())

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.log_std.device)
        dist = self.dist(tensor)
        action = dist.mean if deterministic else dist.sample()
        return action.cpu().numpy(), dist.log_prob(action).sum(-1).cpu().numpy(), self.value(tensor).squeeze(-1).cpu().numpy()

    @torch.no_grad()
    def values(self, obs: np.ndarray) -> np.ndarray:
        return self.value(torch.as_tensor(obs, dtype=torch.float32, device=self.log_std.device)).squeeze(-1).cpu().numpy()

    def weights(self) -> dict[str, torch.Tensor]:
        return {key: value.detach().cpu() for key, value in self.state_dict().items()}


@dataclass
class Batch:
    obs: np.ndarray
    actions: np.ndarray
    logp: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    next_values: np.ndarray
    valid: np.ndarray


def advantages(batch: Batch, config: PPOConfig) -> tuple[np.ndarray, np.ndarray]:
    steps = batch.rewards.shape[0]
    adv = np.zeros_like(batch.rewards)
    running = np.zeros(batch.rewards.shape[1])
    for t in reversed(range(steps)):
        ends = batch.terminated[t] | batch.truncated[t] | ~batch.valid[t]
        boot = np.where(batch.terminated[t], 0.0, batch.next_values[t])
        delta = batch.rewards[t] * config.reward_scale + config.gamma * boot - batch.values[t]
        running = delta + config.gamma * config.lam * np.where(ends, 0.0, running)
        adv[t] = np.where(batch.valid[t], running, 0.0)
    return adv, adv + batch.values


class Trainer:
    def __init__(self, obs_size: int, action_size: int, config: PPOConfig = PPOConfig(), seed: int = 0, device: str = "cpu"):
        torch.manual_seed(seed)
        self.config = config
        self.device = torch.device(device)
        self.policy = Policy(obs_size, action_size, config).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr, eps=1e-5)
        self.generator = torch.Generator().manual_seed(seed)

    def update(self, batch: Batch) -> dict:
        adv, returns = advantages(batch, self.config)
        mask = batch.valid.reshape(-1)
        device = self.device
        obs = torch.as_tensor(batch.obs.reshape(-1, batch.obs.shape[-1])[mask], device=device)
        actions = torch.as_tensor(batch.actions.reshape(-1, batch.actions.shape[-1])[mask], dtype=torch.float32, device=device)
        old_logp = torch.as_tensor(batch.logp.reshape(-1)[mask], dtype=torch.float32, device=device)
        adv_t = torch.as_tensor(adv.reshape(-1)[mask], dtype=torch.float32, device=device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.as_tensor(returns.reshape(-1)[mask], dtype=torch.float32, device=device)
        size = obs.shape[0]
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0, "samples": int(size)}
        count = 0
        for _ in range(self.config.epochs):
            order = torch.randperm(size, generator=self.generator)
            for start in range(0, size, self.config.minibatch):
                pick = order[start : start + self.config.minibatch].to(device)
                dist = self.policy.dist(obs[pick])
                logp = dist.log_prob(actions[pick]).sum(-1)
                ratio = (logp - old_logp[pick]).exp()
                surrogate = torch.min(ratio * adv_t[pick], ratio.clamp(1 - self.config.clip, 1 + self.config.clip) * adv_t[pick])
                value = self.policy.value(obs[pick]).squeeze(-1)
                value_loss = (value - ret_t[pick]).pow(2).mean()
                loss = -surrogate.mean() + self.config.value_coef * value_loss - self.config.entropy_coef * dist.entropy().sum(-1).mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                stats["policy_loss"] += -surrogate.mean().item()
                stats["value_loss"] += value_loss.item()
                stats["kl"] += (old_logp[pick] - logp).mean().item()
                count += 1
        for key in ("policy_loss", "value_loss", "kl"):
            stats[key] /= max(1, count)
        stats["std"] = self.policy.log_std.exp().mean().item()
        return stats


def pack(tensors: dict) -> str:
    buffer = io.BytesIO()
    torch.save(tensors, buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def unpack(text: str, device: str = "cpu") -> dict:
    return torch.load(io.BytesIO(base64.b64decode(text)), map_location=device, weights_only=True)
