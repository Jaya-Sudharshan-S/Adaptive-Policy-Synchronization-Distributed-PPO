"""Shared RL utilities: GAE, returns, observation normalization."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns.

    Terminal steps use next_value = 0 (via dones mask).
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros((), device=rewards.device, dtype=rewards.dtype)

    for t in reversed(range(T)):
        mask = 1.0 - dones[t].float()
        next_val = next_values[t] * mask
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * lam * mask * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns


def discount_returns(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    T = rewards.shape[0]
    returns = torch.zeros_like(rewards)
    running = torch.zeros((), device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(T)):
        running = rewards[t] + gamma * running * (1.0 - dones[t].float())
        returns[t] = running
    return returns


class RunningMeanStd:
    """Online observation normalization."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: float
    ) -> None:
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total
        self.mean = new_mean
        self.var = m2 / total
        self.count = total

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / np.sqrt(self.var + 1e-8)


def serialize_state_dict(state_dict: dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    return buffer.getvalue()


def deserialize_state_dict(data: bytes) -> dict[str, Any]:
    buffer = io.BytesIO(data)
    return torch.load(buffer, map_location="cpu", weights_only=True)


def make_env(env_id: str, seed: int | None = None):
    import gymnasium as gym

    def _init():
        env = gym.make(env_id)
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _init


def get_obs_shape(env) -> tuple[int, ...]:
    obs_space = env.observation_space
    if hasattr(obs_space, "shape") and obs_space.shape is not None:
        return tuple(obs_space.shape)
    raise ValueError(f"Unsupported observation space: {obs_space}")


def is_discrete_action(env) -> bool:
    import gymnasium as gym

    return isinstance(env.action_space, gym.spaces.Discrete)


def get_action_dim(env) -> int:
    import gymnasium as gym

    if isinstance(env.action_space, gym.spaces.Discrete):
        return int(env.action_space.n)
    if isinstance(env.action_space, gym.spaces.Box):
        return int(np.prod(env.action_space.shape))
    raise ValueError(f"Unsupported action space: {env.action_space}")
