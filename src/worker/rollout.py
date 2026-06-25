"""Rollout collection helpers."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from common.buffer import RolloutBuffer, TrajectoryBatch
from common.model import ActorCritic


def collect_rollout(
    policy: ActorCritic,
    envs,
    buffer: RolloutBuffer,
    n_steps: int,
    device: str = "cpu",
) -> tuple[np.ndarray, list[float], list[float]]:
    """Collect n_steps from vectorized envs into buffer."""
    obs, _ = envs.reset()
    episode_rewards: list[float] = []
    episode_lengths: list[float] = []
    ep_returns = np.zeros(envs.num_envs, dtype=np.float32)
    ep_lengths = np.zeros(envs.num_envs, dtype=np.int32)

    for _ in range(n_steps):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            actions, log_probs, _, values = policy.get_action(obs_tensor)

        if policy.discrete:
            action_np = actions.cpu().numpy()
        else:
            action_np = actions.cpu().numpy()

        next_obs, rewards, terminated, truncated, _ = envs.step(action_np)
        dones = terminated | truncated

        for i in range(envs.num_envs):
            buffer.append(
                obs[i],
                action_np[i] if policy.discrete else action_np[i],
                log_probs[i] if log_probs.dim() > 0 else log_probs,
                rewards[i],
                dones[i],
                values[i] if values.dim() > 0 else values,
            )
            ep_returns[i] += rewards[i]
            ep_lengths[i] += 1
            if dones[i]:
                episode_rewards.append(float(ep_returns[i]))
                episode_lengths.append(float(ep_lengths[i]))
                ep_returns[i] = 0.0
                ep_lengths[i] = 0

        obs = next_obs

    return obs, episode_rewards, episode_lengths


def finalize_batch(
    policy: ActorCritic,
    buffer: RolloutBuffer,
    obs: np.ndarray,
    device: str = "cpu",
) -> TrajectoryBatch:
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
    with torch.no_grad():
        next_value = policy.get_value(obs_tensor)
    return buffer.finalize(next_value)
