"""Adaptive Policy Synchronization via KL divergence."""

from __future__ import annotations

import io
import random
from enum import Enum
from typing import Any, Optional

import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence


class SyncMode(str, Enum):
    SYNCHRONOUS = "sync"
    PERIODIC = "periodic"
    APS = "aps"


def compute_kl_divergence(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """Compute KL(p || q) for discrete action spaces."""
    p = Categorical(logits=p_logits)
    q = Categorical(logits=q_logits)
    return kl_divergence(p, q).mean().item()


class SyncController:
    def __init__(
        self,
        mode: str | SyncMode = SyncMode.APS,
        kl_threshold: float = 0.1,
        periodic_interval: int = 5,
        kl_check_interval: int = 100,
        kl_sample_size: int = 64,
    ):
        self.mode = SyncMode(mode)
        self.kl_threshold = kl_threshold
        self.periodic_interval = periodic_interval
        self.kl_check_interval = kl_check_interval
        self.kl_sample_size = kl_sample_size
        self.steps_since_sync = 0
        self.rollouts_since_kl_check = 0
        self.last_mean_kl = 0.0

    def record_rollout(self) -> None:
        self.steps_since_sync += 1
        self.rollouts_since_kl_check += 1

    def reset_sync_counter(self) -> None:
        self.steps_since_sync = 0
        self.rollouts_since_kl_check = 0

    def should_sync(
        self,
        local_version: int,
        learner_version: int,
        recent_obs: list[np.ndarray],
        local_policy: torch.nn.Module,
        learner_ref: Any = None,
        get_central_logits=None,
    ) -> bool:
        if self.mode == SyncMode.SYNCHRONOUS:
            return True

        if self.mode == SyncMode.PERIODIC:
            return self.steps_since_sync >= self.periodic_interval

        # APS mode
        if local_version >= learner_version:
            return False

        if self.kl_check_interval > 0 and self.rollouts_since_kl_check < self.kl_check_interval:
            return False

        if len(recent_obs) == 0:
            return False

        sample_size = min(self.kl_sample_size, len(recent_obs))
        indices = random.sample(range(len(recent_obs)), sample_size)
        sampled = np.stack([recent_obs[i] for i in indices])
        obs_tensor = torch.as_tensor(sampled, dtype=torch.float32)

        with torch.no_grad():
            local_logits, _ = local_policy(obs_tensor)

        if get_central_logits is not None:
            central_logits = get_central_logits(obs_tensor)
        elif learner_ref is not None:
            buf = io.BytesIO()
            torch.save(obs_tensor, buf)
            central_bytes = learner_ref.get_policy_logits_remote.remote(buf.getvalue())
            import ray

            central_logits = torch.load(
                io.BytesIO(ray.get(central_bytes)), weights_only=True
            )
        else:
            return local_version < learner_version

        self.last_mean_kl = compute_kl_divergence(local_logits, central_logits)
        self.rollouts_since_kl_check = 0
        return self.last_mean_kl > self.kl_threshold
