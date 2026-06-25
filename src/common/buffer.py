"""Rollout buffer and trajectory batch dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from common.utils import compute_gae


@dataclass
class TrajectoryBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    policy_version: int
    worker_id: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "observations": self.observations,
            "actions": self.actions,
            "log_probs": self.log_probs,
            "rewards": self.rewards,
            "dones": self.dones,
            "values": self.values,
            "next_values": self.next_values,
            "advantages": self.advantages,
            "returns": self.returns,
            "policy_version": self.policy_version,
            "worker_id": self.worker_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrajectoryBatch:
        return cls(**d)

    def num_transitions(self) -> int:
        return self.observations.shape[0]


@dataclass
class RolloutBuffer:
    n_steps: int
    n_envs: int
    obs_shape: tuple[int, ...]
    action_dim: int
    discrete: bool = True
    device: str = "cpu"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    policy_version: int = 0
    worker_id: int = 0

    _step: int = field(default=0, init=False, repr=False)
    _obs: np.ndarray | None = field(default=None, init=False, repr=False)
    _actions: np.ndarray | None = field(default=None, init=False, repr=False)
    _log_probs: np.ndarray | None = field(default=None, init=False, repr=False)
    _rewards: np.ndarray | None = field(default=None, init=False, repr=False)
    _dones: np.ndarray | None = field(default=None, init=False, repr=False)
    _values: np.ndarray | None = field(default=None, init=False, repr=False)

    def _ensure_arrays(self) -> None:
        if self._obs is not None:
            return
        self._obs = np.zeros(
            (self.n_steps, self.n_envs, *self.obs_shape), dtype=np.float32
        )
        act_shape = () if self.discrete else (self.action_dim,)
        self._actions = np.zeros((self.n_steps, self.n_envs, *act_shape), dtype=np.float32)
        self._log_probs = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self._rewards = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self._dones = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self._values = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)

    @property
    def capacity(self) -> int:
        return self.n_steps * self.n_envs

    @property
    def size(self) -> int:
        return self._step * self.n_envs if self._obs is not None else 0

    def append_step(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray | torch.Tensor,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray | torch.Tensor,
    ) -> None:
        """Append one vectorized step (all envs)."""
        self._ensure_arrays()
        if self._step >= self.n_steps:
            raise RuntimeError("Rollout buffer full")

        self._obs[self._step] = obs
        self._actions[self._step] = actions
        if torch.is_tensor(log_probs):
            self._log_probs[self._step] = log_probs.detach().cpu().numpy()
        else:
            self._log_probs[self._step] = log_probs
        self._rewards[self._step] = rewards
        self._dones[self._step] = dones.astype(np.float32)
        if torch.is_tensor(values):
            self._values[self._step] = values.detach().cpu().numpy()
        else:
            self._values[self._step] = values
        self._step += 1

    def append(
        self,
        obs,
        action,
        log_prob,
        reward,
        done,
        value,
    ) -> None:
        """Legacy single-transition append (for tests)."""
        self._ensure_arrays()
        if self._step >= self.n_steps:
            raise RuntimeError("Rollout buffer full")
        env_idx = self.size % self.n_envs
        step_idx = self._step
        self._obs[step_idx, env_idx] = obs
        self._actions[step_idx, env_idx] = action
        lp = log_prob.detach().cpu().item() if torch.is_tensor(log_prob) else float(log_prob)
        self._log_probs[step_idx, env_idx] = lp
        self._rewards[step_idx, env_idx] = reward
        self._dones[step_idx, env_idx] = float(done)
        val = value.detach().cpu().item() if torch.is_tensor(value) else float(value)
        self._values[step_idx, env_idx] = val
        if env_idx == self.n_envs - 1:
            self._step += 1

    def _compute_next_values(self, bootstrap: np.ndarray) -> np.ndarray:
        """Per-env next values for each stored step."""
        assert self._values is not None
        next_vals = np.zeros_like(self._values)
        for e in range(self.n_envs):
            for t in range(self.n_steps):
                if t < self.n_steps - 1:
                    next_vals[t, e] = self._values[t + 1, e]
                else:
                    next_vals[t, e] = bootstrap[e]
        return next_vals

    def finalize(self, next_value: torch.Tensor | np.ndarray) -> TrajectoryBatch:
        self._ensure_arrays()
        if self._step < self.n_steps:
            raise RuntimeError(f"Buffer not full: {self._step}/{self.n_steps}")

        if torch.is_tensor(next_value):
            bootstrap = next_value.detach().cpu().numpy().reshape(self.n_envs)
        else:
            bootstrap = np.asarray(next_value, dtype=np.float32).reshape(self.n_envs)

        next_values_np = self._compute_next_values(bootstrap)

        # Flatten (T, E, ...) -> (T*E,)
        obs = torch.as_tensor(
            self._obs.reshape(-1, *self.obs_shape), dtype=torch.float32, device=self.device
        )
        if self.discrete:
            actions = torch.as_tensor(
                self._actions.reshape(-1), dtype=torch.long, device=self.device
            )
        else:
            actions = torch.as_tensor(
                self._actions.reshape(-1, self.action_dim),
                dtype=torch.float32,
                device=self.device,
            )

        rewards = torch.as_tensor(self._rewards.flatten(), dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(self._dones.flatten(), dtype=torch.float32, device=self.device)
        values = torch.as_tensor(self._values.flatten(), dtype=torch.float32, device=self.device)

        # GAE per env then flatten
        adv_list = []
        ret_list = []
        nv_flat = []
        for e in range(self.n_envs):
            r = torch.as_tensor(self._rewards[:, e], dtype=torch.float32, device=self.device)
            v = torch.as_tensor(self._values[:, e], dtype=torch.float32, device=self.device)
            d = torch.as_tensor(self._dones[:, e], dtype=torch.float32, device=self.device)
            nv = torch.zeros(self.n_steps, device=self.device)
            for t in range(self.n_steps):
                if t < self.n_steps - 1:
                    nv[t] = v[t + 1]
                else:
                    nv[t] = float(bootstrap[e])
            adv, ret = compute_gae(r, v, nv, d, self.gamma, self.gae_lambda)
            adv_list.append(adv)
            ret_list.append(ret)
            nv_flat.append(nv)

        advantages = torch.cat(adv_list, dim=0)
        returns = torch.cat(ret_list, dim=0)
        next_values = torch.cat(nv_flat, dim=0)
        log_probs = torch.as_tensor(
            self._log_probs.flatten(), dtype=torch.float32, device=self.device
        )

        return TrajectoryBatch(
            observations=obs,
            actions=actions,
            log_probs=log_probs,
            rewards=rewards,
            dones=dones,
            values=values,
            next_values=next_values,
            advantages=advantages,
            returns=returns,
            policy_version=self.policy_version,
            worker_id=self.worker_id,
        )

    def clear(self) -> None:
        self._step = 0
        self._obs = None
        self._actions = None
        self._log_probs = None
        self._rewards = None
        self._dones = None
        self._values = None
