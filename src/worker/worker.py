"""Ray actor: remote rollout worker."""

from __future__ import annotations

import io
import time
from collections import deque
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import ray
import torch
from gymnasium.vector import SyncVectorEnv

from common.buffer import RolloutBuffer
from common.config import Config
from common.model import ActorCritic
from common.utils import (
    deserialize_state_dict,
    get_action_dim,
    get_obs_shape,
    is_discrete_action,
    make_env,
)
from worker.rollout import finalize_batch
from worker.sync_policy import SyncController


class _WorkerCore:
    def __init__(self, worker_id: int, config: Config, learner_ref: Any):
        self.worker_id = worker_id
        self.config = config
        self.learner_ref = learner_ref
        self.device = torch.device(config.device)

        env = gym.make(config.env_id)
        self.obs_shape = get_obs_shape(env)
        self.action_dim = get_action_dim(env)
        self.discrete = is_discrete_action(env)
        env.close()

        self.local_policy = ActorCritic(
            self.obs_shape, self.action_dim, discrete=self.discrete
        ).to(self.device)
        self.local_policy_version = 0

        seeds = [config.seed + worker_id * 1000 + i for i in range(config.n_envs)]
        self.envs = SyncVectorEnv(
            [make_env(config.env_id, seed=s) for s in seeds]
        )

        self.buffer = RolloutBuffer(
            n_steps=config.n_steps,
            n_envs=config.n_envs,
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            discrete=self.discrete,
            device=str(self.device),
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            policy_version=0,
            worker_id=worker_id,
        )

        self.sync_ctrl = SyncController(
            mode=config.sync_mode,
            kl_threshold=config.kl_threshold,
            periodic_interval=config.periodic_interval,
            kl_check_interval=config.kl_check_interval,
        )
        self._steps_since_kl_check = 0
        self.obs_window: deque = deque(maxlen=256)
        self.sync_count = 0
        self.total_steps = 0
        self._episode_rewards: list[float] = []
        self._running = True
        self._last_heartbeat = time.time()

    def load_weights(self, version: int, state_dict_bytes: bytes) -> None:
        state_dict = deserialize_state_dict(state_dict_bytes)
        self.local_policy.load_state_dict(state_dict)
        self.local_policy_version = version
        self.buffer.policy_version = version

    def _fetch_and_load_weights(self) -> None:
        version, data = self._resolve(self._get_weights())
        self.load_weights(version, data)

    def _get_weights(self):
        # Ray actor methods have a .remote attribute; local methods do not.
        if hasattr(self.learner_ref.get_weights, "remote"):
            return self.learner_ref.get_weights.remote()
        return self.learner_ref.get_weights()

    def _resolve(self, maybe_future):
        if isinstance(maybe_future, tuple):
            return maybe_future
        import ray

        return ray.get(maybe_future)

    def _send_heartbeat(self) -> None:
        now = time.time()
        if now - self._last_heartbeat >= self.config.heartbeat_interval:
            if hasattr(self.learner_ref.heartbeat, "remote"):
                self.learner_ref.heartbeat.remote(self.worker_id)
            else:
                self.learner_ref.heartbeat(self.worker_id)
            self._last_heartbeat = now

    def run(self, max_steps: Optional[int] = None) -> dict[str, Any]:
        max_steps = max_steps or self.config.total_timesteps // self.config.n_workers

        self._fetch_and_load_weights()
        if hasattr(self.learner_ref.heartbeat, "remote"):
            self.learner_ref.heartbeat.remote(self.worker_id)
        else:
            self.learner_ref.heartbeat(self.worker_id)
        obs, _ = self.envs.reset()
        ep_returns = np.zeros(self.config.n_envs, dtype=np.float32)

        while self._running and self.total_steps < max_steps:
            self._send_heartbeat()

            for _ in range(self.config.n_steps):
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    actions, log_probs, _, values = self.local_policy.get_action(
                        obs_tensor
                    )

                action_np = actions.cpu().numpy()
                if self.discrete:
                    action_np = action_np.astype(np.int64)
                next_obs, rewards, terminated, truncated, _ = self.envs.step(action_np)
                dones = (terminated | truncated).astype(np.float32)

                self.buffer.append_step(
                    obs,
                    action_np,
                    log_probs.cpu().numpy(),
                    rewards,
                    dones,
                    values.cpu().numpy(),
                )

                for i in range(self.config.n_envs):
                    self.obs_window.append(obs[i].copy())
                    ep_returns[i] += rewards[i]
                    if dones[i]:
                        self._episode_rewards.append(float(ep_returns[i]))
                        ep_returns[i] = 0.0

                obs = next_obs
                self.total_steps += self.config.n_envs

            batch = finalize_batch(self.local_policy, self.buffer, obs, str(self.device))
            self.buffer.clear()

            # Fire-and-forget: do NOT ray.get() submit_batch.
            # Blocking here would deadlock: the worker waits for the learner to
            # process submit_batch, but the learner is simultaneously being
            # awaited by the main process for run_update. Ray actors are
            # single-threaded, so only one request can execute at a time.
            if hasattr(self.learner_ref.submit_batch, "remote"):
                self.learner_ref.submit_batch.remote(batch)  # fire-and-forget
            else:
                self.learner_ref.submit_batch(batch)  # local / mp backend

            self.sync_ctrl.record_rollout()
            rollout_steps = self.config.n_steps * self.config.n_envs
            self._steps_since_kl_check += rollout_steps
            self.sync_ctrl.rollouts_since_kl_check = self._steps_since_kl_check

            learner_ver = self._resolve(
                self.learner_ref.get_version.remote()
                if hasattr(self.learner_ref.get_version, "remote")
                else self.learner_ref.get_version()
            )

            stale_age = learner_ver - self.local_policy_version

            def get_central_logits(obs_tensor: torch.Tensor) -> torch.Tensor:
                if hasattr(self.learner_ref.get_policy_logits_remote, "remote"):
                    buf = io.BytesIO()
                    torch.save(obs_tensor, buf)
                    out = self._resolve(
                        self.learner_ref.get_policy_logits_remote.remote(buf.getvalue())
                    )
                    return torch.load(io.BytesIO(out), weights_only=True)
                return self.learner_ref.get_policy_logits(obs_tensor)

            should = self.sync_ctrl.should_sync(
                self.local_policy_version,
                learner_ver,
                list(self.obs_window),
                self.local_policy,
                self.learner_ref,
                get_central_logits=get_central_logits,
            )

            if should:
                self._fetch_and_load_weights()
                self.sync_count += 1
                self.sync_ctrl.reset_sync_counter()
                self._steps_since_kl_check = 0

            if hasattr(self.learner_ref.log_worker_sync, "remote"):
                self.learner_ref.log_worker_sync.remote(
                    self.worker_id, self.sync_count, self.sync_ctrl.last_mean_kl, stale_age
                )
            else:
                self.learner_ref.log_worker_sync(
                    self.worker_id, self.sync_count, self.sync_ctrl.last_mean_kl, stale_age
                )

            if self._episode_rewards:
                if hasattr(self.learner_ref.log_episode_stats, "remote"):
                    self.learner_ref.log_episode_stats.remote(
                        self.worker_id, self._episode_rewards[-10:], []
                    )
                else:
                    self.learner_ref.log_episode_stats(
                        self.worker_id, self._episode_rewards[-10:], []
                    )

        return self.get_stats()

    def get_stats(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "total_steps": self.total_steps,
            "sync_count": self.sync_count,
            "mean_kl": self.sync_ctrl.last_mean_kl,
            "policy_version": self.local_policy_version,
            "episode_rewards": self._episode_rewards[-20:],
        }

    def stop(self) -> None:
        self._running = False
        self.envs.close()


@ray.remote
class WorkerActor(_WorkerCore):
    def run(self, max_steps: Optional[int] = None) -> dict[str, Any]:
        return super().run(max_steps)

    def get_stats(self) -> dict[str, Any]:
        return super().get_stats()

    def stop(self) -> None:
        super().stop()
