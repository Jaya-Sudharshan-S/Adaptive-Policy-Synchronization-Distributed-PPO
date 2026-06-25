"""Ray actor: central PPO learner."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import ray
import torch

from common.buffer import TrajectoryBatch
from common.config import Config
from common.metrics import MetricsLogger
from common.model import ActorCritic
from common.utils import get_action_dim, get_obs_shape, is_discrete_action
from learner.parameter_store import ParameterStore
from learner.ppo_update import merge_batches, ppo_update, recompute_gae_on_batch


class _LearnerCore:
    """Shared learner logic for Ray and multiprocessing backends."""

    def __init__(self, config: Config, run_name: str = "learner"):
        self.config = config
        self.device = torch.device(config.device)

        env = gym.make(config.env_id)
        self.obs_shape = get_obs_shape(env)
        self.action_dim = get_action_dim(env)
        self.discrete = is_discrete_action(env)
        env.close()

        torch.manual_seed(config.seed)
        self.policy = ActorCritic(
            self.obs_shape, self.action_dim, discrete=self.discrete
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        self.parameter_store = ParameterStore()

        self.trajectory_queue: list[TrajectoryBatch] = []
        self.global_step = 0
        self.policy_version = 0
        self.update_count = 0
        self.metrics = MetricsLogger(config.log_dir, run_name=run_name)

        self.episode_rewards: list[float] = []
        self.episode_lengths: list[float] = []
        self._worker_heartbeats: dict[int, float] = {}
        self._rejected_batches = 0
        self._start_time = time.time()
        self._idle_time = 0.0
        self._bytes_transferred = 0

        self._publish_initial_weights()

    def _publish_initial_weights(self) -> None:
        self.policy_version = 0
        self.parameter_store.publish(self.policy_version, self.policy.state_dict())

    def submit_batch(self, batch: TrajectoryBatch) -> dict[str, Any]:
        staleness = self.policy_version - batch.policy_version
        if staleness > self.config.max_staleness:
            self._rejected_batches += 1
            self.metrics.log_scalar(
                "sync/stale_batch_rejections",
                self._rejected_batches,
                self.update_count,
            )
            return {"accepted": False, "reason": "stale", "staleness": staleness}
        self.trajectory_queue.append(batch)
        return {"accepted": True}

    def heartbeat(self, worker_id: int) -> None:
        self._worker_heartbeats[worker_id] = time.time()

    def get_stale_workers(self) -> list[int]:
        now = time.time()
        return [
            wid
            for wid, ts in self._worker_heartbeats.items()
            if now - ts > self.config.heartbeat_timeout
        ]

    def run_update(self) -> dict[str, Any]:
        # NOTE: Do NOT sleep/block here. Ray actors are single-threaded by default,
        # so blocking inside run_update prevents submit_batch from being processed,
        # causing a deadlock. Return immediately if the queue is not ready yet and
        # let the caller (train_local.py) do the retry loop.
        if not self.trajectory_queue:
            return {"updated": False, "queue_size": 0}

        update_start = time.time()

        batches = self.trajectory_queue[: self.config.n_workers]
        self.trajectory_queue = self.trajectory_queue[self.config.n_workers :]

        merged = merge_batches(batches)
        merged = recompute_gae_on_batch(merged, self.config)

        loss_metrics = ppo_update(self.policy, self.optimizer, merged, self.config)

        self.policy_version += 1
        self.parameter_store.publish(self.policy_version, self.policy.state_dict())

        self.update_count += 1
        self.global_step += merged.num_transitions()

        elapsed = max(time.time() - self._start_time, 1e-6)
        self.metrics.log_dict(
            {
                "loss/clip_loss": loss_metrics["clip_loss"],
                "loss/value_loss": loss_metrics["value_loss"],
                "loss/entropy": loss_metrics["entropy"],
                "loss/approx_kl": loss_metrics["approx_kl"],
                "train/learner_updates": self.update_count,
                "train/policy_version": self.policy_version,
                "perf/trajectory_queue_size": len(self.trajectory_queue),
                "perf/learner_idle_time": self._idle_time,
                "perf/steps_per_second": self.global_step / elapsed,
                "perf/learner_updates_per_second": self.update_count / elapsed,
            },
            self.update_count,
        )

        return {
            "updated": True,
            "loss": loss_metrics,
            "version": self.policy_version,
        }

    def get_weights(self, version: Optional[int] = None) -> tuple[int, bytes]:
        if version is None:
            ver, data = self.parameter_store.get_latest()
        else:
            data = self.parameter_store.get_version(version)
            if data is None:
                ver, data = self.parameter_store.get_latest()
            else:
                ver = version
        self._bytes_transferred += len(data)
        self.metrics.log_scalar(
            "sync/bytes_transferred", self._bytes_transferred, self.update_count
        )
        return ver, data

    def get_version(self) -> int:
        return self.policy_version

    def log_episode_stats(
        self, worker_id: int, rewards: list[float], lengths: list[float]
    ) -> None:
        if rewards:
            self.episode_rewards.extend(rewards)
            self.metrics.log_scalar(
                "train/episode_reward_mean", float(np.mean(rewards)), self.update_count
            )
        if lengths:
            self.episode_lengths.extend(lengths)
            self.metrics.log_scalar(
                "train/episode_length_mean", float(np.mean(lengths)), self.update_count
            )

    def log_worker_sync(
        self, worker_id: int, sync_count: int, mean_kl: float, stale_age: int
    ) -> None:
        step = self.update_count
        self.metrics.log_scalar(f"sync/sync_count_worker_{worker_id}", sync_count, step)
        self.metrics.log_scalar(f"sync/mean_kl_worker_{worker_id}", mean_kl, step)
        self.metrics.log_scalar(
            f"sync/stale_policy_age_worker_{worker_id}", stale_age, step
        )

    def get_metrics(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "policy_version": self.policy_version,
            "update_count": self.update_count,
            "queue_size": len(self.trajectory_queue),
            "episode_reward_mean": (
                float(np.mean(self.episode_rewards[-100:]))
                if self.episode_rewards
                else 0.0
            ),
            "rejected_batches": self._rejected_batches,
            "bytes_transferred": self._bytes_transferred,
        }

    def get_policy_logits(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(self.device)
        with torch.no_grad():
            logits, _ = self.policy(obs)
        return logits.cpu()

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_state": self.policy.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "policy_version": self.policy_version,
                "update_count": self.update_count,
                "global_step": self.global_step,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["policy_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.policy_version = ckpt["policy_version"]
        self.update_count = ckpt["update_count"]
        self.global_step = ckpt.get("global_step", 0)
        self.parameter_store.publish(self.policy_version, self.policy.state_dict())

    def shutdown(self) -> None:
        self.metrics.close()


@ray.remote
class LearnerActor(_LearnerCore):
    def get_policy_logits_remote(self, obs_bytes: bytes) -> bytes:
        obs = torch.load(io.BytesIO(obs_bytes), map_location="cpu", weights_only=True)
        logits = self.get_policy_logits(obs)
        buf = io.BytesIO()
        torch.save(logits, buf)
        return buf.getvalue()
