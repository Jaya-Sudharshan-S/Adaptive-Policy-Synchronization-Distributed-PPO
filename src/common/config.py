"""Configuration dataclass and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    # Environment
    env_id: str = "CartPole-v1"
    n_envs: int = 8

    # Training
    n_workers: int = 4
    n_steps: int = 512
    total_timesteps: int = 2_000_000
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    update_epochs: int = 10
    n_minibatches: int = 4

    # Sync
    sync_mode: str = "aps"
    kl_threshold: float = 0.1
    periodic_interval: int = 5
    kl_check_interval: int = 100
    max_staleness: int = 10

    # Logging
    log_dir: str = "results/runs"
    log_interval: int = 10
    checkpoint_interval: int = 50

    # Runtime
    seed: int = 42
    device: str = "cpu"
    use_ray: bool = True
    learner_queue_timeout: float = 30.0
    heartbeat_interval: float = 30.0
    heartbeat_timeout: float = 90.0

    # Benchmark
    benchmark_timesteps: int = 100_000
    target_reward: float = 400.0

    def total_rollout_steps(self) -> int:
        return self.n_workers * self.n_envs * self.n_steps

    def num_updates(self) -> int:
        steps = self.total_rollout_steps()
        return max(1, self.total_timesteps // steps)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    valid = {f.name for f in fields(Config)}
    kwargs = {k: v for k, v in raw.items() if k in valid}
    return Config(**kwargs)
