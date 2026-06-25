"""Integration tests for worker-learner interaction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.buffer import RolloutBuffer, TrajectoryBatch
from common.config import Config
from learner.learner import _LearnerCore
from worker.worker import _WorkerCore


@pytest.fixture
def config():
    return Config(
        env_id="CartPole-v1",
        n_workers=1,
        n_envs=2,
        n_steps=8,
        sync_mode="sync",
        total_timesteps=512,
        device="cpu",
    )


@pytest.fixture
def learner(config):
    core = _LearnerCore(config, run_name="test")
    yield core
    core.shutdown()


def _make_batch(config, version=0, worker_id=0) -> TrajectoryBatch:
    n = config.n_steps * config.n_envs
    return TrajectoryBatch(
        observations=torch.randn(n, 4),
        actions=torch.zeros(n, dtype=torch.long),
        log_probs=torch.zeros(n),
        rewards=torch.ones(n),
        dones=torch.zeros(n),
        values=torch.zeros(n),
        next_values=torch.zeros(n),
        advantages=torch.zeros(n),
        returns=torch.ones(n),
        policy_version=version,
        worker_id=worker_id,
    )


def test_worker_submits_batch_to_learner(learner, config):
    batch = _make_batch(config)
    result = learner.submit_batch(batch)
    assert result["accepted"] is True
    assert len(learner.trajectory_queue) == 1


def test_learner_publishes_after_update(learner, config):
    config.n_workers = 1
    batch = _make_batch(config)
    learner.submit_batch(batch)
    initial_version = learner.policy_version
    result = learner.run_update()
    assert result["updated"] is True
    assert learner.policy_version == initial_version + 1
    ver, data = learner.get_weights()
    assert ver == learner.policy_version
    assert len(data) > 0


def test_worker_loads_new_weights(config, learner):
    config.sync_mode = "sync"
    worker = _WorkerCore(0, config, learner)
    try:
        ver0, w0 = learner.get_weights()
        worker.load_weights(ver0, w0)
        assert worker.local_policy_version == ver0

        batch = _make_batch(config, version=ver0)
        learner.submit_batch(batch)
        learner.run_update()
        new_ver, new_w = learner.get_weights()
        worker.load_weights(new_ver, new_w)
        assert worker.local_policy_version == new_ver
        assert new_ver > ver0
    finally:
        worker.stop()


def test_version_increments(learner, config):
    v0 = learner.get_version()
    for i in range(3):
        batch = _make_batch(config, version=learner.policy_version)
        learner.submit_batch(batch)
        learner.run_update()
    assert learner.get_version() == v0 + 3


def test_stale_batch_rejection(learner, config):
    config.max_staleness = 2
    learner.policy_version = 10
    batch = _make_batch(config, version=0)
    result = learner.submit_batch(batch)
    assert result["accepted"] is False
