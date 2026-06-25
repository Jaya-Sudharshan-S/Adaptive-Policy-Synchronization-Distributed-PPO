"""Tests for rollout buffer and GAE."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.buffer import RolloutBuffer, TrajectoryBatch
from common.utils import compute_gae


def test_rollout_buffer_fills_correctly():
    buf = RolloutBuffer(
        n_steps=4,
        n_envs=2,
        obs_shape=(3,),
        action_dim=2,
        discrete=True,
    )
    for t in range(4):
        obs = np.random.randn(2, 3).astype(np.float32)
        actions = np.array([0, 1], dtype=np.int64)
        log_probs = np.array([0.1, 0.2], dtype=np.float32)
        rewards = np.array([1.0, 0.5], dtype=np.float32)
        dones = np.array([0.0, 0.0], dtype=np.float32)
        values = np.array([0.3, 0.4], dtype=np.float32)
        buf.append_step(obs, actions, log_probs, rewards, dones, values)

    assert buf.size == 8
    batch = buf.finalize(np.array([0.5, 0.6], dtype=np.float32))
    assert batch.observations.shape == (8, 3)
    assert batch.actions.shape == (8,)
    assert batch.rewards.shape == (8,)


def test_gae_matches_manual():
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.tensor([0.5, 0.5, 0.5])
    dones = torch.tensor([0.0, 0.0, 1.0])
    next_values = torch.tensor([0.5, 0.5, 0.0])

    adv, ret = compute_gae(rewards, values, next_values, dones, gamma=0.99, lam=0.95)

    # Manual GAE for t=2 (done): delta = r + 0 - v = 0.5, gae = 0.5
    assert adv[2].item() == pytest.approx(0.5, abs=1e-5)
    assert ret[2].item() == pytest.approx(1.0, abs=1e-5)
    assert adv.shape == rewards.shape
    assert ret.shape == rewards.shape


def test_batch_serialization_roundtrip():
    batch = TrajectoryBatch(
        observations=torch.randn(10, 4),
        actions=torch.randint(0, 2, (10,)),
        log_probs=torch.randn(10),
        rewards=torch.randn(10),
        dones=torch.zeros(10),
        values=torch.randn(10),
        next_values=torch.randn(10),
        advantages=torch.randn(10),
        returns=torch.randn(10),
        policy_version=3,
        worker_id=1,
    )
    d = batch.to_dict()
    restored = TrajectoryBatch.from_dict(d)
    assert restored.policy_version == 3
    assert restored.worker_id == 1
    assert torch.allclose(restored.observations, batch.observations)
