"""Tests for KL divergence sync policy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.model import ActorCritic
from worker.sync_policy import SyncController, compute_kl_divergence


def test_kl_zero_when_identical():
    logits = torch.tensor([[1.0, 2.0, 0.5], [0.2, 0.3, 0.4]])
    kl = compute_kl_divergence(logits, logits)
    assert kl == 0.0


def test_kl_positive_when_differ():
    p = torch.tensor([[2.0, 0.5, 0.1]])
    q = torch.tensor([[0.1, 0.5, 2.0]])
    kl = compute_kl_divergence(p, q)
    assert kl > 0.0


def test_aps_below_threshold():
    policy = ActorCritic((4,), 2, discrete=True)
    ctrl = SyncController(mode="aps", kl_threshold=1e6, kl_check_interval=0)
    obs = [np.random.randn(4).astype(np.float32) for _ in range(10)]

    def same_logits(o):
        with torch.no_grad():
            logits, _ = policy(o)
        return logits

    should = ctrl.should_sync(
        local_version=0,
        learner_version=1,
        recent_obs=obs,
        local_policy=policy,
        get_central_logits=same_logits,
    )
    assert should is False


def test_aps_above_threshold():
    local = ActorCritic((4,), 2, discrete=True)
    central = ActorCritic((4,), 2, discrete=True)
    central.actor_head.weight.data.fill_(10.0)

    ctrl = SyncController(mode="aps", kl_threshold=0.001, kl_check_interval=0)
    obs = [np.random.randn(4).astype(np.float32) for _ in range(64)]

    def central_logits(o):
        with torch.no_grad():
            logits, _ = central(o)
        return logits

    should = ctrl.should_sync(
        local_version=0,
        learner_version=5,
        recent_obs=obs,
        local_policy=local,
        get_central_logits=central_logits,
    )
    assert should is True


def test_periodic_sync_interval():
    ctrl = SyncController(mode="periodic", periodic_interval=3)
    assert ctrl.should_sync(0, 1, [], None) is False
    ctrl.record_rollout()
    assert ctrl.should_sync(0, 1, [], None) is False
    ctrl.record_rollout()
    assert ctrl.should_sync(0, 1, [], None) is False
    ctrl.record_rollout()
    assert ctrl.should_sync(0, 1, [], None) is True
