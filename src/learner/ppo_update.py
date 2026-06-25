"""PPO loss computation, GAE, and minibatch sampling."""

from __future__ import annotations

from typing import Iterator

import torch
import torch.nn.functional as F

from common.buffer import TrajectoryBatch
from common.config import Config
from common.model import ActorCritic
from common.utils import compute_gae


def random_minibatches(
    batch: TrajectoryBatch, n_minibatches: int
) -> Iterator[dict[str, torch.Tensor]]:
    n = batch.num_transitions()
    indices = torch.arange(n)
    chunk = max(1, n // n_minibatches)
    perm = indices[torch.randperm(n)]
    for start in range(0, n, chunk):
        mb_idx = perm[start : start + chunk]
        yield {
            "observations": batch.observations[mb_idx],
            "actions": batch.actions[mb_idx],
            "log_probs": batch.log_probs[mb_idx],
            "advantages": batch.advantages[mb_idx],
            "returns": batch.returns[mb_idx],
        }


def merge_batches(batches: list[TrajectoryBatch]) -> TrajectoryBatch:
    if not batches:
        raise ValueError("No batches to merge")
    if len(batches) == 1:
        return batches[0]

    def cat(attr: str) -> torch.Tensor:
        return torch.cat([getattr(b, attr) for b in batches], dim=0)

    merged = TrajectoryBatch(
        observations=cat("observations"),
        actions=cat("actions"),
        log_probs=cat("log_probs"),
        rewards=cat("rewards"),
        dones=cat("dones"),
        values=cat("values"),
        next_values=cat("next_values"),
        advantages=cat("advantages"),
        returns=cat("returns"),
        policy_version=max(b.policy_version for b in batches),
        worker_id=-1,
    )
    return merged


def recompute_gae_on_batch(batch: TrajectoryBatch, config: Config) -> TrajectoryBatch:
    advantages, returns = compute_gae(
        batch.rewards,
        batch.values,
        batch.next_values,
        batch.dones,
        config.gamma,
        config.gae_lambda,
    )
    batch.advantages = advantages
    batch.returns = returns
    return batch


def ppo_update(
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: TrajectoryBatch,
    config: Config,
) -> dict[str, float]:
    """Run PPO epochs with re-randomized minibatches each epoch."""
    metrics_accum = {"clip_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
    n_updates = 0

    adv = batch.advantages
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    for _ in range(config.update_epochs):
        for mb in random_minibatches(batch, config.n_minibatches):
            optimizer.zero_grad()
            new_log_prob, entropy, values_pred = policy.evaluate_actions(
                mb["observations"], mb["actions"]
            )
            ratio = torch.exp(new_log_prob - mb["log_probs"])
            surr1 = ratio * mb["advantages"]
            surr2 = torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb[
                "advantages"
            ]
            clip_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values_pred, mb["returns"])
            entropy_loss = entropy.mean()
            total_loss = clip_loss + 0.5 * value_loss - 0.01 * entropy_loss

            approx_kl = (mb["log_probs"] - new_log_prob).mean().item()

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()

            metrics_accum["clip_loss"] += clip_loss.item()
            metrics_accum["value_loss"] += value_loss.item()
            metrics_accum["entropy"] += entropy_loss.item()
            metrics_accum["approx_kl"] += approx_kl
            n_updates += 1

    if n_updates == 0:
        return metrics_accum
    return {k: v / n_updates for k, v in metrics_accum.items()}
