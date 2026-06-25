"""Actor-Critic policy network with MLP backbone."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal


def _build_mlp(input_dim: int, hidden_dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = input_dim
    for dim in hidden_dims:
        layers.append(nn.Linear(prev, dim))
        layers.append(nn.Tanh())
        prev = dim
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Shared MLP backbone with separate actor and critic heads."""

    def __init__(
        self,
        obs_shape: tuple[int, ...],
        action_dim: int,
        discrete: bool = True,
        hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.discrete = discrete
        hidden_dims = hidden_dims or [64, 64]

        flat_dim = int(np.prod(obs_shape))
        self.backbone = _build_mlp(flat_dim, hidden_dims)

        if discrete:
            self.actor_head = nn.Linear(hidden_dims[-1], action_dim)
            self.log_std = None
        else:
            self.actor_head = nn.Linear(hidden_dims[-1], action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))

        self.critic_head = nn.Linear(hidden_dims[-1], 1)

    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        flat = obs.view(obs.shape[0], -1).float()
        return self.backbone(flat)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self._encode(obs)
        if self.discrete:
            action_out = self.actor_head(features)
        else:
            action_out = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return action_out, value

    def get_action_distribution(self, obs: torch.Tensor):
        action_out, _ = self.forward(obs)
        if self.discrete:
            return Categorical(logits=action_out)
        std = self.log_std.exp().expand_as(action_out)
        return Normal(action_out, std)

    def get_action(self, obs: torch.Tensor):
        dist = self.get_action_distribution(obs)
        if self.discrete:
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
        else:
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            entropy = dist.entropy().sum(-1)
        _, value = self.forward(obs)
        return action, log_prob, entropy, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        _, value = self.forward(obs)
        return value

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        dist = self.get_action_distribution(obs)
        _, value = self.forward(obs)
        if self.discrete:
            log_prob = dist.log_prob(actions.long())
            entropy = dist.entropy()
        else:
            log_prob = dist.log_prob(actions).sum(-1)
            entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value
