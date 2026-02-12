"""Custom RLlib RLModule for PufferDrive.

This module defines a TorchRLModule that replicates the neural network
architecture from pufferlib/ocean/torch.py Drive model, adapted for
RLlib's new API stack.
"""

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.spaces import Box, MultiDiscrete

from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import InferenceOnlyAPI, ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.utils.annotations import override
from ray.rllib.utils.typing import TensorType


class TorchJointCategorical:
    """Action distribution for joint categorical action (MultiDiscrete with single element).

    This handles MultiDiscrete([N]) action spaces where there's a single discrete
    dimension with N choices. It wraps torch.distributions.Categorical.
    """

    def __init__(self, logits: torch.Tensor, action_space_nvec: list[int]):
        """Initialize the distribution.

        Args:
            logits: Logits tensor of shape [batch, N] where N = nvec[0].
            action_space_nvec: The nvec from MultiDiscrete action space, e.g., [91].
        """
        self.logits = logits
        self.nvec = action_space_nvec
        # For single dimension MultiDiscrete, logits represent the full joint action
        self._dist = torch.distributions.Categorical(logits=logits)

    @classmethod
    def from_logits(cls, logits: torch.Tensor, input_lens: list[int] | None = None):
        """Create distribution from logits.

        Args:
            logits: Logits tensor of shape [batch, N].
            input_lens: The sizes of each action dimension (e.g., [91]).
        """
        # input_lens is the nvec of the MultiDiscrete space
        return cls(logits, input_lens or [logits.shape[-1]])

    def sample(self) -> torch.Tensor:
        """Sample actions from the distribution."""
        # Returns [batch] shaped tensor, reshape to [batch, 1] for MultiDiscrete
        return self._dist.sample().unsqueeze(-1)

    def logp(self, actions: torch.Tensor) -> torch.Tensor:
        """Compute log probability of actions."""
        # actions shape: [batch, 1] for MultiDiscrete, squeeze for Categorical
        return self._dist.log_prob(actions.squeeze(-1))

    def entropy(self) -> torch.Tensor:
        """Compute entropy of the distribution."""
        return self._dist.entropy()

    def kl(self, other: "TorchJointCategorical") -> torch.Tensor:
        """Compute KL divergence from another distribution."""
        return torch.distributions.kl.kl_divergence(self._dist, other._dist)


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Initialize a linear layer with orthogonal weights.

    This replicates the initialization from pufferlib.pytorch.layer_init.

    Args:
        layer: The linear layer to initialize.
        std: Standard deviation for orthogonal initialization.
        bias_const: Constant value for bias initialization.

    Returns:
        The initialized layer.
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class DriveRLModule(TorchRLModule, InferenceOnlyAPI, ValueFunctionAPI):
    """RLlib RLModule that mirrors the Drive policy from pufferlib/ocean/torch.py.

    This module implements the same encoder architecture:
    - Ego encoder: processes ego agent features
    - Road encoder: processes road segment features with one-hot encoding for categorical
    - Partner encoder: processes partner agent features
    - Shared embedding: combines all encoded features
    - Actor head: outputs action logits for MultiDiscrete action space
    - Value head: outputs state value estimate
    """

    @override(TorchRLModule)
    def setup(self):
        """Set up the neural network architecture."""
        # Get model config parameters
        model_config = self.model_config
        self.input_size = model_config.get("input_size", 64)
        self.hidden_size = model_config.get("hidden_size", 256)

        # Get observation dimensions from model_config (passed from env)
        self.ego_dim = model_config.get("ego_dim", 8)
        self.max_partner_objects = model_config.get("max_partner_objects", 127)
        self.partner_features = model_config.get("partner_features", 8)
        self.max_road_objects = model_config.get("max_road_objects", 32)
        self.road_features = model_config.get("road_features", 6)
        self.road_features_after_onehot = self.road_features + 6  # 7 one-hot classes - 1 original = 6 extra

        # Get action dimensions from action_space
        if isinstance(self.action_space, MultiDiscrete):
            self.atn_dim = self.action_space.nvec.tolist()
            self.is_continuous = False
            # Use custom distribution class for joint categorical action
            self.action_dist_cls = TorchJointCategorical
        elif isinstance(self.action_space, Box):
            self.atn_dim = [self.action_space.shape[0]] * 2
            self.is_continuous = True
        else:
            raise ValueError(f"Unsupported action space type: {type(self.action_space)}")

        # Build encoders (same architecture as pufferlib/ocean/torch.py)
        self.ego_encoder = nn.Sequential(
            layer_init(nn.Linear(self.ego_dim, self.input_size)),
            nn.LayerNorm(self.input_size),
            layer_init(nn.Linear(self.input_size, self.input_size)),
        )

        self.road_encoder = nn.Sequential(
            layer_init(nn.Linear(self.road_features_after_onehot, self.input_size)),
            nn.LayerNorm(self.input_size),
            layer_init(nn.Linear(self.input_size, self.input_size)),
        )

        self.partner_encoder = nn.Sequential(
            layer_init(nn.Linear(self.partner_features, self.input_size)),
            nn.LayerNorm(self.input_size),
            layer_init(nn.Linear(self.input_size, self.input_size)),
        )

        self.shared_embedding = nn.Sequential(
            nn.GELU(),
            layer_init(nn.Linear(3 * self.input_size, self.hidden_size)),
        )

        # Actor and value heads
        self.actor = layer_init(nn.Linear(self.hidden_size, sum(self.atn_dim)), std=0.01)
        self.value_fn = layer_init(nn.Linear(self.hidden_size, 1), std=1.0)

    def _encode_observations(self, obs: TensorType) -> TensorType:
        """Encode observations using the three encoders.

        Args:
            obs: Observation tensor of shape [batch, obs_dim].

        Returns:
            Encoded embedding of shape [batch, hidden_size].
        """
        # Split observations into ego, partner, and road components
        ego_dim = self.ego_dim
        partner_dim = self.max_partner_objects * self.partner_features
        road_dim = self.max_road_objects * self.road_features

        ego_obs = obs[:, :ego_dim]
        partner_obs = obs[:, ego_dim : ego_dim + partner_dim]
        road_obs = obs[:, ego_dim + partner_dim : ego_dim + partner_dim + road_dim]

        # Reshape partner and road observations
        partner_objects = partner_obs.view(-1, self.max_partner_objects, self.partner_features)
        road_objects = road_obs.view(-1, self.max_road_objects, self.road_features)

        # Process road with one-hot encoding for categorical feature (last feature)
        road_continuous = road_objects[:, :, : self.road_features - 1]
        road_categorical = road_objects[:, :, self.road_features - 1]
        road_onehot = F.one_hot(road_categorical.long(), num_classes=7)
        road_objects = torch.cat([road_continuous, road_onehot], dim=2)

        # Encode each component
        ego_features = self.ego_encoder(ego_obs)
        partner_features, _ = self.partner_encoder(partner_objects).max(dim=1)
        road_features, _ = self.road_encoder(road_objects).max(dim=1)

        # Concatenate and pass through shared embedding
        concat_features = torch.cat([ego_features, road_features, partner_features], dim=1)
        embedding = F.relu(self.shared_embedding(concat_features))

        return embedding

    def _compute_action_logits(self, embedding: TensorType) -> TensorType:
        """Compute action logits from embedding.

        Args:
            embedding: Encoded embedding of shape [batch, hidden_size].

        Returns:
            Action logits of shape [batch, sum(atn_dim)].
        """
        return self.actor(embedding)

    def _compute_value(self, embedding: TensorType) -> TensorType:
        """Compute value estimate from embedding.

        Args:
            embedding: Encoded embedding of shape [batch, hidden_size].

        Returns:
            Value estimate of shape [batch, 1].
        """
        return self.value_fn(embedding)

    @override(TorchRLModule)
    def _forward_inference(self, batch: dict[str, Any], **kwargs) -> dict[str, Any]:
        """Forward pass for inference (deterministic actions).

        Args:
            batch: Input batch with Columns.OBS key.

        Returns:
            Dictionary with sampled actions (argmax for discrete).
        """
        obs = batch[Columns.OBS]
        embedding = self._encode_observations(obs)
        action_logits = self._compute_action_logits(embedding)

        if not self.is_continuous:
            # For MultiDiscrete([N]), argmax gives the joint action
            # Return shape [batch, 1] for MultiDiscrete
            actions = action_logits.argmax(dim=-1, keepdim=True)
        else:
            # For continuous, just use the mean (first half of outputs)
            mean = action_logits[:, : self.atn_dim[0]]
            actions = mean

        return {Columns.ACTIONS: actions}

    @override(TorchRLModule)
    def _forward_exploration(self, batch: dict[str, Any], **kwargs) -> dict[str, Any]:
        """Forward pass for exploration (stochastic actions).

        Args:
            batch: Input batch with Columns.OBS key.

        Returns:
            Dictionary with sampled actions and action log probabilities.
        """
        obs = batch[Columns.OBS]
        embedding = self._encode_observations(obs)
        action_logits = self._compute_action_logits(embedding)

        if not self.is_continuous:
            # For MultiDiscrete([N]), sample from the joint categorical distribution
            dist = torch.distributions.Categorical(logits=action_logits)
            actions = dist.sample()  # [batch]
            action_logp = dist.log_prob(actions)  # [batch]
            # Return actions as [batch, 1] for MultiDiscrete compatibility
            actions = actions.unsqueeze(-1)
        else:
            # For continuous actions
            mean = action_logits[:, : self.atn_dim[0]]
            log_std = action_logits[:, self.atn_dim[0] :]
            std = F.softplus(log_std) + 1e-4
            dist = torch.distributions.Normal(mean, std)
            actions = dist.sample()
            action_logp = dist.log_prob(actions).sum(dim=-1)

        return {
            Columns.ACTIONS: actions,
            Columns.ACTION_LOGP: action_logp,
        }

    @override(TorchRLModule)
    def _forward_train(self, batch: dict[str, Any], **kwargs) -> dict[str, Any]:
        """Forward pass for training.

        Args:
            batch: Input batch with Columns.OBS and Columns.ACTIONS keys.

        Returns:
            Dictionary with action distribution inputs, action log probs, and values.
        """
        obs = batch[Columns.OBS]
        embedding = self._encode_observations(obs)
        action_logits = self._compute_action_logits(embedding)
        values = self._compute_value(embedding)

        # Compute action log probs if actions are provided
        output = {
            Columns.ACTION_DIST_INPUTS: action_logits,
            Columns.VF_PREDS: values.squeeze(-1),
        }

        if Columns.ACTIONS in batch:
            actions = batch[Columns.ACTIONS]
            if not self.is_continuous:
                # For MultiDiscrete([N]), actions is [batch, 1], squeeze to [batch]
                dist = torch.distributions.Categorical(logits=action_logits)
                action_logp = dist.log_prob(actions.squeeze(-1))
            else:
                mean = action_logits[:, : self.atn_dim[0]]
                log_std = action_logits[:, self.atn_dim[0] :]
                std = F.softplus(log_std) + 1e-4
                dist = torch.distributions.Normal(mean, std)
                action_logp = dist.log_prob(actions).sum(dim=-1)

            output[Columns.ACTION_LOGP] = action_logp

        return output

    # Explicitly expose distribution classes for the new API stack
    def get_inference_action_dist_cls(self):
        return self.action_dist_cls

    def get_exploration_action_dist_cls(self):
        return self.action_dist_cls

    def get_train_action_dist_cls(self):
        return self.action_dist_cls

    @override(ValueFunctionAPI)
    def compute_values(self, batch: dict[str, Any], embeddings: dict[str, Any] | None = None) -> TensorType:
        """Compute value function estimates.

        Args:
            batch: Input batch with Columns.OBS key.
            embeddings: Optional pre-computed embeddings (not used).

        Returns:
            Value estimates of shape [batch].
        """
        obs = batch[Columns.OBS]
        embedding = self._encode_observations(obs)
        values = self._compute_value(embedding)
        return values.squeeze(-1)

    @override(InferenceOnlyAPI)
    def get_non_inference_attributes(self) -> list[str]:
        """Return attributes not needed for inference.

        These are the module components only used during training,
        such as the value function head.

        Returns:
            List of attribute names that are only needed for training.
        """
        return ["value_fn"]
