"""Custom RLlib TorchModelV2 for PufferDrive.

This module defines a TorchModelV2 that replicates the neural network
architecture from pufferlib/ocean/torch.py Drive model, for use with
RLlib's old (but stable) API stack.

Works with both Discrete(91) and MultiDiscrete action spaces - RLlib
determines num_outputs based on the action space automatically.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
from ray.rllib.utils.typing import TensorType, ModelConfigDict


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Initialize a linear layer with orthogonal weights."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class DriveModel(TorchModelV2, nn.Module):
    """Custom TorchModelV2 that mirrors the Drive policy from pufferlib/ocean/torch.py.

    This model implements the same encoder architecture:
    - Ego encoder: processes ego agent features
    - Road encoder: processes road segment features with one-hot encoding
    - Partner encoder: processes partner agent features
    - Shared embedding: combines all encoded features
    - Actor head: outputs action logits
    - Value head: outputs state value estimate
    """

    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs,
        model_config: ModelConfigDict,
        name: str,
    ):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # Get custom model config
        custom_model_config = model_config.get("custom_model_config", {})
        self.input_size = custom_model_config.get("input_size", 64)
        self.hidden_size = custom_model_config.get("hidden_size", 256)

        # Get observation dimensions
        self.ego_dim = custom_model_config.get("ego_dim", 8)
        self.max_partner_objects = custom_model_config.get("max_partner_objects", 127)
        self.partner_features = custom_model_config.get("partner_features", 8)
        self.max_road_objects = custom_model_config.get("max_road_objects", 32)
        self.road_features = custom_model_config.get("road_features", 6)
        self.road_features_after_onehot = self.road_features + 6  # 7 one-hot classes - 1 original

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

        # Actor head - num_outputs is determined by RLlib based on action space
        self.actor = layer_init(nn.Linear(self.hidden_size, num_outputs), std=0.01)

        # Value head
        self.value_branch = layer_init(nn.Linear(self.hidden_size, 1), std=1.0)

        # Store last features for value function
        self._features = None

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens) -> tuple[TensorType, list]:
        """Forward pass through the model.

        Args:
            input_dict: Dictionary with 'obs' key containing observations.
            state: RNN state (unused, we're not using RNN).
            seq_lens: Sequence lengths (unused).

        Returns:
            Tuple of (action logits, state).
        """
        obs = input_dict["obs"].float()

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
        self._features = F.relu(self.shared_embedding(concat_features))

        # Compute action logits
        logits = self.actor(self._features)

        return logits, state

    @override(TorchModelV2)
    def value_function(self) -> TensorType:
        """Compute value function using cached features from forward pass."""
        assert self._features is not None, "must call forward() first"
        return self.value_branch(self._features).squeeze(-1)
