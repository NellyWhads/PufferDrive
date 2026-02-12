"""Single-agent RLlib environment wrapper for PufferDrive.

This module provides a single-agent gymnasium.Env wrapper that works with
RLlib's standard vectorization. Each DriveSingleAgentEnv wraps one Drive
instance with num_agents=1, allowing RLlib to handle all vectorization.
"""

import gymnasium
import numpy as np
from typing import Any

from pufferlib.ocean.rllib_env import get_drive_env_kwargs, get_policy_config, get_train_config


class DriveSingleAgentEnv(gymnasium.Env):
    """Single-agent gymnasium.Env wrapper for Drive.

    This wrapper creates a Drive instance with num_agents=1 and exposes it
    as a standard gymnasium.Env. RLlib can then create multiple instances
    and vectorize them using its built-in mechanisms.

    The action space is converted from MultiDiscrete([91]) to Discrete(91)
    for simpler RLlib compatibility, since there's only one action dimension.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, env_config: dict[str, Any] | None = None):
        """Initialize the single-agent Drive environment.

        Args:
            env_config: Configuration dictionary from RLlib's EnvContext.
                Expected keys:
                - config_path (optional): Path to drive.ini config file.
                - num_maps (optional): Number of maps to use (default: 100).
                - Any other Drive.__init__ kwargs to override config values.
                Note: num_agents is always set to 1 and cannot be overridden.
        """
        super().__init__()

        # Import here to avoid circular imports
        from pufferlib.ocean.drive.drive import Drive

        # Handle None env_config
        if env_config is None:
            env_config = {}

        # Make a copy to avoid modifying the original
        env_config = dict(env_config)

        # Extract config_path if provided
        config_path = env_config.pop("config_path", None)

        # Get base kwargs from config file
        env_kwargs = get_drive_env_kwargs(config_path=config_path)

        # Apply env_config overrides (excluding RLlib-specific keys)
        excluded_keys = {"worker_index", "vector_index", "num_workers", "remote", "num_envs"}
        for key, value in env_config.items():
            if key not in excluded_keys:
                env_kwargs[key] = value

        # Force num_agents=1 for single-agent wrapper
        env_kwargs["num_agents"] = 1

        # Use fewer maps by default for single-agent (can be overridden)
        if "num_maps" not in env_config:
            env_kwargs["num_maps"] = min(env_kwargs.get("num_maps", 100), 100)

        # Create the Drive environment with 1 agent
        self.drive = Drive(**env_kwargs)

        # Use a more permissive observation space than Drive's default
        # Drive observations can sometimes have values slightly outside [-1, 2]
        # Use [-inf, inf] to avoid RLlib's strict bounds checking
        obs_shape = self.drive.single_observation_space.shape
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs_shape,
            dtype=np.float32,
        )

        # Convert MultiDiscrete([91]) to Discrete(91) for simpler RLlib compatibility
        # Drive uses MultiDiscrete([7*13]) = MultiDiscrete([91]) for classic discrete actions
        nvec = self.drive.single_action_space.nvec
        if len(nvec) == 1:
            # Single dimension MultiDiscrete is equivalent to Discrete
            self.action_space = gymnasium.spaces.Discrete(int(nvec[0]))
            self._action_is_joint = True
        else:
            # Multi-dimension MultiDiscrete - keep as is
            self.action_space = self.drive.single_action_space
            self._action_is_joint = False

        # Store env attributes for model config
        self.ego_features = self.drive.ego_features
        self.max_partner_objects = self.drive.max_partner_objects
        self.partner_features = self.drive.partner_features
        self.max_road_objects = self.drive.max_road_objects
        self.road_features = self.drive.road_features
        self.dynamics_model = self.drive.dynamics_model

        self._initialized = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment.

        Args:
            seed: Random seed for the environment.
            options: Additional options (unused).

        Returns:
            Tuple of (observation, info) for the single agent.
        """
        self._initialized = True

        # Reset Drive and get batched observations
        obs, _ = self.drive.reset(seed=seed if seed is not None else 0)

        # Return single agent observation (index 0)
        return obs[0], {}

    def step(self, action: int | np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Take a step in the environment.

        Args:
            action: Action to take. For Discrete action space, this is an int.
                    For MultiDiscrete, this is an array.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        if not self._initialized:
            raise RuntimeError("Environment must be reset before stepping")

        # Convert action to the format Drive expects
        if self._action_is_joint:
            # Discrete action -> wrap in array with shape (1, 1) for Drive
            drive_action = np.array([[action]], dtype=np.int64)
        else:
            # MultiDiscrete action -> wrap in array with shape (1, num_dims)
            drive_action = np.array([action], dtype=np.int64)

        # Step Drive and get batched results
        obs, rewards, terminals, truncations, info = self.drive.step(drive_action)

        # Return single agent results (index 0)
        return (
            obs[0],
            float(rewards[0]),
            bool(terminals[0]),
            bool(truncations[0]),
            {},
        )

    def render(self):
        """Render the environment."""
        return self.drive.render()

    def close(self):
        """Close the environment and release resources."""
        if hasattr(self, "drive") and self.drive is not None:
            self.drive.close()


def drive_single_agent_creator(env_config: dict[str, Any] | None = None) -> DriveSingleAgentEnv:
    """Factory function to create a DriveSingleAgentEnv.

    This function is designed to be used with RLlib's environment registration.

    Args:
        env_config: Configuration dictionary from RLlib's EnvContext.

    Returns:
        A DriveSingleAgentEnv instance.
    """
    return DriveSingleAgentEnv(env_config)
