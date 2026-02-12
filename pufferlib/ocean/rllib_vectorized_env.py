"""RLlib vectorized environment factory for PufferDrive.

This module provides a factory function that creates a GymnasiumPufferEnv
wrapping a Drive environment. It is intended for RLlib's vectorized
environment entry point (VECTOR_ENTRY_POINT) mode, where the environment
is already pre-vectorized with num_envs = num_agents.
"""

from typing import Any

from pufferlib.ocean.rllib_env import get_drive_env_kwargs


def drive_vectorized_env_creator(env_config: dict[str, Any] | None = None, **kwargs):
    """Create a GymnasiumPufferEnv wrapping a Drive environment.

    This mirrors the PufferLib setup where a single Drive instance manages
    all agents and presents itself as a vectorized environment with
    num_envs == num_agents.

    Args:
        env_config: Configuration dictionary from RLlib's EnvContext.
            Supported keys include:
            - config_path: path to drive.ini
            - num_agents: number of agents (also num_envs)
            - num_maps: number of maps to load
            - Any Drive.__init__ kwargs (e.g., dynamics_model, action_type)
        **kwargs: Additional kwargs from RLlib; unknown keys are ignored.

    Returns:
        A GymnasiumPufferEnv instance with num_envs = num_agents.
    """
    from pufferlib.ocean.drive.drive import Drive
    from pufferlib.ocean.gymnasium_vector import GymnasiumPufferEnv

    if env_config is None:
        env_config = {}

    env_config = dict(env_config)

    # Extract config_path if provided
    config_path = env_config.pop("config_path", None)

    # Gather base kwargs from drive.ini
    env_kwargs = get_drive_env_kwargs(config_path=config_path)

    # Apply env_config overrides, ignoring RLlib-specific keys
    excluded_keys = {"worker_index", "vector_index", "num_workers", "remote", "num_envs"}
    for key, value in env_config.items():
        if key not in excluded_keys:
            env_kwargs[key] = value

    # Apply kwargs passed by RLlib (e.g., from make_vec) while filtering reserved keys
    for key, value in kwargs.items():
        if key not in excluded_keys:
            env_kwargs[key] = value

    # Ensure num_agents is present; defaults to value from config or drive.ini
    num_agents = env_kwargs.get("num_agents", 1024)
    env_kwargs["num_agents"] = num_agents

    # Create Drive and wrap in GymnasiumPufferEnv
    drive_env = Drive(**env_kwargs)
    # Return the vector env directly; RLlib will invoke via VECTOR_ENTRY_POINT
    return GymnasiumPufferEnv(env=drive_env, skip_space_check=True)
