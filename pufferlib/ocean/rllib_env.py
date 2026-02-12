"""RLlib environment utilities for PufferDrive.

This module provides helper functions to create RLlib-compatible environments
from the Drive environment, including configuration loading from drive.ini.
"""

import configparser
import os
from typing import Any

# Package directory for resolving relative paths
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_INI_FILE = os.path.join(_PACKAGE_DIR, "config", "ocean", "drive.ini")


def get_drive_env_kwargs(
    config_path: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Load environment configuration from drive.ini and return kwargs for Drive.

    Args:
        config_path: Path to the INI config file. If None, uses the default
            config at pufferlib/config/ocean/drive.ini.
        **overrides: Additional keyword arguments to override config values.
            Common overrides include: num_agents, action_type, dynamics_model.

    Returns:
        Dictionary of keyword arguments suitable for Drive(**kwargs).
    """
    config_path = config_path or _DEFAULT_INI_FILE

    config = configparser.ConfigParser()
    config.read(config_path)

    # Parse [env] section
    env_kwargs = {}
    if config.has_section("env"):
        for key, value in config.items("env"):
            # Parse the value to the appropriate type
            env_kwargs[key] = _parse_ini_value(value)

    # Resolve map_dir relative to package directory if it's relative
    if "map_dir" in env_kwargs:
        map_dir = env_kwargs["map_dir"]
        if not os.path.isabs(map_dir):
            env_kwargs["map_dir"] = os.path.join(_PACKAGE_DIR, map_dir)

    # Apply overrides
    env_kwargs.update(overrides)

    return env_kwargs


def _parse_ini_value(value: str) -> Any:
    """Parse an INI string value to the appropriate Python type."""
    # Remove quotes if present
    value = value.strip()
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]

    # Handle comments
    if "#" in value:
        value = value.split("#")[0].strip()
    if ";" in value:
        value = value.split(";")[0].strip()

    # Try to parse as different types
    lower_value = value.lower()
    if lower_value in ("true", "yes", "on"):
        return True
    if lower_value in ("false", "no", "off"):
        return False
    if lower_value in ("none", "null"):
        return None

    # Try integer
    try:
        # Handle underscores in numbers (e.g., 1_000_000)
        return int(value.replace("_", ""))
    except ValueError:
        pass

    # Try float
    try:
        return float(value.replace("_", ""))
    except ValueError:
        pass

    # Return as string
    return value


def drive_env_creator(env_config: dict[str, Any] | None = None, **kwargs) -> "GymnasiumPufferEnv":
    """Create a GymnasiumPufferEnv wrapping a Drive environment.

    This function is designed to be used with RLlib's environment registration
    or passed directly to AlgorithmConfig.environment().

    Args:
        env_config: Configuration dictionary from RLlib's EnvContext.
            Expected keys:
            - config_path (optional): Path to drive.ini config file.
            - Any Drive.__init__ kwargs to override config values.
        **kwargs: Additional keyword arguments (e.g., num_envs from gymnasium's
            make_vec when using VECTOR_ENTRY_POINT mode). Note: num_envs is
            ignored since our VectorEnv's num_envs is determined by num_agents.

    Returns:
        A GymnasiumPufferEnv instance wrapping a configured Drive environment.
        This is a gymnasium.vector.VectorEnv where num_envs = num_agents.
    """
    # Import here to avoid circular imports
    from pufferlib.ocean.drive.drive import Drive
    from pufferlib.ocean.gymnasium_vector import GymnasiumPufferEnv

    # Handle both direct call and RLlib call patterns
    if env_config is None:
        env_config = {}

    # Make a copy to avoid modifying the original
    env_config = dict(env_config)

    # Extract config_path if provided
    config_path = env_config.pop("config_path", None)

    # Get base kwargs from config file
    env_kwargs = get_drive_env_kwargs(config_path=config_path)

    # Apply env_config overrides (excluding RLlib/gymnasium-specific keys)
    # num_envs is passed by gymnasium's make_vec but we determine num_envs from num_agents
    excluded_keys = {"worker_index", "vector_index", "num_workers", "remote", "num_envs"}
    for key, value in env_config.items():
        if key not in excluded_keys:
            env_kwargs[key] = value

    # Also apply kwargs (some may come from gymnasium's make_vec)
    for key, value in kwargs.items():
        if key not in excluded_keys:
            env_kwargs[key] = value

    # Create the Drive environment
    drive_env = Drive(**env_kwargs)

    # Wrap in GymnasiumPufferEnv (a gymnasium.vector.VectorEnv)
    # skip_space_check=True for RLlib since boundary values can cause false positives
    return GymnasiumPufferEnv(env=drive_env, skip_space_check=True)


def get_policy_config(config_path: str | None = None) -> dict[str, Any]:
    """Load policy configuration from drive.ini.

    Args:
        config_path: Path to the INI config file. If None, uses the default.

    Returns:
        Dictionary with policy configuration (input_size, hidden_size, etc.).
    """
    config_path = config_path or _DEFAULT_INI_FILE

    config = configparser.ConfigParser()
    config.read(config_path)

    policy_kwargs = {}
    if config.has_section("policy"):
        for key, value in config.items("policy"):
            policy_kwargs[key] = _parse_ini_value(value)

    return policy_kwargs


def get_train_config(config_path: str | None = None) -> dict[str, Any]:
    """Load training configuration from drive.ini.

    Args:
        config_path: Path to the INI config file. If None, uses the default.

    Returns:
        Dictionary with training configuration (lr, gamma, etc.).
    """
    config_path = config_path or _DEFAULT_INI_FILE

    config = configparser.ConfigParser()
    config.read(config_path)

    train_kwargs = {}
    if config.has_section("train"):
        for key, value in config.items("train"):
            train_kwargs[key] = _parse_ini_value(value)

    return train_kwargs
