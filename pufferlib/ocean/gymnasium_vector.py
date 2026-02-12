from typing import Any

import gymnasium
import numpy as np
import pufferlib
from gymnasium.core import ObsType
from gymnasium.vector import AutoresetMode
from pufferlib.emulation import check_space, _seed_and_reset
from pufferlib.ocean.drive.drive import Drive


class GymnasiumPufferEnv(gymnasium.vector.VectorEnv):
    """Gymnasium VectorEnv wrapper for PufferDrive's Drive environment.

    This wrapper presents a single Drive instance (which manages multiple agents internally)
    as a gymnasium.vector.VectorEnv where num_envs equals the number of agents in the
    underlying Drive environment.

    The Drive environment handles agent respawning internally, so autoreset is disabled
    at the VectorEnv level.
    """

    # Metadata for gymnasium VectorEnv compatibility
    metadata = {"autoreset_mode": AutoresetMode.DISABLED}

    def __init__(self, env: Drive, buf=None, skip_space_check: bool = False):
        """Initialize the VectorEnv wrapper.

        Args:
            env: The Drive environment instance to wrap.
            buf: Optional buffer for observations/rewards (used by pufferlib).
            skip_space_check: If True, skip observation and action space validation.
                This is useful for RLlib integration where boundary values may cause
                issues with strict space checking.
        """
        self.env = env
        self.skip_space_check = skip_space_check

        self.initialized = False

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.single_observation_space = self.env.single_observation_space
        self.single_action_space = self.env.single_action_space

        self.num_envs = self.env.num_agents
        self.num_agents = self.env.num_agents

        self.env_num_envs = self.env.num_envs
        self.agent_offsets = self.env.agent_offsets
        # agent_offset = number of agents per sub-environment (training map is 4 for all envs)

        self.observations = self.rewards = self.terminals = self.truncations = self.masks = np.zeros(())
        pufferlib.set_buffers(self, buf)  # self.observation, reward, etc are defined in here

        self.is_observation_checked = skip_space_check  # Skip check if requested
        self.is_action_checked = skip_space_check  # Skip check if requested

    @property
    def render_mode(self):
        return self.env.render_mode

    def seed(self, seed):
        self.env.seed(seed)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        self.initialized = True

        ob, info = _seed_and_reset(self.env, seed)
        if not self.is_observation_checked:
            # print(f'{ob.shape=}, {self.observation_space.shape=}, {self.observations.shape=}')
            # print(f'{np.min(ob)=}, {np.min(self.observation_space.low)=}')
            # print(f'{np.max(ob)=}, {np.max(self.observation_space.high)=}')
            self.is_observation_checked = check_space(ob, self.observation_space)

        self.observations[:] = ob
        self.rewards[:] = 0
        self.terminals[:] = False
        self.truncations[:] = False

        return self.observations, {} # {"report": info}

    def step(self, action):
        """Execute an action and return (observation, reward, done, info)"""
        if not self.initialized:
            raise pufferlib.APIUsageError("step() called before reset()")

        if not self.is_action_checked:
            self.is_action_checked = check_space(action, self.env.action_space)

        ob, reward, terminal, truncated, info = self.env.step(action)

        self.observations[:] = ob
        self.rewards[:] = reward
        self.terminals[:] = terminal
        self.truncations[:] = truncated

        return self.observations, reward, terminal, truncated, {} # {"report": info}

    def render(self):
        return self.env.render()

    def close(self):
        """Close the environment and release resources."""
        if hasattr(self.env, "close"):
            self.env.close()
