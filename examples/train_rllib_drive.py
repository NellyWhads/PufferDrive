#!/usr/bin/env python3
"""RLlib IMPALA training script for PufferDrive.

This script sets up and runs IMPALA training using Ray RLlib with the PufferDrive
environment. It uses a custom TorchModelV2 that mirrors the architecture from
pufferlib/ocean/torch.py.

IMPALA uses V-trace importance sampling, which matches PufferLib's training
approach better than PPO.

Requirements:
    - ray[rllib] >= 2.10.0
    - torch
    - pufferlib with Drive environment compiled
    - wandb (optional, for logging)

Environment Variables (for wandb):
    WANDB_API_KEY: Your wandb API key (required for wandb logging)
    WANDB_ENTITY: Your wandb username or team name (optional, uses default if not set)

Usage:
    python examples/train_rllib_drive.py [--num-env-runners 16] [--num-envs-per-runner 16]

Example:
    # Default: 16 EnvRunners x 16 envs = 256 total Drive instances
    python examples/train_rllib_drive.py

    # With wandb logging
    export WANDB_API_KEY="your-api-key"
    python examples/train_rllib_drive.py --wandb --wandb-project pufferdrive --wandb-run my-run

    # Scale up: 32 EnvRunners x 32 envs = 1024 total Drive instances
    python examples/train_rllib_drive.py --num-env-runners 32 --num-envs-per-runner 32
"""

import argparse
import os
import time

import ray
from ray import tune
from ray.rllib.algorithms.impala import IMPALAConfig
from ray.rllib.models import ModelCatalog

# Import pufferlib env helpers and model
from pufferlib.ocean.rllib_single_env import drive_single_agent_creator, DriveSingleAgentEnv
from pufferlib.ocean.rllib_env import get_policy_config, get_train_config
from pufferlib.ocean.rllib_model import DriveModel


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train PufferDrive with RLlib IMPALA")

    # Scaling settings
    parser.add_argument(
        "--num-env-runners",
        type=int,
        default=16,
        help="Number of EnvRunner workers (default: 16)",
    )
    parser.add_argument(
        "--num-envs-per-runner",
        type=int,
        default=16,
        help="Number of environments per EnvRunner (default: 16)",
    )
    parser.add_argument(
        "--num-gpus",
        type=float,
        default=1.0,
        help="Number of GPUs for the learner (default: 1.0)",
    )

    # Environment settings
    parser.add_argument(
        "--num-maps",
        type=int,
        default=100,
        help="Number of maps to use per environment (default: 100)",
    )

    # Training settings
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=1000,
        help="Number of training iterations (default: 1000)",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=100,
        help="Checkpoint frequency in iterations (default: 100)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/rllib_impala_drive",
        help="Directory to save checkpoints (default: checkpoints/rllib_impala_drive)",
    )

    # Config path
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Path to drive.ini config file (default: use package default)",
    )

    # Wandb settings
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable wandb logging",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="pufferdrive-rllib",
        help="Wandb project name (default: pufferdrive-rllib)",
    )
    parser.add_argument(
        "--wandb-run",
        type=str,
        default=None,
        help="Wandb run name (default: auto-generated)",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="Wandb entity/team (default: uses WANDB_ENTITY env var or your default)",
    )
    parser.add_argument(
        "--wandb-tags",
        type=str,
        nargs="*",
        default=None,
        help="Wandb tags for the run (e.g., --wandb-tags experiment1 baseline)",
    )

    return parser.parse_args()


def create_custom_model_config(env: DriveSingleAgentEnv, config_path: str | None = None) -> dict:
    """Create custom_model_config dict from environment and policy config.

    Args:
        env: A DriveSingleAgentEnv instance.
        config_path: Path to drive.ini for policy config.

    Returns:
        Dictionary with model configuration parameters.
    """
    policy_config = get_policy_config(config_path)

    custom_model_config = {
        "input_size": policy_config.get("input_size", 64),
        "hidden_size": policy_config.get("hidden_size", 256),
        "ego_dim": env.ego_features,
        "max_partner_objects": env.max_partner_objects,
        "partner_features": env.partner_features,
        "max_road_objects": env.max_road_objects,
        "road_features": env.road_features,
    }

    return custom_model_config


def main():
    """Main training function."""
    args = parse_args()

    # Initialize wandb if enabled
    wandb_run = None
    if args.wandb:
        try:
            import wandb
        except ImportError:
            print("ERROR: wandb not installed. Install with: pip install wandb")
            print("Or run without --wandb flag.")
            return

        # Check for API key
        if not os.environ.get("WANDB_API_KEY"):
            print("WARNING: WANDB_API_KEY not set. You may need to run 'wandb login' first.")

        # Initialize wandb
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run,
            entity=args.wandb_entity or os.environ.get("WANDB_ENTITY"),
            tags=args.wandb_tags,
            config={
                "algorithm": "IMPALA",
                "framework": "torch",
                "num_env_runners": args.num_env_runners,
                "num_envs_per_runner": args.num_envs_per_runner,
                "total_envs": args.num_env_runners * args.num_envs_per_runner,
                "num_gpus": args.num_gpus,
                "num_maps": args.num_maps,
                "num_iterations": args.num_iterations,
            },
        )
        print(f"Wandb initialized: {wandb_run.url}")

    # Initialize Ray
    ray.init(ignore_reinit_error=True)

    # Register the custom model
    ModelCatalog.register_custom_model("drive_model", DriveModel)

    # Get training config from drive.ini
    train_config = get_train_config(args.config_path)

    # Log training config to wandb
    if wandb_run:
        import wandb
        wandb.config.update({
            "lr": train_config.get("learning_rate", 0.0003),
            "gamma": train_config.get("gamma", 0.98),
            "entropy_coeff": train_config.get("ent_coef", 0.005),
            "vf_loss_coeff": train_config.get("vf_coef", 2.0),
            "vtrace_clip_rho": train_config.get("vtrace_rho_clip", 1.0),
            "vtrace_clip_c": train_config.get("vtrace_c_clip", 1.0),
            "grad_clip": train_config.get("max_grad_norm", 1.0),
        })

    # Prepare env_config for the environment factory
    env_config = {
        "config_path": args.config_path,
        "num_maps": args.num_maps,
        # Disable rendering for training
        "render_mode": None,
    }

    # Create a temporary environment to get spaces and model config
    print("Creating temporary environment to extract spaces and model config...")
    temp_env = DriveSingleAgentEnv(env_config.copy())
    observation_space = temp_env.observation_space
    action_space = temp_env.action_space
    custom_model_config = create_custom_model_config(temp_env, args.config_path)
    temp_env.close()
    del temp_env
    print(f"Observation space: {observation_space}")
    print(f"Action space: {action_space}")
    print(f"Custom model config: {custom_model_config}")

    # Register environment with Ray
    tune.register_env("drive_single_agent", drive_single_agent_creator)

    # Calculate total environments
    total_envs = args.num_env_runners * args.num_envs_per_runner
    print(f"\nTotal parallel environments: {total_envs}")

    # Build IMPALA configuration using old API stack (more stable)
    config = (
        IMPALAConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .framework("torch")
        .environment(
            env="drive_single_agent",
            env_config=env_config,
        )
        .env_runners(
            num_env_runners=args.num_env_runners,
            num_envs_per_env_runner=args.num_envs_per_runner,
            rollout_fragment_length=50,  # Collect 50 steps per env before sending to learner
        )
        .resources(
            num_gpus=args.num_gpus,
        )
        .training(
            # V-trace settings (matches PufferLib's vtrace_rho_clip=1, vtrace_c_clip=1)
            vtrace_clip_rho_threshold=train_config.get("vtrace_rho_clip", 1.0),
            vtrace_clip_pg_rho_threshold=train_config.get("vtrace_c_clip", 1.0),
            # Learning rate and optimizer
            lr=train_config.get("learning_rate", 0.0003),
            # Loss coefficients
            entropy_coeff=train_config.get("ent_coef", 0.005),
            vf_loss_coeff=train_config.get("vf_coef", 2.0),
            # Discount factor
            gamma=train_config.get("gamma", 0.98),
            # Gradient clipping
            grad_clip=train_config.get("max_grad_norm", 1.0),
            # Model configuration
            model={
                "custom_model": "drive_model",
                "custom_model_config": custom_model_config,
            },
        )
    )

    # Build the algorithm
    print("\nBuilding IMPALA algorithm...")
    algo = config.build()

    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Training loop
    print(f"\nStarting training for {args.num_iterations} iterations...")
    print(f"EnvRunners: {args.num_env_runners}, Envs per runner: {args.num_envs_per_runner}")
    print(f"Total parallel Drive instances: {total_envs}")
    print("-" * 60)

    best_reward = float("-inf")
    start_time = time.time()

    for i in range(args.num_iterations):
        iter_start = time.time()
        result = algo.train()
        iter_time = time.time() - iter_start

        # Extract key metrics from result (handle both old and new API result formats)
        sampler_results = result.get("sampler_results", {})
        episode_reward_mean = result.get("episode_reward_mean") or sampler_results.get("episode_reward_mean")
        episode_reward_min = result.get("episode_reward_min") or sampler_results.get("episode_reward_min")
        episode_reward_max = result.get("episode_reward_max") or sampler_results.get("episode_reward_max")
        episode_len_mean = result.get("episode_len_mean") or sampler_results.get("episode_len_mean")
        num_env_steps_sampled = result.get("num_env_steps_sampled") or result.get("timesteps_total", 0)
        num_episodes = result.get("episodes_this_iter") or sampler_results.get("episodes_this_iter", 0)

        # Extract learner metrics
        learner_info = result.get("info", {}).get("learner", {}).get("default_policy", {}).get("learner_stats", {})
        policy_loss = learner_info.get("policy_loss")
        vf_loss = learner_info.get("vf_loss")
        entropy = learner_info.get("entropy")
        total_loss = learner_info.get("total_loss")

        # Print progress
        print(f"Iteration {i + 1}/{args.num_iterations} ({iter_time:.1f}s)")
        if episode_reward_mean is not None:
            print(f"  Episode reward: mean={episode_reward_mean:.4f}, min={episode_reward_min:.4f}, max={episode_reward_max:.4f}")
        else:
            print("  Episode reward: N/A (no episodes completed yet)")
        if episode_len_mean is not None:
            print(f"  Episode length mean: {episode_len_mean:.2f}")
        print(f"  Total env steps: {num_env_steps_sampled:,}, Episodes this iter: {num_episodes}")
        if policy_loss is not None:
            print(f"  Losses: policy={policy_loss:.4f}, vf={vf_loss:.4f}, entropy={entropy:.4f}")

        # Log to wandb
        if wandb_run:
            import wandb
            metrics = {
                "iteration": i + 1,
                "timesteps_total": num_env_steps_sampled,
                "episodes_this_iter": num_episodes,
                "iter_time_s": iter_time,
                "total_time_s": time.time() - start_time,
            }

            # Add episode metrics if available
            if episode_reward_mean is not None:
                metrics.update({
                    "episode_reward_mean": episode_reward_mean,
                    "episode_reward_min": episode_reward_min,
                    "episode_reward_max": episode_reward_max,
                })
            if episode_len_mean is not None:
                metrics["episode_len_mean"] = episode_len_mean

            # Add learner metrics if available
            if policy_loss is not None:
                metrics.update({
                    "loss/policy": policy_loss,
                    "loss/vf": vf_loss,
                    "loss/entropy": entropy,
                    "loss/total": total_loss,
                })

            wandb.log(metrics, step=num_env_steps_sampled)

        # Track best reward
        if episode_reward_mean is not None and episode_reward_mean > best_reward:
            best_reward = episode_reward_mean
            print(f"  ** New best reward: {best_reward:.4f}")
            if wandb_run:
                import wandb
                wandb.run.summary["best_episode_reward"] = best_reward

        # Checkpoint
        if (i + 1) % args.checkpoint_freq == 0:
            checkpoint_path = algo.save(args.checkpoint_dir)
            print(f"  Checkpoint saved: {checkpoint_path}")
            if wandb_run:
                import wandb
                wandb.log({"checkpoint_saved": i + 1}, step=num_env_steps_sampled)

        print()

    # Final checkpoint
    final_checkpoint = algo.save(args.checkpoint_dir)
    print(f"\nTraining complete! Final checkpoint: {final_checkpoint}")
    if best_reward > float("-inf"):
        print(f"Best episode reward: {best_reward:.4f}")
    else:
        print("Best episode reward: N/A")

    total_time = time.time() - start_time
    print(f"Total training time: {total_time:.1f}s ({total_time / 3600:.2f}h)")

    # Finalize wandb
    if wandb_run:
        import wandb
        wandb.run.summary["total_training_time_s"] = total_time
        wandb.run.summary["final_checkpoint"] = final_checkpoint
        if best_reward > float("-inf"):
            wandb.run.summary["best_episode_reward"] = best_reward
        wandb.finish()
        print("Wandb run finished.")

    # Cleanup
    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
