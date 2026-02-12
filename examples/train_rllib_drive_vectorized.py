#!/usr/bin/env python3
"""RLlib IMPALA training (new API stack) with vectorized PufferDrive.

This script uses RLlib's new API stack with IMPALA and the pre-vectorized
`GymnasiumPufferEnv`, where a single Drive instance manages many agents
(`num_envs == num_agents`). It mirrors the PufferLib training setup while
using RLlib components.

Key points:
- Uses VectorizeMode.VECTOR_ENTRY_POINT to tell RLlib the env is already vectorized.
- Single EnvRunner by default; num_envs_per_env_runner must equal num_agents.
- RLModuleSpec with DriveRLModule (mirrors pufferlib/ocean/torch.py architecture).

Wandb Integration:
- Metrics are logged with the same naming convention as PufferLib for comparison.
- Use --wandb to enable logging, --wandb-project to set project name.

Environment Variables (for wandb):
    WANDB_API_KEY: Your wandb API key (required for wandb logging)
    WANDB_ENTITY: Your wandb username or team name (optional)
    WANDB_BASE_URL: Custom wandb server URL (optional, for self-hosted)
"""

import argparse
import os
import time
from typing import Any

from gymnasium import VectorizeMode
import ray
from ray import tune
from ray.rllib.algorithms.impala import IMPALAConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from pufferlib.ocean.rllib_vectorized_env import drive_vectorized_env_creator
from pufferlib.ocean.rllib_env import get_policy_config, get_train_config
from pufferlib.ocean.rllib_module import DriveRLModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PufferDrive with RLlib IMPALA (vectorized, new API stack)")

    # Scaling
    parser.add_argument("--num-env-runners", type=int, default=1, help="Number of EnvRunners (default: 1)")
    parser.add_argument("--num-agents", type=int, default=1024, help="Number of agents per Drive env (default: 1024)")
    parser.add_argument(
        "--rollout-fragment-length",
        type=int,
        default=50,
        help="Steps per env before sending to learner (default: 50)",
    )
    parser.add_argument("--num-gpus", type=float, default=1.0, help="GPUs for learner (default: 1.0)")

    # Environment
    parser.add_argument("--num-maps", type=int, default=100, help="Number of maps to use (default: 100)")
    parser.add_argument("--config-path", type=str, default=None, help="Path to drive.ini (default: package default)")

    # Training
    parser.add_argument("--num-iterations", type=int, default=200, help="Training iterations (default: 200)")
    parser.add_argument("--checkpoint-freq", type=int, default=50, help="Checkpoint every N iters (default: 50)")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/rllib_impala_drive_vectorized",
        help="Checkpoint directory",
    )

    # Quick test overrides
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="Use small settings for quick validation (num_agents=32, num_env_runners=1, rollout=20, iterations=2)",
    )

    # Wandb settings
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument(
        "--wandb-project", type=str, default="pufferdrive-rllib", help="Wandb project name (default: pufferdrive-rllib)"
    )
    parser.add_argument("--wandb-run", type=str, default=None, help="Wandb run name (default: auto-generated)")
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


def build_model_config(env, config_path: str | None) -> tuple[dict, Any, Any]:
    """Build custom model config and extract spaces from a temp env."""
    policy_cfg = get_policy_config(config_path)

    custom_model_config = {
        "input_size": policy_cfg.get("input_size", 64),
        "hidden_size": policy_cfg.get("hidden_size", 256),
        "ego_dim": env.ego_features,
        "max_partner_objects": env.max_partner_objects,
        "partner_features": env.partner_features,
        "max_road_objects": env.max_road_objects,
        "road_features": env.road_features,
    }

    return custom_model_config, env.observation_space, env.action_space


def main():
    args = parse_args()

    if args.test_mode:
        args.num_agents = 32
        args.num_env_runners = 1
        args.rollout_fragment_length = 20
        args.num_iterations = 2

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
            tags=args.wandb_tags or ["rllib", "impala", "new-api-stack", "vectorized"],
            config={
                "algorithm": "IMPALA",
                "api_stack": "new",
                "framework": "torch",
                "num_env_runners": args.num_env_runners,
                "num_agents": args.num_agents,
                "total_parallel_agents": args.num_env_runners * args.num_agents,
                "rollout_fragment_length": args.rollout_fragment_length,
                "num_gpus": args.num_gpus,
                "num_maps": args.num_maps,
                "num_iterations": args.num_iterations,
            },
        )
        print(f"Wandb initialized: {wandb_run.url}")

    # env_config used by the vectorized env factory
    env_config = {
        "config_path": args.config_path,
        "num_maps": args.num_maps,
        "num_agents": args.num_agents,
        "render_mode": None,
    }

    # Build a temp env to extract spaces and model config
    print("Creating temporary vectorized environment to extract spaces...")
    temp_env = drive_vectorized_env_creator(env_config.copy())
    # Use SINGLE-agent spaces for RLModule (not batched spaces)
    # VectorEnv.single_observation_space / single_action_space are per-agent
    observation_space = temp_env.single_observation_space
    action_space = temp_env.single_action_space
    # Get underlying Drive env for model config
    drive_env = temp_env.env
    custom_model_config, _, _ = build_model_config(drive_env, args.config_path)
    temp_env.close()
    print(f"Observation space (single): {observation_space}")
    print(f"Action space (single): {action_space}")
    print(f"Custom model config: {custom_model_config}")

    # Compute batch sizes
    total_envs = args.num_env_runners * args.num_agents
    train_batch_size = total_envs * args.rollout_fragment_length

    # Register env with RLlib (name required)
    tune.register_env("drive_vectorized", lambda env_ctx: drive_vectorized_env_creator(env_ctx))

    # Load train config from drive.ini
    train_cfg = get_train_config(args.config_path)

    # Log training config to wandb
    if wandb_run:
        import wandb

        wandb.config.update(
            {
                "learning_rate": train_cfg.get("learning_rate", 0.003),
                "gamma": train_cfg.get("gamma", 0.98),
                "entropy_coeff": train_cfg.get("ent_coef", 0.005),
                "vf_loss_coeff": train_cfg.get("vf_coef", 2.0),
                "vtrace_clip_rho": train_cfg.get("vtrace_rho_clip", 1.0),
                "vtrace_clip_c": train_cfg.get("vtrace_c_clip", 1.0),
                "grad_clip": train_cfg.get("max_grad_norm", 1.0),
                "train_batch_size": train_batch_size,
            }
        )

    # Build IMPALA config (new API stack)
    config = (
        IMPALAConfig()
        .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
        .framework("torch")
        .environment(
            env="drive_vectorized",
            env_config=env_config,
        )
        .env_runners(
            num_env_runners=args.num_env_runners,
            num_envs_per_env_runner=args.num_agents,
            rollout_fragment_length=args.rollout_fragment_length,
            gym_env_vectorize_mode=VectorizeMode.VECTOR_ENTRY_POINT,
            # Exploration is handled in forward_exploration
            explore=True,
        )
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=DriveRLModule,
                model_config=custom_model_config,
                observation_space=observation_space,
                action_space=action_space,
            )
        )
        .learners(
            num_learners=1,
            num_gpus_per_learner=args.num_gpus,
        )
        .training(
            vtrace_clip_rho_threshold=train_cfg.get("vtrace_rho_clip", 1.0),
            vtrace_clip_pg_rho_threshold=train_cfg.get("vtrace_c_clip", 1.0),
            lr=train_cfg.get("learning_rate", 0.003),
            entropy_coeff=train_cfg.get("ent_coef", 0.005),
            vf_loss_coeff=train_cfg.get("vf_coef", 2.0),
            gamma=train_cfg.get("gamma", 0.98),
            grad_clip=train_cfg.get("max_grad_norm", 1.0),
            train_batch_size_per_learner=train_batch_size,
        )
    )

    # Build algorithm
    print("\nBuilding IMPALA algorithm (new API stack)...")
    algo = config.build()

    # Use absolute path for checkpoints to avoid pyarrow URI errors
    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"\nStarting training for {args.num_iterations} iterations...")
    print(f"EnvRunners: {args.num_env_runners}, Agents per runner: {args.num_agents}")
    print(f"Total parallel agents: {total_envs}")
    print("-" * 60)

    best_reward = float("-inf")
    start_time = time.time()

    for i in range(args.num_iterations):
        iter_start = time.time()
        result = algo.train()
        iter_time = time.time() - iter_start
        uptime = time.time() - start_time

        # New API stack metrics are under 'env_runners' and 'learners'
        env_runners = result.get("env_runners", {})
        learners = result.get("learners", {})
        default_policy = learners.get("default_policy", {})
        all_modules = learners.get("__all_modules__", {})

        # Episode metrics from env_runners (maps to PufferLib's environment/* metrics)
        episode_reward_mean = env_runners.get("episode_return_mean")
        episode_reward_min = env_runners.get("episode_return_min")
        episode_reward_max = env_runners.get("episode_return_max")
        episode_len_mean = env_runners.get("episode_len_mean")
        episode_len_min = env_runners.get("episode_len_min")
        episode_len_max = env_runners.get("episode_len_max")
        num_env_steps_sampled = env_runners.get("num_env_steps_sampled", 0)
        num_env_steps_lifetime = env_runners.get("num_env_steps_sampled_lifetime", 0)
        num_episodes = env_runners.get("num_episodes", 0)
        num_episodes_lifetime = env_runners.get("num_episodes_lifetime", 0)

        # Throughput metrics (maps to PufferLib's SPS)
        throughput_info = env_runners.get("num_env_steps_sampled_lifetime_throughput", {})
        sps = throughput_info.get("throughput_since_last_reduce", 0)

        # Learner metrics (maps to PufferLib's losses/* metrics)
        policy_loss = default_policy.get("mean_pi_loss")
        vf_loss = default_policy.get("mean_vf_loss")
        entropy = default_policy.get("entropy")
        total_loss = default_policy.get("total_loss")
        curr_entropy_coeff = default_policy.get("curr_entropy_coeff")
        learning_rate = default_policy.get("default_optimizer_learning_rate")
        grad_norm = default_policy.get("gradients_default_optimizer_global_norm")
        num_module_steps_trained = default_policy.get("num_module_steps_trained", 0)
        num_module_steps_trained_lifetime = default_policy.get("num_module_steps_trained_lifetime", 0)

        # Learner throughput
        learner_throughput_info = all_modules.get("num_env_steps_trained_lifetime_throughput", {})
        learner_sps = learner_throughput_info.get("throughput_since_last_reduce", 0)

        print(f"Iteration {i + 1}/{args.num_iterations} ({iter_time:.1f}s)")
        if episode_reward_mean is not None:
            print(
                f"  Episode reward: mean={episode_reward_mean:.4f}, "
                f"min={episode_reward_min:.4f}, max={episode_reward_max:.4f}"
            )
        else:
            print("  Episode reward: N/A (no episodes yet)")
        if episode_len_mean is not None:
            print(f"  Episode length mean: {episode_len_mean:.2f}")
        print(f"  Env steps this iter: {num_env_steps_sampled:,}, Lifetime: {num_env_steps_lifetime:,.0f}")
        print(f"  Episodes this iter: {num_episodes}, SPS: {sps:.0f}")
        if policy_loss is not None and vf_loss is not None:
            entropy_str = f", entropy={entropy:.4f}" if entropy is not None else ""
            total_str = f", total={total_loss:.4f}" if total_loss is not None else ""
            print(f"  Losses: pi={policy_loss:.4f}, vf={vf_loss:.4f}{entropy_str}{total_str}")

        # Log to wandb with PufferLib-compatible metric names
        if wandb_run:
            import wandb

            metrics = {
                # Core metrics (PufferLib naming)
                "SPS": sps,
                "agent_steps": num_env_steps_lifetime,
                "uptime": uptime,
                "epoch": i + 1,
                "learning_rate": learning_rate if learning_rate is not None else train_cfg.get("learning_rate", 0.003),
                # Environment metrics (PufferLib uses environment/* prefix)
                "environment/episode_return": episode_reward_mean,
                "environment/episode_length": episode_len_mean,
                "environment/episode_return_min": episode_reward_min,
                "environment/episode_return_max": episode_reward_max,
                "environment/episode_length_min": episode_len_min,
                "environment/episode_length_max": episode_len_max,
                "environment/num_episodes": num_episodes,
                "environment/num_episodes_lifetime": num_episodes_lifetime,
                # Losses (PufferLib uses losses/* prefix)
                "losses/policy_loss": policy_loss,
                "losses/value_loss": vf_loss,
                "losses/entropy": entropy,
                "losses/total_loss": total_loss,
                # Additional RLlib-specific metrics
                "rllib/grad_norm": grad_norm,
                "rllib/entropy_coeff": curr_entropy_coeff,
                "rllib/num_module_steps_trained": num_module_steps_trained,
                "rllib/num_module_steps_trained_lifetime": num_module_steps_trained_lifetime,
                "rllib/learner_sps": learner_sps,
                # Performance metrics (PufferLib uses performance/* prefix)
                "performance/iter_time": iter_time,
                "performance/env_steps_this_iter": num_env_steps_sampled,
            }

            # Filter out None values
            metrics = {k: v for k, v in metrics.items() if v is not None}

            wandb.log(metrics, step=int(num_env_steps_lifetime))

        if episode_reward_mean is not None and episode_reward_mean > best_reward:
            best_reward = episode_reward_mean
            print(f"  ** New best reward: {best_reward:.4f}")
            if wandb_run:
                import wandb

                wandb.run.summary["best_episode_reward"] = best_reward

        if (i + 1) % args.checkpoint_freq == 0:
            checkpoint_path = algo.save(checkpoint_dir)
            print(f"  Checkpoint saved: {checkpoint_path}")
            if wandb_run:
                import wandb

                wandb.log({"checkpoint_saved": i + 1}, step=int(num_env_steps_lifetime))

        print()

    final_checkpoint = algo.save(checkpoint_dir)
    total_time = time.time() - start_time
    print(f"\nTraining complete! Final checkpoint: {final_checkpoint}")
    if best_reward > float("-inf"):
        print(f"Best episode reward: {best_reward:.4f}")
    else:
        print("Best episode reward: N/A")
    print(f"Total training time: {total_time:.1f}s ({total_time / 3600:.2f}h)")

    # Finalize wandb
    if wandb_run:
        import wandb

        wandb.run.summary["total_training_time_s"] = total_time
        wandb.run.summary["final_checkpoint"] = str(final_checkpoint)
        wandb.run.summary["total_env_steps"] = num_env_steps_lifetime
        if best_reward > float("-inf"):
            wandb.run.summary["best_episode_reward"] = best_reward
        wandb.finish()
        print("Wandb run finished.")

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
