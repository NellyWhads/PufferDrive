#!/usr/bin/env python3
"""Run one distributed Puffer training job with Ray TorchTrainer.

This launcher keeps the default repo training flow unchanged and simply runs
`pufferlib.pufferl.train()` inside Ray Train workers.

Examples:

DDP over 8 GPUs (1 worker/GPU):

    python scripts/train_ray.py \
      --env-name puffer_drive \
      --num-workers 8 \
      --gpus-per-worker 1 \
      -- \
      --wandb \
      --wandb-project rllib-puffer-experiments \
      --wandb-group wakanda-forever \
      --benchmark-csv data/benchmark.csv \
      --benchmark-name ray_ddp_16

Fractional GPU mode with 2 workers sharing one GPU:

    python scripts/train_ray.py \
      --env-name puffer_drive \
      --num-workers 2 \
      --gpus-per-worker 0.5 \
      -- \
      --wandb \
      --wandb-project rllib-puffer-experiments \
      --wandb-group wakanda-forever
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys

import ray
from ray.train import RunConfig, ScalingConfig
from ray.train.torch import TorchConfig, TorchTrainer



def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch distributed puffer training with Ray TorchTrainer.")
    parser.add_argument("--env-name", default="puffer_drive", help="Environment name passed to puffer train")
    parser.add_argument("--num-workers", type=int, default=1, help="Number of distributed training workers")
    parser.add_argument("--gpus-per-worker", type=float, default=1.0, help="GPUs per worker (supports fractions)")
    parser.add_argument("--cpus-per-worker", type=float, default=multiprocessing.cpu_count() - 4, help="CPUs per worker")
    parser.add_argument("--ray-address", default=None, help="Ray address (default: start/use local runtime)")
    parser.add_argument(
        "train_args",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to puffer train (prefix with '--')",
    )

    args = parser.parse_args()
    if args.train_args and args.train_args[0] == "--":
        args.train_args = args.train_args[1:]
    return args


def _worker_train_loop(config: dict) -> None:
    env_name = config["env_name"]
    extra_args = config["train_args"]

    # train() is called directly with env_name, so argv should only contain
    # optional flags consumed by load_config().
    sys.argv = ["puffer", *extra_args]
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    from pufferlib.pufferl import train

    train(env_name=env_name)


def main() -> None:
    args = _parse_args()
    is_fractional_multi_worker = args.num_workers > 1 and 0 < args.gpus_per_worker < 1
    backend = "gloo" if is_fractional_multi_worker else "nccl"
    if is_fractional_multi_worker:
        print(
            "Fractional GPU mode enabled: using gloo backend because NCCL requires one process per physical GPU.",
            flush=True,
        )
    ray.init(address=args.ray_address, ignore_reinit_error=True)

    trainer = TorchTrainer(
        train_loop_per_worker=_worker_train_loop,
        train_loop_config={
            "env_name": args.env_name,
            "train_args": args.train_args,
        },
        torch_config=TorchConfig(backend=backend),
        scaling_config=ScalingConfig(
            num_workers=args.num_workers,
            use_gpu=args.gpus_per_worker > 0,
            resources_per_worker={
                "CPU": args.cpus_per_worker,
                "GPU": args.gpus_per_worker,
            },
        ),
        run_config=RunConfig(name=f"ray_torchtrainer_{args.env_name}"),
    )

    result = trainer.fit()
    print(result, flush=True)


if __name__ == "__main__":
    main()
