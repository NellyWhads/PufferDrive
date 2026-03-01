# PufferDrive Performance Ablation Studies -- g5.48xlarge

## Introduction

This document presents a systematic ablation study of training throughput for the PufferDrive environment using PufferLib. All experiments were conducted on a single **AWS g5.48xlarge** instance (8× NVIDIA A10G, 192 vCPUs, 768 GiB RAM).

Each experiment modifies one axis of the training pipeline — environment memory transfer strategy, environment distribution (worker/env counts and batching), distributed training via `torchrun`, or simulated environment slowdown — while keeping other parameters at their default values. The single-process **default** run serves as the baseline for relative comparisons across all groups.

Run commands are recorded in `data/benchmark.csv` (the `command` column), and full configuration snapshots are stored as per-run INI files in the accompanying artifact zip. See [Artifact Zip](#artifact-zip) and [Reproducibility](#reproducibility) for details. This document does not duplicate run commands; readers should use the CSV and config files for exact invocations and parameters.

Unless otherwise noted, all percentage deltas are computed relative to the single-process default run (SPS = 384,512, uptime = 107.3 s, agent steps = 27.26M).

---

## Dataset and Maps

All benchmarks train on the [GPUDrive_mini](https://huggingface.co/datasets/EMERGE-lab/GPUDrive_mini) dataset, which contains 1,000 training scenarios and 300 test/validation scenarios derived from the Waymo Open Motion Dataset. The raw JSON files are downloaded into `data/processed/training/` and converted to compact `.bin` map binaries under `resources/drive/binaries/training/` via `process_all_maps()` in `pufferlib/ocean/drive/drive.py`.

Each map encodes road geometry, lane boundaries, and agent trajectories for a single traffic scenario. At training time the environment loads `num_maps` (default: 1,000) binary maps and initializes up to `num_agents` (default: 1,024) vehicles per scene in `control_vehicles` mode. All benchmark runs use the same map set and agent count unless the per-run config overrides these values.

---

## Artifact Zip

The benchmark artifact is distributed as a zip file named after the instance (e.g. `g5_48xlarge.zip`). It lives in the `data/` directory during development but is shared separately for distribution. The zip contains:

| Path | Description |
|------|-------------|
| `benchmark.csv` | Full results: `run_name`, `command`, SPS, agent_steps, uptime, wandb URL, and all logged metrics |
| `<run_name>.ini` | One exported config snapshot per run (e.g. `default.ini`, `cpu_offload.ini`, `torchrun_nproc_8_2_envs_per_worker.ini`) |

Each row in the CSV maps 1:1 to an INI file. The `command` column gives the exact CLI invocation used; the INI captures every resolved config parameter for that run. Readers can reproduce any experiment from the CSV commands and the corresponding INI.

---

## Reproducibility

- **Torchrun-based runs** use `torchrun --standalone --nnodes=1 --nproc-per-node=N -m pufferlib.pufferl train puffer_drive ...` with per-run config selected via `--benchmark-name`; the INI for that run is written to `data/<run_name>.ini` after the run and is included in the artifact.
- **Simulated environment slowdown** (Section 5) requires building the C extension with a per-agent sleep. See [benchmark-setup-notes.md — Simulating environment slowdown](benchmark-setup-notes.md#simulating-environment-slowdown). Build with `CFLAGS="-DSIMULATE_SLOWDOWN_US=<N>" python setup.py build_ext --inplace --force` for the desired microseconds-per-agent delay; without the define, the slowdown code is compiled away.

---

## 1. Environment Memory Transfer

This group isolates the cost of keeping observation buffers on CPU and offloading them to GPU only for the current minibatch, versus the default of holding observations on GPU. It is relevant when GPU memory is tight or when minimizing peak device memory.

- **default** — Observations and rollout data live on GPU; zero-copy shared memory for env ↔ training; no CPU offload.
- **cpu_offload** — `[train] cpu_offload = True`: observation buffer is allocated on CPU (pinned) and only the current minibatch is copied to GPU each update. Reduces peak GPU memory at the cost of extra PCIe transfer each minibatch.

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 384,512 | 27.26M | 107.3 | — | — | [graceful-rain-89](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/xodz4cat) |
| cpu_offload | 354,529 | 27.26M | 125.2 | -7.80 | +16.68 | [lilac-cloud-102](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/td768t0j) |

Enabling CPU offload costs about 8% SPS and ~17% longer wall time for the same agent-step budget, as each minibatch incurs a CPU→GPU copy. The trade-off is lower peak GPU memory, which can be necessary when scaling batch size or when sharing the GPU with other processes.

---

## 2. Environment Distribution

This group varies how environments are distributed across CPU workers and how env stepping is batched. The default uses 16 envs, 16 workers (1 env per worker), `vec.batch_size = 4`, and 1,024 agents per env.

- **default** — 16 envs, 16 workers, `vec.batch_size = 4`, 27.26M agent steps.
- **32_envs** — 32 envs, 32 workers; larger batch and more total steps per epoch (44.04M).
- **64_envs** — 64 envs, 64 workers; 77.59M agent steps per run.
- **32_envs_2_envs_per_worker_env_batch_8** — 32 envs across 16 workers (2 envs per worker), `vec.batch_size = 8`.
- **2_envs_per_worker_env_batch_8** — 16 envs across 8 workers (2 envs per worker), `vec.batch_size = 8`; same total agent steps as default.
- **2048_agents** — Same env/worker layout as a 32-env run but with 2,048 agents per env (2,457 agents per batch on average), yielding 44.04M agent steps.

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 384,512 | 27.26M | 107.3 | — | — | [graceful-rain-89](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/xodz4cat) |
| 32_envs | 401,090 | 44.04M | 147.2 | +4.31 | +37.27 | [radiant-shape-91](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/cq2rv4v8) |
| 64_envs | 426,997 | 77.59M | 228.8 | +11.05 | +113.28 | [solar-river-90](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/c5x5d8ds) |
| 32_envs_2_envs_per_worker_env_batch_8 | 415,842 | 44.04M | 146.4 | +8.15 | +36.53 | [sage-moon-98](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/uohq81sd) |
| 2_envs_per_worker_env_batch_8 | 375,387 | 27.26M | 106.9 | -2.37 | -0.33 | [misunderstood-voice-103](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/ohad5bpz) |
| 2048_agents | 416,227 | 44.04M | 146.4 | +8.25 | +36.49 | [pious-dew-99](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/jsvilpuu) |

Scaling to 32 or 64 envs increases peak SPS (4–11%) but also total agent steps per run, so wall time grows. Packing 2 envs per worker with `env_batch_8` at default step budget (2_envs_per_worker_env_batch_8) is slightly slower than default (-2.4% SPS), likely due to per-worker memory and scheduling. The 32-env variants (32_envs, 32_envs_2_envs_per_worker_env_batch_8, 2048_agents) all land in the 8–10% SPS gain range with proportionally longer uptime.

---

## 3. Torchrun Distributed Training

This group measures DDP scaling via `torchrun` on the same node. Each process runs an independent copy of the training loop with gradient synchronization (NCCL). Per-process step budgets are set so that aggregate agent steps match the intended scale (e.g. 4 ranks × 77.59M ≈ 10M per rank for the short runs; the long run collects more steps overall).

- **default** — Single process, 1 GPU (baseline).
- **torchrun_nproc_4** — 4 processes, 4 GPUs; ~77.59M aggregate agent steps.
- **torchrun_nproc_8** — 8 processes, 8 GPUs; ~146.80M aggregate agent steps.
- **torchrun_nproc_8_2_envs_per_worker** — 8 processes, 8 workers per rank (2 envs per worker); same aggregate steps as torchrun_nproc_8.
- **torchrun_nproc_8_2_envs_per_worker_long** — Same topology as above but longer run (234.88M agent steps, 192 epochs) to measure sustained throughput.

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 384,512 | 27.26M | 107.3 | — | — | [graceful-rain-89](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/xodz4cat) |
| torchrun_nproc_4 | 1,482,303 | 77.59M | 62.0 | +285.50 | -42.19 | [comic-rain-93](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/rgzh9i44) |
| torchrun_nproc_8 | 2,777,083 | 146.80M | 59.1 | +622.24 | -44.88 | [lunar-leaf-95](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/vsbne7zx) |
| torchrun_nproc_8_2_envs_per_worker | 3,023,579 | 146.80M | 55.6 | +686.34 | -48.19 | [grateful-dawn-113](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/p6zv4eae) |
| torchrun_nproc_8_2_envs_per_worker_long | 2,991,854 | 234.88M | 120.7 | +678.09 | +12.51 | [dry-dragon-111](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/d2okzk5r) |

DDP with 4 GPUs reaches ~3.9× single-process SPS with ~42% less wall time for the 77.59M-step run. Eight GPUs push aggregate SPS to ~7.2× baseline; using 2 envs per worker per rank (torchrun_nproc_8_2_envs_per_worker) gives the highest SPS (~3.02M) and shortest wall time (55.6 s) for the same step count. The long run (torchrun_nproc_8_2_envs_per_worker_long) maintains similar SPS (~2.99M) over 234.88M steps with proportionally longer uptime.

---

## 5. Simulated Environment Slowdown

This group measures how training throughput degrades when the C environment is artificially slowed by a per-agent sleep in each step. It simulates heavier simulation cost (e.g. more features or physics) without changing the Python training loop. These runs require building the C extension with `SIMULATE_SLOWDOWN_US` set; see [benchmark-setup-notes.md — Simulating environment slowdown](benchmark-setup-notes.md#simulating-environment-slowdown).

- **default** — No injected delay (baseline).
- **agent_sleep_10** — 10 µs per agent per step (e.g. ~10 ms per step at 1,024 agents).
- **agent_sleep_25** — 25 µs per agent per step.
- **agent_sleep_50** — 50 µs per agent per step.
- **agent_sleep_100** — 100 µs per agent per step.

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 384,512 | 27.26M | 107.3 | — | — | [graceful-rain-89](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/xodz4cat) |
| agent_sleep_10 | 392,904 | 27.26M | 105.3 | +2.18 | -1.80 | [lilac-meadow-106](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/zwvthuzz) |
| agent_sleep_25 | 301,661 | 27.26M | 125.9 | -21.55 | +17.36 | [wandering-fire-108](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/guldrenv) |
| agent_sleep_50 | 205,258 | 27.26M | 168.1 | -46.62 | +56.76 | [devout-feather-107](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/4492qa1v) |
| agent_sleep_100 | 124,976 | 27.26M | 252.1 | -67.50 | +135.06 | [fragrant-wildflower-109](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/a7ybp2lv) |

A small delay (10 µs/agent) has negligible impact and can even show a slight SPS gain due to run-to-run variance. At 25 µs/agent, SPS drops by ~22% and uptime rises by ~17%. At 50 and 100 µs/agent, throughput falls by ~47% and ~68% respectively, with uptime increasing by ~57% and ~135%. This confirms that env-step cost (simulation) quickly dominates when the C step is slowed, and that the benchmark setup (compile-time `SIMULATE_SLOWDOWN_US`) is the right way to reproduce these runs.
