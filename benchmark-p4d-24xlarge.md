# PufferDrive Performance Ablation Studies -- p4d.24xlarge

## Introduction

This document presents a systematic ablation study of training throughput for the PufferDrive environment using PufferLib 3.0. All experiments were conducted on a single **AWS p4d.24xlarge** instance (8x NVIDIA A100-SXM4-40GB, 96 vCPUs, 1.1 TiB RAM).

Each experiment modifies one axis of the training pipeline -- memory transfer strategy, environment distribution, model architecture, or distributed training backend -- while keeping all other parameters at their default values. The single-process **default** run serves as the baseline for relative comparisons across all groups.

Run commands are recorded in `data/benchmark.csv` (the `command` column) and full configuration snapshots are stored as per-run INI files in the accompanying artifact zip. See [Reproducibility](#reproducibility) for details.

Unless otherwise noted, all percentage deltas are computed relative to the single-process default run (SPS = 418,514, uptime = 86.5 s).

---

## Dataset and Maps

All benchmarks train on the [GPUDrive_mini](https://huggingface.co/datasets/EMERGE-lab/GPUDrive_mini) dataset, which contains 1,000 training scenarios and 300 test/validation scenarios derived from the Waymo Open Motion Dataset. The raw JSON files are downloaded into `data/processed/training/` and converted to compact `.bin` map binaries under `resources/drive/binaries/training/` via `process_all_maps()` in `pufferlib/ocean/drive/drive.py`.

Each map encodes road geometry, lane boundaries, and agent trajectories for a single traffic scenario. At training time the environment loads `num_maps` (default: 1,000) binary maps and initializes up to `num_agents` (default: 1,024) vehicles per scene in `control_vehicles` mode. All benchmark runs use the same map set and agent count unless the per-run config overrides these values.

---

## Artifact Zip

The benchmark artifact is distributed as a zip file named after the instance (e.g. `p4d_24xlarge.zip`), located in the `data/` directory during development but shared separately for distribution. It contains:

| Path | Description |
|------|-------------|
| `benchmark.csv` | Full results: `run_name`, `command`, SPS, agent_steps, uptime, wandb URL, and all logged metrics |
| `<run_name>.ini` | One exported config snapshot per run (e.g. `default.ini`, `torchrun_nproc_4.ini`, `ray_workers_4_gpus_1_cpus_23.ini`) |

Each row in the CSV maps 1:1 to an INI file. The `command` column gives the exact CLI invocation used; the INI captures every resolved config parameter for that run.

---

## Reproducibility

- **Ray-based runs** require the Ray extras. See [benchmark-setup-notes.md -- Installing Ray for benchmarks](benchmark-setup-notes.md#installing-ray-for-benchmarks).
- **Optional environment slowdown** (injecting per-agent sleep for simulation cost studies) is documented in [benchmark-setup-notes.md -- Simulating environment slowdown](benchmark-setup-notes.md#simulating-environment-slowdown). None of the runs in this study use the slowdown flag.

---

## 1. Environment Memory Transfer

This group isolates the cost of data movement between the C environment and the Python training loop. PufferLib's default path uses shared-memory zero-copy buffers; each variant here forces an additional copy at a different stage of the pipeline.

- **default** -- Zero-copy shared memory for both obs/action and vector-env recv buffers.
- **force_obs_action_copy** -- Forces a `numpy.copy()` on observations and actions at the single-env boundary (`[env] force_obs_action_copy = True`).
- **force_vector_env_copy** -- Forces a copy of the recv buffers in the `Multiprocessing` vector-env backend (`[vec] force_vector_env_copy = True`). This disables the zero-copy optimization in the inter-process data path.
- **pickle** -- Enables `[train] emulate_ray_serialization = True`, which round-trips observations through pickle/unpickle to simulate the overhead of frameworks that serialize env data (e.g. RLlib, SampleFactory default).

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 418,514 | 27.26M | 86.5 | -- | -- | [fallen-hill-80](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/7v89adey) |
| force_obs_action_copy | 415,864 | 27.26M | 87.0 | -0.63 | +0.54 | [valiant-valley-29](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/5902mhx8) |
| force_vector_env_copy | 301,509 | 27.26M | 111.7 | -27.96 | +29.11 | [stoic-paper-110](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/juid5shg) |
| pickle | 54,105 | 27.26M | 720.3 | -87.07 | +732.53 | [honest-river-76](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/jj4x8tg6) |

Forcing obs/action copies at the single-env boundary has negligible impact (~0.6% SPS loss). The vector-env recv copy, however, costs ~28% throughput because it duplicates the entire observation tensor across all workers every step. Pickle serialization is catastrophic: an 87% SPS drop and over 8x wall-time increase, demonstrating why zero-copy shared memory is critical for high-throughput environments like Drive.

---

## 2. Environment Distribution

This group varies how environments are distributed across CPU workers and how batching interacts with the rollout loop. The default configuration uses 16 envs across 16 workers (1 env per worker), `batch_size = 4`, and `rollout_horizon = 32`.

- **default** -- 16 envs, 16 workers, batch_size 4, rollout_horizon 32.
- **env_batch_16** -- `[vec] batch_size = 16` (all envs stepped in a single batch).
- **env_batch_1** -- `[vec] batch_size = 1` (envs stepped one at a time).
- **32_envs** -- 32 envs across 32 workers; `[train] batch_size = 1048576` to match the doubled env count.
- **64_envs_overwork** -- 64 envs across 64 workers with `overwork = True`; `[train] batch_size = 2097152`.
- **2_envs_per_worker** -- 16 envs across 8 workers (2 envs per worker process).
- **4_envs_per_worker** -- 16 envs across 4 workers (4 envs per worker process).
- **32_envs_2_envs_per_worker** -- 32 envs across 16 workers; `[train] batch_size = 1048576`.
- **64_envs_2_envs_per_worker** -- 64 envs across 32 workers; `[train] batch_size = 2097152`.
- **rollout_horizon_64** -- `[train] rollout_horizon = 64`, `[train] batch_size = 1048576` (doubled horizon, doubled batch).

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 418,514 | 27.26M | 86.5 | -- | -- | [fallen-hill-80](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/7v89adey) |
| env_batch_16 | 399,381 | 27.26M | 91.7 | -4.57 | +6.00 | [classic-plasma-64](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/lq160ait) |
| env_batch_1 | 267,857 | 27.26M | 125.1 | -36.00 | +44.62 | [eternal-fog-65](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/ntk8uuzn) |
| 32_envs | 439,302 | 44.04M | 123.9 | +4.97 | +43.25 | [proud-energy-69](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/wzruq50x) |
| 64_envs_overwork | 418,198 | 77.59M | 219.3 | -0.08 | +153.41 | [genial-sound-75](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/3dyiddck) |
| 2_envs_per_worker | 391,843 | 27.26M | 90.0 | -6.37 | +3.96 | [valiant-durian-45](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/s2y15vxj) |
| 4_envs_per_worker | 343,146 | 27.26M | 98.8 | -18.01 | +14.21 | [happy-jazz-46](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/czjdf6j0) |
| 32_envs_2_envs_per_worker | 433,719 | 44.04M | 124.7 | +3.63 | +44.12 | [solar-bush-70](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/gimynv71) |
| 64_envs_2_envs_per_worker | 438,828 | 77.59M | 210.5 | +4.85 | +143.34 | [dark-breeze-71](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/e6hctpof) |
| rollout_horizon_64 | 421,320 | 44.04M | 127.7 | +0.67 | +47.62 | [sandy-meadow-81](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/r1ooqekb) |

Stepping envs one at a time (`env_batch_1`) incurs a 36% throughput penalty from serialized env calls. The default batch size of 4 is close to optimal for 16 envs. Scaling to 32 or 64 envs improves peak SPS by ~5% but proportionally increases wall time because more total agent steps are collected per epoch. Packing multiple envs per worker (2 or 4) reduces throughput due to GIL contention and increased per-worker memory pressure. Doubling the rollout horizon has minimal SPS impact (+0.7%) since the additional compute is amortized across the larger batch.

---

## 3. Transformer Model Architecture

This group compares the default LSTM-based recurrent policy against Transformer encoder variants of increasing size. The default uses `rnn_name = Recurrent` with `[policy] input_size = 64, hidden_size = 256` and `[rnn] input_size = 256, hidden_size = 256`.

- **default** -- LSTM (`Recurrent`), 614K parameters.
- **transformer_num_4** -- `TransformerRecurrent` with 4 layers (`d_model = 32, nhead = 4, dim_feedforward = 48, max_seq_len = 12`); same policy input/hidden sizes as default.
- **transformer_num_16** -- Same as above but with 16 transformer layers.
- **transformer_input_512_hidden_1024** -- `TransformerRecurrent` with 4 layers but scaled policy dimensions: `[policy] input_size = 512, hidden_size = 1024; [rnn] input_size = 1024, hidden_size = 512`.

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 418,514 | 27.26M | 86.5 | -- | -- | [fallen-hill-80](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/7v89adey) |
| transformer_num_4 | 346,895 | 27.26M | 91.5 | -17.11 | +5.76 | [balmy-bird-34](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/nwynl0z6) |
| transformer_num_16 | 151,011 | 27.26M | 216.0 | -63.92 | +149.70 | [sandy-plasma-35](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/83sqq8ch) |
| transformer_input_512_hidden_1024 | 347,447 | 27.26M | 91.4 | -16.98 | +5.69 | [bumbling-water-83](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/6icgve48) |

A 4-layer transformer with small dimensions (`d_model = 32`) costs ~17% SPS relative to the LSTM baseline. Quadrupling the layer count to 16 drops throughput by 64% and more than doubles wall time, as the forward pass becomes compute-bound. Interestingly, scaling the embedding dimensions (`input_size = 512, hidden_size = 1024`) with only 4 layers yields nearly identical throughput to the small 4-layer variant, suggesting that layer count dominates inference cost over embedding width at this scale.

---

## 4. Torchrun Distributed Training

This group measures DDP scaling via `torchrun` on the same node. Each process runs an independent copy of the training loop with gradient synchronization via NCCL (default) or Gloo. Per-process `total_timesteps` is divided by the world size to keep the aggregate step budget constant at ~10M.

- **default** -- Single process, 1 GPU.
- **torchrun_nproc_4** -- 4 processes, NCCL backend, `total_timesteps = 2,500,000` per rank.
- **torchrun_nproc_4_gloo** -- Same as above but with `distributed_backend = gloo`.
- **torchrun_nproc_8** -- 8 processes, NCCL, `total_timesteps = 1,250,000` per rank.
- **torchrun_nproc_4_2_envs_per_worker** -- 4 processes, NCCL, 8 workers (2 envs per worker per rank).
- **torchrun_nproc_8_2_envs_per_worker** -- 8 processes, NCCL, 8 workers per rank.
- **torchrun_nproc_8_2_envs_per_worker_gloo** -- 8 processes, Gloo, 8 workers per rank.

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 418,514 | 27.26M | 86.5 | -- | -- | [fallen-hill-80](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/7v89adey) |
| torchrun_nproc_4 | 1,455,807 | 77.59M | 59.3 | +247.85 | -31.43 | [gentle-durian-42](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/eoacu2uv) |
| torchrun_nproc_4_gloo | 1,421,212 | 77.59M | 61.5 | +239.59 | -28.95 | [dutiful-sea-86](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/w1oc3ula) |
| torchrun_nproc_8 | 1,759,098 | 146.80M | 88.1 | +320.32 | +1.79 | [vital-plasma-43](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/5in6ug2j) |
| torchrun_nproc_4_2_envs_per_worker | 1,572,552 | 77.59M | 55.2 | +275.75 | -36.26 | [iconic-waterfall-72](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/pzai750z) |
| torchrun_nproc_8_2_envs_per_worker | 2,513,410 | 146.80M | 62.6 | +500.56 | -27.64 | [restful-pyramid-84](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/e852zdsi) |
| torchrun_nproc_8_2_envs_per_worker_gloo | 2,572,597 | 146.80M | 62.1 | +514.70 | -28.21 | [flowing-waterfall-87](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/9rd2ia8m) |

DDP with 4 GPUs achieves ~3.5x the single-process SPS with a 31% reduction in wall time. Scaling to 8 GPUs pushes aggregate SPS to 4.2x baseline but wall time increases slightly because the per-rank step budget is halved -- the fixed overhead of initialization and gradient sync becomes proportionally larger. Combining 8 ranks with 2 envs per worker yields the highest observed throughput at 2.57M SPS (6.1x baseline) with Gloo slightly outperforming NCCL in this configuration. The Gloo advantage at 8 ranks with reduced workers is likely due to lower synchronization overhead when each process manages fewer env worker threads, reducing contention on the NVLink interconnect.

---

## 5. Ray Train Distributed Training

This group uses `scripts/train_ray.py` to launch distributed training via Ray TorchTrainer. Each Ray worker runs a full PufferLib training loop; `--gpus-per-worker` and `--cpus-per-worker` control resource allocation. Per-worker `total_timesteps` is divided by the worker count.

- **default** -- Single process (no Ray), 1 GPU, all 96 CPUs available.
- **ray_workers_1_gpus_1_cpus_92** -- 1 Ray worker, 1 GPU, 92 CPUs.
- **ray_workers_4_gpus_1_cpus_23** -- 4 workers, 1 GPU each, 23 CPUs each.
- **ray_workers_8_gpus_1_cpus_11** -- 8 workers, 1 GPU each, 11 CPUs each.
- **ray_workers_4_gpus_0.5_cpus_23** -- 4 workers, 0.5 GPU each (fractional GPU, Gloo backend auto-selected), 23 CPUs each.

| Run | SPS | Agent Steps | Uptime (s) | Delta SPS (%) | Delta Uptime (%) | Wandb |
|-----|-----|-------------|------------|---------------|-----------------|-------|
| default | 418,514 | 27.26M | 86.5 | -- | -- | [fallen-hill-80](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/7v89adey) |
| ray_workers_1_gpus_1_cpus_92 | 420,563 | 27.26M | 85.9 | +0.49 | -0.68 | [desert-moon-58](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/bbudy7d4) |
| ray_workers_4_gpus_1_cpus_23 | 1,437,967 | 77.59M | 59.8 | +243.59 | -30.91 | [skilled-sponge-59](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/lgwj4bab) |
| ray_workers_8_gpus_1_cpus_11 | 1,778,526 | 146.80M | 88.5 | +324.96 | +2.29 | [drawn-sunset-60](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/paptucew) |
| ray_workers_4_gpus_0.5_cpus_23 | 943,799 | 77.59M | 99.6 | +125.51 | +15.12 | [logical-glade-61](https://torc.wandb.io/rl-poc/rllib-puffer-experiments/runs/s383g71i) |

A single Ray worker with 1 GPU and 92 CPUs matches the non-Ray default almost exactly (+0.5% SPS), confirming that the Ray TorchTrainer wrapper adds negligible overhead. Scaling to 4 workers with 1 GPU each delivers ~3.4x SPS, closely matching the equivalent `torchrun --nproc-per-node=4` run. At 8 workers the throughput hits 1.78M SPS (4.25x) but wall time rises slightly due to the halved per-worker step budget. Fractional GPU mode (0.5 GPU per worker, 4 workers sharing 2 GPUs) achieves 2.26x SPS but is significantly slower than the full-GPU 4-worker variant, as GPU memory bandwidth becomes the bottleneck when two processes time-share the same device.
