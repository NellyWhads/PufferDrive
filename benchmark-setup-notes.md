# Benchmark Environment Setup Notes

## Installing Ray for benchmarks

The Ray-based benchmarks (`scripts/train_ray.py`) require the `ray[default,train]` extras. Install them into your environment with:

```bash
uv pip install "ray[default,train]"
```

## Simulating environment slowdown

To study how training throughput degrades as simulation cost increases, you can inject a per-agent sleep into each `c_step` call. This is controlled by the `SIMULATE_SLOWDOWN_US` compile-time define, which adds a `usleep(N * active_agent_count)` after `compute_observations` in `drive.h`.

When the define is not set, the code compiles away entirely.

### Build with slowdown

```bash
CFLAGS="-DSIMULATE_SLOWDOWN_US=10" python setup.py build_ext --inplace --force
```

The value is in microseconds per agent per step. For example, `10` means 10us per agent -- an env with 1024 active agents would sleep ~10ms per `c_step` call.

### Build without slowdown (normal)

```bash
python setup.py build_ext --inplace --force
```
