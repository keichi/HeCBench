# HeCBench

## Build

CUDA build for this machine (RTX 3060, sm_86):

```bash
cmake -DCMAKE_BUILD_TYPE=Release -DHECBENCH_CUDA_ARCH=86 --preset cuda-sm80
cmake --build build/cuda-sm80 --parallel 12
```

Binaries land in `build/cuda-sm80/bin/cuda/<name>`; run them from `src/<name>-cuda/` when they read data files. Some benchmarks need data from `dvc pull <path>`.

## Julia + JACC.jl port (branch `jacc-port`)

- Plan: `JACC_PORTING_PLAN.md`. Procedure and conventions: the `port-to-jacc` skill (`.claude/skills/port-to-jacc/SKILL.md`).
- Ports live in `src/<name>-jacc/main.jl` and share the Julia environment and helpers in `src/jacc-common/` (backend: CUDA, set in `LocalPreferences.toml`).
- Check a port: `tools/check_jacc.py <name>`. Progress: `src/jacc-common/progress.csv`.
- Never weaken a benchmark's verification (tolerances, checks) to make a port pass; report it instead.
- Run GPU timing one benchmark at a time: there is a single GPU.
