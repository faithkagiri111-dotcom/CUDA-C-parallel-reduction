# CUDA Parallel Reduction Benchmark

A small CUDA C++ project that sums a large float array on the GPU and compares two reduction strategies:

- A shared-memory tree reduction with block-wide synchronization.
- A shared-memory reduction followed by warp-level shuffle operations.

The executable reports the GPU model, element count, result, elapsed kernel time, and a basic correctness check.

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (including `nvcc`)
- CMake 3.18+

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

## Run

```bash
./build/cuda_parallel_reduction
./build/cuda_parallel_reduction 8388608
```

The optional argument is the number of input elements. Timings depend on the GPU, driver, compiler, and workload. Benchmark on your own CUDA-capable machine before reporting performance results.

## What it explores

- Parallel reduction across thread blocks
- Shared-memory aggregation
- Warp shuffle intrinsics (`__shfl_down_sync`)
- Synchronization and launch overhead
- GPU timing with CUDA events
