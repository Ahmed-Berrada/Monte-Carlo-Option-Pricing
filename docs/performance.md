# Performance

Measured, with what it ran on and what the numbers do not say. Back to the [README](../README.md).

## The engine

`python tools/benchmark.py`, 2026-12-09. NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), AMD Ryzen 7 7735HS (8 cores,
16 threads), Windows 11, Python 3.13, CuPy 14.2, CUDA 12.9 runtime. Best of 3 after a warm-up; compilation
excluded. Full record: [`mcpricer/data/benchmarks.json`](../mcpricer/data/benchmarks.json).

"Asset-steps" are paths x time steps x assets x scenarios: the unit of work that stays comparable between products.

| Case | Paths | Steps | CPU, 16 threads | GPU float64 | GPU float32 | GPU float64 vs CPU |
|---|---|---|---|---|---|---|
| European call, one exact step | 100,000,000 | 1 | 1.32 s | 0.192 s | 0.125 s | 6.9x |
| Asian call, 12 dates, control variate | 16,777,216 | 12 | 1.75 s | 0.311 s | 0.189 s | 5.6x |
| Worst-of autocall, 3 assets, 12 dates | 4,194,304 | 12 | 0.770 s | 0.149 s | 0.119 s | 5.2x |
| Worst-of autocall, 3 assets, knock-in watched daily | 1,048,576 | 756 | 11.9 s | 2.16 s | 1.74 s | 5.5x |
| European call under Heston, 52 steps | 4,194,304 | 52 | 2.86 s | 0.775 s | 0.266 s | 3.7x |
| Worst-of autocall with Greeks, 11 scenarios | 1,048,576 | 12 | 2.16 s | 0.410 s | 0.325 s | 5.3x |

On the autocall cases the GPU sustains about 1.0 to 1.1 billion asset-steps per second in float64 and 1.3 to 1.4
billion in float32; the CPU about 0.2 billion.

How to read these:

- **The CPU baseline is honest but not tuned.** It is the same C++ core on all 16 hardware threads, compiled with
  `-O2`, with no hand-written vector instructions. A vectorised CPU implementation would be faster, so "5 to 7
  times" overstates what a GPU buys against the best possible CPU code.
- **This is a laptop GPU, shared with the desktop** (about 3.6 GB of its 6 GB were in use by other programs). The
  float64 numbers reflect a consumer card's double-precision throughput.
- **Heston in float64 is the weak spot** (3.7x): the scheme is heavy on double-precision transcendental functions.
  In float32 it reaches 10.8x.
- **Nothing here was tuned kernel by kernel.** One thing was tried and measured: keeping the accumulators in
  registers instead of global memory changed 1.93 ns per path to 1.90, so it was not kept. The core is bound by
  arithmetic, not by memory.

## In the browser

The live demo runs the core in WebAssembly, float64, on one thread. European call, 1,048,576 paths, in headless
Chromium 161 on a Ryzen 7 7735HS under WSL, 2026-12-30, median of nine runs:

| | Time |
|---|---|
| Price alone | 0.22 s (0.18 to 0.26) |
| Price and Greeks, 7 scenarios | 1.3 s (0.95 to 1.7) |

The machine was busy with other work at the time (load average 30 on 16 threads), so these are not best-case numbers.
No phone was measured. Phones start with fewer paths and have a lower limit.

## Generality has a price

The repository's first GPU kernel prices one product, a European option, and nothing else. On the same machine
(`python -m mcpricer.bench`, 100 M paths, float64, [`results/gpu-rtx4050-laptop.json`](../results/gpu-rtx4050-laptop.json)):

| Implementation | Per path | What it can price |
|---|---|---|
| NumPy, one thread | 29.6 ns | European |
| CuPy array expressions | 1.35 ns | European |
| Numba CUDA kernel, xoroshiro128+ | 0.84 ns | European |
| The generic engine, GPU float64 | 1.92 ns | Everything in the README |

The generic engine is 2.3 times slower than the specialised kernel on the one product that kernel handles. It reads
its parameters from memory, branches on the product and the model, and uses a 10-round counter-based generator
instead of a 4-line xoroshiro. That is the cost of one core for every product, and it is paid on every path.

## Other timings

- Risk grid of a worst-of autocall, 118 scenarios x 262,144 paths: 1.1 to 1.4 s on the GPU.
- American put by Longstaff-Schwartz, 2 x 524,288 paths, 50 exercise dates: 0.8 s on the GPU, 3.6 s on the CPU.
- Heston calibration to 40 quotes: 1 to 3 s (SciPy, one thread).
- First use: NVRTC compiles the GPU core in a few seconds (CuPy caches it). The CPU core is compiled once per
  version: a few seconds with g++ or clang++, about 40 s with the `ziglang` wheel on Windows.
