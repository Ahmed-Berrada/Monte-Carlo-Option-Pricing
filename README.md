# Monte Carlo Option Pricing

[![CI](https://github.com/Ahmed-Berrada/Monte-Carlo-Option-Pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Berrada/Monte-Carlo-Option-Pricing/actions/workflows/ci.yml)

Prices a European option by Monte Carlo simulation on a CPU and on a GPU, and checks every estimate against the
exact Black-Scholes price. Written to learn two things: how much a GPU really buys on an embarrassingly parallel
problem, and how to know a simulation is right.

- **Four implementations of the same estimator:** a Python loop (the baseline), vectorised NumPy, CuPy on the GPU, and
  a hand-written CUDA kernel with Numba.
- **Every estimate comes with its error:** the price, its standard error and a 95 % confidence interval.
- **Variance reduction:** antithetic variates, on every backend except the loop.
- **A benchmark that records what it ran on:** CPU, GPU, library versions, path count and every timing, as JSON.

The theory (payoffs, geometric Brownian motion, risk-neutral pricing, why the error falls as 1/√N) is in
[docs/theory.md](docs/theory.md).

## Results

### The original run (the notebook)

100 million paths, European call, S₀ = 100, K = 105, r = 5 %, σ = 20 %, T = 1 year. Exact price: **8.0214**.

| Implementation | Time | Per path | vs Python loop | vs NumPy | Price |
|---|---|---|---|---|---|
| Python loop | 294.8 s | 2,948 ns | 1× | | 8.0231 |
| NumPy, vectorised | 7.44 s | 74.4 ns | 40× | 1× | 8.0219 |
| Numba CUDA kernel | 4.03 s | 40.3 ns | 73× | 1.8× | 8.0194 |
| CuPy | 0.456 s | 4.6 ns | 647× | 16× | 8.0215 |

Read these with care:

- **The GPU model was not recorded,** so the GPU rows cannot be compared with anyone else's hardware.
- **Each implementation was timed once, with no warm-up.** The Numba time includes JIT compilation, generating
  100 million seeds on the CPU and copying 800 MB to the device and back. The CuPy time includes its first-call setup.
- **The honest comparison is against NumPy: 16×.** The 647× is against an interpreter loop that nobody would ship,
  and that loop was slower than it had to be (see below).
- **The notebook's kernel used one step of a linear congruential generator per thread.** That is a weak random
  source. The package's kernel uses an independent xoroshiro128+ stream per thread instead.

The notebook, with its outputs, is kept as the record of that run:
[GPU_programming_mini_project.ipynb](GPU_programming_mini_project.ipynb).

### A reproducible CPU run

`python -m mcpricer.bench` on a laptop without a GPU (Intel Core i7-10510U, Python 3.12, NumPy 2.5), best of 3 after
a warm-up. Full record: [results/cpu-i7-10510u.json](results/cpu-i7-10510u.json).

| Backend | Paths | Best time | Per path | vs loop | Price ± 95 % interval | Exact price inside |
|---|---|---|---|---|---|---|
| Python loop | 1,000,000 | 0.688 s | 688 ns | 1× | 8.0248 ± 0.0259 | yes |
| NumPy, chunked | 100,000,000 | 2.77 s | 27.7 ns | 25× | 8.0232 ± 0.0026 | yes |

The loop here takes 688 ns per path against 2,948 ns in the notebook, on a different machine: the notebook's loop
called NumPy's global generator and `np.exp` on a scalar at every iteration. A baseline that slow inflates every
speedup measured against it, which is why the table above also gives the ratio against NumPy.

### A recorded GPU run

`python -m mcpricer.bench` on a laptop: AMD Ryzen 7 7735HS with Radeon Graphics, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Windows 11, Python 3.13.5,
NumPy 2.3.5, CuPy 14.2.0, Numba 0.68.1. Best of 3 after a warm-up, float64 throughout.
Full record: [results/gpu-rtx4050-laptop.json](results/gpu-rtx4050-laptop.json).

| Backend | Paths | Best time | Per path | vs NumPy | Price ± 95 % interval | Exact price inside |
|---|---|---|---|---|---|---|
| Python loop | 1,000,000 | 0.718 s | 717.84 ns | 0.0× | 8.0248 ± 0.0259 | yes |
| NumPy, chunked | 100,000,000 | 2.955 s | 29.55 ns | 1.0× | 8.0232 ± 0.0026 | yes |
| Numba CUDA kernel | 100,000,000 | 0.084 s | 0.84 ns | 35.3× | 8.0242 ± 0.0026 | no |
| CuPy | 100,000,000 | 0.135 s | 1.35 ns | 21.9× | 8.0220 ± 0.0026 | yes |

- **The NumPy baseline is single-threaded.** A multi-threaded CPU baseline is the fair opponent and is not measured yet.
- **One interval misses the exact price** (the Numba kernel, by 1.08 half-widths). A 95 % interval does that one time
  in twenty. Over 40 seeds at 100 M paths each, both GPU backends cover the exact price 38 times out of 40, with a
  mean standardised error of -0.05 (Numba) and 0.06 (CuPy): no bias.
- **The GPU was shared with the desktop** (3.6 GB of its 6 GB in use by other programs during the run).

## Use it

```bash
git clone https://github.com/Ahmed-Berrada/Monte-Carlo-Option-Pricing && cd Monte-Carlo-Option-Pricing
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # CPU only
pip install -e ".[dev,gpu]"        # with CuPy (CUDA 12) and Numba; for CUDA 11 install cupy-cuda11x instead
```

```python
from mcpricer import Option, black_scholes_price, price_numpy

call = Option(spot=100, strike=105, rate=0.05, volatility=0.2, maturity=1.0)
estimate = price_numpy(call, paths=10_000_000, seed=42, antithetic=True)

print(f"{estimate.price:.4f} ± {estimate.half_width:.4f}")  # 95 % confidence interval
print(black_scholes_price(call))  # 8.0214
print(estimate.contains(black_scholes_price(call)))  # True
```

On a GPU, `mcpricer.gpu.price_cupy` and `mcpricer.gpu.price_numba_cuda` take the same arguments.

```bash
python -m mcpricer.bench                                   # 100 M paths, 3 repeats, writes bench-result.json
python -m mcpricer.bench --paths 10000000 --antithetic --out my-machine.json
```

## How it is checked

```bash
pytest                                              # CPU backends, Black-Scholes, the benchmark script
NUMBA_ENABLE_CUDASIM=1 pytest tests/test_gpu.py     # the CUDA kernel, on Numba's CPU simulator
```

| What is checked | How |
|---|---|
| Black-Scholes is right | Textbook values, put-call parity to 1e-10, no-arbitrage bounds |
| The simulation is unbiased | Over 20 fixed seeds, the 95 % interval must contain the exact price at least 17 times, for calls and puts, plain and antithetic |
| The loop and NumPy are the same estimator | Fed the same random draws, they agree to rounding |
| The error behaves as theory says | 16 times the paths gives a quarter of the standard error |
| Antithetic variates help | At equal paths the standard error drops by more than 15 % |
| Batching changes nothing | Any chunk size gives the same result as one batch |
| The CUDA kernel is right | Same interval test, run on Numba's CUDA simulator in CI; no path is dropped when paths do not divide evenly between threads |

CI runs all of this on every push. **It has no GPU:** the CuPy backend shares its pricing expression with the NumPy
one, but it has not been run on a device by CI, and the kernel has only run on the simulator. The CuPy test runs
automatically on a machine with CUDA.

## Layout

```
mcpricer/
  option.py          the contract (validated)
  black_scholes.py   exact price
  estimate.py        Estimate, running statistics, the payoff expression shared by NumPy and CuPy
  cpu.py             price_loop, price_numpy
  gpu.py             price_cupy, price_numba_cuda
  _cuda_kernel.py    the CUDA kernel
  bench.py           the benchmark
tests/               pytest
results/             recorded benchmark runs
docs/theory.md       the maths
```

## What comes next

- A multi-threaded CPU baseline, so the GPU is compared with a CPU that is trying.
- Control variates and Sobol sequences, each measured against plain sampling at equal cost.
- Path-dependent options (Asian, barrier), where there is no closed form and the simulation earns its keep.

The write-up of the validation method is on my site:
[Checking a Monte Carlo pricer against the closed form](https://www.ahmedberrada.com/writing/monte-carlo-against-black-scholes).

## License

MIT. See [LICENSE](LICENSE).
