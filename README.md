# mcpricer

[![CI](https://github.com/Ahmed-Berrada/Monte-Carlo-Option-Pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Berrada/Monte-Carlo-Option-Pricing/actions/workflows/ci.yml)

A Monte Carlo pricer for equity derivatives that runs on a GPU, on a CPU and in a web page. Every price comes with its
error and, where one exists, an independent reference to be judged against. Right first, then fast.

**[Price an option in your browser](https://ahmed-berrada.github.io/Monte-Carlo-Option-Pricing/)**: the demo is live.
Change the strike, the volatility or the product, and the C++ core, compiled to WebAssembly, computes the price on your
own device. Nothing to install, no server behind it.

![The live pricer: a European call with its price, interval, reference and Greeks](docs/img/pricer.jpg)

- **Products:** European, digital, barrier, Asian, lookback, autocallable (Phoenix with memory), American and
  Bermudan; on one asset, a basket, the worst or the best of up to 8 assets.
- **Models:** Black-Scholes with term structures, Dupire local volatility from an SVI surface, Heston.
- **One C++ core, compiled for the GPU, the CPU and the browser.** Same seed, same paths everywhere: the builds are
  tested against each other.
- **Greeks and risk grids on common random numbers**, each number with its own standard error.
- **Checked:** 42 of 42 recorded validation checks pass, 278 automated tests.
- **An interface** to price a ticket, watch it converge and read its risk.

> **Status: complete, December 2026.** Everything described here is built and tested. No further features are planned.

It is a study tool, not a trading system. What it assumes and where it stops is in the
[model card](docs/model-card.md).

## Measured

On a laptop (RTX 4050 Laptop GPU, Ryzen 7 7735HS), 2026-12-09, float64. Details and caveats in
[docs/performance.md](docs/performance.md).

| | GPU | CPU, 16 threads |
|---|---|---|
| European call, 100 M paths | 0.19 s | 1.32 s |
| Worst-of autocall on 3 assets, 12 dates, 4.2 M paths | 0.15 s | 0.77 s |
| The same with daily knock-in (756 steps), 1 M paths | 2.2 s | 11.9 s |
| Its risk grid: 118 scenarios on 262,144 common paths | 1.1 s | |

The CPU column is the same core on every hardware thread, without hand-written vector code: the 5 to 7 times is
against a CPU that is trying, not against the best CPU code possible. The generic engine is also 2.3 times slower
than this repository's original single-product kernel on the one product that kernel prices; that trade is
[written down](docs/performance.md#generality-has-a-price).

## Install

```bash
pip install "mcpricer[gpu,service] @ git+https://github.com/Ahmed-Berrada/Monte-Carlo-Option-Pricing"
```

- `gpu` brings CuPy and the CUDA 12 runtime from PyPI: an NVIDIA driver is the only system requirement.
- `service` brings the web interface and the HTTP API (FastAPI, SciPy).
- Without `gpu`, everything runs on the CPU. The CPU engine is compiled on first use and needs a C++ compiler:
  g++ or clang++ if you have one, else `pip install ziglang`.

```bash
mcpricer info      # what this machine can run on
mcpricer serve     # the interface, on http://127.0.0.1:8000
```

## Use it

```python
from mcpricer import Autocall, BlackScholes, WorstOf, price

market = BlackScholes(
    spot=[100, 80, 120],
    vol=[0.25, 0.30, 0.20],
    rate=0.03,
    dividend=0.02,
    correlation=[[1, 0.6, 0.5], [0.6, 1, 0.4], [0.5, 0.4, 1]],
)
note = Autocall(
    maturity=3.0,
    observations=12,
    first_call=4,
    autocall_barrier=1.0,
    coupon_barrier=0.7,
    coupon=0.025,
    ki_barrier=0.6,
    memory=True,
    underlying=WorstOf(),
)
result = price(note, market, paths=1 << 22, seed=42, greeks=True)

print(result)  # 0.958642 ± 0.00026 (95 %, 4,194,304 paths, gpu)
print(result.diagnostics["expected_life"])  # years before the note is called or matures
print(result.greeks.delta)  # one estimate per asset, each with its std_error
```

A product with a closed form, checked against it:

```python
from mcpricer import Barrier, BlackScholes, price
from mcpricer.reference import reference_price

market = BlackScholes(100, 0.25, rate=0.05, dividend=0.02)
option = Barrier(strike=95, maturity=1.0, barrier=120, direction="up-and-out")
result = price(option, market, paths=1 << 22, seed=42)
exact = reference_price(option, market)  # Reiner-Rubinstein: 1.3107
print(result.price, exact.value, result.contains(exact.value))  # ... True
# A 95 % interval misses one time in twenty, and seed=1 is such a time here (2.2 standard errors).
# Over seeds 1 to 60, 56 intervals contain the exact price.
```

Other entry points: `risk_grid` (spot x volatility P&L), `price_american` (Longstaff-Schwartz), `Heston`,
`LocalVol`, `mcpricer.calibration` (Heston and SVI fits), `mcpricer.heston.heston_price` (Fourier). From the shell,
`mcpricer price ticket.json` takes the same JSON as the API (`/api/docs` on a running service).

![Paths of the worst performer, with the note's barriers, and the convergence of its price](docs/img/paths.jpg)

![Risk grid: profit and loss by spot move and volatility move](docs/img/risk-grid.jpg)

## The live demo

[The page](https://ahmed-berrada.github.io/Monte-Carlo-Option-Pricing/) is a static site on GitHub Pages.
`tools/build_web.py` compiles [`core.h`](mcpricer/kernels/core.h), unchanged, with Emscripten.
[`web.cpp`](mcpricer/kernels/web.cpp) is the part around it that Python does elsewhere: it lays out the parameters, sums
the output in batches and turns the sums into estimates. A Web Worker runs it, one thread and no special headers, so the
page stays responsive, the price settles in front of you and a long run can be cancelled.

| | In the browser |
|---|---|
| Live | European, digital, barrier, Asian, lookback, autocallable and American options, on one or several assets, under Black-Scholes or Heston, with Greeks, sample paths and the risk grid |
| Recorded, and labelled so | The local volatility example (its surface is fitted in Python with SciPy), the calibration, the validation report and the benchmarks |
| Only in the package | Sobol points, float32, term structures |

The seven live examples show the price recorded on the GPU next to their own. With the same number of paths it is the
same number, to the six digits recorded.

```bash
pip install -e ".[dev,web]" && playwright install chromium-headless-shell
python tools/build_web.py                 # needs Emscripten (em++ on PATH, or $EMSDK)
python -m http.server -d mcpricer/webui   # the page, as GitHub Pages serves it
```

The compiled engine is not in the repository: [the Pages workflow](.github/workflows/pages.yml) builds it, tests it and
publishes it. Timings are in [docs/performance.md](docs/performance.md#in-the-browser).

## How it is checked

| What | How |
|---|---|
| The random numbers | Philox4x32-10 reproduces Random123's published vectors; moments and independence of the normals; stratification of the scrambled Sobol points |
| The two builds of the core | Same seed: GPU and CPU sums agree stream by stream, to rounding |
| The browser engine | Its native build against the Python engine on 17 tickets, each with price, error, Greeks and diagnostics; its WebAssembly build against the native one (within 1e-9, in practice the last bit); the seven live examples against the prices recorded on the GPU; 100 seeds against Black-Scholes; the page itself in Chromium at desktop and phone sizes |
| Every product family | Against a closed form (Black-Scholes, Reiner-Rubinstein, Goldman-Sosin-Gatto, Conze-Viswanathan, Margrabe, geometric Asian), a Fourier inversion (Heston), a binomial tree (early exercise), or a separate NumPy simulation (autocall, arithmetic Asian, discrete barrier) |
| The error estimates | Over 200 seeds, 95 % intervals cover the exact price at the stated rate; the error falls as 1/sqrt(N) |
| Reproducibility | Same seed gives the same price whatever the batching and the number of streams |
| Greeks | Against Black-Scholes; a difference on common paths has a far smaller error than either price |
| Local volatility | Vanillas simulated under it come back at the surface's implied volatilities |
| Calibration | Quotes generated from known Heston parameters: the fit finds them again |
| The service | Every product family prices; malformed and oversized requests are refused with a reason |

```bash
pip install -e ".[dev]"                   # add ,gpu on a machine with an NVIDIA card
pytest                                    # GPU tests are skipped without a device
python tools/validate.py                  # the recorded validation report
python tools/benchmark.py                 # the recorded benchmark
```

The hosted CI has no GPU: it runs the CPU build of the same core. The GPU tests and both reports were run on the
laptop named above.

## Layout

```
mcpricer/
  kernels/core.h       the simulation core, C++, compiled for GPU, CPU and browser
  kernels/web.cpp      what surrounds the core in the browser
  engine/              parameter layout, compilation, run loop, statistics
  models.py            Black-Scholes, local volatility, Heston
  products.py          the contracts
  american.py          Longstaff-Schwartz
  analytic.py          closed forms used as references
  heston.py            Heston by Fourier inversion
  surface.py           SVI surface and Dupire local volatility
  calibration.py       Heston and surface fits
  risk.py              risk grid
  service/, webui/     HTTP API and interface
  cpu.py, gpu.py       the original European-only backends (see below)
tests/                 pytest
tools/                 browser build; validation, benchmark and demo recorders
docs/                  methods, model card, performance, theory
```

Read next: [methods](docs/methods.md), [model card](docs/model-card.md), [performance](docs/performance.md).

## Where this started

The project began as a notebook that priced one European option four ways (a Python loop, NumPy, CuPy, a Numba
CUDA kernel) to learn what a GPU buys on an embarrassingly parallel problem. That code is still here
(`mcpricer.price_numpy`, `mcpricer.gpu`, `python -m mcpricer.bench`), with its results:

| Backend, 100 M paths, float64 | Per path | vs NumPy |
|---|---|---|
| Python loop (1 M paths) | 718 ns | |
| NumPy, one thread | 29.6 ns | 1x |
| CuPy | 1.35 ns | 22x |
| Numba CUDA kernel | 0.84 ns | 35x |

Recorded in [results/gpu-rtx4050-laptop.json](results/gpu-rtx4050-laptop.json); the first run, on an unrecorded
GPU, is kept in [the notebook](GPU_programming_mini_project.ipynb). To record the same run on a free Tesla T4 (Colab or Kaggle), open
[tools/bench_on_t4.ipynb](tools/bench_on_t4.ipynb): it writes `results/gpu-tesla-t4.json` in the same format. The write-up of the validation method is on my
site: [Checking a Monte Carlo pricer against the closed form](https://www.ahmedberrada.com/writing/monte-carlo-against-black-scholes).

## License

© 2026 Ahmed Berrada. All rights reserved. See [LICENSE](LICENSE). The Sobol direction numbers are Joe and Kuo's, extracted from SciPy (BSD).
