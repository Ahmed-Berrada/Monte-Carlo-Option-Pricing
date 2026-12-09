# Methods

What the engine does, in the order a path meets it. The option-pricing background is in [theory.md](theory.md);
what the engine does not do is in the [model card](model-card.md). Back to the [README](../README.md).

## One core, two compilers

The simulation is one C++ file, [`mcpricer/kernels/core.h`](../mcpricer/kernels/core.h). NVRTC compiles it for the
GPU at run time (through CuPy), and a host C++ compiler compiles the same file for the CPU. Python builds the
parameters, launches the core and reduces its sums; it never touches a path.

The reason for a single source is the test it allows: with the same seed, the GPU build and the CPU build must
return the same sums, stream by stream, to rounding (`tests/test_core.py`). They are compiled by different
compilers against different maths libraries, so a bug in one build shows up as a disagreement with the other.

The constants shared by the two languages (array offsets, enumerations) are defined once, in
[`engine/layout.py`](../mcpricer/engine/layout.py), and turned into `#define`s that are prepended to the C++ source.

## Random numbers

**Philox4x32-10** (Salmon et al. 2011), a counter-based generator: the draw for (seed, path, step, index) is a pure
function of those four numbers. Consequences:

- a path does not depend on the thread, the device or the batch that simulates it. Cutting a run into batches or
  changing the number of GPU streams reorders a sum and changes nothing else (`tests/test_engine.py`);
- common random numbers for Greeks and scenarios come for free: the bumped market is simulated with the same
  counters;
- no generator state to store, seed or advance.

The implementation reproduces Random123's published known-answer vectors. Normals come from Box-Muller on two
53-bit uniforms.

**Scrambled Sobol points** (`rng="sobol"`): Joe and Kuo's direction numbers, Owen-scrambled by hashing (Laine and
Karras 2011, Burley 2020), mapped to normals through an inverse CDF accurate to 1e-14. Points of one scrambling are
not independent, so the engine runs 16 independent scramblings and takes the error from the spread between them.
There is no Brownian-bridge ordering of the dimensions: see the measurements below for what that costs.

## Models

| Model | Step | Exact? |
|---|---|---|
| Black-Scholes, with term structures of rates, dividend yields and volatilities | log-normal, date to date | Yes: no time-discretisation error, whatever the grid |
| Local volatility (Dupire), from an SVI surface | log-Euler, 252 steps a year by default | No: bias shrinks with the step |
| Heston | Andersen's quadratic-exponential scheme with martingale correction (QE-M), 52 steps a year by default | No, but accurate with coarse steps, including when the Feller condition fails |

Several assets are correlated through the Cholesky factor of their correlation matrix.

Under Black-Scholes with one asset, what happens between two grid dates is handled exactly rather than by adding
steps:

- **Barriers:** the payoff is weighted by the probability that a Brownian bridge between the two simulated levels
  did not touch the barrier. A continuously monitored barrier option is priced without bias in one step.
- **Lookbacks:** the extremum between the two levels is sampled from its exact conditional law.

## Estimators

Every price is a sample mean with its standard error and a 95 % interval. On top of that:

- **Antithetic pairs:** each path is paired with its mirror; the pair's mean is one sample.
- **Control variates:** the geometric-average option (closed form) for arithmetic Asians under Black-Scholes; the
  discounted underlying for anything on a single asset or a basket.
- **Greeks by finite differences with common random numbers.** The bumped markets are extra *scenarios* run on the
  same paths, inside the same launch. The core accumulates the cross products that give the standard error of a
  difference, so each Greek comes with its own error. Bumps: 1 % of spot, 1 volatility point, 10 basis points of
  rate, central differences.
- **Scenarios and the risk grid** use the same mechanism: any list of market moves is repriced on common paths.
- **Early exercise (Longstaff-Schwartz):** the exercise rule is fitted on one set of paths and valued on a second,
  independent set, which makes the result a lower bound with a valid error.

### What each technique buys, measured

Efficiency is variance times run time, relative to plain pseudo-random sampling: 2 means the same error in half the
time. Median over 8 seeds, 1,048,576 paths, on the GPU (RTX 4050 Laptop), 2026-12-09.

| Product | Antithetic | Scrambled Sobol | Control variate |
|---|---|---|---|
| European call | 1.6 | 41,600 | |
| Asian call, 12 dates | 2.1 | 96 | 1,300 (geometric average) |
| Up-and-out call, watched monthly | 1.0 | 0.6 | |
| Worst-of autocall, 3 assets, 12 dates | 1.3 | 1.5 | |
| Worst-of autocall, knock-in watched daily (2,268 dimensions) | 1.6 | 0.9 | |

Read it as it is: Sobol points are spectacular on smooth payoffs in few dimensions and do nothing for
discontinuous ones (barriers, autocalls), where they even lose once their extra cost is counted (a Sobol run takes
2 to 3.5 times longer per path here). The Sobol error is estimated from 16 values, so these ratios are themselves
rough.

## Calibration

- **Heston** is fitted to implied volatilities by least squares (SciPy), with prices from a Fourier inversion
  ([`heston.py`](../mcpricer/heston.py): Lewis's formula, characteristic function in the "little trap" form).
- **Local volatility** comes from an SVI slice per maturity, interpolated linearly in total variance, through
  Dupire's formula in Gatheral's total-variance form ([`surface.py`](../mcpricer/surface.py)).

The package ships a **synthetic** surface generated from known Heston parameters. It is there to test the
machinery, not to say anything about a market.
