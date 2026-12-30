# Model card

What this pricer is for, what it assumes, how it was checked and where it stops. Written in the spirit of a model
validation note: the limits are part of the deliverable. Back to the [README](../README.md).

## Intended use

Studying and demonstrating Monte Carlo pricing of equity derivatives: products, models, error control, GPU
implementation. It prices what you describe to it under the model you give it.

**Not intended for:** trading, hedging or valuing real positions. It has no market data, no trade capture, no
independent validation and no operational controls. Nothing it outputs is investment advice.

## Scope

| | Covered | Not covered |
|---|---|---|
| Underlyings | 1 to 8 equity-like assets | Rates, credit, FX quanto effects, commodities |
| Products | European, digital, forward, barrier (single), Asian (fixed strike), lookback, autocallable (Phoenix, with memory), Bermudan/American; on one asset, a basket, the worst or the best performer | Double barriers, cliquets, variance swaps, callable notes at the issuer's option, anything with issuer credit or funding |
| Models | Black-Scholes with term structures; Dupire local volatility; Heston | Stochastic local volatility, jumps, rough volatility, stochastic rates, stochastic correlation |
| Dividends | Continuous yields, with a term structure | Discrete cash dividends |
| Greeks | Delta, gamma (per asset), vega, rho, by bumping | Cross-gammas, theta, vanna and volga as outputs; pathwise or adjoint methods |

## Assumptions that matter

- **Deterministic rates and dividend yields.** A three-year autocall is sensitive to rates and dividends; here they
  are curves, not processes.
- **Heston with several assets:** each asset has its own variance process, independent of the others'. The
  correlation between two returns is therefore somewhat below the input correlation (see the `Heston` docstring).
  This is a simplification, not a market standard.
- **Local volatility is sticky-strike** under spot bumps, and a vega bump is a parallel shift of the local
  volatility surface.
- **Autocall knock-in "continuous"** means watched at every simulation step (daily by default), not continuously.
- **The barrier rebate is paid at maturity**, not when the barrier is touched.

## Known numerical limits

- **Local volatility:** the log-Euler step has a bias. With 400 steps a year, vanillas reprice the surface to within
  about 3 basis points of volatility at one year, at the money and one standard deviation either side; with 100
  steps a year, a three-month option one and a half standard deviations out is off by 15 to 20. Outside the quoted
  strikes the SVI extrapolation is not arbitrage-free; the engine falls back on the implied volatility there, and
  the surface no longer reprices exactly at the edge of the quoted range.
- **Heston:** the QE scheme is not exact. With the default 52 steps a year the error measured against the Fourier
  price stayed within 2.5 basis points of volatility across strikes, including a case that violates the Feller condition.
- **Longstaff-Schwartz** gives a lower bound. On at-the-money and in-the-money puts it sat 0.01 % to 0.15 % below a
  binomial tree. Where early exercise is almost never optimal (a call with a low dividend yield), the estimated
  rule exercises too often and the bound was 0.9 % low. The regression uses the product's level only, which is a
  weak basis for several assets.
- **Bumped Greeks of discontinuous payoffs** (barriers, digitals, autocalls) are noisy and carry a bias of the
  order of the bump. Their standard errors are reported; no smoothing is applied.
- **Single precision** (`precision="single"`) changes prices by far less than their statistical error in the cases
  tested, but it has not been tested on long-dated, many-step products where rounding accumulates.
- **Sobol:** 4,096 dimensions at most (steps times draws per step), and no Brownian-bridge construction.
- **The 95 % interval is a normal approximation.** For rare-event payoffs with few paths it is too narrow.

## How it was checked

- **278 automated tests**, 57 of them on the browser engine and its page, the others on the package: the building
  blocks against published values (Philox known answers), the GPU against the CPU stream by stream, every product
  family against a closed form or against a separate NumPy simulation that shares no code with the engine, error
  estimates against their stated coverage (200 seeds), and the service against malformed and oversized requests.
  The hosted CI has no GPU: it runs the tests that need none on the CPU build of the same core, and the GPU tests
  were run on the machine named below.
- **A recorded validation report**, [`mcpricer/data/validation.json`](../mcpricer/data/validation.json), produced
  by [`tools/validate.py`](../tools/validate.py): 21 checks on the GPU and the same 21 on the CPU, 42 of 42
  passing on 2026-12-09 (RTX 4050 Laptop). The interface shows it in full.
- **Calibration on a known truth:** the sample quotes are generated from known Heston parameters; the calibration
  finds them again to within 2.3 % (mean reversion, the least identified) and reprices every quote inside its
  bid-ask.

What was **not** checked: no comparison with a production library such as QuantLib, no review by a second person,
no real market data, no GPU other than the one above, no Linux GPU run. The Dockerfile has not been built.

On Linux, the hosted CI builds the CPU core with g++ and runs the suite on Python 3.10 and 3.13 (Ubuntu 24.04); it
also builds the wheel and prices from a clean install. All of it passed on the first run, on 2026-12-09. The same
suite had passed before that under WSL with the `ziglang` compiler.

## In the browser

The live demo runs the same core in WebAssembly, in float64. Its surroundings (parameter layout, statistics, closed
forms, Longstaff-Schwartz) are written again in C++ because the page has no Python; the tests hold them to the Python
originals. Rates, dividend yields and volatilities are flat there. A reference is withheld, not guessed, where a formula
breaks down: a lookback whose rate equals its dividend yield, or a Heston integral that has not converged.

Two builds draw the same random integers, but `log`, `exp`, `cos` and `erfc` may differ in the last bit between
mathematics libraries. On the 17 tickets of the tests the largest relative gap between WebAssembly and native prices was
2.2e-16; the tests allow 1e-9.

## Service

`mcpricer serve` listens on 127.0.0.1 by default. It has **no authentication**: do not expose it. Requests are
validated field by field and bounded in size (about a minute of simulation at most); one simulation runs at a
time; a GPU out-of-memory error falls back to the CPU.
