# Changelog

## Unreleased

- The demo page prices live: the C++ core is compiled to WebAssembly (`tools/build_web.py`) and runs in a Web Worker,
  with progress and cancel. It replaces the replay of recorded runs, except for local volatility.
- Invalid inputs are answered in words, and `20%`, `0,2` and `1,000` are understood.
- The page no longer asks a static host for an API it does not have.

## 0.2.0 (2026-12-09)

The package grows from one European option priced four ways into a general pricer.

- A C++ simulation core compiled for the GPU (NVRTC) and for the CPU, with a counter-based generator
  (Philox4x32-10) and scrambled Sobol points.
- Models: Black-Scholes with term structures, Dupire local volatility, Heston (QE-M).
- Products: digital, barrier, Asian, lookback, autocallable, American and Bermudan (Longstaff-Schwartz), on one
  asset, a basket, the worst or the best of several.
- Greeks, scenarios and risk grids on common random numbers, with standard errors.
- Antithetic pairs and control variates; single-precision path arithmetic as an option.
- Heston pricing by Fourier inversion; Heston and SVI calibration; a synthetic sample surface.
- HTTP service, web interface and command line (`mcpricer info | price | serve | bench`).
- Recorded validation and benchmark reports; methods, model card and performance documents.

Compatible: the 0.1.0 functions (`Option`, `price_loop`, `price_numpy`, `mcpricer.gpu`, `mcpricer.bench`) are
unchanged.

## 0.1.0

European options by Monte Carlo on CPU and GPU (Python loop, NumPy, CuPy, Numba CUDA), with confidence intervals,
antithetic variates and tests against Black-Scholes.
