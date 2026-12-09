"""Time every available backend on the same contract and record what it ran on.

    python -m mcpricer.bench                      # 100 M paths, 3 repeats, writes bench-result.json
    python -m mcpricer.bench --paths 10000000 --repeats 5 --out laptop.json

Each backend is run once to warm up (JIT compilation, CUDA context, memory pools), then timed `repeats` times.
Backends are compared on time per path, because the Python loop runs fewer paths than the others.
"""

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .black_scholes import black_scholes_price
from .cpu import price_loop, price_numpy
from .estimate import Estimate
from .gpu import cuda_device_name
from .option import Option

_WINDOWS_CPU_KEY = "HARDWARE/DESCRIPTION/System/CentralProcessor/0".replace("/", chr(92))

NOTEBOOK_CONTRACT = Option(spot=100.0, strike=105.0, rate=0.05, volatility=0.2, maturity=1.0)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WINDOWS_CPU_KEY)
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def version(package: str) -> str | None:
    for name in (package, f"{package}-cuda12x", f"{package}-cuda11x"):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def time_backend(run: Callable[[int], Estimate], paths: int, repeats: int, exact: float) -> dict:
    started = time.perf_counter()
    run(min(paths, 1_000_000))
    warm_up = time.perf_counter() - started

    seconds: list[float] = []
    estimate: Estimate | None = None
    for _ in range(repeats):
        started = time.perf_counter()
        estimate = run(paths)
        seconds.append(time.perf_counter() - started)
    assert estimate is not None
    best = min(seconds)
    return {
        "paths": paths,
        "warm_up_seconds": warm_up,
        "seconds": seconds,
        "best_seconds": best,
        "ns_per_path": best / paths * 1e9,
        "price": estimate.price,
        "ci95_half_width": estimate.half_width,
        "error_vs_exact": estimate.price - exact,
        "inside_ci95": estimate.contains(exact),
    }


def backends(option: Option, seed: int, antithetic: bool) -> dict[str, Callable[[int], Estimate]]:
    found: dict[str, Callable[[int], Estimate]] = {
        "python_loop": lambda n: price_loop(option, n, seed),
        "numpy": lambda n: price_numpy(option, n, seed, antithetic=antithetic),
    }
    if cuda_device_name() is None:
        return found
    try:
        from numba import cuda

        from .gpu import price_numba_cuda

        if not cuda.is_available():
            raise ImportError("Numba is installed but cannot reach the CUDA device")
        found["numba_cuda"] = lambda n: price_numba_cuda(option, n, seed, antithetic=antithetic)
    except ImportError:
        pass
    try:
        import cupy  # noqa: F401

        from .gpu import price_cupy

        found["cupy"] = lambda n: price_cupy(option, n, seed, antithetic=antithetic)
    except ImportError:
        pass
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--paths", type=int, default=100_000_000, help="paths per timed run (default: 100 M)")
    parser.add_argument(
        "--loop-paths", type=int, default=1_000_000, help="paths for the Python loop (default: 1 M)"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--antithetic", action="store_true", help="use antithetic variates (not for the loop)"
    )
    parser.add_argument("--out", type=Path, default=Path("bench-result.json"))
    args = parser.parse_args(argv)

    option = NOTEBOOK_CONTRACT
    exact = black_scholes_price(option)
    results = {}
    for name, run in backends(option, args.seed, args.antithetic).items():
        paths = min(args.loop_paths, args.paths) if name == "python_loop" else args.paths
        print(f"{name}: {paths:,} paths x {args.repeats} ...", file=sys.stderr, flush=True)
        results[name] = time_backend(run, paths, args.repeats, exact)

    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {
            "cpu": cpu_model(),
            "gpu": cuda_device_name(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "cupy": version("cupy"),
            "numba": version("numba"),
        },
        "contract": asdict(option),
        "black_scholes": exact,
        "seed": args.seed,
        "antithetic": args.antithetic,
        "repeats": args.repeats,
        "results": results,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    machine = report["machine"]
    print(f"\nCPU: {machine['cpu']}\nGPU: {machine['gpu'] or 'none found'}\nBlack-Scholes: {exact:.4f}\n")
    header = [
        "Backend",
        "Paths",
        "Best time",
        "ns per path",
        "vs loop",
        "vs NumPy",
        "Price ± 95 % CI",
        "Exact inside",
    ]
    print("| " + " | ".join(header) + " |")
    print("|---|---|---|---|---|---|---|---|")
    loop_ns = results["python_loop"]["ns_per_path"]
    numpy_ns = results["numpy"]["ns_per_path"]
    for name, r in results.items():
        print(
            f"| {name} | {r['paths']:,} | {r['best_seconds']:.3f} s | {r['ns_per_path']:.2f} "
            f"| {loop_ns / r['ns_per_path']:.0f}x | {numpy_ns / r['ns_per_path']:.1f}x "
            f"| {r['price']:.4f} ± {r['ci95_half_width']:.4f} | {'yes' if r['inside_ci95'] else 'NO'} |"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
