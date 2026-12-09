"""Times the engine on a few representative products, on every device this machine has.

    python tools/benchmark.py            # writes mcpricer/data/benchmarks.json

Each case is run once to warm up (compilation, CUDA context), then REPEATS times; the best time is kept. Times
are the simulation alone, as reported by `price`.
"""

import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from mcpricer import Asian, Autocall, BlackScholes, European, Heston, price
from mcpricer.bench import cpu_model
from mcpricer.engine.run import gpu_available

REPEATS = 3
THREE = {"correlation": [[1, 0.6, 0.5], [0.6, 1, 0.4], [0.5, 0.4, 1]], "rate": 0.03, "dividend": 0.02}
CASES = [
    ("European call, one exact step", European(105, 1.0), BlackScholes(100, 0.2, rate=0.05), 100_000_000, {}),
    ("Asian call, 12 dates, control variate", Asian(100, 1.0, 12), BlackScholes(100, 0.2, rate=0.05), 1 << 24, {}),
    ("Worst-of autocall, 3 assets, 12 dates", Autocall(3.0, 12, coupon=0.025, first_call=4),
     BlackScholes([100, 80, 120], [0.25, 0.3, 0.2], **THREE), 1 << 22, {}),
    ("Worst-of autocall, 3 assets, knock-in watched daily", Autocall(3.0, 12, coupon=0.025, first_call=4,
     ki_monitoring="continuous"), BlackScholes([100, 80, 120], [0.25, 0.3, 0.2], **THREE), 1 << 20, {}),
    ("European call under Heston, 52 steps", European(100, 1.0), Heston(100, 0.04, 1.5, 0.06, 0.5, -0.7, rate=0.03),
     1 << 22, {}),
    ("Worst-of autocall with Greeks, 11 scenarios", Autocall(3.0, 12, coupon=0.025, first_call=4),
     BlackScholes([100, 80, 120], [0.25, 0.3, 0.2], **THREE), 1 << 20, {"greeks": True}),
]  # fmt: skip


def measure(product, model, paths, device, precision, extra) -> dict:
    kwargs = dict(paths=paths, seed=1, device=device, precision=precision, **extra)
    price(product, model, **{**kwargs, "paths": min(paths, 1 << 16)})
    runs = [price(product, model, **kwargs) for _ in range(REPEATS)]
    best = min(r.seconds for r in runs)
    result = runs[0]
    steps, scenarios = result.meta["steps"], result.meta["scenarios"]
    return {
        "device": device, "precision": precision, "paths": paths, "steps": steps, "scenarios": scenarios,
        "seconds": [r.seconds for r in runs], "best_seconds": best, "ns_per_path": best / paths * 1e9,
        "asset_steps_per_second": paths * steps * model.n_assets * scenarios / best,
        "price": result.price, "half_width": result.half_width,
    }  # fmt: skip


if __name__ == "__main__":
    gpu = None
    if gpu_available():
        import cupy as cp

        gpu = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    configurations = [("cpu", "double")] + ([("gpu", "double"), ("gpu", "single")] if gpu else [])
    rows = []
    for name, product, model, paths, extra in CASES:
        baseline = None
        for device, precision in configurations:
            print(f"{name}: {device} {precision} ...", file=sys.stderr, flush=True)
            entry = {"case": name, **measure(product, model, paths, device, precision, extra)}
            if device == "cpu":
                baseline = entry["best_seconds"]
            entry["speedup_vs_cpu"] = None if device == "cpu" else baseline / entry["best_seconds"]
            rows.append(entry)
    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {
            "cpu": cpu_model(),
            "cpu_threads": os.cpu_count(),
            "gpu": gpu,
            "os": platform.platform(),
            "python": platform.python_version(),
        },  # fmt: skip
        "repeats": REPEATS,
        "rows": rows,
    }
    target = Path(__file__).resolve().parent.parent / "mcpricer" / "data" / "benchmarks.json"
    target.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        speed = "" if r["speedup_vs_cpu"] is None else f"  {r['speedup_vs_cpu']:.1f}x the CPU"
        print(f"{r['case']:52s} {r['device']} {r['precision']:6s} {r['best_seconds']:7.3f} s "
              f"{r['asset_steps_per_second'] / 1e6:6.0f} M asset-steps/s{speed}")  # fmt: skip
