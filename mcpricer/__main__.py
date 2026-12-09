"""Command line.

mcpricer info                         what this machine can run on
mcpricer price ticket.json            price the product described in a JSON file (same schema as the API)
mcpricer price - < ticket.json        ... or read it from standard input
mcpricer serve                        the web interface and the API, on http://127.0.0.1:8000
mcpricer bench                        the original four-backend benchmark (python -m mcpricer.bench)
"""

import argparse
import json
import sys
from pathlib import Path


def _info() -> int:
    from importlib import metadata

    from .engine.compile import CompilerNotFound, _compiler
    from .engine.run import gpu_available

    print(f"mcpricer {metadata.version('mcpricer')}")
    if gpu_available():
        import cupy as cp

        device = cp.cuda.Device()
        name = cp.cuda.runtime.getDeviceProperties(device.id)["name"].decode()
        free, total = device.mem_info
        print(f"GPU: {name}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free, CuPy {cp.__version__}")
    else:
        print("GPU: none usable (needs an NVIDIA driver and `pip install mcpricer[gpu]`)")
    try:
        print(f"CPU engine compiler: {' '.join(_compiler())}")
    except CompilerNotFound as error:
        print(f"CPU engine: unavailable ({error})")
    return 0


def _price(path: str) -> int:
    from fastapi.testclient import TestClient

    from .service.app import create_app

    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    response = TestClient(create_app()).post("/api/price", json=json.loads(text))
    body = response.json()
    if response.status_code != 200:
        print(json.dumps(body, indent=2), file=sys.stderr)
        return 1
    body.pop("convergence", None)
    print(json.dumps(body, indent=2))
    return 0


def _serve(host: str, port: int) -> int:
    import uvicorn

    from .service.app import create_app

    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"warning: listening on {host}. The service has no authentication: anyone who can reach this port can "
            "use this machine's GPU.",
            file=sys.stderr,
        )
    uvicorn.run(create_app(), host=host, port=port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mcpricer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info")
    price = commands.add_parser("price")
    price.add_argument("ticket", help="JSON file, or - for standard input")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    bench = commands.add_parser("bench", add_help=False)
    bench.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "info":
        return _info()
    if args.command == "price":
        return _price(args.ticket)
    if args.command == "serve":
        return _serve(args.host, args.port)
    from .bench import main as bench_main

    return bench_main(args.rest)


if __name__ == "__main__":
    raise SystemExit(main())
