"""Builds the shared C++ core for the GPU (NVRTC, through CuPy) and for the CPU (a host C++ compiler).

The CPU library is compiled on first use and cached under ~/.cache/mcpricer (or $MCPRICER_CACHE), keyed by a
hash of the source, the flags and the compiler. The compiler is $MCPRICER_CXX if set, else the first of c++,
g++, clang++ found on PATH, else the `ziglang` wheel (`pip install ziglang`), which needs nothing else installed.
"""

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path

from . import layout

_KERNELS = Path(__file__).resolve().parent.parent / "kernels"
_REAL = {"double": "double", "single": "float"}


def import_cupy():
    """CuPy, without its warning that no CUDA_PATH is set: the runtime comes from PyPI wheels, there is none."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="CUDA path could not be detected")
        import cupy

    return cupy


class CompilerNotFound(RuntimeError):
    """No host C++ compiler: the CPU engine cannot be built."""


def source(*entries: str) -> str:
    """layout.h + core.h + the entry-point files, as one translation unit."""
    return layout.header() + "\n".join((_KERNELS / name).read_text(encoding="utf-8") for name in ("core.h", *entries))


WEB_ENTRIES = ("reference.h", "web.cpp")
"""What tools/build_web.py compiles for the browser on top of the core."""


@cache
def gpu_module(precision: str = "double"):
    """The compiled CUDA module. CuPy caches the binary on disk, so only the first call pays for NVRTC."""
    cp = import_cupy()
    return cp.RawModule(code=source("kernel.cu"), options=("-std=c++14", f"-DMC_REAL={_REAL[precision]}"))


def _compiler() -> list[str]:
    explicit = os.environ.get("MCPRICER_CXX")
    if explicit:
        return explicit.split()
    for name in ("c++", "g++", "clang++"):
        found = shutil.which(name)
        if found:
            return [found]
    try:
        import ziglang  # noqa: F401
    except ImportError:
        raise CompilerNotFound(
            "no C++ compiler found for the CPU engine: install g++ or clang++, set MCPRICER_CXX, "
            "or `pip install ziglang`"
        ) from None
    return [sys.executable, "-m", "ziglang", "c++"]


def cache_dir() -> Path:
    return Path(os.environ.get("MCPRICER_CACHE") or Path.home() / ".cache" / "mcpricer")


def _shared_library(code: str, name: str, *extra: str) -> ctypes.CDLL:
    """Compiles `code` with the host compiler, or finds it in the cache, and loads it."""
    compiler = _compiler()
    flags = ["-O2", "-std=c++17", "-shared", *extra]
    if sys.platform != "win32":
        flags += ["-fPIC", "-pthread"]
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    digest = hashlib.sha256("\0".join([code, *flags, *compiler, sys.platform]).encode()).hexdigest()[:16]
    target = cache_dir() / f"mcpricer-{name}-{digest}{suffix}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        src = target.with_suffix(".cpp")
        src.write_text(code, encoding="utf-8")
        partial = target.with_name(f"{target.stem}.{os.getpid()}{suffix}")
        done = subprocess.run([*compiler, *flags, "-o", str(partial), str(src)], capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"building the CPU engine failed:\n{done.stderr}")
        os.replace(partial, target)
    return ctypes.CDLL(str(target))


@cache
def web_library() -> ctypes.CDLL:
    """A native build of the browser entry points, which the tests hold to the Python engine and to WebAssembly."""
    lib = _shared_library(source(*WEB_ENTRIES), "web")
    c = ctypes
    lib.web_start.argtypes, lib.web_start.restype = [c.c_char_p], c.c_char_p
    lib.web_advance.argtypes, lib.web_advance.restype = [], c.c_double
    lib.web_result.argtypes, lib.web_result.restype = [], c.c_char_p
    lib.web_paths.argtypes, lib.web_paths.restype = [c.c_char_p, c.c_int], c.c_char_p
    return lib


@cache
def host_library(precision: str = "double") -> ctypes.CDLL:
    """The CPU build of the core, loaded with ctypes."""
    lib = _shared_library(source("host.cpp"), precision, f"-DMC_REAL={_REAL[precision]}")
    c = ctypes
    pointer = c.c_void_p
    common = [pointer, pointer, pointer, pointer, pointer, pointer]
    lib.mc_run.argtypes = [*common, c.c_longlong, c.c_longlong, c.c_longlong, c.c_uint, c.c_uint, pointer,
                           pointer, c.c_int]  # fmt: skip
    lib.mc_run.restype = None
    lib.mc_store.argtypes = [
        *common,
        c.c_longlong,
        c.c_longlong,
        c.c_uint,
        c.c_uint,
        pointer,
        pointer,
        c.c_int,
    ]
    lib.mc_store.restype = None
    lib.mc_philox.argtypes = [c.c_uint] * 6 + [pointer]
    lib.mc_philox.restype = None
    lib.mc_norm_ppf.argtypes = [c.c_double]
    lib.mc_norm_ppf.restype = c.c_double
    lib.mc_normals.argtypes = [c.c_ulonglong, c.c_int, c.c_int, c.c_int, c.c_uint, c.c_uint, pointer, c.c_int,
                               pointer]  # fmt: skip
    lib.mc_normals.restype = None
    return lib
