"""Shared fixtures: every engine test runs on each device this machine has."""

import pytest

from mcpricer.engine.compile import CompilerNotFound, host_library
from mcpricer.engine.run import gpu_available


def _cpu_available() -> bool:
    try:
        host_library()
        return True
    except CompilerNotFound:
        return False


DEVICES = [
    pytest.param("cpu", marks=pytest.mark.skipif(not _cpu_available(), reason="no host C++ compiler")),
    pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.skipif(not gpu_available(), reason="no CUDA device")]),
]


@pytest.fixture(params=DEVICES)
def device(request) -> str:
    return request.param


def z_score(result, exact: float) -> float:
    """Distance between an estimate and the exact value, in standard errors."""
    return (result.price - exact) / result.std_error


def assert_agrees(result, exact: float, sigmas: float = 4.0) -> None:
    """The seeds are fixed, so this is deterministic: 4 standard errors leaves room for an unlucky seed only."""
    assert result.std_error > 0
    assert abs(z_score(result, exact)) < sigmas, f"{result.price} vs {exact} (se {result.std_error})"
