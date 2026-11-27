"""The Numba CUDA kernel. Importing this module imports Numba, so `gpu.py` only does it on demand."""

import math

from numba import cuda
from numba.cuda.random import xoroshiro128p_normal_float64


@cuda.jit
def simulate(rng_states, counts, spot, strike, drift, diffusion, discount, sign, antithetic, sums, sums_sq):
    """Each thread simulates `counts[thread]` samples and writes their sum and sum of squares."""
    thread = cuda.grid(1)
    if thread >= counts.shape[0]:
        return
    total = 0.0
    total_sq = 0.0
    for _ in range(counts[thread]):
        z = xoroshiro128p_normal_float64(rng_states, thread)
        sample = discount * max(sign * (spot * math.exp(drift + diffusion * z) - strike), 0.0)
        if antithetic:
            mirror = discount * max(sign * (spot * math.exp(drift - diffusion * z) - strike), 0.0)
            sample = 0.5 * (sample + mirror)
        total += sample
        total_sq += sample * sample
    sums[thread] = total
    sums_sq[thread] = total_sq
