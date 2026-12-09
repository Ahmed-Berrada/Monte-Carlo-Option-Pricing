"""Writes mcpricer/data/sobol_directions.npz: 32 direction numbers for each of the first 4,096 Sobol dimensions.

The numbers are Joe and Kuo's (2008, "new-joe-kuo-6.21201"), as shipped in SciPy; this script only extracts them,
so the package can generate Sobol points on the GPU without depending on SciPy at run time.

    python tools/make_sobol_directions.py
"""

from pathlib import Path

import numpy as np
from scipy.stats import qmc

DIMENSIONS = 4096

if __name__ == "__main__":
    directions = np.ascontiguousarray(qmc.Sobol(d=DIMENSIONS, scramble=False, bits=32)._sv, dtype=np.uint32)
    assert directions.shape == (DIMENSIONS, 32)
    target = Path(__file__).resolve().parent.parent / "mcpricer" / "data" / "sobol_directions.npz"
    np.savez_compressed(target, directions=directions)
    print(f"wrote {target} ({target.stat().st_size / 1024:.0f} KiB)")
