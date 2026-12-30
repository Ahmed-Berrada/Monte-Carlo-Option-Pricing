"""Names for every slot of the flat arrays the C++ core reads.

Python is the source of truth: `header()` turns these tables into the `#define`s that are prepended to the
C++ source, so the two sides cannot drift apart.
"""

from enum import IntEnum

MAX_ASSETS = 8
OUT_SIZE = 7
"""Per scenario and thread: sum y, sum y^2, sum y*y_base, sum c, sum c^2, sum y*c, sum y*y_previous."""

_IP = [
    "N_ASSETS", "N_STEPS", "MODEL", "AGG", "PAYOFF", "BAR_TYPE", "BAR_BRIDGE", "INCLUDE_START", "ASIAN_GEO",
    "LOOKBACK_FLOATING", "AC_MEMORY", "AC_KI_MONITORED", "CONTROL", "ANTITHETIC", "RNG", "N_OBS", "N_SCEN",
    "SP_STRIDE", "N_AUX", "LV_NX", "OFF_DT", "OFF_LV", "OFF_SPOT", "OFF_REF", "OFF_WEIGHT", "OFF_CHOL",
    "OFF_MU", "OFF_SV", "OFF_HESTON", "OFF_PP", "OFF_OBS_DF", "OFF_AC_BAR", "OFF_CPN_BAR", "OFF_CPN",
]  # fmt: skip
IP = IntEnum("IP", {name: i for i, name in enumerate(_IP)})
IP_SIZE = len(_IP)

_PP = ["STRIKE", "CP", "NOTIONAL", "BARRIER", "REBATE", "KI_BARRIER", "DF_FINAL", "CASH", "VOL_SHIFT"]
PP = IntEnum("PP", {name: i for i, name in enumerate(_PP)})
PP_SIZE = len(_PP)

_HS = ["V0", "KAPPA", "THETA", "XI", "RHO"]
HS = IntEnum("HS", {name: i for i, name in enumerate(_HS)})
HS_SIZE = len(_HS)

# Global doubles: the local-volatility grid origin and spacing, each asset's log reference, then dt and the grid.
GP_LV_X0 = 0
GP_LV_DX = 1
GP_LV_LOGREF = 2
GP_HEADER = GP_LV_LOGREF + MAX_ASSETS


class Model(IntEnum):
    BS = 0
    LV = 1
    HESTON = 2


class Agg(IntEnum):
    SINGLE = 0
    BASKET = 1
    WORST = 2
    BEST = 3


class Pay(IntEnum):
    VANILLA = 0
    DIGITAL = 1
    FORWARD = 2
    ASIAN = 3
    LOOKBACK = 4
    AUTOCALL = 5


class Bar(IntEnum):
    NONE = 0
    UP_OUT = 1
    DOWN_OUT = 2
    UP_IN = 3
    DOWN_IN = 4


class Ctrl(IntEnum):
    NONE = 0
    UNDERLYING = 1
    GEO_ASIAN = 2


class Rng(IntEnum):
    PHILOX = 0
    SOBOL = 1


SF_MONITOR = 1
SF_AVERAGE = 2


def header() -> str:
    """The C preprocessor view of this module."""
    lines = [f"#define IP_{e.name} {e.value}" for e in IP]
    lines += [f"#define PP_{e.name} {e.value}" for e in PP]
    lines += [f"#define HS_{e.name} {e.value}" for e in HS]
    lines += [f"#define HS_SIZE {HS_SIZE}", f"#define OUT_SIZE {OUT_SIZE}"]
    lines += [
        f"#define GP_LV_X0 {GP_LV_X0}",
        f"#define GP_LV_DX {GP_LV_DX}",
        f"#define GP_LV_LOGREF {GP_LV_LOGREF}",
        f"#define GP_HEADER {GP_HEADER}",
        f"#define IP_SIZE {IP_SIZE}",
        f"#define PP_SIZE {PP_SIZE}",
    ]
    for prefix, enum in (
        ("MODEL", Model),
        ("AGG", Agg),
        ("PAY", Pay),
        ("BAR", Bar),
        ("CTRL", Ctrl),
        ("RNG", Rng),
    ):
        lines += [f"#define {prefix}_{e.name} {e.value}" for e in enum]
    lines += [f"#define SF_MONITOR {SF_MONITOR}", f"#define SF_AVERAGE {SF_AVERAGE}"]
    return "\n".join(lines) + "\n"
