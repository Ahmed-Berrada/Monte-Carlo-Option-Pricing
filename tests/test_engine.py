"""How the engine behaves: reproducibility, batching, error estimates, Greeks, scenarios, quasi-random points."""

from math import sqrt

import numpy as np
import pytest
from conftest import assert_agrees, z_score

from mcpricer import Asian, Autocall, Barrier, BlackScholes, Bump, European, Heston, price
from mcpricer import analytic as an

MODEL = BlackScholes(100, 0.2, rate=0.05, dividend=0.01)
CALL = European(105, 1.0)
EXACT = an.european_price(100, 105, 1.0, 0.05, 0.01, 0.2)


def test_same_seed_gives_the_same_price(device):
    first = price(CALL, MODEL, paths=100_000, seed=5, device=device)
    assert price(CALL, MODEL, paths=100_000, seed=5, device=device).estimate == first.estimate
    assert price(CALL, MODEL, paths=100_000, seed=6, device=device).price != first.price


def test_batches_and_streams_do_not_change_the_paths(device):
    """A path is a function of (seed, index) only: cutting the run differently reorders a sum, nothing else."""
    whole = price(CALL, MODEL, paths=200_000, seed=5, device=device)
    for kwargs in ({"batches": 7}, {"threads": 333}, {"batches": 3, "threads": 64}):
        cut = price(CALL, MODEL, paths=200_000, seed=5, device=device, **kwargs)
        assert cut.price == pytest.approx(whole.price, rel=1e-12)
        assert cut.std_error == pytest.approx(whole.std_error, rel=1e-9)


def test_on_batch_reports_a_running_estimate(device):
    seen = []
    final = price(CALL, MODEL, paths=80_000, seed=1, device=device, batches=4, on_batch=seen.append)
    assert [e.paths for e in seen] == [20_000, 40_000, 60_000, 80_000]
    assert seen[-1] == final.estimate
    assert seen[0].std_error > seen[-1].std_error


def test_intervals_cover_the_exact_price_at_the_stated_rate(device):
    scores = [z_score(price(CALL, MODEL, paths=20_000, seed=s, device=device), EXACT) for s in range(200)]
    inside = sum(abs(z) < 1.96 for z in scores)
    assert 180 <= inside <= 198  # 95 % of 200, give or take four binomial standard deviations
    assert abs(np.mean(scores)) < 4 / sqrt(200)


def test_error_falls_as_one_over_root_n(device):
    small = price(CALL, MODEL, paths=1 << 14, seed=2, device=device)
    large = price(CALL, MODEL, paths=1 << 18, seed=2, device=device)
    assert small.std_error / large.std_error == pytest.approx(4.0, rel=0.05)


def test_antithetic_pairs_reduce_the_error_at_equal_paths(device):
    plain = price(CALL, MODEL, paths=1 << 18, seed=3, device=device)
    paired = price(CALL, MODEL, paths=1 << 18, seed=3, device=device, antithetic=True)
    assert paired.paths == plain.paths
    assert paired.std_error < 0.85 * plain.std_error
    assert_agrees(paired, EXACT)


def test_single_precision_agrees_with_double(device):
    double = price(CALL, MODEL, paths=1 << 18, seed=4, device=device)
    single = price(CALL, MODEL, paths=1 << 18, seed=4, device=device, precision="single")
    # Same random numbers, float32 arithmetic along the path: the difference is rounding, far below the error.
    assert abs(single.price - double.price) < 0.02 * double.std_error
    assert single.price != double.price


def test_greeks_match_black_scholes(device):
    result = price(CALL, MODEL, paths=1 << 20, seed=5, device=device, greeks=True, antithetic=True)
    exact = an.european_greeks(100, 105, 1.0, 0.05, 0.01, 0.2)
    greeks = result.greeks
    for estimate, value in ((greeks.delta[0], exact.delta), (greeks.vega, exact.vega), (greeks.rho, exact.rho)):
        assert abs(estimate.value - value) < 4 * estimate.std_error + 1e-3 * abs(value)  # error + bump bias
    assert abs(greeks.gamma[0].value - exact.gamma) < 4 * greeks.gamma[0].std_error + 0.01 * exact.gamma


def test_common_random_numbers_make_differences_precise(device):
    """A bumped price moves with the base price, so their difference is known far better than either."""
    result = price(CALL, MODEL, paths=1 << 18, seed=6, device=device, scenarios={"spot +1%": Bump(spot=1.01)})
    move = result.pnl["spot +1%"]
    assert move.std_error < 0.05 * result.std_error
    assert move.value == pytest.approx(result.scenarios["spot +1%"].price - result.price, rel=1e-9)
    exact_move = an.european_price(101, 105, 1.0, 0.05, 0.01, 0.2) - EXACT
    assert abs(move.value - exact_move) < 4 * move.std_error


def test_scenarios_reprice_on_the_same_paths(device):
    grid = {f"{s:+.0%} / {v:+.0%}": Bump(spot=1 + s, vol=v) for s in (-0.1, 0.0, 0.1) for v in (-0.05, 0.05)}
    result = price(CALL, MODEL, paths=1 << 18, seed=7, device=device, scenarios=grid)
    for name, bump in grid.items():
        exact = an.european_price(100 * bump.spot, 105, 1.0, 0.05, 0.01, 0.2 + bump.vol)
        assert_agrees(result.scenarios[name], exact)
    assert result.meta["scenarios"] == 7


def test_a_relative_product_keeps_its_fixing_when_the_spot_is_bumped(device):
    three = BlackScholes([100, 80, 120], 0.25, rate=0.03, correlation=0.5)
    result = price(Autocall(2.0, 8), three, paths=1 << 17, seed=8, device=device, greeks=True)
    # Were the fixings to follow the spots, the performances would not move and every delta would be zero.
    assert all(d.value > 5 * d.std_error for d in result.greeks.delta)
    assert result.greeks.vega.value < 0


def test_sobol_points_beat_pseudo_random_ones_on_a_smooth_payoff(device):
    pseudo = price(CALL, MODEL, paths=1 << 16, seed=9, device=device)
    quasi = price(CALL, MODEL, paths=1 << 16, seed=9, device=device, rng="sobol")
    assert quasi.meta["randomisations"] == 16
    assert quasi.std_error < 0.2 * pseudo.std_error
    assert abs(quasi.price - EXACT) < 5 * quasi.std_error  # the error comes from 16 values: allow a wider band


def test_sobol_on_a_path_dependent_product(device):
    times = tuple((k + 1) / 12 for k in range(12))
    exact = an.geometric_asian_price(100, 100, times, 0.05, 0.01, 0.2)
    product = Asian(100, 1.0, 12, average="geometric")
    quasi = price(product, MODEL, paths=1 << 16, seed=10, device=device, rng="sobol")
    assert abs(quasi.price - exact) < 5 * quasi.std_error
    assert quasi.std_error < 0.5 * price(product, MODEL, paths=1 << 16, seed=10, device=device).std_error


def test_heston_forward_is_a_martingale(device):
    model = Heston(100, v0=0.04, kappa=1.5, theta=0.06, xi=0.6, rho=-0.7, rate=0.03, dividend=0.01)
    from mcpricer import Forward

    exact = model.rate.discount(1.0) * (model.forward(0, 1.0) - 100)
    assert_agrees(price(Forward(100, 1.0), model, paths=1 << 19, seed=11, device=device), exact)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"paths": 1}, "at least 2"),
        ({"paths": 101, "antithetic": True}, "even number"),
        ({"rng": "sobol", "antithetic": True}, "already balanced"),
        ({"precision": "half"}, "precision"),
        ({"device": "tpu"}, "device"),
        ({"control": "geometric"}, "arithmetic Asian"),
    ],
)
def test_bad_arguments_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        price(CALL, MODEL, **{"paths": 100, "device": "cpu", **kwargs})


def test_a_barrier_already_touched_is_handled(device):
    out = price(Barrier(100, 1.0, 95, "up-and-out", rebate=2.0), MODEL, paths=1000, seed=1, device=device)
    assert out.price == pytest.approx(2.0 * MODEL.rate.discount(1.0))


def test_risk_grid_reprices_every_cell_on_the_same_paths(device):
    from mcpricer import risk_grid

    grid = risk_grid(CALL, MODEL, [-0.1, 0.0, 0.1], [-0.05, 0.0, 0.05], paths=1 << 17, seed=3, device=device)
    assert grid.price.shape == (3, 3) and grid.meta["scenarios"] == 10
    assert grid.pnl[1, 1] == pytest.approx(0.0, abs=1e-12) and grid.pnl_error[1, 1] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(grid.price, axis=0) > 0) and np.all(np.diff(grid.price, axis=1) > 0)  # a call
    exact = an.european_price(110, 105, 1.0, 0.05, 0.01, 0.25) - EXACT
    assert abs(grid.pnl[2, 2] - exact) < 4 * grid.pnl_error[2, 2]
