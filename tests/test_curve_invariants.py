"""Invariant tests for NSS sovereign yield curve and monotonic credit spreads."""

import numpy as np

from yubi_valuation.domain import CreditRating, Sector
from yubi_valuation.simulator import generate_sovereign_quotes, simulate_market_dataset
from yubi_valuation.yield_curve import MonotonicCreditSpreadModel, fit_nss_curve


def test_nss_positivity_and_discount_factor_monotonicity() -> None:
    tenors, yields = generate_sovereign_quotes(seed=42)
    nss = fit_nss_curve(tenors, yields)

    grid = np.linspace(0.05, 25.0, 200)
    eval_y = nss.evaluate(grid)
    dfs = nss.discount_factors(grid)

    assert np.all(eval_y > 0.0)
    assert np.all(np.isfinite(eval_y))
    assert np.all((dfs > 0.0) & (dfs <= 1.0))
    # Arbitrage-free discount factor monotonicity: DF(t1) > DF(t2) for t1 < t2
    assert np.all(np.diff(dfs) < 0.0)


def test_credit_spread_monotonicity_across_ratings() -> None:
    tenors, yields = generate_sovereign_quotes(seed=42)
    nss = fit_nss_curve(tenors, yields)
    train_obs, _, _ = simulate_market_dataset(n_observations=600, seed=42)

    model = MonotonicCreditSpreadModel().fit(train_obs, nss)
    for sector in (Sector.PSU_BANK, Sector.MANUFACTURING, Sector.NBFC, Sector.INFRASTRUCTURE):
        curve = model.rating_curve_bps(tenor_years=5.0, sector=sector)
        ordered = [curve[r.value] for r in CreditRating]
        for i in range(len(ordered) - 1):
            assert ordered[i] <= ordered[i + 1] + 1e-9
