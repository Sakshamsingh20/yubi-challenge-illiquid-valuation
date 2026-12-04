"""Invariant tests for Mondrian Conformalized Quantile Regression (CQR)."""

import pytest

from yubi_valuation.domain import LiquidityTier
from yubi_valuation.engine import IlliquidValuationEngine
from yubi_valuation.simulator import generate_sovereign_quotes, simulate_market_dataset


@pytest.fixture(scope="module")
def fitted_engine_and_test():
    tenors, yields = generate_sovereign_quotes(seed=42)
    train_obs, cal_obs, test_obs = simulate_market_dataset(n_observations=1800, seed=42)
    engine = IlliquidValuationEngine(seed=42).fit(tenors, yields, train_obs, cal_obs)
    return engine, test_obs


def test_interval_ordering_and_uncertainty_positivity(fitted_engine_and_test) -> None:
    engine, test_obs = fitted_engine_and_test
    results = engine.valuate_batch(test_obs, nominal_coverage=0.90)

    for res in results:
        iv = res.interval
        assert iv.spread_bps_lower <= iv.spread_bps_point <= iv.spread_bps_upper
        assert iv.yield_lower <= iv.yield_point <= iv.yield_upper
        assert iv.clean_price_lower <= iv.clean_price_point <= iv.clean_price_upper
        assert iv.epistemic_std_bps > 0.0
        assert iv.aleatoric_std_bps > 0.0


@pytest.mark.parametrize("nominal", [0.80, 0.90, 0.95])
def test_finite_sample_empirical_coverage_invariant(fitted_engine_and_test, nominal: float) -> None:
    engine, test_obs = fitted_engine_and_test
    assert engine.nss is not None
    metrics = engine.conformal.evaluate_calibration(
        test_obs, engine.nss, engine.spread_model, nominal_coverage=nominal, use_true_fair=True
    )
    # Finite-sample conformal guarantee within statistical slack
    assert metrics.empirical_coverage >= nominal - 0.04


def test_illiquid_intervals_wider_than_liquid_intervals(fitted_engine_and_test) -> None:
    engine, test_obs = fitted_engine_and_test
    assert engine.nss is not None
    metrics = engine.conformal.evaluate_calibration(
        test_obs, engine.nss, engine.spread_model, nominal_coverage=0.90, use_true_fair=True
    )
    assert metrics.group_width_bps[LiquidityTier.ILLIQUID.value] > metrics.group_width_bps[LiquidityTier.LIQUID.value]
