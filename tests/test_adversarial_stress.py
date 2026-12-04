"""Adversarial stress-test and latency SLA verification suite."""

import math

from yubi_valuation.domain import LiquidityTier, MarketObservation
from yubi_valuation.engine import IlliquidValuationEngine
from yubi_valuation.simulator import (
    apply_adversarial_stress,
    generate_sovereign_quotes,
    simulate_market_dataset,
)


def test_adversarial_stress_scenarios_maintain_stability() -> None:
    tenors, yields = generate_sovereign_quotes(seed=42)
    train_obs, cal_obs, test_obs = simulate_market_dataset(n_observations=1200, seed=42)
    engine = IlliquidValuationEngine(seed=42).fit(tenors, yields, train_obs, cal_obs)

    for scenario in ("LIQUIDITY_FREEZE", "CREDIT_WIDENING_SHOCK", "STALE_QUOTE_BLACKOUT"):
        stressed = apply_adversarial_stress(test_obs[:100], scenario=scenario, seed=77)
        results = engine.valuate_batch(stressed, nominal_coverage=0.90)
        assert len(results) == 100
        for r in results:
            assert math.isfinite(r.interval.clean_price_point)
            assert r.interval.clean_price_lower <= r.interval.clean_price_point <= r.interval.clean_price_upper
            assert r.dv01 >= 0.0


def test_stale_and_wide_bid_ask_flags_warnings() -> None:
    tenors, yields = generate_sovereign_quotes(seed=42)
    train_obs, cal_obs, test_obs = simulate_market_dataset(n_observations=1000, seed=42)
    engine = IlliquidValuationEngine(seed=42).fit(tenors, yields, train_obs, cal_obs)

    base = test_obs[0]
    extreme = MarketObservation(
        bond=base.bond,
        valuation_date=base.valuation_date,
        days_since_last_trade=240.0,
        trades_last_30d=0,
        trade_size_cr=0.5,
        bid_ask_bps=160.0,
        liquidity_tier=LiquidityTier.ILLIQUID,
        market_yield=base.market_yield,
    )
    res = engine.valuate_batch([extreme], nominal_coverage=0.90)[0]
    assert "STALE_QUOTE_GT_90D" in res.warnings
    assert "WIDE_BID_ASK_GT_100BPS" in res.warnings


def test_latency_and_throughput_sla() -> None:
    tenors, yields = generate_sovereign_quotes(seed=42)
    train_obs, cal_obs, test_obs = simulate_market_dataset(n_observations=1000, seed=42)
    engine = IlliquidValuationEngine(seed=42).fit(tenors, yields, train_obs, cal_obs)

    bm = engine.benchmark_latency(test_obs, nominal_coverage=0.90, single_sample_runs=50)
    assert bm["single_p99_ms"] < 50.0
    assert bm["batch_throughput_bonds_per_sec"] > 200.0
