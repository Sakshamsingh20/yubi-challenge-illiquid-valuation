"""High-throughput illiquid bond valuation and uncertainty calibration engine."""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from yubi_valuation.conformal import SUPPORTED_COVERAGES, MondrianConformalCalibrator
from yubi_valuation.domain import (
    BondValuationResult,
    CalibrationMetrics,
    LiquidityTier,
    MarketObservation,
    ValuationInterval,
)
from yubi_valuation.math_core import bond_risk_metrics, price_from_yield, year_fraction
from yubi_valuation.yield_curve import MonotonicCreditSpreadModel, NSSParameters, fit_nss_curve


class IlliquidValuationEngine:
    """End-to-end deterministic valuation and conformal uncertainty engine."""

    def __init__(self, seed: int = 42, coverages: Sequence[float] = SUPPORTED_COVERAGES) -> None:
        self.seed = seed
        self.coverages = tuple(sorted(coverages))
        self.nss: NSSParameters | None = None
        self.spread_model = MonotonicCreditSpreadModel()
        self.conformal = MondrianConformalCalibrator(seed=seed, coverages=self.coverages)
        self.fitted = False

    def fit(
        self,
        sovereign_tenors: np.ndarray,
        sovereign_yields: np.ndarray,
        train_obs: Sequence[MarketObservation],
        cal_obs: Sequence[MarketObservation],
    ) -> "IlliquidValuationEngine":
        """Fit NSS sovereign curve, monotonic credit spread surface, and Mondrian CQR."""
        self.nss = fit_nss_curve(sovereign_tenors, sovereign_yields)
        self.spread_model.fit(train_obs, self.nss)
        self.conformal.fit_and_calibrate(train_obs, cal_obs, self.nss, self.spread_model)
        self.fitted = True
        return self

    def valuate_batch(
        self,
        observations: Sequence[MarketObservation],
        nominal_coverage: float = 0.90,
    ) -> List[BondValuationResult]:
        """Valuate a batch of fixed-income instruments with calibrated confidence intervals."""
        if not self.fitted or self.nss is None:
            raise RuntimeError("IlliquidValuationEngine must be fitted before valuation.")

        lo_bps, pt_bps, hi_bps, ep_std, al_std = self.conformal.predict_spread_intervals(
            observations, self.nss, self.spread_model, nominal_coverage=nominal_coverage
        )

        ttms = np.array(
            [max(year_fraction(o.valuation_date, o.bond.maturity_date, o.bond.day_count), 0.01) for o in observations],
            dtype=np.float64,
        )
        bench_yields = self.nss.evaluate(ttms)

        results: List[BondValuationResult] = []
        for i, obs in enumerate(observations):
            b = obs.bond
            val_dt = obs.valuation_date
            bench = float(bench_yields[i])

            y_lo = max(bench + float(lo_bps[i]) / 10000.0, 0.001)
            y_pt = max(bench + float(pt_bps[i]) / 10000.0, 0.001)
            y_hi = max(bench + float(hi_bps[i]) / 10000.0, 0.001)

            # Note: yield-price inverse monotonicity => y_hi gives clean_price_lower, y_lo gives clean_price_upper
            c_upper, _, _ = price_from_yield(b, val_dt, y_lo)
            c_point, d_point, accrued = price_from_yield(b, val_dt, y_pt)
            c_lower, _, _ = price_from_yield(b, val_dt, y_hi)

            mac_dur, mod_dur, conv, dv01 = bond_risk_metrics(b, val_dt, y_pt)

            warnings: List[str] = []
            if obs.liquidity_tier == LiquidityTier.ILLIQUID and obs.days_since_last_trade > 90:
                warnings.append("STALE_QUOTE_GT_90D")
            if obs.bid_ask_bps > 100.0:
                warnings.append("WIDE_BID_ASK_GT_100BPS")

            interval = ValuationInterval(
                nominal_coverage=nominal_coverage,
                yield_lower=y_lo,
                yield_point=y_pt,
                yield_upper=y_hi,
                spread_bps_lower=float(lo_bps[i]),
                spread_bps_point=float(pt_bps[i]),
                spread_bps_upper=float(hi_bps[i]),
                clean_price_lower=min(c_lower, c_point),
                clean_price_point=c_point,
                clean_price_upper=max(c_upper, c_point),
                dirty_price_point=d_point,
                accrued_interest=accrued,
                uncertainty_width_bps=float(hi_bps[i] - lo_bps[i]),
                uncertainty_width_price=abs(c_upper - c_lower),
                epistemic_std_bps=float(ep_std[i]),
                aleatoric_std_bps=float(al_std[i]),
            )

            results.append(
                BondValuationResult(
                    isin=b.isin,
                    valuation_date=val_dt,
                    liquidity_tier=obs.liquidity_tier,
                    benchmark_yield=bench,
                    time_to_maturity_years=float(ttms[i]),
                    modified_duration=mod_dur,
                    macaulay_duration=mac_dur,
                    convexity=conv,
                    dv01=dv01,
                    interval=interval,
                    warnings=warnings,
                )
            )
        return results

    def evaluate_reliability_curve(
        self,
        observations: Sequence[MarketObservation],
        use_true_fair: bool = True,
    ) -> List[CalibrationMetrics]:
        """Evaluate calibration metrics across all supported nominal coverage levels."""
        if not self.fitted or self.nss is None:
            raise RuntimeError("IlliquidValuationEngine must be fitted before evaluation.")
        return [
            self.conformal.evaluate_calibration(
                observations, self.nss, self.spread_model, nominal_coverage=cov, use_true_fair=use_true_fair
            )
            for cov in self.coverages
        ]

    def benchmark_latency(
        self,
        observations: Sequence[MarketObservation],
        nominal_coverage: float = 0.90,
        single_sample_runs: int = 200,
    ) -> Dict[str, float]:
        """Measure single-bond p50/p95/p99 latency (ms) and batch throughput (bonds/sec)."""
        if not self.fitted:
            raise RuntimeError("Engine must be fitted before benchmarking.")

        # Single-bond latency distribution
        n_obs = len(observations)
        latencies_ms: List[float] = []
        for idx in range(min(single_sample_runs, n_obs)):
            obs_slice = [observations[idx]]
            t0 = time.perf_counter()
            self.valuate_batch(obs_slice, nominal_coverage=nominal_coverage)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Batch throughput
        t_batch0 = time.perf_counter()
        self.valuate_batch(observations, nominal_coverage=nominal_coverage)
        batch_sec = max(time.perf_counter() - t_batch0, 1e-9)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        return {
            "single_p50_ms": float(np.percentile(arr, 50)),
            "single_p95_ms": float(np.percentile(arr, 95)),
            "single_p99_ms": float(np.percentile(arr, 99)),
            "batch_bonds": float(n_obs),
            "batch_total_ms": float(batch_sec * 1000.0),
            "batch_throughput_bonds_per_sec": float(n_obs / batch_sec),
        }
