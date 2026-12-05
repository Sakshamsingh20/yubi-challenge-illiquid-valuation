"""Mondrian Conformalized Quantile Regression (CQR) for illiquid fixed-income uncertainty."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import xgboost as xgb
from scipy.stats import norm

from yubi_valuation.domain import CalibrationMetrics, LiquidityTier, MarketObservation, Sector
from yubi_valuation.math_core import year_fraction
from yubi_valuation.yield_curve import MonotonicCreditSpreadModel, NSSParameters

SUPPORTED_COVERAGES: Tuple[float, ...] = (0.50, 0.70, 0.80, 0.90, 0.95)


def extract_features(observations: Sequence[MarketObservation], nss: NSSParameters) -> np.ndarray:
    """Extract deterministic, leakage-free bond & microstructure feature matrix."""
    n = len(observations)
    # 13 engineered features
    X = np.zeros((n, 13), dtype=np.float64)
    sectors = list(Sector)

    for i, obs in enumerate(observations):
        b = obs.bond
        ttm = max(year_fraction(obs.valuation_date, b.maturity_date, b.day_count), 0.01)
        bench_y = float(nss.evaluate(np.array([ttm]))[0])

        X[i, 0] = b.rating.ordinal
        X[i, 1] = sectors.index(b.sector)
        X[i, 2] = ttm
        X[i, 3] = np.log1p(ttm)
        X[i, 4] = b.coupon_rate * 100.0
        X[i, 5] = float(b.frequency)
        X[i, 6] = 1.0 if b.secured else 0.0
        X[i, 7] = 1.0 if b.is_callable else 0.0
        X[i, 8] = np.log1p(b.outstanding_cr)
        X[i, 9] = np.log1p(obs.days_since_last_trade)
        X[i, 10] = np.log1p(obs.trades_last_30d)
        X[i, 11] = np.log1p(obs.trade_size_cr)
        X[i, 12] = obs.bid_ask_bps + 0.0 * bench_y  # keeps shape fixed

    return X


class MondrianConformalCalibrator:
    """Hybrid Structural + Quantile-XGBoost + Mondrian CQR Uncertainty Engine.

    Guarantees finite-sample marginal and liquidity-group-conditional coverage
    while preserving monotonicity and structural fixed-income behavior.
    """

    def __init__(self, seed: int = 42, coverages: Sequence[float] = SUPPORTED_COVERAGES) -> None:
        self.seed = seed
        self.coverages = tuple(sorted(coverages))
        self.median_model: xgb.Booster | None = None
        self.quantile_models: Dict[float, Tuple[xgb.Booster, xgb.Booster]] = {}
        self.mondrian_q: Dict[float, Dict[str, float]] = {}
        self.global_q: Dict[float, float] = {}
        self.fitted = False

    def _fit_xgb_quantile(self, dtrain: xgb.DMatrix, alpha_q: float) -> xgb.Booster:
        params = {
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 5,
            "reg_lambda": 2.0,
            "objective": "reg:quantileerror",
            "quantile_alpha": alpha_q,
            "seed": self.seed,
            "nthread": 1,
            "verbosity": 0,
        }
        return xgb.train(params, dtrain, num_boost_round=180)

    def fit_and_calibrate(
        self,
        train_obs: Sequence[MarketObservation],
        cal_obs: Sequence[MarketObservation],
        nss: NSSParameters,
        struct_model: MonotonicCreditSpreadModel,
    ) -> "MondrianConformalCalibrator":
        """Train quantile residual models on `train_obs` and calibrate CQR on `cal_obs`."""
        X_train = extract_features(train_obs, nss)
        y_train_resid = self._compute_residual_bps(train_obs, nss, struct_model)
        dtrain = xgb.DMatrix(X_train, label=y_train_resid)

        self.median_model = self._fit_xgb_quantile(dtrain, 0.5)

        X_cal = extract_features(cal_obs, nss)
        dcal = xgb.DMatrix(X_cal)
        y_cal_resid = self._compute_residual_bps(cal_obs, nss, struct_model)
        cal_groups = [obs.liquidity_tier.value for obs in cal_obs]

        self.quantile_models.clear()
        self.mondrian_q.clear()
        self.global_q.clear()

        for cov in self.coverages:
            alpha = 1.0 - cov
            q_lo = self._fit_xgb_quantile(dtrain, alpha / 2.0)
            q_hi = self._fit_xgb_quantile(dtrain, 1.0 - alpha / 2.0)
            self.quantile_models[cov] = (q_lo, q_hi)

            pred_lo = q_lo.predict(dcal)
            pred_hi = q_hi.predict(dcal)
            # Ensure quantile crossing does not corrupt non-conformity scores
            lo_c = np.minimum(pred_lo, pred_hi)
            hi_c = np.maximum(pred_lo, pred_hi)

            scores = np.maximum(lo_c - y_cal_resid, y_cal_resid - hi_c)

            # Global finite-sample conformal quantile
            self.global_q[cov] = self._finite_sample_quantile(scores, alpha)

            # Mondrian group-conditional conformal quantiles
            group_map: Dict[str, float] = {}
            for tier in LiquidityTier:
                mask = np.array([g == tier.value for g in cal_groups], dtype=bool)
                if np.sum(mask) >= 15:
                    group_map[tier.value] = self._finite_sample_quantile(scores[mask], alpha)
                else:
                    group_map[tier.value] = self.global_q[cov]
            self.mondrian_q[cov] = group_map

        self.fitted = True
        return self

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 0.0
        level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
        return float(np.quantile(scores, level, method="higher"))

    @staticmethod
    def _compute_residual_bps(
        observations: Sequence[MarketObservation],
        nss: NSSParameters,
        struct_model: MonotonicCreditSpreadModel,
    ) -> np.ndarray:
        ttms = np.array(
            [max(year_fraction(o.valuation_date, o.bond.maturity_date, o.bond.day_count), 0.01) for o in observations],
            dtype=np.float64,
        )
        bench = nss.evaluate(ttms)
        obs_y = np.array([o.market_yield for o in observations], dtype=np.float64)
        obs_spread_bps = (obs_y - bench) * 10000.0
        struct_spread_bps = struct_model.predict_spread_bps(observations)
        return obs_spread_bps - struct_spread_bps

    def predict_spread_intervals(
        self,
        observations: Sequence[MarketObservation],
        nss: NSSParameters,
        struct_model: MonotonicCreditSpreadModel,
        nominal_coverage: float = 0.90,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict (lower_bps, point_bps, upper_bps, epistemic_std_bps, aleatoric_std_bps)."""
        if not self.fitted or self.median_model is None:
            raise RuntimeError("MondrianConformalCalibrator must be fitted before inference.")
        if nominal_coverage not in self.quantile_models:
            raise ValueError(f"Unsupported nominal_coverage {nominal_coverage}. Choose from {self.coverages}")

        X = extract_features(observations, nss)
        dmat = xgb.DMatrix(X)
        struct_bps = struct_model.predict_spread_bps(observations)
        med_resid = self.median_model.predict(dmat)
        point_bps = np.maximum(struct_bps + med_resid, 0.0)

        q_lo_model, q_hi_model = self.quantile_models[nominal_coverage]
        raw_lo = struct_bps + q_lo_model.predict(dmat)
        raw_hi = struct_bps + q_hi_model.predict(dmat)

        lo_clean = np.minimum(raw_lo, raw_hi)
        hi_clean = np.maximum(raw_lo, raw_hi)

        q_adj = np.array(
            [self.mondrian_q[nominal_coverage][obs.liquidity_tier.value] for obs in observations],
            dtype=np.float64,
        )
        lower_bps = np.maximum(lo_clean - q_adj, 0.0)
        upper_bps = np.maximum(hi_clean + q_adj, lower_bps)

        # Guarantee invariant: lower <= point <= upper
        lower_bps = np.minimum(lower_bps, point_bps)
        upper_bps = np.maximum(upper_bps, point_bps)

        # Uncertainty decomposition:
        # Aleatoric: market/microstructure dispersion captured by raw quantile width
        z_val = float(norm.ppf(1.0 - (1.0 - nominal_coverage) / 2.0))
        aleatoric_std = np.maximum((hi_clean - lo_clean) / (2.0 * z_val), 1e-3)
        # Epistemic: conformal finite-sample margin + structural-vs-ML divergence
        epistemic_std = np.maximum(q_adj / z_val + 0.25 * np.abs(med_resid), 1e-3)

        return lower_bps, point_bps, upper_bps, epistemic_std, aleatoric_std

    def evaluate_calibration(
        self,
        observations: Sequence[MarketObservation],
        nss: NSSParameters,
        struct_model: MonotonicCreditSpreadModel,
        nominal_coverage: float = 0.90,
        use_true_fair: bool = True,
    ) -> CalibrationMetrics:
        """Compute empirical coverage, sharpness, Winkler score, Pinball loss, and group metrics."""
        lo_bps, pt_bps, hi_bps, _, _ = self.predict_spread_intervals(
            observations, nss, struct_model, nominal_coverage=nominal_coverage
        )

        ttms = np.array(
            [max(year_fraction(o.valuation_date, o.bond.maturity_date, o.bond.day_count), 0.01) for o in observations],
            dtype=np.float64,
        )
        bench = nss.evaluate(ttms)

        target_yields = np.array(
            [
                (o.true_fair_yield if (use_true_fair and o.true_fair_yield is not None) else o.market_yield)
                for o in observations
            ],
            dtype=np.float64,
        )
        target_spread_bps = (target_yields - bench) * 10000.0

        covered = (target_spread_bps >= lo_bps) & (target_spread_bps <= hi_bps)
        emp_cov = float(np.mean(covered))
        widths_bps = hi_bps - lo_bps
        alpha = 1.0 - nominal_coverage

        # Winkler score: width + (2/alpha) * miscoverage_distance
        below_pen = np.where(target_spread_bps < lo_bps, (2.0 / alpha) * (lo_bps - target_spread_bps), 0.0)
        above_pen = np.where(target_spread_bps > hi_bps, (2.0 / alpha) * (target_spread_bps - hi_bps), 0.0)
        winkler = float(np.mean(widths_bps + below_pen + above_pen))

        # Average Pinball loss across lower and upper quantiles
        err_lo = target_spread_bps - lo_bps
        err_hi = target_spread_bps - hi_bps
        pinball_lo = np.maximum((alpha / 2.0) * err_lo, ((alpha / 2.0) - 1.0) * err_lo)
        pinball_hi = np.maximum((1.0 - alpha / 2.0) * err_hi, ((1.0 - alpha / 2.0) - 1.0) * err_hi)
        pinball = float(0.5 * (np.mean(pinball_lo) + np.mean(pinball_hi)))

        # Approximate price-space width using duration * 100 * bps / 10000
        # Exact price-space evaluation is done in engine; here we compute fast duration proxy or exact
        from yubi_valuation.math_core import price_from_yield

        price_widths: List[float] = []
        price_errs: List[float] = []
        for i, obs in enumerate(observations):
            y_lo = float(bench[i] + lo_bps[i] / 10000.0)
            y_pt = float(bench[i] + pt_bps[i] / 10000.0)
            y_hi = float(bench[i] + hi_bps[i] / 10000.0)
            c_hi, _, _ = price_from_yield(obs.bond, obs.valuation_date, y_lo)
            c_pt, _, _ = price_from_yield(obs.bond, obs.valuation_date, y_pt)
            c_lo, _, _ = price_from_yield(obs.bond, obs.valuation_date, y_hi)
            price_widths.append(abs(c_hi - c_lo))
            ref_clean = obs.true_fair_clean_price if (use_true_fair and obs.true_fair_clean_price is not None) else obs.market_clean_price
            if ref_clean is not None:
                price_errs.append(abs(c_pt - ref_clean))

        group_cov: Dict[str, float] = {}
        group_width: Dict[str, float] = {}
        tiers = [o.liquidity_tier.value for o in observations]
        for tier in LiquidityTier:
            mask = np.array([t == tier.value for t in tiers], dtype=bool)
            if np.any(mask):
                group_cov[tier.value] = float(np.mean(covered[mask]))
                group_width[tier.value] = float(np.mean(widths_bps[mask]))

        mae_bps = float(np.mean(np.abs(pt_bps - target_spread_bps)))
        rmse_bps = float(np.sqrt(np.mean((pt_bps - target_spread_bps) ** 2)))

        return CalibrationMetrics(
            nominal_coverage=nominal_coverage,
            empirical_coverage=emp_cov,
            coverage_gap=emp_cov - nominal_coverage,
            mean_interval_width_bps=float(np.mean(widths_bps)),
            mean_interval_width_price=float(np.mean(price_widths)) if price_widths else 0.0,
            winkler_score_bps=winkler,
            pinball_loss_bps=pinball,
            point_mae_bps=mae_bps,
            point_rmse_bps=rmse_bps,
            point_mae_price=float(np.mean(price_errs)) if price_errs else 0.0,
            group_coverage=group_cov,
            group_width_bps=group_width,
        )

    def evaluate_adaptive_conformal_stress(
        self,
        observations: Sequence[MarketObservation],
        nss: NSSParameters,
        struct_model: MonotonicCreditSpreadModel,
        nominal_coverage: float = 0.90,
        gamma: float = 0.08,
        use_true_fair: bool = True,
    ) -> Tuple[CalibrationMetrics, List[float]]:
        """Run Gibbs-Candes Adaptive Conformal Inference (ACI) over sequential stream.

        Dynamically adjusts miscoverage level alpha_t = clip(alpha_t + gamma*(alpha - err_t))
        and scales the CQR interval half-width by the normal-quantile ratio z(1-alpha_t/2)/z(1-alpha/2)
        plus a streaming residual shift tracker to recover coverage under regime shifts.
        """
        lo_bps, pt_bps, hi_bps, _, _ = self.predict_spread_intervals(
            observations, nss, struct_model, nominal_coverage=nominal_coverage
        )
        ttms = np.array(
            [max(year_fraction(o.valuation_date, o.bond.maturity_date, o.bond.day_count), 0.01) for o in observations],
            dtype=np.float64,
        )
        bench = nss.evaluate(ttms)
        target_yields = np.array(
            [
                (o.true_fair_yield if (use_true_fair and o.true_fair_yield is not None) else o.market_yield)
                for o in observations
            ],
            dtype=np.float64,
        )
        target_spread_bps = (target_yields - bench) * 10000.0

        alpha_target = 1.0 - nominal_coverage
        alpha_t = alpha_target
        ewma_shift = 0.0
        z_base = float(norm.ppf(1.0 - alpha_target / 2.0))

        n = len(observations)
        aci_lo = np.zeros(n, dtype=np.float64)
        aci_hi = np.zeros(n, dtype=np.float64)
        covered_arr = np.zeros(n, dtype=bool)
        rolling_cov: List[float] = []

        for i in range(n):
            z_curr = float(norm.ppf(1.0 - np.clip(alpha_t, 0.002, 0.45) / 2.0))
            scale = max(z_curr / z_base, 0.6)
            half_w = 0.5 * (hi_bps[i] - lo_bps[i]) * scale
            center = pt_bps[i] + ewma_shift

            l_i = max(center - half_w, 0.0)
            u_i = max(center + half_w, l_i)
            aci_lo[i] = l_i
            aci_hi[i] = u_i

            y_i = float(target_spread_bps[i])
            is_cov = (l_i <= y_i <= u_i)
            covered_arr[i] = is_cov
            err_t = 0.0 if is_cov else 1.0

            # Gibbs-Candes ACI update + EWMA bias adaptation for sudden spread shocks
            alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_t), 0.002, 0.45))
            ewma_shift = 0.88 * ewma_shift + 0.12 * (y_i - pt_bps[i])

            win_start = max(0, i - 49)
            rolling_cov.append(float(np.mean(covered_arr[win_start : i + 1])))

        emp_cov = float(np.mean(covered_arr))
        widths_bps = aci_hi - aci_lo
        below_pen = np.where(target_spread_bps < aci_lo, (2.0 / alpha_target) * (aci_lo - target_spread_bps), 0.0)
        above_pen = np.where(target_spread_bps > aci_hi, (2.0 / alpha_target) * (target_spread_bps - aci_hi), 0.0)
        winkler = float(np.mean(widths_bps + below_pen + above_pen))

        err_lo = target_spread_bps - aci_lo
        err_hi = target_spread_bps - aci_hi
        pinball_lo = np.maximum((alpha_target / 2.0) * err_lo, ((alpha_target / 2.0) - 1.0) * err_lo)
        pinball_hi = np.maximum((1.0 - alpha_target / 2.0) * err_hi, ((1.0 - alpha_target / 2.0) - 1.0) * err_hi)
        pinball = float(0.5 * (np.mean(pinball_lo) + np.mean(pinball_hi)))

        group_cov: Dict[str, float] = {}
        group_width: Dict[str, float] = {}
        tiers = [o.liquidity_tier.value for o in observations]
        for tier in LiquidityTier:
            mask = np.array([t == tier.value for t in tiers], dtype=bool)
            if np.any(mask):
                group_cov[tier.value] = float(np.mean(covered_arr[mask]))
                group_width[tier.value] = float(np.mean(widths_bps[mask]))

        mae_bps = float(np.mean(np.abs(pt_bps - target_spread_bps)))
        rmse_bps = float(np.sqrt(np.mean((pt_bps - target_spread_bps) ** 2)))

        metrics = CalibrationMetrics(
            nominal_coverage=nominal_coverage,
            empirical_coverage=emp_cov,
            coverage_gap=emp_cov - nominal_coverage,
            mean_interval_width_bps=float(np.mean(widths_bps)),
            mean_interval_width_price=0.0,
            winkler_score_bps=winkler,
            pinball_loss_bps=pinball,
            point_mae_bps=mae_bps,
            point_rmse_bps=rmse_bps,
            point_mae_price=0.0,
            group_coverage=group_cov,
            group_width_bps=group_width,
        )
        return metrics, rolling_cov
