"""Nelson-Siegel-Svensson (NSS) sovereign curve and monotonic credit spread surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from yubi_valuation.domain import CreditRating, MarketObservation, Sector
from yubi_valuation.math_core import year_fraction


@dataclass(frozen=True)
class NSSParameters:
    """Calibrated Nelson-Siegel-Svensson yield curve parameters."""

    beta0: float  # Long-run level
    beta1: float  # Short-end slope
    beta2: float  # First curvature (hump)
    beta3: float  # Second curvature
    tau1: float   # First decay factor (years)
    tau2: float   # Second decay factor (years)

    def evaluate(self, maturities: np.ndarray) -> np.ndarray:
        """Evaluate zero/benchmark yield at given maturities (in years)."""
        t = np.maximum(np.asarray(maturities, dtype=np.float64), 1e-6)
        x1 = t / self.tau1
        x2 = t / self.tau2

        f1 = np.where(x1 < 1e-5, 1.0 - 0.5 * x1, (1.0 - np.exp(-x1)) / x1)
        f2 = f1 - np.exp(-x1)

        f3_base = np.where(x2 < 1e-5, 1.0 - 0.5 * x2, (1.0 - np.exp(-x2)) / x2)
        f3 = f3_base - np.exp(-x2)

        y = self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3
        return np.maximum(y, 1e-5)

    def discount_factors(self, maturities: np.ndarray) -> np.ndarray:
        """Compute continuous-compounded arbitrage-free discount factors exp(-y(t)*t)."""
        t = np.maximum(np.asarray(maturities, dtype=np.float64), 0.0)
        y = self.evaluate(t)
        return np.exp(-y * t)


def fit_nss_curve(maturities: np.ndarray, yields: np.ndarray) -> NSSParameters:
    """Fit an NSS curve to sovereign/benchmark maturities and yields."""
    t = np.asarray(maturities, dtype=np.float64)
    y = np.asarray(yields, dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        nss = NSSParameters(*params)
        return nss.evaluate(t) - y

    x0 = np.array([float(np.mean(y)), -0.01, 0.01, 0.005, 1.5, 5.0], dtype=np.float64)
    lower = np.array([0.005, -0.15, -0.15, -0.15, 0.15, 0.5], dtype=np.float64)
    upper = np.array([0.25, 0.15, 0.15, 0.15, 10.0, 25.0], dtype=np.float64)

    res = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf", ftol=1e-10, xtol=1e-10)
    return NSSParameters(*[float(v) for v in res.x])


class MonotonicCreditSpreadModel:
    """Structural credit spread estimator with guaranteed monotonic rating ordering.

    Uses constrained linear least squares (`lsq_linear`) where rating effects are
    parameterized as cumulative non-negative step-ups from AAA -> BB, guaranteeing
    spread(r_worse) >= spread(r_better) by construction.
    """

    def __init__(self) -> None:
        self.rating_steps: np.ndarray = np.zeros(len(CreditRating), dtype=np.float64)
        self.sector_offsets: Dict[Sector, float] = {s: 0.0 for s in Sector}
        self.tenor_coef: float = 0.0
        self.log_tenor_coef: float = 0.0
        self.unsecured_premium: float = 0.0
        self.callable_premium: float = 0.0
        self.illiquidity_coef: float = 0.0
        self.fitted: bool = False

    def _build_design_matrix(
        self,
        observations: Sequence[MarketObservation],
    ) -> np.ndarray:
        n = len(observations)
        n_ratings = len(CreditRating)
        sectors = [s for s in Sector if s != Sector.SOVEREIGN]
        n_sectors = len(sectors)
        # Columns:
        # [0..n_ratings-1]: cumulative rating indicators (step_k = 1 if ordinal >= k)
        # [n_ratings .. n_ratings+n_sectors-1]: sector one-hot
        # [+0]: tenor (years)
        # [+1]: log(1 + tenor)
        # [+2]: unsecured indicator (1 - secured)
        # [+3]: callable indicator
        # [+4]: log(1 + days_since_last_trade) * (bid_ask_bps / 100)
        p = n_ratings + n_sectors + 5
        X = np.zeros((n, p), dtype=np.float64)

        for i, obs in enumerate(observations):
            r_ord = obs.bond.rating.ordinal
            X[i, : r_ord + 1] = 1.0  # Cumulative step encoding!

            if obs.bond.sector in sectors:
                s_idx = sectors.index(obs.bond.sector)
                X[i, n_ratings + s_idx] = 1.0

            ttm = max(year_fraction(obs.valuation_date, obs.bond.maturity_date, obs.bond.day_count), 0.01)
            base_col = n_ratings + n_sectors
            X[i, base_col + 0] = ttm
            X[i, base_col + 1] = np.log1p(ttm)
            X[i, base_col + 2] = 0.0 if obs.bond.secured else 1.0
            X[i, base_col + 3] = 1.0 if obs.bond.is_callable else 0.0
            X[i, base_col + 4] = np.log1p(obs.days_since_last_trade) * (1.0 + obs.bid_ask_bps / 50.0)

        return X

    def fit(self, observations: Sequence[MarketObservation], nss: NSSParameters) -> "MonotonicCreditSpreadModel":
        """Fit structural spread parameters (in bps) with non-negativity on rating steps."""
        X = self._build_design_matrix(observations)
        ttms = np.array(
            [max(year_fraction(o.valuation_date, o.bond.maturity_date, o.bond.day_count), 0.01) for o in observations],
            dtype=np.float64,
        )
        bench = nss.evaluate(ttms)
        obs_yields = np.array(
            [o.market_yield for o in observations if o.market_yield is not None],
            dtype=np.float64,
        )
        if len(obs_yields) != len(observations):
            raise ValueError("All training observations must have market_yield populated.")

        target_spread_bps = (obs_yields - bench) * 10000.0

        n_ratings = len(CreditRating)
        sectors = [s for s in Sector if s != Sector.SOVEREIGN]
        n_sectors = len(sectors)
        p = X.shape[1]

        lb = np.full(p, -np.inf, dtype=np.float64)
        ub = np.full(p, np.inf, dtype=np.float64)
        # Rating step-ups (index 0 is AAA base spread >= 0; indices 1..n_ratings-1 are non-negative increments)
        lb[:n_ratings] = 0.0
        # Unsecured, callable, and illiquidity premia must be non-negative
        base_col = n_ratings + n_sectors
        lb[base_col + 2] = 0.0
        lb[base_col + 3] = 0.0
        lb[base_col + 4] = 0.0

        res = lsq_linear(X, target_spread_bps, bounds=(lb, ub), lsmr_tol="auto")
        coef = res.x

        self.rating_steps = coef[:n_ratings].copy()
        self.sector_offsets = {Sector.SOVEREIGN: 0.0}
        for idx, sec in enumerate(sectors):
            self.sector_offsets[sec] = float(coef[n_ratings + idx])

        self.tenor_coef = float(coef[base_col + 0])
        self.log_tenor_coef = float(coef[base_col + 1])
        self.unsecured_premium = float(coef[base_col + 2])
        self.callable_premium = float(coef[base_col + 3])
        self.illiquidity_coef = float(coef[base_col + 4])
        self.fitted = True
        return self

    def predict_spread_bps(self, observations: Sequence[MarketObservation]) -> np.ndarray:
        """Predict structural credit spread in basis points."""
        if not self.fitted:
            raise RuntimeError("MonotonicCreditSpreadModel must be fitted before prediction.")
        X = self._build_design_matrix(observations)
        n_ratings = len(CreditRating)
        sectors = [s for s in Sector if s != Sector.SOVEREIGN]
        coef = np.concatenate([
            self.rating_steps,
            np.array([self.sector_offsets[s] for s in sectors], dtype=np.float64),
            np.array([
                self.tenor_coef,
                self.log_tenor_coef,
                self.unsecured_premium,
                self.callable_premium,
                self.illiquidity_coef,
            ], dtype=np.float64),
        ])
        return np.maximum(X @ coef, 0.0)

    def rating_curve_bps(self, tenor_years: float = 5.0, sector: Sector = Sector.MANUFACTURING) -> Dict[str, float]:
        """Return monotonically ordered spread curve across all credit ratings."""
        cum_steps = np.cumsum(self.rating_steps)
        base = (
            self.sector_offsets.get(sector, 0.0)
            + self.tenor_coef * tenor_years
            + self.log_tenor_coef * np.log1p(tenor_years)
        )
        return {
            rating.value: float(max(cum_steps[rating.ordinal] + base, 0.0))
            for rating in CreditRating
        }
