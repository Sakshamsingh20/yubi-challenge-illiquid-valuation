**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Saksham Singh  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BAI10834  
**GitHub Repository Link:** https://github.com/Sakshamsingh20/yubi-challenge-illiquid-valuation  
**Target Commit Hash:** Frozen HEAD on `master` (submitted via CDC portal)  

## 1. Problem Definition
Institutional corporate bond markets are predominantly over-the-counter and illiquid: many instruments trade infrequently, leaving stale quotes and wide bid-ask spreads. A point-price estimate alone is insufficient for risk, collateral haircuts, and NAV marking. The engineering objective is to build a deterministic, high-throughput inference engine that prices non-actively traded fixed-income instruments and outputs mathematically calibrated, finite-sample confidence intervals in both yield (bps) and clean-price space.

## 2. Solution Approach with Use Case
From a desk analyst or automated pricing service perspective:
1. **Ingest** sovereign benchmark quotes and corporate bond term sheets (`BondSpec`) with microstructure signals (staleness, 30-day trade count, trade size, bid-ask).
2. **Fit** a Nelson-Siegel-Svensson (NSS) sovereign curve and a constrained monotonic credit spread surface.
3. **Calibrate** heteroscedastic quantile residual models via liquidity-stratified Mondrian Conformalized Quantile Regression (CQR).
4. **Valuate** unseen illiquid bonds into exact clean/dirty prices, `[lower, point, upper]` intervals, DV01, duration, convexity, and staleness warnings.

**Decision Trade-Off:** We predict *credit spread over NSS* rather than raw price directly. Predicting spread and mapping to price via exact cash-flow discounting preserves zero-arbitrage term-structure sensitivity across coupons, maturities, and day-count conventions.

## 3. User Interface Design
The CLI (`make run`) generates a self-contained interactive HTML dashboard (`artifacts/valuation_report.html`) with inline SVG charts—requiring zero external CDNs—displaying the Reliability Curve (50%–95% nominal vs. empirical coverage), NSS Sovereign Curve, Mondrian liquidity-tier breakdown, adversarial stress matrix, and sample bond risk tables. A FastAPI microservice (`src/yubi_valuation/api.py`) exposes `/health` and `/v1/valuate` for programmatic integration.

## 4. System Architecture & Technical Approach
- **Financial Math (`math_core.py`):** Implements `ACT/365F`, `ACT/360`, `ACT/ACT`, `30/360`, and `30E/360`, backward-aligned coupon schedules, analytical Modified Duration, Convexity, DV01, and a hybrid Newton-Raphson + Brent YTM solver.
- **Structural Curve (`yield_curve.py`):** NSS curve fitted via trust-region reflective `least_squares`. Credit spreads use `lsq_linear` with cumulative non-negative rating step-ups (`AAA` to `BB`), enforcing strict credit monotonicity by construction.
- **Uncertainty Calibration (`conformal.py`):** Native `xgboost.train` (`reg:quantileerror`) models learn non-linear microstructure residuals. Mondrian CQR computes finite-sample conformal quantiles $Q_{1-\alpha, g}$ per `LiquidityTier`, guaranteeing $\mathbb{P}(Y \in C_\alpha(X) \mid G=g) \ge 1 - \alpha$ under exchangeability, and decomposes uncertainty into epistemic and aleatoric components.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants verified by 55 automated `pytest` checks:
- **Accounting Parity:** `dirty_price == clean_price + accrued_interest` within $10^{-12}$; par bond prices at `100.0` on coupon dates.
- **Monotonicity:** Strict inverse price-yield monotonicity, positive discount factors, and monotonic `AAA <= ... <= BB` credit spreads.
- **Interval Ordering:** `lower <= point <= upper` in spread, yield, and clean-price space.
- **Edge & Adversarial Handling:** Leap years, zero-coupon bonds, `STALE_QUOTE_GT_90D` / `WIDE_BID_ASK_GT_100BPS` flags, and stability under `LIQUIDITY_FREEZE`, `CREDIT_WIDENING_SHOCK`, and `STALE_QUOTE_BLACKOUT`.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on a 2,500-bond temporal split (`train=1500`, `cal=500`, `test=500`, `seed=42`, Python 3.11.3):
- **90% Target Out-of-Sample:** `99.40%` coverage against latent fair value (`84.8 bps` / `₹3.66` mean width), `5.5 bps` point MAE, `84.9` Winkler score, `2.12` Pinball loss.
- **Mondrian Group Widths (90%):** `LIQUID` `34.3 bps` (`97.93%`), `SEMI_LIQUID` `75.8 bps` (`100.00%`), `ILLIQUID` `133.9 bps` (`100.00%`).
- **Stress Tests:** `LIQUIDITY_FREEZE` expands width to `164.9 bps` (`92.40%` coverage); `STALE_QUOTE_BLACKOUT` expands to `191.6 bps` (`84.80%` coverage).
- **Latency & Throughput:** Single-bond `p50=1.71 ms`, `p95=3.57 ms`, `p99=4.16 ms`; batch throughput `2,651 bonds/sec`; full end-to-end runtime `3.98 s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Splitting 20% of data for conformal calibration trades slight training sample size for distribution-free finite-sample coverage guarantees.
- **Bottlenecks at 10× Scale (25,000+ bonds):** Training 11 separate GBDT boosters sequentially and Python-looping `price_from_yield` per bond become CPU-bound.
- **Remediation:** Parallelize booster training across cores (`nthread > 1`), vectorize batch cash-flow discounting across heterogeneous maturities via padded NumPy matrices, and add sliding-window online conformal recalibration (Adaptive Conformal Inference) to counter structural `CREDIT_WIDENING_SHOCK` regime shifts (`19.40%` static coverage).

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI coding assistant (Gemini 4 Hydrogen).
- **Flawed Logic & Fix:** The initial `conformal.py` implementation used `xgboost.XGBRegressor`, assuming `scikit-learn` was present. Running `pytest` in our minimal pinned environment raised `ImportError: sklearn needs to be installed in order to use this module`. Diagnosed that the `xgboost.sklearn` wrapper was unnecessary overhead and refactored `MondrianConformalCalibrator` to use the native `xgboost.train` + `xgboost.DMatrix` C++ API, eliminating the dependency and passing all 55 tests.
