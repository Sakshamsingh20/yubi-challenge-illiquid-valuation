# Yubi Illiquid Asset Valuation & Uncertainty Calibration Engine

[![CI & Deploy Valuation Dashboard](https://github.com/Sakshamsingh20/yubi-challenge-illiquid-valuation/actions/workflows/deploy.yml/badge.svg)](https://github.com/Sakshamsingh20/yubi-challenge-illiquid-valuation/actions/workflows/deploy.yml)
[![Live Terminal](https://img.shields.io/badge/Live%20Terminal-GitHub%20Pages-2563eb)](https://sakshamsingh20.github.io/yubi-challenge-illiquid-valuation/)

**Problem Statement 2:** *Illiquid Asset Valuation & Uncertainty Calibration* — deterministic fixed-income pricing and distribution-free uncertainty quantification for non-actively traded corporate bonds.

- **Live 5-Tab Institutional Dashboard:** https://sakshamsingh20.github.io/yubi-challenge-illiquid-valuation/

## Architecture & Execution Flow

1. **Fixed-Income Math Core (`src/yubi_valuation/math_core.py`):** Exact day-count conventions (`ACT/365F`, `ACT/360`, `ACT/ACT`, `30/360`, `30E/360`), backward-aligned cash-flow schedules, clean/dirty pricing, analytical Macaulay/Modified Duration, Convexity, DV01, and hybrid Newton-Raphson + Brent YTM solver.
2. **Sovereign Curve & Monotonic Spread Surface (`src/yubi_valuation/yield_curve.py`):** Nelson-Siegel-Svensson (NSS) sovereign benchmark curve calibrated via `scipy.optimize.least_squares`, paired with a constrained `lsq_linear` credit spread model guaranteeing monotonic rating ordering (`AAA <= AA+ <= ... <= BB`).
3. **Mondrian Conformalized Quantile Regression (`src/yubi_valuation/conformal.py`):** Native `xgboost.train` (`reg:quantileerror`) residual models calibrated via liquidity-stratified Mondrian CQR (`LIQUID`, `SEMI_LIQUID`, `ILLIQUID`), providing finite-sample coverage guarantees and epistemic/aleatoric uncertainty decomposition.
4. **Market Simulator & Adversarial Stress (`src/yubi_valuation/simulator.py`):** Temporal train/calibration/test split with heavy-tailed microstructure noise and adversarial stress scenarios (`LIQUIDITY_FREEZE`, `CREDIT_WIDENING_SHOCK`, `STALE_QUOTE_BLACKOUT`).
5. **CLI, FastAPI & HTML Report (`cli.py`, `api.py`, `report.py`):** Produces `artifacts/valuation_report.html` and `artifacts/metrics.json`.

## Repository Structure

```text
yubi-challenge-illiquid-valuation/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/yubi_valuation/
│   ├── __init__.py
│   ├── domain.py
│   ├── math_core.py
│   ├── yield_curve.py
│   ├── conformal.py
│   ├── simulator.py
│   ├── engine.py
│   ├── report.py
│   ├── api.py
│   └── cli.py
└── tests/
    ├── test_math_invariants.py
    ├── test_curve_invariants.py
    ├── test_conformal_invariants.py
    └── test_adversarial_stress.py
```

## One-Command Execution

Run the full end-to-end pipeline (simulation, training, Mondrian CQR calibration, adversarial stress tests, latency benchmark, and HTML/JSON report generation in ~4 seconds):

```bash
make run
```

Or directly via Python:

```bash
PYTHONPATH=src python -m yubi_valuation.cli run --seed 42 --n-bonds 2500
```

Or via Docker:

```bash
docker build -t yubi-valuation:latest .
docker run --rm yubi-valuation:latest
```

## Run Automated Invariant & Unit Tests

```bash
make test
```

## Start Optional Production API

```bash
make api
# Swagger UI available at http://localhost:8000/docs
```
