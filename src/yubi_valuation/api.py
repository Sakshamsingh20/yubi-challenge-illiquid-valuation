"""FastAPI production microservice for illiquid fixed-income valuation."""

from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from yubi_valuation.domain import BondValuationResult, MarketObservation
from yubi_valuation.engine import IlliquidValuationEngine
from yubi_valuation.simulator import generate_sovereign_quotes, simulate_market_dataset

app = FastAPI(
    title="Yubi Illiquid Asset Valuation & Conformal Calibration API",
    version="1.0.0",
)

_ENGINE: IlliquidValuationEngine | None = None


def get_engine() -> IlliquidValuationEngine:
    global _ENGINE
    if _ENGINE is None:
        tenors, yields = generate_sovereign_quotes(seed=42)
        train_obs, cal_obs, _ = simulate_market_dataset(n_observations=1500, seed=42)
        _ENGINE = IlliquidValuationEngine(seed=42).fit(tenors, yields, train_obs, cal_obs)
    return _ENGINE


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    report_file = Path("artifacts/valuation_report.html")
    if report_file.exists():
        return report_file.read_text(encoding="utf-8")
    return "<h1>Yubi Illiquid Valuation API</h1><p>Run <code>make run</code> to generate the dashboard, or visit <a href='/docs'>/docs</a>.</p>"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "IlliquidValuationEngine"}


@app.post("/v1/valuate", response_model=List[BondValuationResult])
def valuate_bonds(
    observations: List[MarketObservation],
    nominal_coverage: float = Query(0.90, ge=0.50, le=0.95),
) -> List[BondValuationResult]:
    engine = get_engine()
    if nominal_coverage not in engine.coverages:
        raise HTTPException(
            status_code=400,
            detail=f"nominal_coverage must be one of {engine.coverages}",
        )
    return engine.valuate_batch(observations, nominal_coverage=nominal_coverage)
