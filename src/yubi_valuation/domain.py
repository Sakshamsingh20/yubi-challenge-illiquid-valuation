"""Domain types, enums, and validated schemas for illiquid fixed-income valuation."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class DayCountConvention(str, Enum):
    """Supported institutional fixed-income day-count conventions."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT = "ACT/ACT"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"


class CreditRating(str, Enum):
    """Standardized corporate credit rating scale ordered by credit quality."""

    AAA = "AAA"
    AA_PLUS = "AA+"
    AA = "AA"
    AA_MINUS = "AA-"
    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    BBB_PLUS = "BBB+"
    BBB = "BBB"
    BBB_MINUS = "BBB-"
    BB_PLUS = "BB+"
    BB = "BB"

    @property
    def ordinal(self) -> int:
        """Return integer credit risk rank (0 = AAA, 11 = BB)."""
        order = [
            CreditRating.AAA,
            CreditRating.AA_PLUS,
            CreditRating.AA,
            CreditRating.AA_MINUS,
            CreditRating.A_PLUS,
            CreditRating.A,
            CreditRating.A_MINUS,
            CreditRating.BBB_PLUS,
            CreditRating.BBB,
            CreditRating.BBB_MINUS,
            CreditRating.BB_PLUS,
            CreditRating.BB,
        ]
        return order.index(self)


class LiquidityTier(str, Enum):
    """Market microstructure liquidity classification."""

    LIQUID = "LIQUID"
    SEMI_LIQUID = "SEMI_LIQUID"
    ILLIQUID = "ILLIQUID"


class Sector(str, Enum):
    """Corporate bond issuer sectors."""

    SOVEREIGN = "SOVEREIGN"
    PSU_BANK = "PSU_BANK"
    NBFC = "NBFC"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    MANUFACTURING = "MANUFACTURING"
    TELECOM_TECH = "TELECOM_TECH"


class BondSpec(BaseModel):
    """Immutable contractual term-sheet specification of a fixed-coupon bond."""

    isin: str = Field(..., min_length=4, description="Unique bond identifier")
    issuer: str = Field(..., min_length=1)
    sector: Sector
    rating: CreditRating
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(..., ge=0.0, le=0.35, description="Annual coupon rate in decimal (e.g. 0.085 for 8.5%)")
    frequency: int = Field(2, description="Coupons per year: 0 (zero-coupon), 1, 2, 4, or 12")
    face_value: float = Field(100.0, gt=0.0)
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    is_callable: bool = False
    secured: bool = True
    outstanding_cr: float = Field(500.0, gt=0.0, description="Issue size in INR Crores")

    @model_validator(mode="after")
    def _validate_dates_and_freq(self) -> "BondSpec":
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})")
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError(f"frequency must be one of (0, 1, 2, 4, 12), got {self.frequency}")
        if self.frequency == 0 and self.coupon_rate != 0.0:
            raise ValueError("Zero-coupon bond (frequency=0) must have coupon_rate=0.0")
        return self


class MarketObservation(BaseModel):
    """Observed trade or quote record used for model training, calibration, or inference."""

    bond: BondSpec
    valuation_date: date
    days_since_last_trade: float = Field(..., ge=0.0)
    trades_last_30d: int = Field(..., ge=0)
    trade_size_cr: float = Field(..., gt=0.0)
    bid_ask_bps: float = Field(..., ge=0.0)
    liquidity_tier: LiquidityTier
    market_yield: Optional[float] = Field(None, gt=-0.05, lt=0.60)
    market_dirty_price: Optional[float] = Field(None, gt=0.0)
    market_clean_price: Optional[float] = Field(None, gt=0.0)
    true_fair_yield: Optional[float] = Field(None, gt=-0.05, lt=0.60)
    true_fair_clean_price: Optional[float] = Field(None, gt=0.0)


class ValuationInterval(BaseModel):
    """Calibrated point estimate and finite-sample confidence interval."""

    nominal_coverage: float = Field(..., gt=0.0, lt=1.0)
    yield_lower: float
    yield_point: float
    yield_upper: float
    spread_bps_lower: float
    spread_bps_point: float
    spread_bps_upper: float
    clean_price_lower: float
    clean_price_point: float
    clean_price_upper: float
    dirty_price_point: float
    accrued_interest: float
    uncertainty_width_bps: float
    uncertainty_width_price: float
    epistemic_std_bps: float
    aleatoric_std_bps: float


class BondValuationResult(BaseModel):
    """Full valuation output for a single fixed-income instrument."""

    isin: str
    valuation_date: date
    liquidity_tier: LiquidityTier
    benchmark_yield: float
    time_to_maturity_years: float
    modified_duration: float
    macaulay_duration: float
    convexity: float
    dv01: float
    interval: ValuationInterval
    warnings: List[str] = Field(default_factory=list)


class CalibrationMetrics(BaseModel):
    """Statistical validation metrics for conformal uncertainty calibration."""

    nominal_coverage: float
    empirical_coverage: float
    coverage_gap: float
    mean_interval_width_bps: float
    mean_interval_width_price: float
    winkler_score_bps: float
    pinball_loss_bps: float
    point_mae_bps: float
    point_rmse_bps: float
    point_mae_price: float
    group_coverage: Dict[str, float]
    group_width_bps: Dict[str, float]
