"""Dynamic corporate bond market simulator and adversarial stress scenario generator."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from yubi_valuation.domain import (
    BondSpec,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    MarketObservation,
    Sector,
)
from yubi_valuation.math_core import price_from_yield, year_fraction
from yubi_valuation.yield_curve import NSSParameters

# Realistic ground-truth sovereign benchmark curve parameters
DEFAULT_TRUE_NSS = NSSParameters(
    beta0=0.0735,
    beta1=-0.0110,
    beta2=0.0085,
    beta3=0.0040,
    tau1=1.6,
    tau2=6.0,
)

# Ground-truth structural rating spreads (bps)
_RATING_BASE_SPREAD_BPS: Dict[CreditRating, float] = {
    CreditRating.AAA: 32.0,
    CreditRating.AA_PLUS: 54.0,
    CreditRating.AA: 76.0,
    CreditRating.AA_MINUS: 102.0,
    CreditRating.A_PLUS: 138.0,
    CreditRating.A: 175.0,
    CreditRating.A_MINUS: 220.0,
    CreditRating.BBB_PLUS: 285.0,
    CreditRating.BBB: 355.0,
    CreditRating.BBB_MINUS: 440.0,
    CreditRating.BB_PLUS: 560.0,
    CreditRating.BB: 690.0,
}

_SECTOR_SPREAD_BPS: Dict[Sector, float] = {
    Sector.SOVEREIGN: 0.0,
    Sector.PSU_BANK: 12.0,
    Sector.MANUFACTURING: 28.0,
    Sector.TELECOM_TECH: 36.0,
    Sector.INFRASTRUCTURE: 48.0,
    Sector.NBFC: 62.0,
}


def generate_sovereign_quotes(
    nss: NSSParameters = DEFAULT_TRUE_NSS,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate noisy sovereign benchmark quotes across 0.25Y–20Y tenors."""
    rng = np.random.default_rng(seed)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0], dtype=np.float64)
    clean_y = nss.evaluate(tenors)
    noisy_y = clean_y + rng.normal(0.0, 0.00025, size=len(tenors))
    return tenors, noisy_y


def _generate_bond_universe(
    n_bonds: int,
    base_date: date,
    rng: np.random.Generator,
) -> List[BondSpec]:
    ratings = list(CreditRating)
    rating_probs = np.array([0.14, 0.12, 0.12, 0.10, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03])
    rating_probs /= rating_probs.sum()

    sectors = [s for s in Sector if s != Sector.SOVEREIGN]
    day_counts = list(DayCountConvention)
    freqs = [1, 2, 4, 12, 0]
    freq_probs = [0.25, 0.50, 0.12, 0.05, 0.08]

    bonds: List[BondSpec] = []
    for idx in range(n_bonds):
        rating = ratings[int(rng.choice(len(ratings), p=rating_probs))]
        sector = sectors[int(rng.integers(0, len(sectors)))]
        dc = day_counts[int(rng.integers(0, len(day_counts)))]
        freq = int(rng.choice(freqs, p=freq_probs))

        age_days = int(rng.integers(30, 1400))
        tenor_days = int(rng.integers(365, 365 * 14))
        issue_dt = base_date - timedelta(days=age_days)
        maturity_dt = base_date + timedelta(days=tenor_days)

        coupon = 0.0 if freq == 0 else float(np.round(rng.uniform(0.062, 0.118), 4))
        secured = bool(rng.random() < (0.82 if rating.ordinal <= 5 else 0.58))
        is_callable = bool(rng.random() < 0.18)
        outstanding = float(np.round(np.exp(rng.uniform(np.log(80.0), np.log(4500.0))), 1))

        bonds.append(
            BondSpec(
                isin=f"INE{idx:06d}A01",
                issuer=f"{sector.value[:4]}_CORP_{idx % 120:03d}",
                sector=sector,
                rating=rating,
                issue_date=issue_dt,
                maturity_date=maturity_dt,
                coupon_rate=coupon,
                frequency=freq,
                face_value=100.0,
                day_count=dc,
                is_callable=is_callable,
                secured=secured,
                outstanding_cr=outstanding,
            )
        )
    return bonds


def simulate_market_dataset(
    n_observations: int = 2500,
    seed: int = 42,
    nss: NSSParameters = DEFAULT_TRUE_NSS,
) -> Tuple[List[MarketObservation], List[MarketObservation], List[MarketObservation]]:
    """Simulate a temporal corporate bond dataset split into train / calibration / test."""
    rng = np.random.default_rng(seed)
    base_date = date(2026, 6, 1)
    bonds = _generate_bond_universe(n_observations, base_date, rng)

    tiers = [LiquidityTier.LIQUID, LiquidityTier.SEMI_LIQUID, LiquidityTier.ILLIQUID]
    tier_probs = [0.30, 0.35, 0.35]

    observations: List[MarketObservation] = []
    # Temporal ordering across 120 trading days to enforce out-of-sample temporal split
    day_offsets = np.sort(rng.integers(0, 120, size=n_observations))

    for idx, bond in enumerate(bonds):
        val_date = base_date + timedelta(days=int(day_offsets[idx]))
        ttm = max(year_fraction(val_date, bond.maturity_date, bond.day_count), 0.05)
        bench_y = float(nss.evaluate(np.array([ttm]))[0])

        tier = tiers[int(rng.choice(3, p=tier_probs))]
        if tier == LiquidityTier.LIQUID:
            days_stale = float(rng.uniform(0.0, 3.0))
            trades_30d = int(rng.integers(18, 90))
            bid_ask = float(rng.uniform(2.0, 11.0))
            trade_sz = float(rng.uniform(5.0, 50.0))
            noise_scale_bps = 4.5
        elif tier == LiquidityTier.SEMI_LIQUID:
            days_stale = float(rng.uniform(4.0, 25.0))
            trades_30d = int(rng.integers(3, 17))
            bid_ask = float(rng.uniform(12.0, 38.0))
            trade_sz = float(rng.uniform(1.0, 15.0))
            noise_scale_bps = 13.0
        else:
            days_stale = float(rng.uniform(26.0, 180.0))
            trades_30d = int(rng.integers(0, 3))
            bid_ask = float(rng.uniform(40.0, 145.0))
            trade_sz = float(rng.uniform(0.25, 5.0))
            noise_scale_bps = 28.0

        # Non-linear true fair spread (structural + microstructure interactions)
        r_spread = _RATING_BASE_SPREAD_BPS[bond.rating]
        s_spread = _SECTOR_SPREAD_BPS[bond.sector]
        tenor_term = 5.5 * np.log1p(ttm) + 1.8 * ttm
        unsec_term = 0.0 if bond.secured else (18.0 + 3.2 * bond.rating.ordinal)
        call_term = 14.0 if bond.is_callable else 0.0
        nbfc_sub_ig_interaction = 38.0 if (bond.sector == Sector.NBFC and bond.rating.ordinal >= 6) else 0.0
        illiq_premium = 3.8 * np.log1p(days_stale) * (1.0 + bid_ask / 80.0) - 2.5 * np.log1p(bond.outstanding_cr / 500.0)

        true_spread_bps = max(
            r_spread + s_spread + tenor_term + unsec_term + call_term + nbfc_sub_ig_interaction + illiq_premium,
            10.0,
        )
        true_yield = bench_y + true_spread_bps / 10000.0
        true_clean, _, _ = price_from_yield(bond, val_date, true_yield)

        # Heteroscedastic heavy-tailed microstructure observation noise (Student-t df=5)
        hetero_mult = 1.0 + 0.06 * bond.rating.ordinal + 0.12 * np.log1p(days_stale) / 5.0
        obs_noise_bps = float(rng.standard_t(df=5) * noise_scale_bps * hetero_mult * 0.78)
        obs_yield = max(true_yield + obs_noise_bps / 10000.0, 0.005)
        obs_clean, obs_dirty, _ = price_from_yield(bond, val_date, obs_yield)

        observations.append(
            MarketObservation(
                bond=bond,
                valuation_date=val_date,
                days_since_last_trade=days_stale,
                trades_last_30d=trades_30d,
                trade_size_cr=trade_sz,
                bid_ask_bps=bid_ask,
                liquidity_tier=tier,
                market_yield=obs_yield,
                market_dirty_price=obs_dirty,
                market_clean_price=obs_clean,
                true_fair_yield=true_yield,
                true_fair_clean_price=true_clean,
            )
        )

    n_train = int(0.60 * n_observations)
    n_cal = int(0.20 * n_observations)
    return observations[:n_train], observations[n_train : n_train + n_cal], observations[n_train + n_cal :]


def apply_adversarial_stress(
    observations: List[MarketObservation],
    scenario: str,
    seed: int = 99,
) -> List[MarketObservation]:
    """Generate an adversarial stress-test copy of `observations`."""
    rng = np.random.default_rng(seed)
    stressed: List[MarketObservation] = []

    for obs in observations:
        if scenario == "LIQUIDITY_FREEZE":
            days_stale = obs.days_since_last_trade * 4.5 + 30.0
            bid_ask = obs.bid_ask_bps * 2.8 + 25.0
            trades_30d = 0
            tier = LiquidityTier.ILLIQUID
            shock_bps = float(rng.normal(25.0, 20.0))
        elif scenario == "CREDIT_WIDENING_SHOCK":
            days_stale = obs.days_since_last_trade * 1.5
            bid_ask = obs.bid_ask_bps * 1.8
            trades_30d = max(obs.trades_last_30d // 2, 0)
            tier = obs.liquidity_tier
            shock_bps = 60.0 + 18.0 * obs.bond.rating.ordinal + float(rng.normal(0.0, 18.0))
        elif scenario == "STALE_QUOTE_BLACKOUT":
            days_stale = float(rng.uniform(180.0, 365.0))
            bid_ask = float(rng.uniform(90.0, 220.0))
            trades_30d = 0
            tier = LiquidityTier.ILLIQUID
            shock_bps = float(rng.standard_t(df=4) * 35.0)
        else:
            raise ValueError(f"Unknown stress scenario: {scenario}")

        new_true_y = max((obs.true_fair_yield or obs.market_yield or 0.08) + shock_bps / 10000.0, 0.01)
        new_true_clean, _, _ = price_from_yield(obs.bond, obs.valuation_date, new_true_y)
        new_mkt_y = max((obs.market_yield or new_true_y) + shock_bps / 10000.0, 0.01)
        new_mkt_clean, new_mkt_dirty, _ = price_from_yield(obs.bond, obs.valuation_date, new_mkt_y)

        stressed.append(
            MarketObservation(
                bond=obs.bond,
                valuation_date=obs.valuation_date,
                days_since_last_trade=days_stale,
                trades_last_30d=trades_30d,
                trade_size_cr=obs.trade_size_cr,
                bid_ask_bps=bid_ask,
                liquidity_tier=tier,
                market_yield=new_mkt_y,
                market_dirty_price=new_mkt_dirty,
                market_clean_price=new_mkt_clean,
                true_fair_yield=new_true_y,
                true_fair_clean_price=new_true_clean,
            )
        )
    return stressed
