"""Invariant tests for deterministic fixed-income mathematics."""

from datetime import date

import pytest

from yubi_valuation.domain import BondSpec, CreditRating, DayCountConvention, Sector
from yubi_valuation.math_core import (
    bond_risk_metrics,
    price_from_yield,
    year_fraction,
    yield_from_dirty_price,
)


def _sample_bond(
    dc: DayCountConvention = DayCountConvention.ACT_365F,
    freq: int = 2,
    coupon: float = 0.085,
) -> BondSpec:
    return BondSpec(
        isin="INE001A01001",
        issuer="TEST_ISSUER",
        sector=Sector.MANUFACTURING,
        rating=CreditRating.AA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=coupon,
        frequency=freq,
        face_value=100.0,
        day_count=dc,
    )


@pytest.mark.parametrize("dc", list(DayCountConvention))
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_clean_plus_accrued_equals_dirty_invariant(dc: DayCountConvention, freq: int) -> None:
    bond = _sample_bond(dc=dc, freq=freq)
    settle = date(2026, 6, 18)
    clean, dirty, accrued = price_from_yield(bond, settle, 0.0815)
    assert abs((clean + accrued) - dirty) < 1e-12
    assert accrued >= 0.0


def test_par_bond_on_coupon_date_prices_at_face_value() -> None:
    bond = _sample_bond(dc=DayCountConvention.THIRTY_360, freq=2, coupon=0.08)
    settle = date(2026, 1, 15)  # Exact coupon anniversary
    clean, dirty, accrued = price_from_yield(bond, settle, 0.08)
    assert abs(accrued) < 1e-10
    assert abs(clean - 100.0) < 1e-6
    assert abs(dirty - 100.0) < 1e-6


def test_price_yield_strict_inverse_monotonicity() -> None:
    bond = _sample_bond()
    settle = date(2026, 7, 1)
    yields = [0.03, 0.06, 0.085, 0.12, 0.18]
    prices = [price_from_yield(bond, settle, y)[1] for y in yields]
    for i in range(len(prices) - 1):
        assert prices[i] > prices[i + 1]


@pytest.mark.parametrize("ytm", [0.025, 0.075, 0.085, 0.145, 0.24])
@pytest.mark.parametrize("freq", [0, 1, 2, 4])
def test_ytm_solver_round_trip_parity(ytm: float, freq: int) -> None:
    coupon = 0.0 if freq == 0 else 0.0825
    bond = _sample_bond(freq=freq, coupon=coupon)
    settle = date(2026, 8, 10)
    _, dirty, _ = price_from_yield(bond, settle, ytm)
    solved_y = yield_from_dirty_price(bond, settle, dirty)
    assert abs(solved_y - ytm) < 1e-8


def test_dv01_analytical_matches_finite_difference() -> None:
    bond = _sample_bond(freq=2, coupon=0.09)
    settle = date(2026, 6, 15)
    y = 0.085
    _, _, _, dv01_analytic = bond_risk_metrics(bond, settle, y)
    _, d_down, _ = price_from_yield(bond, settle, y - 1e-4)
    _, d_up, _ = price_from_yield(bond, settle, y + 1e-4)
    dv01_fd = (d_down - d_up) / 2.0
    assert abs(dv01_analytic - dv01_fd) < 1e-4


def test_duration_and_convexity_invariants() -> None:
    bond = _sample_bond(freq=2, coupon=0.08)
    settle = date(2026, 6, 15)
    mac_dur, mod_dur, conv, dv01 = bond_risk_metrics(bond, settle, 0.08)
    assert 0.0 < mod_dur < mac_dur
    assert conv > 0.0
    assert dv01 > 0.0


def test_day_count_leap_year_and_30_360_boundaries() -> None:
    # 2024 is a leap year (366 days)
    yf_act_act = year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT)
    assert abs(yf_act_act - 1.0) < 1e-12

    yf_30_360 = year_fraction(date(2026, 1, 31), date(2026, 2, 28), DayCountConvention.THIRTY_360)
    assert abs(yf_30_360 - (28.0 / 360.0)) < 1e-12

    yf_30e_360 = year_fraction(date(2026, 1, 31), date(2026, 3, 31), DayCountConvention.THIRTY_E_360)
    assert abs(yf_30e_360 - (60.0 / 360.0)) < 1e-12
