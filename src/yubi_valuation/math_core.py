"""Deterministic, high-precision fixed-income financial mathematics core.

Implements exact day-count conventions, cash-flow schedule generation,
clean/dirty bond pricing, analytical duration/convexity/DV01, and
hybrid Newton-Raphson + Brent YTM solving.
"""

from __future__ import annotations

import calendar
from datetime import date
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq

from yubi_valuation.domain import BondSpec, DayCountConvention


def _is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def _days_in_year(year: int) -> int:
    return 366 if _is_leap_year(year) else 365


def _add_months(dt: date, months: int) -> date:
    """Add `months` calendar months to `dt`, clamping day to month end."""
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(dt.day, last_day))


def year_fraction(start: date, end: date, convention: DayCountConvention) -> float:
    """Compute exact day-count year fraction between `start` and `end`."""
    if end == start:
        return 0.0
    if end < start:
        return -year_fraction(end, start, convention)

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.ACT_ACT:
        # ISDA Actual/Actual: split across calendar years
        if start.year == end.year:
            return (end - start).days / _days_in_year(start.year)
        total = 0.0
        first_year_end = date(start.year + 1, 1, 1)
        total += (first_year_end - start).days / _days_in_year(start.year)
        for yr in range(start.year + 1, end.year):
            total += 1.0
        last_year_start = date(end.year, 1, 1)
        total += (end - last_year_start).days / _days_in_year(end.year)
        return total

    if convention == DayCountConvention.THIRTY_360:
        # US 30/360 (Bond Basis)
        d1 = min(start.day, 30)
        d2 = end.day
        if d2 == 31 and d1 == 30:
            d2 = 30
        return (360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)) / 360.0

    if convention == DayCountConvention.THIRTY_E_360:
        # Eurobond 30E/360
        d1 = min(start.day, 30)
        d2 = min(end.day, 30)
        return (360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)) / 360.0

    raise ValueError(f"Unsupported day-count convention: {convention}")


def generate_cash_flow_schedule(
    bond: BondSpec,
    settlement_date: date,
) -> Tuple[List[date], np.ndarray, float]:
    """Generate future cash-flow dates, cash-flow amounts, and accrued interest.

    Returns:
        cf_dates: List of future payment dates strictly after `settlement_date`.
        cf_amounts: 1D float64 array of corresponding cash flows.
        accrued_interest: Accrued interest on `settlement_date` per `bond.face_value`.
    """
    if settlement_date >= bond.maturity_date:
        return [], np.array([], dtype=np.float64), 0.0

    if bond.frequency == 0:
        return [bond.maturity_date], np.array([bond.face_value], dtype=np.float64), 0.0

    step_months = 12 // bond.frequency
    coupon_amount = bond.face_value * bond.coupon_rate / bond.frequency

    # Build coupon dates backward from maturity to guarantee exact maturity alignment
    schedule_rev: List[date] = [bond.maturity_date]
    k = 1
    while True:
        prev_dt = _add_months(bond.maturity_date, -k * step_months)
        schedule_rev.append(prev_dt)
        if prev_dt <= bond.issue_date:
            break
        k += 1

    full_schedule = list(reversed(schedule_rev))

    # Find previous coupon date <= settlement_date and future dates > settlement_date
    future_dates = [d for d in full_schedule if d > settlement_date]
    past_or_current = [d for d in full_schedule if d <= settlement_date]
    prev_coupon_dt = past_or_current[-1] if past_or_current else bond.issue_date
    next_coupon_dt = future_dates[0]

    # Accrued interest using exact day-count ratio within the current coupon period
    accrual_start = max(prev_coupon_dt, bond.issue_date)
    if settlement_date <= accrual_start:
        accrued = 0.0
    else:
        period_frac = year_fraction(prev_coupon_dt, next_coupon_dt, bond.day_count)
        elapsed_frac = year_fraction(accrual_start, settlement_date, bond.day_count)
        if period_frac <= 0.0:
            accrued = 0.0
        else:
            accrued = coupon_amount * min(max(elapsed_frac / period_frac, 0.0), 1.0)

    amounts = np.full(len(future_dates), coupon_amount, dtype=np.float64)
    amounts[-1] += bond.face_value
    return future_dates, amounts, float(accrued)


def _cash_flow_times(
    cf_dates: List[date],
    settlement_date: date,
    day_count: DayCountConvention,
) -> np.ndarray:
    """Compute time in years from `settlement_date` to each cash-flow date."""
    return np.array([year_fraction(settlement_date, d, day_count) for d in cf_dates], dtype=np.float64)


def price_from_yield(
    bond: BondSpec,
    settlement_date: date,
    ytm: float,
) -> Tuple[float, float, float]:
    """Compute (clean_price, dirty_price, accrued_interest) from annual compounded yield.

    Uses periodic compounding matching `bond.frequency` (semi-annual/annual/etc.,
    or semi-annual convention for zero-coupon bonds).
    """
    cf_dates, cf_amounts, accrued = generate_cash_flow_schedule(bond, settlement_date)
    if len(cf_dates) == 0:
        return bond.face_value, bond.face_value, 0.0

    times = _cash_flow_times(cf_dates, settlement_date, bond.day_count)
    freq = bond.frequency if bond.frequency > 0 else 2
    base = 1.0 + ytm / freq
    if base <= 1e-9:
        raise ValueError(f"Invalid yield {ytm} causing non-positive compounding base {base}")

    discount_factors = np.power(base, -freq * times)
    dirty_price = float(np.dot(cf_amounts, discount_factors))
    clean_price = dirty_price - accrued
    return clean_price, dirty_price, accrued


def bond_risk_metrics(
    bond: BondSpec,
    settlement_date: date,
    ytm: float,
) -> Tuple[float, float, float, float]:
    """Compute (macaulay_duration, modified_duration, convexity, dv01) analytically."""
    cf_dates, cf_amounts, _ = generate_cash_flow_schedule(bond, settlement_date)
    if len(cf_dates) == 0:
        return 0.0, 0.0, 0.0, 0.0

    times = _cash_flow_times(cf_dates, settlement_date, bond.day_count)
    freq = bond.frequency if bond.frequency > 0 else 2
    base = 1.0 + ytm / freq
    discount_factors = np.power(base, -freq * times)
    pv = cf_amounts * discount_factors
    dirty = float(np.sum(pv))
    if dirty <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    macaulay_dur = float(np.dot(times, pv) / dirty)
    modified_dur = macaulay_dur / base
    convexity = float(np.dot(pv, times * (times + 1.0 / freq)) / (dirty * (base ** 2)))
    dv01 = modified_dur * dirty * 1e-4  # Price change per 1 bp (0.0001)
    return macaulay_dur, modified_dur, convexity, dv01


def yield_from_dirty_price(
    bond: BondSpec,
    settlement_date: date,
    target_dirty_price: float,
    initial_guess: float = 0.075,
) -> float:
    """Solve for YTM given a target dirty price via Newton-Raphson with Brent fallback."""
    cf_dates, cf_amounts, _ = generate_cash_flow_schedule(bond, settlement_date)
    if len(cf_dates) == 0:
        return 0.0

    times = _cash_flow_times(cf_dates, settlement_date, bond.day_count)
    freq = bond.frequency if bond.frequency > 0 else 2

    def f_and_df(y: float) -> Tuple[float, float]:
        base = 1.0 + y / freq
        if base <= 1e-9:
            return float("inf"), 0.0
        df = np.power(base, -freq * times)
        pv = cf_amounts * df
        price = float(np.sum(pv))
        dprice_dy = float(-np.dot(times, pv) / base)
        return price - target_dirty_price, dprice_dy

    y = initial_guess
    for _ in range(30):
        err, deriv = f_and_df(y)
        if abs(err) < 1e-10:
            return float(y)
        if abs(deriv) < 1e-12:
            break
        y_next = y - err / deriv
        if y_next <= -freq + 1e-4 or y_next > 1.5:
            break
        y = y_next

    # Guaranteed fallback via Brent root-finding
    low = -freq * 0.9 + 1e-4
    high = 1.5
    return float(brentq(lambda r: f_and_df(r)[0], low, high, xtol=1e-11, maxiter=200))


def price_yield_array_for_bond(
    bond: BondSpec,
    settlement_date: date,
    yields: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Vectorized clean/dirty pricing for a single bond across an array of yields."""
    cf_dates, cf_amounts, accrued = generate_cash_flow_schedule(bond, settlement_date)
    if len(cf_dates) == 0:
        n = len(yields)
        fv = np.full(n, bond.face_value, dtype=np.float64)
        return fv, fv, 0.0

    times = _cash_flow_times(cf_dates, settlement_date, bond.day_count)
    freq = bond.frequency if bond.frequency > 0 else 2
    bases = np.maximum(1.0 + yields[:, None] / freq, 1e-9)
    dfs = np.power(bases, -freq * times[None, :])
    dirty = dfs @ cf_amounts
    clean = dirty - accrued
    return clean, dirty, accrued
