"""Standalone HTML dashboard generator for valuation & uncertainty calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from yubi_valuation.domain import BondValuationResult, CalibrationMetrics
from yubi_valuation.yield_curve import MonotonicCreditSpreadModel, NSSParameters


def _build_calibration_svg(reliability: List[CalibrationMetrics]) -> str:
    w, h, pad = 420, 260, 42
    plot_w, plot_h = w - 2 * pad, h - 2 * pad

    def sx(v: float) -> float:
        return pad + ((v - 0.45) / 0.55) * plot_w

    def sy(v: float) -> float:
        return h - pad - ((v - 0.45) / 0.55) * plot_h

    diag = f'<line x1="{sx(0.45):.1f}" y1="{sy(0.45):.1f}" x2="{sx(1.0):.1f}" y2="{sy(1.0):.1f}" stroke="#94a3b8" stroke-dasharray="4 4" stroke-width="1.5"/>'
    pts = " ".join(f"{sx(m.nominal_coverage):.1f},{sy(m.empirical_coverage):.1f}" for m in reliability)
    poly = f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{pts}"/>'
    dots = "".join(
        f'<circle cx="{sx(m.nominal_coverage):.1f}" cy="{sy(m.empirical_coverage):.1f}" r="4.5" fill="#1d4ed8">'
        f'<title>Nominal {m.nominal_coverage:.0%}: Empirical {m.empirical_coverage:.1%}</title></circle>'
        for m in reliability
    )

    ticks = ""
    for val in (0.5, 0.7, 0.8, 0.9, 0.95):
        x, y = sx(val), sy(val)
        ticks += f'<text x="{x:.1f}" y="{h - 14}" font-size="10" text-anchor="middle" fill="#475569">{int(val*100)}%</text>'
        ticks += f'<text x="{pad - 8}" y="{y + 3:.1f}" font-size="10" text-anchor="end" fill="#475569">{int(val*100)}%</text>'

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="260">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>'
        f"{diag}{poly}{dots}{ticks}"
        f'<text x="{w/2}" y="{h - 2}" font-size="11" text-anchor="middle" fill="#334155">Nominal Coverage</text>'
        f'<text x="12" y="{h/2}" font-size="11" text-anchor="middle" fill="#334155" transform="rotate(-90 12 {h/2})">Empirical Coverage</text>'
        "</svg>"
    )


def _build_nss_svg(nss: NSSParameters) -> str:
    import numpy as np

    w, h, pad = 420, 260, 42
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    tenors = np.linspace(0.25, 20.0, 60)
    yields_pct = nss.evaluate(tenors) * 100.0
    ymin, ymax = float(np.min(yields_pct)) - 0.3, float(np.max(yields_pct)) + 0.3

    def sx(t: float) -> float:
        return pad + (t / 20.0) * plot_w

    def sy(y: float) -> float:
        return h - pad - ((y - ymin) / max(ymax - ymin, 0.1)) * plot_h

    pts = " ".join(f"{sx(float(t)):.1f},{sy(float(y)):.1f}" for t, y in zip(tenors, yields_pct))
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="260">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>'
        f'<polyline fill="none" stroke="#059669" stroke-width="2.5" points="{pts}"/>'
        f'<text x="{w/2}" y="{h - 6}" font-size="11" text-anchor="middle" fill="#334155">Maturity (Years 0.25 - 20)</text>'
        f'<text x="{pad - 6}" y="{sy(float(yields_pct[0])):.1f}" font-size="10" text-anchor="end" fill="#059669">{yields_pct[0]:.2f}%</text>'
        f'<text x="{w - pad + 4}" y="{sy(float(yields_pct[-1])):.1f}" font-size="10" text-anchor="start" fill="#059669">{yields_pct[-1]:.2f}%</text>'
        "</svg>"
    )


def generate_html_report(
    output_path: Path,
    reliability: List[CalibrationMetrics],
    stress_metrics: Dict[str, CalibrationMetrics],
    bench_metrics: Dict[str, float],
    sample_results: List[BondValuationResult],
    nss: NSSParameters,
    spread_model: MonotonicCreditSpreadModel,
) -> Path:
    """Write a self-contained HTML valuation & calibration report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m90 = next((m for m in reliability if abs(m.nominal_coverage - 0.90) < 1e-6), reliability[-1])

    cal_svg = _build_calibration_svg(reliability)
    nss_svg = _build_nss_svg(nss)

    tier_rows = "".join(
        f"<tr><td>{tier}</td><td>{m90.group_coverage.get(tier, 0.0):.2%}</td>"
        f"<td>{m90.group_width_bps.get(tier, 0.0):.1f} bps</td></tr>"
        for tier in ("LIQUID", "SEMI_LIQUID", "ILLIQUID")
    )

    stress_rows = "".join(
        f"<tr><td>{name}</td><td>{m.empirical_coverage:.2%}</td>"
        f"<td>{m.mean_interval_width_bps:.1f} bps</td>"
        f"<td>{m.point_mae_bps:.1f} bps</td><td>{m.winkler_score_bps:.1f}</td></tr>"
        for name, m in stress_metrics.items()
    )

    sample_rows = "".join(
        f"<tr><td><code>{r.isin}</code></td><td>{r.liquidity_tier.value}</td>"
        f"<td>{r.interval.yield_point:.3%}</td>"
        f"<td>[{r.interval.clean_price_lower:.2f}, <b>{r.interval.clean_price_point:.2f}</b>, {r.interval.clean_price_upper:.2f}]</td>"
        f"<td>{r.interval.uncertainty_width_bps:.1f} bps</td>"
        f"<td>{r.modified_duration:.2f}</td><td>{r.dv01:.4f}</td></tr>"
        for r in sample_results[:12]
    )

    rating_curve = spread_model.rating_curve_bps()
    rating_rows = "".join(
        f"<tr><td><b>{r}</b></td><td>{val:.1f} bps</td></tr>" for r, val in rating_curve.items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Yubi Illiquid Asset Valuation & Conformal Calibration Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f1f5f9; color: #0f172a; }}
  .container {{ max-width: 1180px; margin: auto; }}
  h1 {{ font-size: 24px; margin-bottom: 4px; }}
  .sub {{ color: #475569; margin-bottom: 20px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }}
  .card {{ background: #fff; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .kpi-val {{ font-size: 24px; font-weight: 700; color: #1d4ed8; }}
  .kpi-lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
</style>
</head>
<body>
<div class="container">
  <h1>Yubi Illiquid Fixed-Income Valuation &amp; Uncertainty Calibration</h1>
  <div class="sub">Mondrian Conformalized Quantile Regression (CQR) + Nelson-Siegel-Svensson + Monotonic Credit Spread Surface</div>

  <div class="kpis">
    <div class="card"><div class="kpi-lbl">90% Empirical Coverage</div><div class="kpi-val">{m90.empirical_coverage:.2%}</div></div>
    <div class="card"><div class="kpi-lbl">Point MAE (Spread / Price)</div><div class="kpi-val">{m90.point_mae_bps:.1f} bps / ₹{m90.point_mae_price:.2f}</div></div>
    <div class="card"><div class="kpi-lbl">Batch Throughput</div><div class="kpi-val">{bench_metrics['batch_throughput_bonds_per_sec']:.0f} bonds/s</div></div>
    <div class="card"><div class="kpi-lbl">Single-Bond p99 Latency</div><div class="kpi-val">{bench_metrics['single_p99_ms']:.2f} ms</div></div>
  </div>

  <div class="grid2">
    <div class="card"><h3>Reliability Curve (Nominal vs. Empirical Coverage)</h3>{cal_svg}</div>
    <div class="card"><h3>Nelson-Siegel-Svensson Sovereign Benchmark Curve</h3>{nss_svg}</div>
  </div>

  <div class="grid2">
    <div class="card">
      <h3>Mondrian Stratified Coverage (90% Target)</h3>
      <table><thead><tr><th>Liquidity Tier</th><th>Empirical Coverage</th><th>Mean Width</th></tr></thead><tbody>{tier_rows}</tbody></table>
    </div>
    <div class="card">
      <h3>Adversarial Stress Test Matrix (90% Target)</h3>
      <table><thead><tr><th>Scenario</th><th>Coverage</th><th>Width</th><th>Point MAE</th><th>Winkler</th></tr></thead><tbody>{stress_rows}</tbody></table>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h3>Sample Out-of-Sample Illiquid Valuations (90% CI)</h3>
      <table><thead><tr><th>ISIN</th><th>Tier</th><th>Yield</th><th>Clean Price [L, Pt, U]</th><th>Width</th><th>ModDur</th><th>DV01</th></tr></thead><tbody>{sample_rows}</tbody></table>
    </div>
    <div class="card">
      <h3>Monotonic 5Y Manufacturing Spread Ladder</h3>
      <table><thead><tr><th>Rating</th><th>Spread</th></tr></thead><tbody>{rating_rows}</tbody></table>
    </div>
  </div>
</div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
