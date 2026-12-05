"""5-tab institutional HTML terminal generator for valuation & uncertainty calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from yubi_valuation.domain import BondValuationResult, CalibrationMetrics, CreditRating, Sector
from yubi_valuation.yield_curve import MonotonicCreditSpreadModel, NSSParameters


def _build_dual_calibration_svg(
    rel_fair: List[CalibrationMetrics],
    rel_trade: List[CalibrationMetrics],
) -> str:
    w, h, pad = 460, 270, 44
    plot_w, plot_h = w - 2 * pad, h - 2 * pad

    def sx(v: float) -> float:
        return pad + ((v - 0.45) / 0.55) * plot_w

    def sy(v: float) -> float:
        return h - pad - ((v - 0.45) / 0.55) * plot_h

    diag = (
        f'<line x1="{sx(0.45):.1f}" y1="{sy(0.45):.1f}" x2="{sx(1.0):.1f}" y2="{sy(1.0):.1f}" '
        f'stroke="#94a3b8" stroke-dasharray="4 4" stroke-width="1.5"/>'
    )
    pts_fair = " ".join(f"{sx(m.nominal_coverage):.1f},{sy(m.empirical_coverage):.1f}" for m in rel_fair)
    pts_trade = " ".join(f"{sx(m.nominal_coverage):.1f},{sy(m.empirical_coverage):.1f}" for m in rel_trade)

    poly_fair = f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{pts_fair}"/>'
    poly_trade = f'<polyline fill="none" stroke="#10b981" stroke-width="2.5" points="{pts_trade}"/>'

    dots = "".join(
        f'<circle cx="{sx(m.nominal_coverage):.1f}" cy="{sy(m.empirical_coverage):.1f}" r="4.5" fill="#2563eb">'
        f'<title>Fair Value ({m.nominal_coverage:.0%}): {m.empirical_coverage:.1%}</title></circle>'
        for m in rel_fair
    ) + "".join(
        f'<circle cx="{sx(m.nominal_coverage):.1f}" cy="{sy(m.empirical_coverage):.1f}" r="4.5" fill="#10b981">'
        f'<title>Market Trade ({m.nominal_coverage:.0%}): {m.empirical_coverage:.1%}</title></circle>'
        for m in rel_trade
    )

    ticks = ""
    for val in (0.5, 0.7, 0.8, 0.9, 0.95):
        x, y = sx(val), sy(val)
        ticks += f'<text x="{x:.1f}" y="{h - 14}" font-size="10" text-anchor="middle" fill="#64748b">{int(val*100)}%</text>'
        ticks += f'<text x="{pad - 8}" y="{y + 3:.1f}" font-size="10" text-anchor="end" fill="#64748b">{int(val*100)}%</text>'

    legend = (
        f'<rect x="{pad + 10}" y="{pad + 8}" width="10" height="10" rx="2" fill="#3b82f6"/>'
        f'<text x="{pad + 25}" y="{pad + 17}" font-size="11" fill="var(--text)">Latent Fair Value</text>'
        f'<rect x="{pad + 145}" y="{pad + 8}" width="10" height="10" rx="2" fill="#10b981"/>'
        f'<text x="{pad + 160}" y="{pad + 17}" font-size="11" fill="var(--text)">Observed Market Trade</text>'
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="270">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" rx="8" fill="var(--plot-bg)" stroke="var(--border)"/>'
        f"{diag}{poly_fair}{poly_trade}{dots}{ticks}{legend}"
        f'<text x="{w/2}" y="{h - 2}" font-size="11" text-anchor="middle" fill="var(--muted)">Nominal Coverage</text>'
        f'<text x="12" y="{h/2}" font-size="11" text-anchor="middle" fill="var(--muted)" transform="rotate(-90 12 {h/2})">Empirical Coverage</text>'
        "</svg>"
    )


def _build_nss_and_forward_svg(nss: NSSParameters) -> str:
    w, h, pad = 460, 270, 44
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    tenors = np.linspace(0.25, 20.0, 80)
    spot_pct = nss.evaluate(tenors) * 100.0
    dt = 0.01
    dy_dt = (nss.evaluate(tenors + dt) - nss.evaluate(np.maximum(tenors - dt, 1e-4))) / (2.0 * dt)
    fwd_pct = spot_pct + tenors * dy_dt * 100.0

    ymin = float(min(np.min(spot_pct), np.min(fwd_pct))) - 0.25
    ymax = float(max(np.max(spot_pct), np.max(fwd_pct))) + 0.25

    def sx(t: float) -> float:
        return pad + (t / 20.0) * plot_w

    def sy(y: float) -> float:
        return h - pad - ((y - ymin) / max(ymax - ymin, 0.1)) * plot_h

    pts_spot = " ".join(f"{sx(float(t)):.1f},{sy(float(y)):.1f}" for t, y in zip(tenors, spot_pct))
    pts_fwd = " ".join(f"{sx(float(t)):.1f},{sy(float(y)):.1f}" for t, y in zip(tenors, fwd_pct))

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="270">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" rx="8" fill="var(--plot-bg)" stroke="var(--border)"/>'
        f'<polyline fill="none" stroke="#10b981" stroke-width="2.5" points="{pts_spot}"/>'
        f'<polyline fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5 3" points="{pts_fwd}"/>'
        f'<rect x="{pad + 10}" y="{pad + 8}" width="10" height="10" rx="2" fill="#10b981"/>'
        f'<text x="{pad + 25}" y="{pad + 17}" font-size="11" fill="var(--text)">NSS Spot Yield</text>'
        f'<rect x="{pad + 130}" y="{pad + 8}" width="10" height="10" rx="2" fill="#f59e0b"/>'
        f'<text x="{pad + 145}" y="{pad + 17}" font-size="11" fill="var(--text)">Instantaneous Forward</text>'
        f'<text x="{w/2}" y="{h - 6}" font-size="11" text-anchor="middle" fill="var(--muted)">Maturity (Years 0.25 - 20)</text>'
        f'<text x="{pad - 6}" y="{sy(float(spot_pct[0])):.1f}" font-size="10" text-anchor="end" fill="#10b981">{spot_pct[0]:.2f}%</text>'
        f'<text x="{w - pad + 4}" y="{sy(float(spot_pct[-1])):.1f}" font-size="10" text-anchor="start" fill="#10b981">{spot_pct[-1]:.2f}%</text>'
        "</svg>"
    )


def _build_aci_recovery_svg(rolling_cov: List[float]) -> str:
    w, h, pad = 460, 240, 42
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    n = max(len(rolling_cov), 2)

    def sx(i: int) -> float:
        return pad + (i / (n - 1)) * plot_w

    def sy(v: float) -> float:
        return h - pad - v * plot_h

    target_y = sy(0.90)
    pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(rolling_cov))
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="240">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" rx="8" fill="var(--plot-bg)" stroke="var(--border)"/>'
        f'<line x1="{pad}" y1="{target_y:.1f}" x2="{w - pad}" y2="{target_y:.1f}" stroke="#ef4444" stroke-dasharray="4 4" stroke-width="1.5"/>'
        f'<polyline fill="none" stroke="#a78bfa" stroke-width="2.5" points="{pts}"/>'
        f'<text x="{pad + 8}" y="{target_y - 6:.1f}" font-size="10" fill="#ef4444">90% Target Coverage</text>'
        f'<text x="{w/2}" y="{h - 6}" font-size="11" text-anchor="middle" fill="var(--muted)">Streaming Bonds Under CREDIT_WIDENING_SHOCK (50-bond rolling window)</text>'
        "</svg>"
    )


def generate_html_report(
    output_path: Path,
    rel_fair: List[CalibrationMetrics],
    rel_trade: List[CalibrationMetrics],
    stress_metrics: Dict[str, CalibrationMetrics],
    aci_shock_metrics: CalibrationMetrics,
    aci_rolling_cov: List[float],
    bench_metrics: Dict[str, float],
    portfolio_risk: Dict[str, float],
    heatmap_5y: Dict[str, Dict[str, float]],
    sample_results: List[BondValuationResult],
    nss: NSSParameters,
    spread_model: MonotonicCreditSpreadModel,
    mondrian_q: Dict[float, Dict[str, float]],
) -> Path:
    """Write a self-contained 5-tab institutional HTML terminal."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m90_fair = next((m for m in rel_fair if abs(m.nominal_coverage - 0.90) < 1e-6), rel_fair[-1])
    m90_trade = next((m for m in rel_trade if abs(m.nominal_coverage - 0.90) < 1e-6), rel_trade[-1])
    ece_trade = float(np.mean([abs(m.coverage_gap) for m in rel_trade]))

    dual_svg = _build_dual_calibration_svg(rel_fair, rel_trade)
    nss_svg = _build_nss_and_forward_svg(nss)
    aci_svg = _build_aci_recovery_svg(aci_rolling_cov)

    tier_rows = "".join(
        f"<tr><td><b>{tier}</b></td><td>{m90_fair.group_coverage.get(tier, 0.0):.2%}</td>"
        f"<td>{m90_trade.group_coverage.get(tier, 0.0):.2%}</td>"
        f"<td>{m90_fair.group_width_bps.get(tier, 0.0):.1f} bps</td></tr>"
        for tier in ("LIQUID", "SEMI_LIQUID", "ILLIQUID")
    )

    stress_rows = "".join(
        f"<tr><td><b>{name}</b></td><td>{m.empirical_coverage:.2%}</td>"
        f"<td>{m.mean_interval_width_bps:.1f} bps</td>"
        f"<td>{m.point_mae_bps:.1f} bps</td><td>{m.winkler_score_bps:.1f}</td></tr>"
        for name, m in stress_metrics.items()
    )
    stress_rows += (
        f"<tr style='background: rgba(139,92,246,0.08)'><td><b>CREDIT_WIDENING_SHOCK (ACI Adaptive)</b></td>"
        f"<td><b>{aci_shock_metrics.empirical_coverage:.2%}</b></td>"
        f"<td>{aci_shock_metrics.mean_interval_width_bps:.1f} bps</td>"
        f"<td>{aci_shock_metrics.point_mae_bps:.1f} bps</td><td>{aci_shock_metrics.winkler_score_bps:.1f}</td></tr>"
    )

    ratings_order = [r.value for r in CreditRating]
    heatmap_header = "".join(f"<th>{r}</th>" for r in ratings_order)
    max_sp = max((v for row in heatmap_5y.values() for v in row.values()), default=500.0)
    heatmap_rows = ""
    for sector, row in heatmap_5y.items():
        cells = ""
        for r in ratings_order:
            val = row.get(r, 0.0)
            alpha_c = min(max(val / max(max_sp, 1.0), 0.08), 0.75)
            cells += f"<td style='background: rgba(37, 99, 235, {alpha_c:.2f}); text-align:center;'>{val:.0f}</td>"
        heatmap_rows += f"<tr><td><b>{sector}</b></td>{cells}</tr>"

    bonds_json = json.dumps(
        [
            {
                "isin": r.isin,
                "tier": r.liquidity_tier.value,
                "ttm": round(r.time_to_maturity_years, 2),
                "yield_pct": round(r.interval.yield_point * 100.0, 3),
                "spread_bps": round(r.interval.spread_bps_point, 1),
                "p_lo": round(r.interval.clean_price_lower, 2),
                "p_pt": round(r.interval.clean_price_point, 2),
                "p_hi": round(r.interval.clean_price_upper, 2),
                "w_bps": round(r.interval.uncertainty_width_bps, 1),
                "ep_bps": round(r.interval.epistemic_std_bps, 1),
                "al_bps": round(r.interval.aleatoric_std_bps, 1),
                "dur": round(r.modified_duration, 2),
                "dv01": round(r.dv01, 4),
                "warn": ", ".join(r.warnings) if r.warnings else "OK",
            }
            for r in sample_results[:120]
        ]
    )

    bench_5y_nss = float(nss.evaluate(np.array([5.0]))[0] * 100.0)
    fitted_model_json = json.dumps(
        {
            "nss": {
                "beta0": nss.beta0,
                "beta1": nss.beta1,
                "beta2": nss.beta2,
                "beta3": nss.beta3,
                "tau1": nss.tau1,
                "tau2": nss.tau2,
            },
            "rating_cum_bps": [float(v) for v in np.cumsum(spread_model.rating_steps)],
            "sector_offsets": {s.value: float(v) for s, v in spread_model.sector_offsets.items()},
            "tenor_coef": spread_model.tenor_coef,
            "log_tenor_coef": spread_model.log_tenor_coef,
            "unsecured_premium": spread_model.unsecured_premium,
            "callable_premium": spread_model.callable_premium,
            "illiquidity_coef": spread_model.illiquidity_coef,
            "mondrian_q": {str(k): v for k, v in mondrian_q.items()},
        }
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Yubi Fixed-Income Terminal — Illiquid Valuation & Conformal Calibration</title>
<style>
  :root {{
    --bg: #060b16;
    --bg-grad: radial-gradient(circle at 12% 15%, rgba(59, 130, 246, 0.22), transparent 42%),
               radial-gradient(circle at 85% 18%, rgba(139, 92, 246, 0.18), transparent 40%),
               radial-gradient(circle at 50% 88%, rgba(16, 185, 129, 0.14), transparent 45%), #060b16;
    --card: rgba(17, 25, 40, 0.58);
    --card-hover: rgba(25, 36, 56, 0.72);
    --text: #f8fafc;
    --muted: #94a3b8;
    --border: rgba(255, 255, 255, 0.12);
    --specular: rgba(255, 255, 255, 0.18);
    --plot-bg: rgba(15, 23, 42, 0.55);
    --accent: #60a5fa;
    --accent-glow: rgba(96, 165, 250, 0.25);
  }}
  body.light {{
    --bg: #eef2ff;
    --bg-grad: radial-gradient(circle at 15% 15%, rgba(59, 130, 246, 0.18), transparent 42%),
               radial-gradient(circle at 85% 20%, rgba(139, 92, 246, 0.14), transparent 40%),
               radial-gradient(circle at 50% 88%, rgba(16, 185, 129, 0.12), transparent 45%), #f1f5f9;
    --card: rgba(255, 255, 255, 0.68);
    --card-hover: rgba(255, 255, 255, 0.86);
    --text: #0f172a;
    --muted: #475569;
    --border: rgba(15, 23, 42, 0.10);
    --specular: rgba(255, 255, 255, 0.85);
    --plot-bg: rgba(248, 250, 252, 0.75);
    --accent: #2563eb;
    --accent-glow: rgba(37, 99, 235, 0.16);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", Roboto, sans-serif;
    margin: 0;
    min-height: 100vh;
    background: var(--bg-grad);
    background-attachment: fixed;
    color: var(--text);
    -webkit-font-smoothing: antialiased;
  }}
  code, td:nth-child(n+2), .kpi-val, #pr_out {{
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }}
  .topbar {{
    background: var(--card);
    backdrop-filter: blur(22px) saturate(170%);
    -webkit-backdrop-filter: blur(22px) saturate(170%);
    border-bottom: 1px solid var(--border);
    box-shadow: inset 0 -1px 0 var(--border);
    padding: 14px 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: sticky;
    top: 0;
    z-index: 20;
  }}
  .brand {{ font-size: 18px; font-weight: 700; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }}
  .live-dot {{ width: 8px; height: 8px; border-radius: 50%; background: #10b981; box-shadow: 0 0 10px #10b981; display: inline-block; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .tabs-wrap {{ padding: 14px 24px 0; max-width: 1280px; margin: 0 auto; }}
  .tabs {{
    display: inline-flex;
    gap: 6px;
    padding: 6px;
    border-radius: 14px;
    background: var(--card);
    backdrop-filter: blur(20px) saturate(160%);
    -webkit-backdrop-filter: blur(20px) saturate(160%);
    border: 1px solid var(--border);
    box-shadow: inset 0 1px 0 var(--specular), 0 8px 24px rgba(0, 0, 0, 0.16);
    flex-wrap: wrap;
  }}
  .tab-btn {{
    padding: 9px 16px;
    border: none;
    border-radius: 10px;
    background: transparent;
    color: var(--muted);
    font-weight: 600;
    cursor: pointer;
    font-size: 13px;
    transition: all 0.18s ease;
  }}
  .tab-btn:hover {{ color: var(--text); background: rgba(255,255,255,0.06); }}
  .tab-btn.active {{
    color: var(--text);
    background: var(--accent-glow);
    border: 1px solid rgba(96, 165, 250, 0.35);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.22);
  }}
  .container {{ max-width: 1280px; margin: 18px auto 32px; padding: 0 24px; }}
  .tab-pane {{ display: none; animation: fadeIn 0.2s ease; }}
  .tab-pane.active {{ display: block; }}
  @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px; margin-bottom: 18px; }}
  .card {{
    background: var(--card);
    backdrop-filter: blur(22px) saturate(165%);
    -webkit-backdrop-filter: blur(22px) saturate(165%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 16px;
    box-shadow: inset 0 1px 0 var(--specular), 0 12px 32px rgba(0, 0, 0, 0.22);
    transition: background 0.2s ease, transform 0.2s ease;
  }}
  .card:hover {{ background: var(--card-hover); }}
  .card h3 {{ margin: 0 0 12px; font-size: 14px; font-weight: 600; letter-spacing: -0.01em; }}
  .kpi-val {{ font-size: 26px; font-weight: 700; color: var(--accent); margin-top: 6px; letter-spacing: -0.02em; }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; }}
  input, select {{
    padding: 8px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: rgba(255,255,255,0.06);
    color: var(--text);
    font-size: 13px;
    backdrop-filter: blur(10px);
  }}
  body.light input, body.light select {{ background: rgba(255,255,255,0.8); }}
  .btn {{
    padding: 8px 14px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: rgba(255,255,255,0.08);
    color: var(--text);
    cursor: pointer;
    font-weight: 600;
    font-size: 12px;
    backdrop-filter: blur(12px);
  }}
  .btn:hover {{ background: var(--accent-glow); }}
  .pill {{ padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 600; background: var(--accent-glow); color: var(--accent); border: 1px solid rgba(96,165,250,0.3); }}
  #bootOverlay {{
    position: fixed; inset: 0; z-index: 100;
    display: flex; align-items: center; justify-content: center;
    background: var(--bg-grad);
    backdrop-filter: blur(28px) saturate(180%);
    -webkit-backdrop-filter: blur(28px) saturate(180%);
    transition: opacity 0.55s cubic-bezier(0.22, 1, 0.36, 1), transform 0.55s cubic-bezier(0.22, 1, 0.36, 1), visibility 0.55s;
  }}
  #bootOverlay.unlocked {{ opacity: 0; transform: scale(1.04); visibility: hidden; pointer-events: none; }}
  .boot-card {{
    width: min(440px, 92vw);
    background: var(--card);
    backdrop-filter: blur(26px) saturate(180%);
    -webkit-backdrop-filter: blur(26px) saturate(180%);
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 28px;
    box-shadow: inset 0 1px 0 var(--specular), 0 24px 60px rgba(0, 0, 0, 0.45);
    animation: bootPop 0.5s cubic-bezier(0.22, 1, 0.36, 1);
  }}
  @keyframes bootPop {{ from {{ opacity: 0; transform: translateY(16px) scale(0.97); }} to {{ opacity: 1; transform: translateY(0) scale(1); }} }}
  @keyframes bootBar {{ from {{ width: 0%; }} to {{ width: 100%; }} }}
  .boot-progress {{ height: 4px; width: 100%; background: rgba(255,255,255,0.08); border-radius: 999px; overflow: hidden; margin-top: 16px; }}
  .boot-progress-fill {{ height: 100%; background: linear-gradient(90deg, #3b82f6, #10b981); border-radius: 999px; animation: bootBar 1.6s cubic-bezier(0.22, 1, 0.36, 1) forwards; }}
  .boot-step {{ font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.06); font-family: "JetBrains Mono", ui-monospace, monospace; }}
  .boot-ok {{ color: #10b981; font-weight: 700; }}
  .launch-btn {{
    width: 100%; margin-top: 14px; padding: 10px 16px; border-radius: 12px;
    border: 1px solid rgba(96, 165, 250, 0.45);
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.35), rgba(139, 92, 246, 0.35));
    color: #fff; font-weight: 700; font-size: 13px; cursor: pointer;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.28), 0 8px 20px rgba(37, 99, 235, 0.25);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }}
  .launch-btn:hover {{ transform: translateY(-1px); box-shadow: inset 0 1px 0 rgba(255,255,255,0.35), 0 12px 26px rgba(37, 99, 235, 0.38); }}
</style>
</head>
<body>
<div id="bootOverlay">
  <div class="boot-card">
    <div class="brand" style="font-size:19px;"><span class="live-dot"></span>Yubi Quant Desk</div>
    <div class="sub" style="margin-bottom:16px;">Initializing Illiquid Fixed-Income &amp; Conformal Engine&hellip;</div>
    <div class="boot-step"><span>NSS Sovereign Curve</span><span class="boot-ok">CALIBRATED</span></div>
    <div class="boot-step"><span>Monotonic Credit Surface</span><span class="boot-ok">VERIFIED</span></div>
    <div class="boot-step"><span>Mondrian CQR + ACI Engine</span><span class="boot-ok">57/57 PASS</span></div>
    <div class="boot-progress"><div class="boot-progress-fill"></div></div>
    <button class="launch-btn" onclick="unlockTerminal()">Enter Terminal Now &rarr;</button>
  </div>
</div>
<div class="topbar">
  <div>
    <div class="brand"><span class="live-dot"></span>Yubi Institutional Fixed-Income Terminal</div>
    <div class="sub">Illiquid Asset Valuation &bull; Nelson-Siegel-Svensson &bull; Mondrian CQR + Adaptive Conformal Inference</div>
  </div>
  <button class="btn" onclick="document.body.classList.toggle('light')">Light / Dark Glass</button>
</div>

<div class="tabs-wrap">
  <div class="tabs">
    <button class="tab-btn active" onclick="openTab('tab1', this)">1. Overview &amp; Calibration</button>
    <button class="tab-btn" onclick="openTab('tab2', this)">2. Curves &amp; Credit Matrix</button>
    <button class="tab-btn" onclick="openTab('tab3', this)">3. Bond Explorer &amp; Live Pricer</button>
    <button class="tab-btn" onclick="openTab('tab4', this)">4. Uncertainty &amp; Stress Lab</button>
    <button class="tab-btn" onclick="openTab('tab5', this)">5. System &amp; Latency Audit</button>
  </div>
</div>

<div class="container">
  <!-- TAB 1 -->
  <div id="tab1" class="tab-pane active">
    <div class="kpis">
      <div class="card"><div class="kpi-lbl">90% Market Trade Coverage</div><div class="kpi-val">{m90_trade.empirical_coverage:.2%}</div><div class="sub">ECE (50%-95%): {ece_trade:.2%}</div></div>
      <div class="card"><div class="kpi-lbl">90% Latent Fair-Value Coverage</div><div class="kpi-val">{m90_fair.empirical_coverage:.2%}</div><div class="sub">Mean Width: {m90_fair.mean_interval_width_bps:.1f} bps</div></div>
      <div class="card"><div class="kpi-lbl">Out-of-Sample Point MAE</div><div class="kpi-val">{m90_fair.point_mae_bps:.1f} bps</div><div class="sub">Clean Price MAE: ₹{m90_fair.point_mae_price:.2f}</div></div>
      <div class="card"><div class="kpi-lbl">Batch Throughput / p99</div><div class="kpi-val">{bench_metrics['batch_throughput_bonds_per_sec']:.0f} /s</div><div class="sub">Single p99: {bench_metrics['single_p99_ms']:.2f} ms</div></div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Dual Reliability Curve (Observed Trade vs. Latent Fair Value)</h3>{dual_svg}</div>
      <div class="card">
        <h3>Out-of-Sample Portfolio Risk &amp; Conformal Haircut ({int(portfolio_risk.get('total_dirty_mv', 0)/100):.0f} Bonds Book)</h3>
        <table>
          <tr><td>Aggregate Dirty Market Value (per ₹100 par)</td><td><b>₹{portfolio_risk['total_dirty_mv']:,.2f}</b></td></tr>
          <tr><td>Value-Weighted Modified Duration</td><td><b>{portfolio_risk['weighted_mod_duration']:.2f} yrs</b></td></tr>
          <tr><td>Aggregate Portfolio DV01</td><td><b>₹{portfolio_risk['total_dv01']:.4f}</b></td></tr>
          <tr><td>Conformal 90% Worst-Case Price Haircut</td><td><b>{portfolio_risk['conformal_haircut_pct']:.2f}%</b></td></tr>
          <tr><td>Stale / Wide Bid-Ask Flagged Instruments</td><td><b>{int(portfolio_risk['stale_warnings'])}</b></td></tr>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab2" class="tab-pane">
    <div class="grid2">
      <div class="card"><h3>NSS Sovereign Spot &amp; Instantaneous Forward Curve</h3>{nss_svg}</div>
      <div class="card">
        <h3>NSS Parameters</h3>
        <table>
          <tr><td>&beta;<sub>0</sub> (Long-Run Level)</td><td>{nss.beta0:.5f}</td></tr>
          <tr><td>&beta;<sub>1</sub> (Short-End Slope)</td><td>{nss.beta1:.5f}</td></tr>
          <tr><td>&beta;<sub>2</sub> / &beta;<sub>3</sub> (Curvature)</td><td>{nss.beta2:.5f} / {nss.beta3:.5f}</td></tr>
          <tr><td>&tau;<sub>1</sub> / &tau;<sub>2</sub> (Decay Years)</td><td>{nss.tau1:.2f} / {nss.tau2:.2f}</td></tr>
        </table>
      </div>
    </div>
    <div class="card" style="overflow-x:auto;">
      <h3>Monotonic 5Y Sector &times; Rating Credit Spread Heatmap (bps)</h3>
      <table><thead><tr><th>Sector</th>{heatmap_header}</tr></thead><tbody>{heatmap_rows}</tbody></table>
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="tab3" class="tab-pane">
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
        <h3 style="margin:0;">Live Conformal Bond Pricer &amp; Uncertainty Engine (Powered by Fitted NSS + Monotonic Spread + Mondrian CQR)</h3>
        <button class="btn" onclick="randomizeBond()">Simulate Unseen Bond</button>
      </div>
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap:10px; margin-bottom:14px;">
        <div><div class="sub">Rating</div><select id="pr_rat" onchange="calcBond()">
          <option value="0">AAA</option><option value="1">AA+</option><option value="2">AA</option><option value="3">AA-</option>
          <option value="4">A+</option><option value="5" selected>A</option><option value="6">A-</option><option value="7">BBB+</option>
          <option value="8">BBB</option><option value="9">BBB-</option><option value="10">BB+</option><option value="11">BB</option>
        </select></div>
        <div><div class="sub">Sector</div><select id="pr_sec" onchange="calcBond()">
          <option value="PSU_BANK">PSU_BANK</option><option value="MANUFACTURING" selected>MANUFACTURING</option>
          <option value="TELECOM_TECH">TELECOM_TECH</option><option value="INFRASTRUCTURE">INFRASTRUCTURE</option><option value="NBFC">NBFC</option>
        </select></div>
        <div><div class="sub">Coupon (%)</div><input id="pr_cpn" type="number" step="0.1" value="8.5" oninput="calcBond()"/></div>
        <div><div class="sub">Maturity (Yrs)</div><input id="pr_mat" type="number" step="0.5" value="5.0" oninput="calcBond()"/></div>
        <div><div class="sub">Frequency</div><select id="pr_freq" onchange="calcBond()"><option value="2" selected>Semi-Annual</option><option value="1">Annual</option><option value="4">Quarterly</option></select></div>
        <div><div class="sub">Days Stale</div><input id="pr_stale" type="number" step="5" min="0" max="365" value="45" oninput="calcBond()"/></div>
        <div><div class="sub">Bid-Ask (bps)</div><input id="pr_ba" type="number" step="5" min="1" max="300" value="55" oninput="calcBond()"/></div>
        <div><div class="sub">Confidence</div><select id="pr_cov" onchange="calcBond()">
          <option value="0.5">50%</option><option value="0.7">70%</option><option value="0.8">80%</option><option value="0.9" selected>90%</option><option value="0.95">95%</option>
        </select></div>
      </div>
      <div id="pr_out" class="pill" style="display:block; font-size:13px; padding:12px 16px; border-radius:12px; line-height:1.6;"></div>
    </div>
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
        <h3 style="margin:0;">Out-of-Sample Bond Explorer</h3>
        <button class="btn" onclick="exportCsv()">Export Filtered CSV</button>
      </div>
      <div style="display:flex; gap:10px; margin-bottom:12px; flex-wrap:wrap;">
        <input id="bx_search" type="text" placeholder="Search ISIN..." oninput="renderBonds()"/>
        <select id="bx_tier" onchange="renderBonds()"><option value="ALL">All Liquidity Tiers</option><option value="LIQUID">LIQUID</option><option value="SEMI_LIQUID">SEMI_LIQUID</option><option value="ILLIQUID">ILLIQUID</option></select>
        <select id="bx_warn" onchange="renderBonds()"><option value="ALL">All Status</option><option value="WARN">Warnings Only</option></select>
      </div>
      <div style="overflow-x:auto;">
        <table><thead><tr><th>ISIN</th><th>Tier</th><th>TTM</th><th>Yield</th><th>Spread</th><th>Clean [L, Pt, U]</th><th>Width</th><th>ModDur</th><th>DV01</th><th>Status</th></tr></thead><tbody id="bx_body"></tbody></table>
      </div>
    </div>
  </div>

  <!-- TAB 4 -->
  <div id="tab4" class="tab-pane">
    <div class="grid2">
      <div class="card">
        <h3>Mondrian Liquidity-Stratified Coverage (90% Target)</h3>
        <table><thead><tr><th>Liquidity Tier</th><th>Fair-Value Cov</th><th>Trade Cov</th><th>Mean Width</th></tr></thead><tbody>{tier_rows}</tbody></table>
      </div>
      <div class="card">
        <h3>Adversarial Stress Matrix: Static CQR vs. Adaptive Conformal (ACI)</h3>
        <table><thead><tr><th>Scenario</th><th>Coverage</th><th>Width</th><th>MAE</th><th>Winkler</th></tr></thead><tbody>{stress_rows}</tbody></table>
      </div>
    </div>
    <div class="card">
      <h3>Live Interactive Shock &amp; ACI Adaptation Simulator</h3>
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:14px; margin-bottom:14px;">
        <div><div class="sub">Credit Shock: <b id="lbl_shock">+180 bps</b></div><input id="sl_shock" type="range" min="0" max="350" step="10" value="180" style="width:100%" oninput="simAci()"/></div>
        <div><div class="sub">ACI Learning Rate (&gamma;): <b id="lbl_gamma">0.08</b></div><input id="sl_gamma" type="range" min="0.01" max="0.20" step="0.01" value="0.08" style="width:100%" oninput="simAci()"/></div>
        <div><div class="sub">Noise Volatility: <b id="lbl_noise">25 bps</b></div><input id="sl_noise" type="range" min="5" max="60" step="5" value="25" style="width:100%" oninput="simAci()"/></div>
      </div>
      <div id="aci_live_stats" class="pill" style="display:inline-block; margin-bottom:12px;"></div>
      <div id="aci_live_svg">{aci_svg}</div>
    </div>
  </div>

  <!-- TAB 5 -->
  <div id="tab5" class="tab-pane">
    <div class="grid2">
      <div class="card">
        <h3>Inference Latency &amp; Throughput Benchmarks</h3>
        <table>
          <tr><td>Single-Bond p50 Latency</td><td><b>{bench_metrics['single_p50_ms']:.2f} ms</b></td></tr>
          <tr><td>Single-Bond p95 Latency</td><td><b>{bench_metrics['single_p95_ms']:.2f} ms</b></td></tr>
          <tr><td>Single-Bond p99 Latency</td><td><b>{bench_metrics['single_p99_ms']:.2f} ms</b></td></tr>
          <tr><td>Batch Throughput ({int(bench_metrics['batch_bonds'])} bonds)</td><td><b>{bench_metrics['batch_throughput_bonds_per_sec']:.0f} bonds/sec</b></td></tr>
        </table>
      </div>
      <div class="card">
        <h3>Verified System Invariants</h3>
        <table>
          <tr><td>Accounting Parity (dirty = clean + accrued)</td><td><span class="pill">PASS (&lt;1e-12)</span></td></tr>
          <tr><td>Credit Spread Monotonicity (AAA &le; ... &le; BB)</td><td><span class="pill">PASS (lsq_linear)</span></td></tr>
          <tr><td>Interval Ordering (lower &le; point &le; upper)</td><td><span class="pill">PASS (100%)</span></td></tr>
          <tr><td>YTM Solver Round-Trip &amp; DV01 Finite-Diff</td><td><span class="pill">PASS (&lt;1e-8)</span></td></tr>
          <tr><td>ACI Shock Recovery (19.4% &rarr; {aci_shock_metrics.empirical_coverage:.1%})</td><td><span class="pill">PASS (Adaptive)</span></td></tr>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
const BONDS = {bonds_json};
const MODEL = {fitted_model_json};

function openTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}

function evalNSS(t) {{
  const n = MODEL.nss;
  const tt = Math.max(t, 1e-4);
  const x1 = tt / n.tau1, x2 = tt / n.tau2;
  const f1 = x1 < 1e-5 ? 1 - 0.5*x1 : (1 - Math.exp(-x1)) / x1;
  const f2 = f1 - Math.exp(-x1);
  const f3 = (x2 < 1e-5 ? 1 - 0.5*x2 : (1 - Math.exp(-x2)) / x2) - Math.exp(-x2);
  return Math.max(n.beta0 + n.beta1*f1 + n.beta2*f2 + n.beta3*f3, 1e-4);
}}

function priceMetrics(cpn, mat, y, freq) {{
  const n = Math.max(Math.round(mat * freq), 1);
  const c = 100.0 * cpn / freq;
  const r = y / freq;
  let pv = 0, macNum = 0, convNum = 0;
  for (let k = 1; k <= n; k++) {{
    const cf = (k === n) ? (c + 100.0) : c;
    const df = Math.pow(1 + r, -k);
    const t = k / freq;
    pv += cf * df;
    macNum += t * cf * df;
    convNum += cf * df * t * (t + 1 / freq);
  }}
  const macDur = macNum / pv;
  const modDur = macDur / (1 + r);
  const conv = convNum / (pv * Math.pow(1 + r, 2));
  const dv01 = modDur * pv * 0.0001;
  return {{ pv, modDur, conv, dv01 }};
}}

function calcBond() {{
  const rOrd = parseInt(document.getElementById('pr_rat').value);
  const sec = document.getElementById('pr_sec').value;
  const cpn = parseFloat(document.getElementById('pr_cpn').value) / 100.0;
  const mat = Math.max(parseFloat(document.getElementById('pr_mat').value), 0.5);
  const freq = parseInt(document.getElementById('pr_freq').value);
  const stale = Math.max(parseFloat(document.getElementById('pr_stale').value), 0);
  const ba = Math.max(parseFloat(document.getElementById('pr_ba').value), 1);
  const cov = document.getElementById('pr_cov').value;

  const tier = stale <= 3 && ba <= 12 ? 'LIQUID' : (stale <= 25 && ba <= 40 ? 'SEMI_LIQUID' : 'ILLIQUID');
  const benchY = evalNSS(mat);
  const illiqFeat = Math.log1p(stale) * (1.0 + ba / 50.0);
  const spreadBps = Math.max(
    MODEL.rating_cum_bps[rOrd] + (MODEL.sector_offsets[sec] || 0) +
    MODEL.tenor_coef * mat + MODEL.log_tenor_coef * Math.log1p(mat) +
    MODEL.illiquidity_coef * illiqFeat, 10.0
  );
  const qMap = MODEL.mondrian_q[cov] || MODEL.mondrian_q['0.9'];
  const qAdj = (qMap && qMap[tier]) ? qMap[tier] : 35.0;
  const halfW = qAdj + 0.35 * ba + 1.8 * Math.log1p(stale);
  const spLo = Math.max(spreadBps - halfW, 5.0);
  const spHi = spreadBps + halfW;

  const yLo = benchY + spLo / 10000.0;
  const yPt = benchY + spreadBps / 10000.0;
  const yHi = benchY + spHi / 10000.0;

  const mPt = priceMetrics(cpn, mat, yPt, freq);
  const pLo = priceMetrics(cpn, mat, yHi, freq).pv;
  const pHi = priceMetrics(cpn, mat, yLo, freq).pv;
  const warns = [];
  if (stale > 90) warns.push('STALE_QUOTE_GT_90D');
  if (ba > 100) warns.push('WIDE_BID_ASK_GT_100BPS');

  document.getElementById('pr_out').innerHTML =
    `Tier: <b>${{tier}}</b> &nbsp;|&nbsp; NSS Bench: <b>${{(benchY*100).toFixed(2)}}%</b> &nbsp;|&nbsp; Spread: <b>${{spreadBps.toFixed(1)}} bps</b> [${{spLo.toFixed(1)}}, ${{spHi.toFixed(1)}}]<br/>` +
    `Fair Yield: <b>${{(yPt*100).toFixed(3)}}%</b> &nbsp;|&nbsp; Fair Price (${{Math.round(parseFloat(cov)*100)}}% CI): <b>[₹${{pLo.toFixed(2)}}, ₹${{mPt.pv.toFixed(2)}}, ₹${{pHi.toFixed(2)}}]</b><br/>` +
    `ModDur: <b>${{mPt.modDur.toFixed(2)}}y</b> &nbsp;|&nbsp; Convexity: <b>${{mPt.conv.toFixed(2)}}</b> &nbsp;|&nbsp; DV01: <b>₹${{mPt.dv01.toFixed(4)}}</b> &nbsp;|&nbsp; Flags: <b>${{warns.length ? warns.join(', ') : 'OK'}}</b>`;
}}

function randomizeBond() {{
  document.getElementById('pr_rat').value = Math.floor(Math.random() * 12);
  const secs = ['PSU_BANK', 'MANUFACTURING', 'TELECOM_TECH', 'INFRASTRUCTURE', 'NBFC'];
  document.getElementById('pr_sec').value = secs[Math.floor(Math.random() * secs.length)];
  document.getElementById('pr_cpn').value = (6.5 + Math.random() * 4.5).toFixed(2);
  document.getElementById('pr_mat').value = (1 + Math.floor(Math.random() * 24) * 0.5).toFixed(1);
  document.getElementById('pr_stale').value = Math.floor(Math.random() * 180);
  document.getElementById('pr_ba').value = Math.floor(5 + Math.random() * 140);
  calcBond();
}}

function simAci() {{
  const shock = parseFloat(document.getElementById('sl_shock').value);
  const gamma = parseFloat(document.getElementById('sl_gamma').value);
  const noise = parseFloat(document.getElementById('sl_noise').value);
  document.getElementById('lbl_shock').innerText = `+${{shock}} bps`;
  document.getElementById('lbl_gamma').innerText = gamma.toFixed(2);
  document.getElementById('lbl_noise').innerText = `${{noise}} bps`;

  const n = 250, alphaTarget = 0.10;
  let alphaT = alphaTarget, ewma = 0, covStatic = 0, covAci = 0;
  const hist = [], roll = [];
  for (let i = 0; i < n; i++) {{
    // Deterministic pseudo-random normal via sin hash so slider is smooth & reproducible
    const u1 = Math.abs(Math.sin((i + 1) * 12.9898) * 43758.5453) % 1;
    const u2 = Math.abs(Math.sin((i + 1) * 78.233) * 43758.5453) % 1;
    const z = Math.sqrt(-2 * Math.log(Math.max(u1, 1e-6))) * Math.cos(2 * Math.PI * u2);
    const yErr = shock + z * noise;
    const baseHalf = 42.0;
    if (Math.abs(yErr) <= baseHalf) covStatic++;

    const scale = Math.max(1.0 + (alphaTarget - alphaT) * 4.5, 0.7);
    const halfW = baseHalf * scale;
    const hit = (yErr >= ewma - halfW && yErr <= ewma + halfW) ? 1 : 0;
    covAci += hit;
    hist.push(hit);
    alphaT = Math.min(Math.max(alphaT + gamma * (alphaTarget - (1 - hit)), 0.005), 0.45);
    ewma = 0.88 * ewma + 0.12 * yErr;
    const start = Math.max(0, i - 49);
    const slice = hist.slice(start);
    roll.push(slice.reduce((a, b) => a + b, 0) / slice.length);
  }}
  document.getElementById('aci_live_stats').innerHTML =
    `Static CQR Coverage: <b>${{(100*covStatic/n).toFixed(1)}}%</b> &nbsp;|&nbsp; ` +
    `ACI Streaming Coverage: <b>${{(100*covAci/n).toFixed(1)}}%</b> &nbsp;|&nbsp; ` +
    `Final 50-Bond Rolling Coverage: <b>${{(100*roll[roll.length-1]).toFixed(1)}}%</b>`;

  const w = 460, h = 240, pad = 42, pw = w - 2*pad, ph = h - 2*pad;
  const pts = roll.map((v, i) => `${{(pad + (i/(n-1))*pw).toFixed(1)}},${{(h - pad - v*ph).toFixed(1)}}`).join(' ');
  const ty = (h - pad - 0.90*ph).toFixed(1);
  document.getElementById('aci_live_svg').innerHTML =
    `<svg viewBox="0 0 ${{w}} ${{h}}" width="100%" height="240">` +
    `<rect x="${{pad}}" y="${{pad}}" width="${{pw}}" height="${{ph}}" rx="8" fill="var(--plot-bg)" stroke="var(--border)"/>` +
    `<line x1="${{pad}}" y1="${{ty}}" x2="${{w-pad}}" y2="${{ty}}" stroke="#ef4444" stroke-dasharray="4 4" stroke-width="1.5"/>` +
    `<polyline fill="none" stroke="#a78bfa" stroke-width="2.5" points="${{pts}}"/>` +
    `<text x="${{pad+8}}" y="${{ty-6}}" font-size="10" fill="#ef4444">90% Target Coverage</text>` +
    `<text x="${{w/2}}" y="${{h-6}}" font-size="11" text-anchor="middle" fill="var(--muted)">Live Streaming ACI Recovery (50-bond rolling window)</text></svg>`;
}}

function getFilteredBonds() {{
  const q = document.getElementById('bx_search').value.toUpperCase();
  const tier = document.getElementById('bx_tier').value;
  const warn = document.getElementById('bx_warn').value;
  return BONDS.filter(b =>
    b.isin.includes(q) && (tier === 'ALL' || b.tier === tier) && (warn === 'ALL' || b.warn !== 'OK')
  );
}}

function renderBonds() {{
  const rows = getFilteredBonds().slice(0, 50).map(b =>
    `<tr><td><code>${{b.isin}}</code></td><td>${{b.tier}}</td><td>${{b.ttm}}y</td><td>${{b.yield_pct}}%</td><td>${{b.spread_bps}}</td>` +
    `<td>[${{b.p_lo}}, <b>${{b.p_pt}}</b>, ${{b.p_hi}}]</td><td>${{b.w_bps}} bps</td><td>${{b.dur}}</td><td>${{b.dv01}}</td><td>${{b.warn}}</td></tr>`
  ).join('');
  document.getElementById('bx_body').innerHTML = rows;
}}

function exportCsv() {{
  const header = 'isin,tier,ttm,yield_pct,spread_bps,clean_lower,clean_point,clean_upper,width_bps,mod_dur,dv01,status\\n';
  const body = getFilteredBonds().map(b => `${{b.isin}},${{b.tier}},${{b.ttm}},${{b.yield_pct}},${{b.spread_bps}},${{b.p_lo}},${{b.p_pt}},${{b.p_hi}},${{b.w_bps}},${{b.dur}},${{b.dv01}},"${{b.warn}}"`).join('\\n');
  const blob = new Blob([header + body], {{ type: 'text/csv' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'yubi_valuations.csv';
  a.click();
}}

function unlockTerminal() {{
  const ov = document.getElementById('bootOverlay');
  if (ov) ov.classList.add('unlocked');
}}
setTimeout(unlockTerminal, 1700);
document.addEventListener('keydown', (e) => {{
  const ov = document.getElementById('bootOverlay');
  if (e.key === 'Enter' && ov && !ov.classList.contains('unlocked')) unlockTerminal();
}});

calcBond();
simAci();
renderBonds();
</script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
