"""One-command CLI for end-to-end illiquid asset valuation, calibration, and benchmarking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import typer
from rich.console import Console
from rich.table import Table

from yubi_valuation.domain import CalibrationMetrics
from yubi_valuation.engine import IlliquidValuationEngine
from yubi_valuation.report import generate_html_report
from yubi_valuation.simulator import (
    apply_adversarial_stress,
    generate_sovereign_quotes,
    simulate_market_dataset,
)

app = typer.Typer(help="Yubi Illiquid Asset Valuation & Uncertainty Calibration CLI")
console = Console()


@app.command()
def run(
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
    n_bonds: int = typer.Option(2500, help="Total simulated market observations"),
    output_dir: Path = typer.Option(Path("artifacts"), help="Directory for output artifacts"),
) -> None:
    """Run end-to-end training, Mondrian CQR calibration, ACI stress testing, and reporting."""
    t_start = time.perf_counter()
    console.rule("[bold blue]Yubi Illiquid Asset Valuation & Conformal Calibration Engine")

    tenors, yields = generate_sovereign_quotes(seed=seed)
    train_obs, cal_obs, test_obs = simulate_market_dataset(n_observations=n_bonds, seed=seed)
    console.print(
        f"Dataset (temporal split): train={len(train_obs)}, cal={len(cal_obs)}, test={len(test_obs)}"
    )

    engine = IlliquidValuationEngine(seed=seed)
    t_fit0 = time.perf_counter()
    engine.fit(tenors, yields, train_obs, cal_obs)
    fit_sec = time.perf_counter() - t_fit0
    console.print(f"Engine fitted & calibrated in [bold green]{fit_sec:.2f}s[/bold green]")

    rel_fair = engine.evaluate_reliability_curve(test_obs, use_true_fair=True)
    rel_trade = engine.evaluate_reliability_curve(test_obs, use_true_fair=False)

    rel_table = Table(title="Out-of-Sample Reliability & Sharpness Curve (Fair Value vs. Market Trade)")
    rel_table.add_column("Nominal")
    rel_table.add_column("Fair Cov")
    rel_table.add_column("Trade Cov")
    rel_table.add_column("Width (bps)")
    rel_table.add_column("Width (Price)")
    rel_table.add_column("Winkler")
    rel_table.add_column("MAE (bps)")

    for mf, mt in zip(rel_fair, rel_trade):
        rel_table.add_row(
            f"{mf.nominal_coverage:.0%}",
            f"{mf.empirical_coverage:.2%}",
            f"{mt.empirical_coverage:.2%}",
            f"{mf.mean_interval_width_bps:.1f}",
            f"{mf.mean_interval_width_price:.2f}",
            f"{mf.winkler_score_bps:.1f}",
            f"{mf.point_mae_bps:.1f}",
        )
    console.print(rel_table)

    m90_fair = next(m for m in rel_fair if abs(m.nominal_coverage - 0.90) < 1e-6)
    tier_table = Table(title="Mondrian Stratified Coverage (90% Target)")
    tier_table.add_column("Liquidity Tier")
    tier_table.add_column("Empirical Coverage")
    tier_table.add_column("Mean Width (bps)")
    for tier in ("LIQUID", "SEMI_LIQUID", "ILLIQUID"):
        tier_table.add_row(
            tier,
            f"{m90_fair.group_coverage.get(tier, 0.0):.2%}",
            f"{m90_fair.group_width_bps.get(tier, 0.0):.1f}",
        )
    console.print(tier_table)

    # Adversarial stress tests + Adaptive Conformal Inference (ACI)
    assert engine.nss is not None
    stress_metrics: Dict[str, CalibrationMetrics] = {"BASELINE_OOS": m90_fair}
    shock_obs = None
    for scenario in ("LIQUIDITY_FREEZE", "CREDIT_WIDENING_SHOCK", "STALE_QUOTE_BLACKOUT"):
        stressed_obs = apply_adversarial_stress(test_obs, scenario=scenario, seed=seed + 10)
        if scenario == "CREDIT_WIDENING_SHOCK":
            shock_obs = stressed_obs
        stress_metrics[scenario] = engine.conformal.evaluate_calibration(
            stressed_obs, engine.nss, engine.spread_model, nominal_coverage=0.90, use_true_fair=True
        )

    assert shock_obs is not None
    aci_shock_metrics, aci_rolling_cov = engine.conformal.evaluate_adaptive_conformal_stress(
        shock_obs, engine.nss, engine.spread_model, nominal_coverage=0.90, gamma=0.08, use_true_fair=True
    )

    stress_table = Table(title="Adversarial Stress Test Matrix (90% Target)")
    stress_table.add_column("Scenario")
    stress_table.add_column("Coverage")
    stress_table.add_column("Width (bps)")
    stress_table.add_column("Point MAE (bps)")
    stress_table.add_column("Winkler")
    for name, sm in stress_metrics.items():
        stress_table.add_row(
            name,
            f"{sm.empirical_coverage:.2%}",
            f"{sm.mean_interval_width_bps:.1f}",
            f"{sm.point_mae_bps:.1f}",
            f"{sm.winkler_score_bps:.1f}",
        )
    stress_table.add_row(
        "CREDIT_WIDENING_SHOCK (ACI)",
        f"{aci_shock_metrics.empirical_coverage:.2%}",
        f"{aci_shock_metrics.mean_interval_width_bps:.1f}",
        f"{aci_shock_metrics.point_mae_bps:.1f}",
        f"{aci_shock_metrics.winkler_score_bps:.1f}",
    )
    console.print(stress_table)

    bench_metrics = engine.benchmark_latency(test_obs, nominal_coverage=0.90)
    console.print(
        f"Latency: p50={bench_metrics['single_p50_ms']:.2f}ms, "
        f"p95={bench_metrics['single_p95_ms']:.2f}ms, "
        f"p99={bench_metrics['single_p99_ms']:.2f}ms | "
        f"Batch Throughput={bench_metrics['batch_throughput_bonds_per_sec']:.0f} bonds/sec"
    )

    sample_results = engine.valuate_batch(test_obs[:120], nominal_coverage=0.90)
    portfolio_risk = engine.compute_portfolio_risk_summary(engine.valuate_batch(test_obs, nominal_coverage=0.90))
    heatmap_5y = engine.compute_sector_rating_heatmap(tenor_years=5.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = generate_html_report(
        output_path=output_dir / "valuation_report.html",
        rel_fair=rel_fair,
        rel_trade=rel_trade,
        stress_metrics=stress_metrics,
        aci_shock_metrics=aci_shock_metrics,
        aci_rolling_cov=aci_rolling_cov,
        bench_metrics=bench_metrics,
        portfolio_risk=portfolio_risk,
        heatmap_5y=heatmap_5y,
        sample_results=sample_results,
        nss=engine.nss,
        spread_model=engine.spread_model,
        mondrian_q=engine.conformal.mondrian_q,
    )

    summary_payload = {
        "fit_seconds": round(fit_sec, 3),
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "benchmark": bench_metrics,
        "portfolio_risk": portfolio_risk,
        "reliability_fair": [m.model_dump() for m in rel_fair],
        "reliability_trade": [m.model_dump() for m in rel_trade],
        "stress": {k: v.model_dump() for k, v in stress_metrics.items()},
        "aci_credit_shock": aci_shock_metrics.model_dump(),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    console.print(f"[bold green]Saved 5-tab HTML terminal:[/bold green] {report_path}")
    console.print(f"[bold green]Saved JSON metrics:[/bold green] {metrics_path}")
    console.print(f"[bold green]Total runtime:[/bold green] {time.perf_counter() - t_start:.2f}s")


@app.command()
def bench(
    seed: int = typer.Option(42),
    n_bonds: int = typer.Option(5000),
) -> None:
    """Run high-throughput latency benchmark."""
    tenors, yields = generate_sovereign_quotes(seed=seed)
    train_obs, cal_obs, test_obs = simulate_market_dataset(n_observations=n_bonds, seed=seed)
    engine = IlliquidValuationEngine(seed=seed).fit(tenors, yields, train_obs, cal_obs)
    bm = engine.benchmark_latency(test_obs, nominal_coverage=0.90, single_sample_runs=300)
    console.print_json(data=bm)


if __name__ == "__main__":
    app()
