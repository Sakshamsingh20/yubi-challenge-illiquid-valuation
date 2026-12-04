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
    """Run end-to-end training, Mondrian CQR calibration, stress testing, and reporting."""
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

    reliability = engine.evaluate_reliability_curve(test_obs, use_true_fair=True)

    rel_table = Table(title="Out-of-Sample Reliability & Sharpness Curve")
    rel_table.add_column("Nominal")
    rel_table.add_column("Empirical")
    rel_table.add_column("Gap")
    rel_table.add_column("Width (bps)")
    rel_table.add_column("Width (Price)")
    rel_table.add_column("Winkler")
    rel_table.add_column("Pinball")
    rel_table.add_column("MAE (bps)")

    for m in reliability:
        rel_table.add_row(
            f"{m.nominal_coverage:.0%}",
            f"{m.empirical_coverage:.2%}",
            f"{m.coverage_gap:+.2%}",
            f"{m.mean_interval_width_bps:.1f}",
            f"{m.mean_interval_width_price:.2f}",
            f"{m.winkler_score_bps:.1f}",
            f"{m.pinball_loss_bps:.2f}",
            f"{m.point_mae_bps:.1f}",
        )
    console.print(rel_table)

    m90 = next(m for m in reliability if abs(m.nominal_coverage - 0.90) < 1e-6)
    tier_table = Table(title="Mondrian Stratified Coverage (90% Target)")
    tier_table.add_column("Liquidity Tier")
    tier_table.add_column("Empirical Coverage")
    tier_table.add_column("Mean Width (bps)")
    for tier in ("LIQUID", "SEMI_LIQUID", "ILLIQUID"):
        tier_table.add_row(
            tier,
            f"{m90.group_coverage.get(tier, 0.0):.2%}",
            f"{m90.group_width_bps.get(tier, 0.0):.1f}",
        )
    console.print(tier_table)

    # Adversarial stress tests
    stress_metrics: Dict[str, CalibrationMetrics] = {"BASELINE_OOS": m90}
    for scenario in ("LIQUIDITY_FREEZE", "CREDIT_WIDENING_SHOCK", "STALE_QUOTE_BLACKOUT"):
        stressed_obs = apply_adversarial_stress(test_obs, scenario=scenario, seed=seed + 10)
        assert engine.nss is not None
        stress_metrics[scenario] = engine.conformal.evaluate_calibration(
            stressed_obs, engine.nss, engine.spread_model, nominal_coverage=0.90, use_true_fair=True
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
    console.print(stress_table)

    bench_metrics = engine.benchmark_latency(test_obs, nominal_coverage=0.90)
    console.print(
        f"Latency: p50={bench_metrics['single_p50_ms']:.2f}ms, "
        f"p95={bench_metrics['single_p95_ms']:.2f}ms, "
        f"p99={bench_metrics['single_p99_ms']:.2f}ms | "
        f"Batch Throughput={bench_metrics['batch_throughput_bonds_per_sec']:.0f} bonds/sec"
    )

    sample_results = engine.valuate_batch(test_obs[:20], nominal_coverage=0.90)
    output_dir.mkdir(parents=True, exist_ok=True)
    assert engine.nss is not None
    report_path = generate_html_report(
        output_path=output_dir / "valuation_report.html",
        reliability=reliability,
        stress_metrics=stress_metrics,
        bench_metrics=bench_metrics,
        sample_results=sample_results,
        nss=engine.nss,
        spread_model=engine.spread_model,
    )

    summary_payload = {
        "fit_seconds": round(fit_sec, 3),
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "benchmark": bench_metrics,
        "reliability": [m.model_dump() for m in reliability],
        "stress": {k: v.model_dump() for k, v in stress_metrics.items()},
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    console.print(f"[bold green]Saved HTML report:[/bold green] {report_path}")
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
