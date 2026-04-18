from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.metrics import (
    aggregate_histories,
    load_aggregate_summary,
    load_histories,
    summarize_runs,
)
from analysis.plots import (
    plot_boxplot_fitness,
    plot_boxplot_size,
    plot_convergence,
    plot_success_rate,
)
from utils import ensure_dir


def collect_run_dirs(config_dir: str | Path) -> list[Path]:
    config_dir = Path(config_dir)
    run_dirs = sorted(
        [
            path for path in config_dir.iterdir()
            if path.is_dir() and path.name.startswith("run_")
        ]
    )
    return run_dirs


def build_summary_table(f1_df: pd.DataFrame, f2_df: pd.DataFrame) -> pd.DataFrame:
    f1_stats = summarize_runs(f1_df)
    f2_stats = summarize_runs(f2_df)

    rows = [
        {
            "config": "F1",
            **f1_stats,
        },
        {
            "config": "F2",
            **f2_stats,
        },
    ]
    return pd.DataFrame(rows)


def main():
    base_dir = Path("results/boolean")
    f1_dir = base_dir / "F1"
    f2_dir = base_dir / "F2"
    analysis_dir = ensure_dir(base_dir / "analysis")

    f1_summary_path = f1_dir / "aggregate_summary.csv"
    f2_summary_path = f2_dir / "aggregate_summary.csv"

    if not f1_summary_path.exists():
        raise FileNotFoundError(f"No existe: {f1_summary_path}")
    if not f2_summary_path.exists():
        raise FileNotFoundError(f"No existe: {f2_summary_path}")

    f1_df = load_aggregate_summary(f1_summary_path)
    f2_df = load_aggregate_summary(f2_summary_path)

    f1_run_dirs = collect_run_dirs(f1_dir)
    f2_run_dirs = collect_run_dirs(f2_dir)

    f1_histories = load_histories(f1_run_dirs)
    f2_histories = load_histories(f2_run_dirs)

    if not f1_histories:
        raise ValueError("No se encontraron historiales para F1.")
    if not f2_histories:
        raise ValueError("No se encontraron historiales para F2.")

    f1_history_agg = aggregate_histories(f1_histories)
    f2_history_agg = aggregate_histories(f2_histories)

    # Guardar historiales agregados
    f1_history_agg.to_csv(analysis_dir / "F1_convergence_summary.csv", index=False)
    f2_history_agg.to_csv(analysis_dir / "F2_convergence_summary.csv", index=False)

    # Guardar tabla resumen
    summary_table = build_summary_table(f1_df, f2_df)
    summary_table.to_csv(analysis_dir / "boolean_comparison_summary.csv", index=False)

    # Plots de convergencia por configuración
    plot_convergence(
        history_df=f1_history_agg,
        save_path=analysis_dir / "F1_convergence.png",
        title="Convergencia promedio - F1",
    )

    plot_convergence(
        history_df=f2_history_agg,
        save_path=analysis_dir / "F2_convergence.png",
        title="Convergencia promedio - F2",
    )

    # Plots comparativos
    summaries = {
        "F1": f1_df,
        "F2": f2_df,
    }

    plot_boxplot_fitness(
        summaries=summaries,
        save_path=analysis_dir / "fitness_boxplot_F1_vs_F2.png",
        title="Fitness final: F1 vs F2",
    )

    plot_boxplot_size(
        summaries=summaries,
        save_path=analysis_dir / "size_boxplot_F1_vs_F2.png",
        title="Tamaño del mejor árbol: F1 vs F2",
    )

    plot_success_rate(
        summaries=summaries,
        save_path=analysis_dir / "success_rate_F1_vs_F2.png",
        title="Tasa de éxito: F1 vs F2",
    )

    print("\nAnálisis booleano completado.")
    print(f"Resultados guardados en: {analysis_dir}")


if __name__ == "__main__":
    main()