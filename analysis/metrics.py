from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_aggregate_summary(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    return pd.read_csv(csv_path)


def summarize_runs(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("El DataFrame está vacío.")

    summary = {
        "runs": int(len(df)),
        "best_fitness_min": float(df["best_fitness"].min()),
        "best_fitness_mean": float(df["best_fitness"].mean()),
        "best_fitness_std": float(df["best_fitness"].std(ddof=1)) if len(df) > 1 else 0.0,
        "best_size_mean": float(df["best_size"].mean()),
        "best_size_std": float(df["best_size"].std(ddof=1)) if len(df) > 1 else 0.0,
        "best_depth_mean": float(df["best_depth"].mean()),
        "best_depth_std": float(df["best_depth"].std(ddof=1)) if len(df) > 1 else 0.0,
        "success_rate": float((df["best_fitness"] == 0.0).mean()),
    }
    return summary


def load_histories(run_dirs: list[str | Path]) -> list[pd.DataFrame]:
    histories = []
    for run_dir in run_dirs:
        history_path = Path(run_dir) / "history.csv"
        if history_path.exists():
            histories.append(pd.read_csv(history_path))
    return histories


def aggregate_histories(histories: list[pd.DataFrame]) -> pd.DataFrame:
    if not histories:
        raise ValueError("No se proporcionaron historiales.")

    merged = pd.concat(histories, axis=0, ignore_index=True)

    grouped = (
        merged.groupby("generation", as_index=False)
        .agg({
            "best_fitness": ["mean", "std"],
            "mean_fitness": ["mean", "std"],
            "best_size": ["mean", "std"],
            "mean_size": ["mean", "std"],
            "best_depth": ["mean", "std"],
            "mean_depth": ["mean", "std"],
        })
    )

    grouped.columns = [
        "generation",
        "best_fitness_mean", "best_fitness_std",
        "mean_fitness_mean", "mean_fitness_std",
        "best_size_mean", "best_size_std",
        "mean_size_mean", "mean_size_std",
        "best_depth_mean", "best_depth_std",
        "mean_depth_mean", "mean_depth_std",
    ]

    grouped = grouped.fillna(0.0)
    return grouped