from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from utils import ensure_dir


def plot_convergence(
    history_df: pd.DataFrame,
    save_path: str | Path,
    title: str = "Convergencia",
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    plt.figure(figsize=(9, 5))
    plt.plot(history_df["generation"], history_df["best_fitness_mean"], label="Best fitness promedio")
    plt.plot(history_df["generation"], history_df["mean_fitness_mean"], label="Mean fitness promedio")

    plt.xlabel("Generación")
    plt.ylabel("Fitness")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_boxplot_fitness(
    summaries: dict[str, pd.DataFrame],
    save_path: str | Path,
    title: str = "Comparación de fitness final",
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    labels = list(summaries.keys())
    data = [summaries[label]["best_fitness"].values for label in labels]

    plt.figure(figsize=(8, 5))
    plt.boxplot(data, tick_labels=labels)
    plt.xlabel("Configuración")
    plt.ylabel("Best fitness final")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_boxplot_size(
    summaries: dict[str, pd.DataFrame],
    save_path: str | Path,
    title: str = "Comparación de tamaño final",
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    labels = list(summaries.keys())
    data = [summaries[label]["best_size"].values for label in labels]

    plt.figure(figsize=(8, 5))
    plt.boxplot(data, tick_labels=labels)
    plt.xlabel("Configuración")
    plt.ylabel("Tamaño del mejor árbol")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_success_rate(
    summaries: dict[str, pd.DataFrame],
    save_path: str | Path,
    title: str = "Tasa de éxito",
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    labels = list(summaries.keys())
    success_rates = [
        float((df["best_fitness"] == 0.0).mean())
        for df in summaries.values()
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, success_rates)
    plt.xlabel("Configuración")
    plt.ylabel("Proporción de corridas con error 0")
    plt.title(title)
    plt.ylim(0, 1.05)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_boxplot_depth(
    summaries: dict[str, pd.DataFrame],
    save_path: str | Path,
    title: str = "Comparación de profundidad final",
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    labels = list(summaries.keys())
    data = [summaries[label]["best_depth"].values for label in labels]

    plt.figure(figsize=(8, 5))
    plt.boxplot(data, tick_labels=labels)
    plt.xlabel("Configuración")
    plt.ylabel("Profundidad del mejor árbol")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_regression_fit(
    x_values,
    y_true,
    predictions_dict: dict[str, list[float]],
    save_path: str | Path,
    title: str = "Ajuste real vs predicho",
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    plt.figure(figsize=(9, 5))
    plt.plot(x_values, y_true, marker="o", label="Real")

    for label, preds in predictions_dict.items():
        plt.plot(x_values, preds, marker="o", label=label)

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()