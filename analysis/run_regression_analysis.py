from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.metrics import (
    aggregate_histories,
    load_aggregate_summary,
    load_histories,
    summarize_runs,
)
from analysis.plots import (
    plot_boxplot_depth,
    plot_boxplot_fitness,
    plot_boxplot_size,
    plot_convergence,
    plot_regression_fit,
)
from gp.node import Node
from gp.tree import ExpressionTree
from problems.symbolic_regression_problem import SymbolicRegressionProblem
from utils import ensure_dir


BINARY_OPS = {"add", "sub", "mul", "div", "pow"}
UNARY_OPS = {"sin", "cos", "abs", "sqrt", "log", "exp", "not"}


def collect_run_dirs(config_dir: str | Path) -> list[Path]:
    config_dir = Path(config_dir)
    return sorted(
        [
            path for path in config_dir.iterdir()
            if path.is_dir() and path.name.startswith("run_")
        ]
    )


def build_summary_table(f3_df: pd.DataFrame, f4_df: pd.DataFrame) -> pd.DataFrame:
    f3_stats = summarize_runs(f3_df)
    f4_stats = summarize_runs(f4_df)

    rows = [
        {"config": "F3", **f3_stats},
        {"config": "F4", **f4_stats},
    ]
    return pd.DataFrame(rows)


def load_json(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def tokenize_expression(expr: str) -> list[str]:
    expr = expr.replace("(", " ( ").replace(")", " ) ")
    return expr.split()


def parse_atom(token: str) -> Node:
    if token == "x":
        return Node("x")

    try:
        return Node(float(token))
    except ValueError:
        return Node(token)


def parse_expression(tokens):
    if not tokens:
        raise ValueError("Expresión vacía.")

    token = tokens.pop(0)

    # 1) función unaria directa: log(...), sqrt(...), exp(...)
    if token in UNARY_OPS:
        if not tokens or tokens.pop(0) != "(":
            raise ValueError(f"Se esperaba '(' después de la función unaria {token}.")
        child = parse_expression(tokens)
        if not tokens or tokens.pop(0) != ")":
            raise ValueError(f"Falta ')' al cerrar operación unaria {token}.")
        return Node(token, [child])

    # 2) átomo
    if token != "(":
        return parse_atom(token)

    # 3) agrupación o binaria
    left = parse_expression(tokens)

    if not tokens:
        raise ValueError("Expresión incompleta después del operando izquierdo.")

    if tokens[0] == ")":
        tokens.pop(0)
        return left

    op = tokens.pop(0)
    if op not in BINARY_OPS:
        raise ValueError(f"Operador binario inválido: {op}")

    right = parse_expression(tokens)

    if not tokens or tokens.pop(0) != ")":
        raise ValueError(f"Falta ')' al cerrar operación binaria {op}.")

    return Node(op, [left, right])

def expression_to_tree(expr: str) -> ExpressionTree:
    tokens = tokenize_expression(expr)
    root = parse_expression(tokens)

    if tokens:
        raise ValueError(f"Quedaron tokens sin consumir: {tokens[:20]}")

    return ExpressionTree(root)


def get_predictions(problem: SymbolicRegressionProblem, tree: ExpressionTree):
    x_values = problem.df[problem.input_column].tolist()
    y_true = problem.df[problem.target_column].tolist()

    preds = []
    for x in x_values:
        try:
            y_pred = float(tree.evaluate({"x": float(x)}))
        except Exception:
            y_pred = 1e6
        preds.append(y_pred)

    return x_values, y_true, preds


def main():
    base_dir = Path("results/regression")
    f3_dir = base_dir / "F3"
    f4_dir = base_dir / "F4"
    analysis_dir = ensure_dir(base_dir / "analysis")

    f3_summary_path = f3_dir / "aggregate_summary.csv"
    f4_summary_path = f4_dir / "aggregate_summary.csv"

    if not f3_summary_path.exists():
        raise FileNotFoundError(f"No existe: {f3_summary_path}")
    if not f4_summary_path.exists():
        raise FileNotFoundError(f"No existe: {f4_summary_path}")

    f3_df = load_aggregate_summary(f3_summary_path)
    f4_df = load_aggregate_summary(f4_summary_path)

    f3_run_dirs = collect_run_dirs(f3_dir)
    f4_run_dirs = collect_run_dirs(f4_dir)

    f3_histories = load_histories(f3_run_dirs)
    f4_histories = load_histories(f4_run_dirs)

    if not f3_histories:
        raise ValueError("No se encontraron historiales para F3.")
    if not f4_histories:
        raise ValueError("No se encontraron historiales para F4.")

    f3_history_agg = aggregate_histories(f3_histories)
    f4_history_agg = aggregate_histories(f4_histories)

    f3_history_agg.to_csv(analysis_dir / "F3_convergence_summary.csv", index=False)
    f4_history_agg.to_csv(analysis_dir / "F4_convergence_summary.csv", index=False)

    summary_table = build_summary_table(f3_df, f4_df)
    summary_table.to_csv(analysis_dir / "regression_comparison_summary.csv", index=False)

    plot_convergence(
        history_df=f3_history_agg,
        save_path=analysis_dir / "F3_convergence.png",
        title="Convergencia promedio - F3",
    )

    plot_convergence(
        history_df=f4_history_agg,
        save_path=analysis_dir / "F4_convergence.png",
        title="Convergencia promedio - F4",
    )

    summaries = {
        "F3": f3_df,
        "F4": f4_df,
    }

    plot_boxplot_fitness(
        summaries=summaries,
        save_path=analysis_dir / "fitness_boxplot_F3_vs_F4.png",
        title="Fitness final: F3 vs F4",
    )

    plot_boxplot_size(
        summaries=summaries,
        save_path=analysis_dir / "size_boxplot_F3_vs_F4.png",
        title="Tamaño del mejor árbol: F3 vs F4",
    )

    plot_boxplot_depth(
        summaries=summaries,
        save_path=analysis_dir / "depth_boxplot_F3_vs_F4.png",
        title="Profundidad del mejor árbol: F3 vs F4",
    )

    f3_best_global = load_json(f3_dir / "best_global_summary.json")
    f4_best_global = load_json(f4_dir / "best_global_summary.json")

    problem = SymbolicRegressionProblem(
        data_path="data/RegSymb_v1.csv",
        function_set_name="F3",
        size_penalty_lambda=0.0,
    )

    f3_tree = expression_to_tree(f3_best_global["best_expression"])
    f4_tree = expression_to_tree(f4_best_global["best_expression"])

    x_values, y_true, f3_preds = get_predictions(problem, f3_tree)
    _, _, f4_preds = get_predictions(problem, f4_tree)

    fit_df = pd.DataFrame({
        "x": x_values,
        "y_true": y_true,
        "F3_pred": f3_preds,
        "F4_pred": f4_preds,
    }).sort_values("x")

    fit_df.to_csv(analysis_dir / "best_fit_predictions.csv", index=False)

    plot_regression_fit(
        x_values=fit_df["x"].tolist(),
        y_true=fit_df["y_true"].tolist(),
        predictions_dict={
            "F3 predicho": fit_df["F3_pred"].tolist(),
            "F4 predicho": fit_df["F4_pred"].tolist(),
        },
        save_path=analysis_dir / "real_vs_predicho_F3_F4.png",
        title="Regresión simbólica: real vs predicho",
    )

    print("\nAnálisis de regresión completado.")
    print(f"Resultados guardados en: {analysis_dir}")


if __name__ == "__main__":
    main()