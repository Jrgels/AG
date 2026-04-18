from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import get_regression_function_set, get_regression_terminals
from gp.tree import ExpressionTree


@dataclass
class SymbolicRegressionProblem:
    data_path: str | Path
    function_set_name: str = "F3"
    size_penalty_lambda: float = 0.0

    def __post_init__(self):
        self.data_path = Path(self.data_path)
        self.function_set = get_regression_function_set(self.function_set_name)

        # Agregamos "R" aquí para usar constantes aleatorias efímeras
        self.terminals = get_regression_terminals() + ["R"]

        self.df = pd.read_csv(self.data_path)
        self.df.columns = [str(col).strip() for col in self.df.columns]

        if "x" not in self.df.columns:
            raise ValueError(
                f"No se encontró la columna 'x' en {self.data_path}. "
                f"Columnas disponibles: {list(self.df.columns)}"
            )

        self.input_column = "x"
        self.target_column = self.df.columns[-1]

        if self.target_column == self.input_column:
            raise ValueError(
                "No se pudo inferir la columna objetivo. "
                "La última columna coincide con la entrada x."
            )

        self.df[self.input_column] = pd.to_numeric(self.df[self.input_column], errors="coerce")
        self.df[self.target_column] = pd.to_numeric(self.df[self.target_column], errors="coerce")
        self.df = self.df.dropna().reset_index(drop=True)

    def get_function_set(self) -> list[str]:
        return list(self.function_set)

    def get_terminal_set(self) -> list:
        return list(self.terminals)

    def num_cases(self) -> int:
        return len(self.df)

    def evaluate_tree(self, tree: ExpressionTree) -> dict:
        y_true = self.df[self.target_column].values
        predictions = []

        for _, row in self.df.iterrows():
            context = {"x": float(row[self.input_column])}

            try:
                y_pred = float(tree.evaluate(context))
            except Exception:
                y_pred = 1e6

            if y_pred != y_pred:  # NaN
                y_pred = 1e6

            predictions.append(y_pred)

        errors = [(pred - true) ** 2 for pred, true in zip(predictions, y_true)]
        mse = sum(errors) / len(errors)

        penalty = self.size_penalty_lambda * tree.size()
        fitness = mse + penalty

        return {
            "fitness": fitness,
            "mse": mse,
            "penalty": penalty,
            "errors": errors,
            "predictions": predictions,
        }

    def describe(self) -> dict:
        return {
            "data_path": str(self.data_path),
            "function_set_name": self.function_set_name,
            "function_set": self.function_set,
            "terminals": self.terminals,
            "input_column": self.input_column,
            "target_column": self.target_column,
            "num_cases": len(self.df),
            "size_penalty_lambda": self.size_penalty_lambda,
        }