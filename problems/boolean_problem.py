from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import get_boolean_function_set, get_boolean_terminals
from gp.tree import ExpressionTree


@dataclass
class BooleanProblem:
    data_path: str | Path
    function_set_name: str = "F1"

    def __post_init__(self):
        self.data_path = Path(self.data_path)
        self.function_set = get_boolean_function_set(self.function_set_name)
        self.terminals = get_boolean_terminals()

        self.df = pd.read_csv(self.data_path)
        self.df.columns = [str(col).strip() for col in self.df.columns]

        expected_inputs = ["A", "B", "C"]
        for col in expected_inputs:
            if col not in self.df.columns:
                raise ValueError(
                    f"No se encontró la columna '{col}' en {self.data_path}. "
                    f"Columnas disponibles: {list(self.df.columns)}"
                )

        self.input_columns = expected_inputs
        self.target_column = self.df.columns[-1]

        if self.target_column in self.input_columns:
            raise ValueError(
                "No se pudo inferir la columna objetivo. "
                "La última columna del CSV coincide con una entrada."
            )

        # Normalizar a enteros 0/1
        for col in self.input_columns + [self.target_column]:
            self.df[col] = self.df[col].astype(int)

    def get_function_set(self) -> list[str]:
        return list(self.function_set)

    def get_terminal_set(self) -> list:
        return list(self.terminals)

    def num_cases(self) -> int:
        return len(self.df)

    def evaluate_tree(self, tree: ExpressionTree) -> dict:
        """
        Evalúa un árbol sobre toda la tabla de verdad.

        Regresa:
        {
            'fitness': error medio,
            'errors': número de errores,
            'correct': número de aciertos,
            'outputs': salidas predichas
        }
        """
        outputs = []
        errors = 0

        for _, row in self.df.iterrows():
            context = {
                "A": int(row["A"]),
                "B": int(row["B"]),
                "C": int(row["C"]),
            }
            y_true = int(row[self.target_column])

            try:
                y_pred = int(tree.evaluate(context))
            except Exception:
                # Si el árbol falla por alguna razón, lo penalizamos fuerte
                y_pred = 0
                errors += 1
                outputs.append(y_pred)
                continue

            y_pred = 1 if y_pred else 0
            outputs.append(y_pred)

            if y_pred != y_true:
                errors += 1

        fitness = errors / len(self.df)
        correct = len(self.df) - errors

        return {
            "fitness": fitness,
            "errors": errors,
            "correct": correct,
            "outputs": outputs,
        }

    def is_perfect_solution(self, tree: ExpressionTree) -> bool:
        result = self.evaluate_tree(tree)
        return result["errors"] == 0

    def describe(self) -> dict:
        return {
            "data_path": str(self.data_path),
            "function_set_name": self.function_set_name,
            "function_set": self.function_set,
            "terminals": self.terminals,
            "input_columns": self.input_columns,
            "target_column": self.target_column,
            "num_cases": len(self.df),
        }