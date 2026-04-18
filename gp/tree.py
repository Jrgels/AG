from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from gp.node import Node


EPS = 1e-8
MAX_ABS_VALUE = 1e6
MAX_EXP_INPUT = 50.0


def clip_value(x: float, limit: float = MAX_ABS_VALUE) -> float:
    if isinstance(x, (int, float)):
        if math.isnan(x) or math.isinf(x):
            return limit
        if x > limit:
            return limit
        if x < -limit:
            return -limit
        return x
    return x


def protected_div(a: float, b: float) -> float:
    if abs(b) < EPS:
        return clip_value(a)
    return clip_value(a / b)


def protected_log(x: float) -> float:
    return clip_value(math.log(abs(x) + EPS))


def protected_sqrt(x: float) -> float:
    return clip_value(math.sqrt(abs(x)))


def protected_pow(x: float, y: float) -> float:
    try:
        if x < 0 and abs(y - round(y)) > EPS:
            return 1.0

        y = max(min(y, 10.0), -10.0)
        result = x ** y

        if math.isnan(result) or math.isinf(result):
            return 1.0

        return clip_value(result)
    except (OverflowError, ValueError):
        return 1.0


def protected_exp(x: float) -> float:
    x = max(min(x, MAX_EXP_INPUT), -MAX_EXP_INPUT)
    return clip_value(math.exp(x))


@dataclass
class ExpressionTree:
    root: Node

    def copy(self) -> "ExpressionTree":
        return ExpressionTree(self.root.copy())

    def size(self) -> int:
        return self._size(self.root)

    def depth(self) -> int:
        return self._depth(self.root)

    def evaluate(self, context: dict[str, Any]) -> Any:
        return self._evaluate_node(self.root, context)

    def get_all_nodes_with_paths(self) -> list[tuple[Node, tuple[int, ...]]]:
        nodes_with_paths: list[tuple[Node, tuple[int, ...]]] = []
        self._collect_nodes_with_paths(self.root, (), nodes_with_paths)
        return nodes_with_paths

    def get_subtree(self, path: tuple[int, ...]) -> Node:
        current = self.root
        for idx in path:
            current = current.children[idx]
        return current

    def replace_subtree(self, path: tuple[int, ...], new_subtree: Node) -> "ExpressionTree":
        if len(path) == 0:
            return ExpressionTree(new_subtree.copy())

        new_root = self.root.copy()
        parent_path = path[:-1]
        child_idx = path[-1]

        parent = new_root
        for idx in parent_path:
            parent = parent.children[idx]

        parent.children[child_idx] = new_subtree.copy()
        return ExpressionTree(new_root)

    def to_prefix(self) -> str:
        return self._to_prefix(self.root)

    def to_infix(self) -> str:
        return self._to_infix(self.root)

    def _size(self, node: Node) -> int:
        return 1 + sum(self._size(child) for child in node.children)

    def _depth(self, node: Node) -> int:
        if node.is_terminal():
            return 0
        return 1 + max(self._depth(child) for child in node.children)

    def _collect_nodes_with_paths(
        self,
        node: Node,
        path: tuple[int, ...],
        out: list[tuple[Node, tuple[int, ...]]]
    ) -> None:
        out.append((node, path))
        for i, child in enumerate(node.children):
            self._collect_nodes_with_paths(child, path + (i,), out)

    def _evaluate_node(self, node: Node, context: dict[str, Any]) -> Any:
        if node.is_terminal():
            if isinstance(node.value, str) and node.value in context:
                return context[node.value]
            return node.value

        op = node.value

        # ===== Booleano =====
        if op == "not":
            child_value = self._evaluate_node(node.children[0], context)
            return int(not bool(child_value))

        if op in {"and", "or", "xor"}:
            left_value = self._evaluate_node(node.children[0], context)
            right_value = self._evaluate_node(node.children[1], context)

            left_bool = bool(left_value)
            right_bool = bool(right_value)

            if op == "and":
                return int(left_bool and right_bool)
            if op == "or":
                return int(left_bool or right_bool)
            if op == "xor":
                return int(left_bool ^ right_bool)

        # ===== Regresión simbólica =====
        if op == "add":
            a = float(self._evaluate_node(node.children[0], context))
            b = float(self._evaluate_node(node.children[1], context))
            return clip_value(a + b)

        if op == "sub":
            a = float(self._evaluate_node(node.children[0], context))
            b = float(self._evaluate_node(node.children[1], context))
            return clip_value(a - b)

        if op == "mul":
            a = float(self._evaluate_node(node.children[0], context))
            b = float(self._evaluate_node(node.children[1], context))
            return clip_value(a * b)

        if op == "div":
            a = float(self._evaluate_node(node.children[0], context))
            b = float(self._evaluate_node(node.children[1], context))
            return protected_div(a, b)

        if op == "sin":
            x = float(self._evaluate_node(node.children[0], context))
            return clip_value(math.sin(x))

        if op == "cos":
            x = float(self._evaluate_node(node.children[0], context))
            return clip_value(math.cos(x))

        if op == "abs":
            x = float(self._evaluate_node(node.children[0], context))
            return clip_value(abs(x))

        if op == "sqrt":
            x = float(self._evaluate_node(node.children[0], context))
            return protected_sqrt(x)

        if op == "log":
            x = float(self._evaluate_node(node.children[0], context))
            return protected_log(x)

        if op == "exp":
            x = float(self._evaluate_node(node.children[0], context))
            return protected_exp(x)

        if op == "pow":
            x = float(self._evaluate_node(node.children[0], context))
            y = float(self._evaluate_node(node.children[1], context))
            return protected_pow(x, y)

        raise ValueError(f"Operador no soportado: {op}")

    def _to_prefix(self, node: Node) -> str:
        if node.is_terminal():
            return str(node.value)

        children_str = " ".join(self._to_prefix(child) for child in node.children)
        return f"({node.value} {children_str})"

    def _to_infix(self, node: Node) -> str:
        if node.is_terminal():
            return str(node.value)

        if node.value == "not":
            return f"(not {self._to_infix(node.children[0])})"

        if node.value in {"sin", "cos", "abs", "sqrt", "log", "exp"}:
            return f"{node.value}({self._to_infix(node.children[0])})"

        if len(node.children) == 2:
            left = self._to_infix(node.children[0])
            right = self._to_infix(node.children[1])
            return f"({left} {node.value} {right})"

        children_str = ", ".join(self._to_infix(child) for child in node.children)
        return f"{node.value}({children_str})"