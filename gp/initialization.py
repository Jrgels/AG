from __future__ import annotations

import random

from config import get_function_arity
from gp.node import Node
from gp.tree import ExpressionTree


def random_terminal(terminal_set: list):
    terminal = random.choice(terminal_set)

    # Constante aleatoria efímera
    if terminal == "R":
        return round(random.uniform(-5.0, 5.0), 4)

    return terminal


def random_function(function_set: list[str]) -> str:
    return random.choice(function_set)


def generate_full_tree(
    function_set: list[str],
    terminal_set: list,
    max_depth: int,
) -> ExpressionTree:
    root = _generate_full_node(
        function_set=function_set,
        terminal_set=terminal_set,
        current_depth=0,
        max_depth=max_depth,
    )
    return ExpressionTree(root)


def _generate_full_node(
    function_set: list[str],
    terminal_set: list,
    current_depth: int,
    max_depth: int,
) -> Node:
    if current_depth >= max_depth:
        return Node(random_terminal(terminal_set))

    func = random_function(function_set)
    arity = get_function_arity(func)

    children = [
        _generate_full_node(
            function_set=function_set,
            terminal_set=terminal_set,
            current_depth=current_depth + 1,
            max_depth=max_depth,
        )
        for _ in range(arity)
    ]
    return Node(func, children)


def generate_grow_tree(
    function_set: list[str],
    terminal_set: list,
    max_depth: int,
) -> ExpressionTree:
    root = _generate_grow_node(
        function_set=function_set,
        terminal_set=terminal_set,
        current_depth=0,
        max_depth=max_depth,
        force_function_at_root=True,
    )
    return ExpressionTree(root)


def _generate_grow_node(
    function_set: list[str],
    terminal_set: list,
    current_depth: int,
    max_depth: int,
    force_function_at_root: bool = False,
) -> Node:
    if current_depth >= max_depth:
        return Node(random_terminal(terminal_set))

    choose_function = force_function_at_root
    if not force_function_at_root:
        choose_function = random.random() < 0.5

    if not choose_function:
        return Node(random_terminal(terminal_set))

    func = random_function(function_set)
    arity = get_function_arity(func)

    children = [
        _generate_grow_node(
            function_set=function_set,
            terminal_set=terminal_set,
            current_depth=current_depth + 1,
            max_depth=max_depth,
            force_function_at_root=False,
        )
        for _ in range(arity)
    ]
    return Node(func, children)


def ramped_half_and_half(
    population_size: int,
    function_set: list[str],
    terminal_set: list,
    max_init_depth: int,
) -> list[ExpressionTree]:
    if population_size <= 0:
        raise ValueError("population_size debe ser > 0")

    if max_init_depth <= 0:
        raise ValueError("max_init_depth debe ser > 0")

    population = []
    depths = list(range(1, max_init_depth + 1))

    while len(population) < population_size:
        for depth in depths:
            if len(population) >= population_size:
                break
            population.append(generate_full_tree(function_set, terminal_set, depth))

            if len(population) >= population_size:
                break
            population.append(generate_grow_tree(function_set, terminal_set, depth))

    return population[:population_size]