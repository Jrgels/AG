from __future__ import annotations

import random

from gp.initialization import generate_grow_tree
from gp.node import Node
from gp.tree import ExpressionTree


def subtree_crossover(
    parent1: ExpressionTree,
    parent2: ExpressionTree,
    max_tree_depth: int,
    max_attempts: int = 10,
) -> tuple[ExpressionTree, ExpressionTree]:
    """
    Cruza de subárboles:
    - selecciona un nodo aleatorio de cada padre
    - intercambia los subárboles
    - intenta respetar la profundidad máxima

    Si tras varios intentos no logra producir hijos válidos,
    regresa copias de los padres.
    """
    for _ in range(max_attempts):
        p1_nodes = parent1.get_all_nodes_with_paths()
        p2_nodes = parent2.get_all_nodes_with_paths()

        node1, path1 = random.choice(p1_nodes)
        node2, path2 = random.choice(p2_nodes)

        child1 = parent1.replace_subtree(path1, node2)
        child2 = parent2.replace_subtree(path2, node1)

        if child1.depth() <= max_tree_depth and child2.depth() <= max_tree_depth:
            return child1, child2

    return parent1.copy(), parent2.copy()


def grow_mutation(
    tree: ExpressionTree,
    function_set: list[str],
    terminal_set: list,
    max_tree_depth: int,
    max_attempts: int = 10,
) -> ExpressionTree:
    """
    Mutación tipo grow:
    - selecciona un nodo aleatorio
    - reemplaza su subárbol por uno nuevo generado con grow

    Se intenta respetar la profundidad máxima global del árbol.
    Si no se logra, regresa copia del árbol original.
    """
    nodes_with_paths = tree.get_all_nodes_with_paths()

    for _ in range(max_attempts):
        _, target_path = random.choice(nodes_with_paths)

        # Profundidad del punto donde se inserta el nuevo subárbol
        insertion_depth = len(target_path)

        remaining_depth = max_tree_depth - insertion_depth
        if remaining_depth < 0:
            continue

        new_subtree = generate_grow_tree(
            function_set=function_set,
            terminal_set=terminal_set,
            max_depth=remaining_depth,
        )

        mutated = tree.replace_subtree(target_path, new_subtree.root)

        if mutated.depth() <= max_tree_depth:
            return mutated

    return tree.copy()


def maybe_crossover(
    parent1: ExpressionTree,
    parent2: ExpressionTree,
    crossover_prob: float,
    max_tree_depth: int,
) -> tuple[ExpressionTree, ExpressionTree]:
    """
    Aplica cruza con cierta probabilidad.
    """
    if random.random() < crossover_prob:
        return subtree_crossover(parent1, parent2, max_tree_depth=max_tree_depth)
    return parent1.copy(), parent2.copy()


def maybe_mutate(
    tree: ExpressionTree,
    mutation_prob: float,
    function_set: list[str],
    terminal_set: list,
    max_tree_depth: int,
) -> ExpressionTree:
    """
    Aplica mutación grow con cierta probabilidad.
    """
    if random.random() < mutation_prob:
        return grow_mutation(
            tree=tree,
            function_set=function_set,
            terminal_set=terminal_set,
            max_tree_depth=max_tree_depth,
        )
    return tree.copy()