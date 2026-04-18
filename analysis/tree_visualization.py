from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from gp.tree import ExpressionTree
from utils import ensure_dir


SYMBOL_MAP = {
    "and": "∧",
    "or": "∨",
    "not": "¬",
    "xor": "⊕",
}


def _node_label(value) -> str:
    return SYMBOL_MAP.get(str(value), str(value))


def tree_to_digraph(tree: ExpressionTree) -> tuple[nx.DiGraph, int]:
    graph = nx.DiGraph()
    node_counter = 0

    def visit(node, parent_id=None):
        nonlocal node_counter
        current_id = node_counter
        node_counter += 1

        graph.add_node(current_id, label=_node_label(node.value))

        if parent_id is not None:
            graph.add_edge(parent_id, current_id)

        for child in node.children:
            visit(child, current_id)

        return current_id

    root_id = visit(tree.root)
    return graph, root_id


def hierarchy_pos(
    graph: nx.DiGraph,
    root: int,
    width=1.0,
    vert_gap=0.15,
    vert_loc=0,
    xcenter=0.5,
):
    children = list(graph.successors(root))
    if not children:
        return {root: (xcenter, vert_loc)}

    dx = width / max(len(children), 1)
    next_x = xcenter - width / 2 - dx / 2

    pos = {root: (xcenter, vert_loc)}
    for child in children:
        next_x += dx
        child_pos = hierarchy_pos(
            graph,
            child,
            width=dx,
            vert_gap=vert_gap,
            vert_loc=vert_loc - vert_gap,
            xcenter=next_x,
        )
        pos.update(child_pos)

    return pos


def plot_tree(
    tree: ExpressionTree,
    save_path: str | Path,
    title: str | None = None,
    metadata: dict | None = None,
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    graph, root_id = tree_to_digraph(tree)
    pos = hierarchy_pos(graph, root_id)

    labels = nx.get_node_attributes(graph, "label")

    fig, ax = plt.subplots(figsize=(14, 9))

    nx.draw(
        graph,
        pos,
        labels=labels,
        with_labels=True,
        node_size=900,
        font_size=14,
        arrows=False,
        ax=ax,
    )

    if title:
        ax.set_title(title, fontsize=18, pad=18)

    ax.axis("off")

    if metadata:
        meta_lines = [f"{k}: {v}" for k, v in metadata.items()]
        meta_text = "    ".join(meta_lines)

        # Reservar espacio abajo para el pie de figura
        fig.subplots_adjust(bottom=0.18)

        # Texto centrado abajo, fuera del área principal del árbol
        fig.text(
            0.5,
            0.04,
            meta_text,
            ha="center",
            va="bottom",
            fontsize=13,
            wrap=True,
        )
    else:
        fig.subplots_adjust(bottom=0.08)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()