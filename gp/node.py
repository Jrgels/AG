from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Node:
    value: Any
    children: list["Node"] = field(default_factory=list)

    def is_terminal(self) -> bool:
        return len(self.children) == 0

    def arity(self) -> int:
        return len(self.children)

    def copy(self) -> "Node":
        return Node(
            value=self.value,
            children=[child.copy() for child in self.children]
        )

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return f"Node(value={self.value!r}, children={self.children!r})"