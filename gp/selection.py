from __future__ import annotations

import random


def tournament_selection(
    population: list,
    fitnesses: list[float],
    tournament_size: int = 3,
):
    """
    Selecciona un individuo por torneo minimizando fitness.
    En esta tarea, menor fitness = mejor individuo.
    """
    if len(population) == 0:
        raise ValueError("La población está vacía.")

    if len(population) != len(fitnesses):
        raise ValueError("population y fitnesses deben tener el mismo tamaño.")

    if tournament_size <= 0:
        raise ValueError("tournament_size debe ser mayor que 0")

    indices = random.sample(
        range(len(population)),
        k=min(tournament_size, len(population))
    )

    best_idx = min(indices, key=lambda idx: fitnesses[idx])
    return population[best_idx]


def tournament_selection_index(
    population: list,
    fitnesses: list[float],
    tournament_size: int = 3,
) -> int:
    """
    Igual que tournament_selection, pero regresa el índice del ganador.
    """
    if len(population) == 0:
        raise ValueError("La población está vacía.")

    if len(population) != len(fitnesses):
        raise ValueError("population y fitnesses deben tener el mismo tamaño.")

    if tournament_size <= 0:
        raise ValueError("tournament_size debe ser mayor que 0")

    indices = random.sample(
        range(len(population)),
        k=min(tournament_size, len(population))
    )

    best_idx = min(indices, key=lambda idx: fitnesses[idx])
    return best_idx