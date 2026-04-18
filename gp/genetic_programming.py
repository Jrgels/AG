from __future__ import annotations

from dataclasses import dataclass

from gp.initialization import ramped_half_and_half
from gp.operators import maybe_crossover, maybe_mutate
from gp.selection import tournament_selection


@dataclass
class GPRunResult:
    best_tree: object
    best_fitness: float
    best_expression: str
    best_size: int
    best_depth: int
    best_generation: int
    history: list[dict]
    extra_metrics: dict


class GeneticProgramming:
    def __init__(self, config: dict, problem):
        self.config = config
        self.problem = problem

        self.population_size = config["population_size"]
        self.generations = config["generations"]
        self.max_init_depth = config["max_init_depth"]
        self.max_tree_depth = config["max_tree_depth"]
        self.crossover_prob = config["crossover_prob"]
        self.mutation_prob = config["mutation_prob"]
        self.elitism = config["elitism"]
        self.tournament_size = config["tournament_size"]

        self.function_set = problem.get_function_set()
        self.terminal_set = problem.get_terminal_set()

    def initialize_population(self):
        return ramped_half_and_half(
            population_size=self.population_size,
            function_set=self.function_set,
            terminal_set=self.terminal_set,
            max_init_depth=self.max_init_depth,
        )

    def evaluate_population(self, population):
        evaluations = []
        for individual in population:
            result = self.problem.evaluate_tree(individual)
            evaluations.append(result)
        return evaluations

    def _get_best_index(self, evaluations: list[dict], population=None) -> int:
        if population is None:
            return min(range(len(evaluations)), key=lambda i: evaluations[i]["fitness"])

        return min(
            range(len(evaluations)),
            key=lambda i: (
                evaluations[i]["fitness"],
                population[i].size(),
            )
        )

    def _build_generation_stats(self, generation: int, population, evaluations) -> dict:
        fitnesses = [ev["fitness"] for ev in evaluations]
        sizes = [ind.size() for ind in population]
        depths = [ind.depth() for ind in population]

        best_idx = self._get_best_index(evaluations, population)
        best_individual = population[best_idx]
        best_eval = evaluations[best_idx]

        stats = {
            "generation": generation,
            "best_fitness": best_eval["fitness"],
            "mean_fitness": sum(fitnesses) / len(fitnesses),
            "best_size": best_individual.size(),
            "mean_size": sum(sizes) / len(sizes),
            "best_depth": best_individual.depth(),
            "mean_depth": sum(depths) / len(depths),
            "best_expression": best_individual.to_infix(),
        }

        # Métricas específicas del problema booleano
        if "errors" in best_eval and isinstance(best_eval["errors"], (int, float)):
            stats["best_errors"] = best_eval["errors"]
            stats["mean_errors"] = sum(ev["errors"] for ev in evaluations) / len(evaluations)

        if "correct" in best_eval:
            stats["best_correct"] = best_eval["correct"]
            stats["mean_correct"] = sum(ev["correct"] for ev in evaluations) / len(evaluations)

        # Métricas específicas de regresión
        if "mse" in best_eval:
            stats["best_mse"] = best_eval["mse"]
            stats["mean_mse"] = sum(ev["mse"] for ev in evaluations) / len(evaluations)

        if "penalty" in best_eval:
            stats["best_penalty"] = best_eval["penalty"]
            stats["mean_penalty"] = sum(ev["penalty"] for ev in evaluations) / len(evaluations)

        return stats

    def evolve(self) -> GPRunResult:
        population = self.initialize_population()
        evaluations = self.evaluate_population(population)

        history = []

        best_idx = self._get_best_index(evaluations, population)
        best_tree = population[best_idx].copy()
        best_eval = dict(evaluations[best_idx])
        best_generation = 0

        history.append(self._build_generation_stats(0, population, evaluations))

        for generation in range(1, self.generations + 1):
            new_population = []

            # Elitismo
            if self.elitism > 0:
                ranked_indices = sorted(
                    range(len(population)),
                    key=lambda i: (evaluations[i]["fitness"], population[i].size())
                )
                elite_indices = ranked_indices[:self.elitism]
                for idx in elite_indices:
                    new_population.append(population[idx].copy())

            # Generar descendencia
            while len(new_population) < self.population_size:
                parent1 = tournament_selection(
                    population=population,
                    fitnesses=[ev["fitness"] for ev in evaluations],
                    tournament_size=self.tournament_size,
                )
                parent2 = tournament_selection(
                    population=population,
                    fitnesses=[ev["fitness"] for ev in evaluations],
                    tournament_size=self.tournament_size,
                )

                child1, child2 = maybe_crossover(
                    parent1=parent1,
                    parent2=parent2,
                    crossover_prob=self.crossover_prob,
                    max_tree_depth=self.max_tree_depth,
                )

                child1 = maybe_mutate(
                    tree=child1,
                    mutation_prob=self.mutation_prob,
                    function_set=self.function_set,
                    terminal_set=self.terminal_set,
                    max_tree_depth=self.max_tree_depth,
                )

                child2 = maybe_mutate(
                    tree=child2,
                    mutation_prob=self.mutation_prob,
                    function_set=self.function_set,
                    terminal_set=self.terminal_set,
                    max_tree_depth=self.max_tree_depth,
                )

                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)

            population = new_population[:self.population_size]
            evaluations = self.evaluate_population(population)

            current_best_idx = self._get_best_index(evaluations, population)
            current_best_tree = population[current_best_idx]
            current_best_eval = evaluations[current_best_idx]

            is_better = (
                current_best_eval["fitness"] < best_eval["fitness"]
                or (
                    current_best_eval["fitness"] == best_eval["fitness"]
                    and current_best_tree.size() < best_tree.size()
                )
            )

            if is_better:
                best_tree = current_best_tree.copy()
                best_eval = dict(current_best_eval)
                best_generation = generation

            history.append(
                self._build_generation_stats(generation, population, evaluations)
            )

            # Paro temprano solo para booleano
            if "errors" in best_eval and isinstance(best_eval["errors"], (int, float)):
                if best_eval["fitness"] == 0.0:
                    break

        extra_metrics = {}

        if "errors" in best_eval and isinstance(best_eval["errors"], (int, float)):
            extra_metrics["best_errors"] = best_eval["errors"]

        if "correct" in best_eval:
            extra_metrics["best_correct"] = best_eval["correct"]

        if "mse" in best_eval:
            extra_metrics["best_mse"] = best_eval["mse"]

        if "penalty" in best_eval:
            extra_metrics["best_penalty"] = best_eval["penalty"]

        return GPRunResult(
            best_tree=best_tree,
            best_fitness=best_eval["fitness"],
            best_expression=best_tree.to_infix(),
            best_size=best_tree.size(),
            best_depth=best_tree.depth(),
            best_generation=best_generation,
            history=history,
            extra_metrics=extra_metrics,
        )