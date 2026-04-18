from pathlib import Path

from analysis.tree_visualization import plot_tree
from gp.genetic_programming import GeneticProgramming
from problems.boolean_problem import BooleanProblem
from utils import (
    ensure_dir,
    save_csv,
    save_json,
    config_to_serializable,
    set_seed,
)


def run_boolean_experiment(config: dict) -> None:
    function_set_name = config["function_set"]

    output_dir = Path(config["output_dir"]) / function_set_name
    ensure_dir(output_dir)

    print("\n=== Experimento booleano ===")
    print(f"Conjunto de funciones: {function_set_name}")
    print(f"Corridas: {config['runs']}")
    print(f"Directorio de salida: {output_dir}")

    problem = BooleanProblem(
        data_path=config["data_path"],
        function_set_name=function_set_name,
    )

    experiment_info = {
        "config": config_to_serializable(config),
        "problem_description": problem.describe(),
    }
    save_json(experiment_info, output_dir / "experiment_config.json")

    all_run_summaries = []
    best_global = None

    for run_idx in range(1, config["runs"] + 1):
        run_seed = config["seed"] + (run_idx - 1)
        set_seed(run_seed)

        run_name = f"run_{run_idx:02d}"
        run_dir = ensure_dir(output_dir / run_name)

        print(f"\n--- {run_name} ---")
        print(f"Seed: {run_seed}")

        gp = GeneticProgramming(config=config, problem=problem)
        result = gp.evolve()

        save_csv(result.history, run_dir / "history.csv")

        run_summary = {
            "run": run_idx,
            "seed": run_seed,
            "function_set": function_set_name,
            "best_fitness": result.best_fitness,
            "best_errors": result.best_errors,
            "best_correct": result.best_correct,
            "best_size": result.best_size,
            "best_depth": result.best_depth,
            "best_generation": result.best_generation,
            "best_expression": result.best_expression,
        }

        save_json(run_summary, run_dir / "summary.json")
        all_run_summaries.append(run_summary)

        plot_tree(
            tree=result.best_tree,
            save_path=run_dir / "best_tree.png",
            title=f"Best tree - {function_set_name} - run {run_idx}",
            metadata={
                "Error": result.best_errors,
                "Fitness": result.best_fitness,
                "Tamaño": result.best_size,
                "Profundidad": result.best_depth,
                "Generación": result.best_generation,
            },
        )

        print(f"Best fitness: {result.best_fitness}")
        print(f"Best errors: {result.best_errors}")
        print(f"Best size: {result.best_size}")
        print(f"Best depth: {result.best_depth}")
        print(f"Best generation: {result.best_generation}")
        print(f"Best expression: {result.best_expression}")

        if best_global is None:
            best_global = {"run": run_idx, "seed": run_seed, "result": result}
        else:
            current = result
            best_so_far = best_global["result"]

            is_better = (
                current.best_fitness < best_so_far.best_fitness
                or (
                    current.best_fitness == best_so_far.best_fitness
                    and current.best_size < best_so_far.best_size
                )
            )

            if is_better:
                best_global = {"run": run_idx, "seed": run_seed, "result": result}

    save_csv(all_run_summaries, output_dir / "aggregate_summary.csv")

    if best_global is not None:
        best_global_summary = {
            "run": best_global["run"],
            "seed": best_global["seed"],
            "best_fitness": best_global["result"].best_fitness,
            "best_errors": best_global["result"].best_errors,
            "best_correct": best_global["result"].best_correct,
            "best_size": best_global["result"].best_size,
            "best_depth": best_global["result"].best_depth,
            "best_generation": best_global["result"].best_generation,
            "best_expression": best_global["result"].best_expression,
        }
        save_json(best_global_summary, output_dir / "best_global_summary.json")

        plot_tree(
            tree=best_global["result"].best_tree,
            save_path=output_dir / "best_global_tree.png",
            title=f"Best global tree - {function_set_name}",
            metadata={
                "Run": best_global["run"],
                "Seed": best_global["seed"],
                "Error": best_global["result"].best_errors,
                "Fitness": best_global["result"].best_fitness,
                "Tamaño": best_global["result"].best_size,
                "Profundidad": best_global["result"].best_depth,
                "Generación": best_global["result"].best_generation,
            },
        )

    print("\nExperimento booleano completado.")