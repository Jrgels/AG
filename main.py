import argparse
from pprint import pprint

from config import (
    get_default_config,
    BOOLEAN_FUNCTION_SETS,
    REGRESSION_FUNCTION_SETS,
)
from experiments.run_boolean import run_boolean_experiment
from experiments.run_regression import run_regression_experiment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tarea 4 - Programación Genética"
    )

    parser.add_argument(
        "--problem",
        type=str,
        default=None,
        choices=["boolean", "regression"],
        help="Problema a resolver: boolean o regression"
    )

    parser.add_argument(
        "--function-set",
        type=str,
        default=None,
        help="Conjunto de funciones a usar (F1, F2, F3, F4)"
    )

    parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="Tamaño de la población"
    )

    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Número de generaciones"
    )

    parser.add_argument(
        "--max-init-depth",
        type=int,
        default=None,
        help="Profundidad inicial máxima de los árboles"
    )

    parser.add_argument(
        "--max-tree-depth",
        type=int,
        default=None,
        help="Profundidad máxima permitida durante la evolución"
    )

    parser.add_argument(
        "--crossover-prob",
        type=float,
        default=None,
        help="Probabilidad de cruza"
    )

    parser.add_argument(
        "--mutation-prob",
        type=float,
        default=None,
        help="Probabilidad de mutación"
    )

    parser.add_argument(
        "--elitism",
        type=int,
        default=None,
        help="Número de individuos élite"
    )

    parser.add_argument(
        "--tournament-size",
        type=int,
        default=None,
        help="Tamaño del torneo"
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Número de corridas independientes"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Semilla aleatoria"
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Ruta al archivo CSV de datos"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directorio de salida para resultados"
    )

    parser.add_argument(
        "--size-penalty-lambda",
        type=float,
        default=None,
        help="Penalización opcional por tamaño del árbol en regresión"
    )

    return parser.parse_args()


def build_config_from_args(args) -> dict:
    config = get_default_config()

    arg_to_config_key = {
        "problem": "problem",
        "function_set": "function_set",
        "population_size": "population_size",
        "generations": "generations",
        "max_init_depth": "max_init_depth",
        "max_tree_depth": "max_tree_depth",
        "crossover_prob": "crossover_prob",
        "mutation_prob": "mutation_prob",
        "elitism": "elitism",
        "tournament_size": "tournament_size",
        "runs": "runs",
        "seed": "seed",
        "data_path": "data_path",
        "output_dir": "output_dir",
        "size_penalty_lambda": "size_penalty_lambda",
    }

    for arg_name, config_key in arg_to_config_key.items():
        value = getattr(args, arg_name)
        if value is not None:
            config[config_key] = value

    # Ajustes por default según problema
    if config["problem"] == "regression":
        if args.function_set is None:
            config["function_set"] = "F3"
        if args.data_path is None:
            config["data_path"] = "data/RegSymb_v1.csv"
        if args.output_dir is None:
            config["output_dir"] = "results/regression"
        if "size_penalty_lambda" not in config:
            config["size_penalty_lambda"] = 0.0
    else:
        if args.function_set is None:
            config["function_set"] = "F1"
        if args.data_path is None:
            config["data_path"] = "data/TablaParidad.csv"
        if args.output_dir is None:
            config["output_dir"] = "results/boolean"

    validate_config(config)
    return config


def validate_config(config: dict):
    if config["population_size"] <= 0:
        raise ValueError("population_size debe ser mayor que 0")

    if config["generations"] <= 0:
        raise ValueError("generations debe ser mayor que 0")

    if config["max_init_depth"] <= 0:
        raise ValueError("max_init_depth debe ser mayor que 0")

    if config["max_tree_depth"] < config["max_init_depth"]:
        raise ValueError("max_tree_depth no puede ser menor que max_init_depth")

    if not (0.0 <= config["crossover_prob"] <= 1.0):
        raise ValueError("crossover_prob debe estar en [0, 1]")

    if not (0.0 <= config["mutation_prob"] <= 1.0):
        raise ValueError("mutation_prob debe estar en [0, 1]")

    if config["elitism"] < 0:
        raise ValueError("elitism no puede ser negativo")

    if config["tournament_size"] <= 0:
        raise ValueError("tournament_size debe ser mayor que 0")

    if config["runs"] <= 0:
        raise ValueError("runs debe ser mayor que 0")

    if config["problem"] not in {"boolean", "regression"}:
        raise ValueError("problem debe ser 'boolean' o 'regression'")

    if config["problem"] == "boolean":
        if config["function_set"] not in BOOLEAN_FUNCTION_SETS:
            valid = ", ".join(BOOLEAN_FUNCTION_SETS.keys())
            raise ValueError(
                f"function_set inválido para boolean. Opciones válidas: {valid}"
            )

    if config["problem"] == "regression":
        if config["function_set"] not in REGRESSION_FUNCTION_SETS:
            valid = ", ".join(REGRESSION_FUNCTION_SETS.keys())
            raise ValueError(
                f"function_set inválido para regression. Opciones válidas: {valid}"
            )

        if "size_penalty_lambda" not in config:
            config["size_penalty_lambda"] = 0.0

        if config["size_penalty_lambda"] < 0:
            raise ValueError("size_penalty_lambda no puede ser negativo")


def main():
    args = parse_args()
    config = build_config_from_args(args)

    print("\nConfiguración final:")
    pprint(config)

    if config["problem"] == "boolean":
        run_boolean_experiment(config)
    elif config["problem"] == "regression":
        run_regression_experiment(config)
    else:
        raise ValueError(f"Problema no soportado: {config['problem']}")


if __name__ == "__main__":
    main()