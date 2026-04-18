from copy import deepcopy


DEFAULT_CONFIG = {
    # Parámetros generales del algoritmo
    "problem": "boolean",
    "function_set": "F1",
    "population_size": 200,
    "generations": 200,
    "max_init_depth": 5,
    "max_tree_depth": 15,
    "crossover_prob": 0.8,
    "mutation_prob": 0.1,
    "elitism": 1,
    "tournament_size": 3,
    "runs": 1,
    "seed": 42,

    # Rutas
    "data_path": "data/TablaParidad.csv",
    "output_dir": "results/boolean",
}


BOOLEAN_FUNCTION_SETS = {
    "F1": ["and", "or", "not"],
    "F2": ["and", "or", "not", "xor"],
}

BOOLEAN_TERMINALS = ["A", "B", "C", 0, 1]


REGRESSION_FUNCTION_SETS = {
    "F3": ["add", "sub", "mul", "div", "sin", "cos", "abs", "sqrt", "log"],
    "F4": ["add", "sub", "mul", "div", "sin", "cos", "abs", "sqrt", "log", "exp", "pow"],
}

# Constantes fijas base. Además se usarán constantes aleatorias efímeras.
REGRESSION_TERMINALS = ["x", -1.0, 1.0, 2.0]


FUNCTION_ARITY = {
    # Booleanas
    "not": 1,
    "and": 2,
    "or": 2,
    "xor": 2,

    # Regresión
    "add": 2,
    "sub": 2,
    "mul": 2,
    "div": 2,
    "sin": 1,
    "cos": 1,
    "abs": 1,
    "sqrt": 1,
    "log": 1,
    "exp": 1,
    "pow": 2,
}


def get_default_config() -> dict:
    return deepcopy(DEFAULT_CONFIG)


def get_boolean_function_set(name: str) -> list:
    if name not in BOOLEAN_FUNCTION_SETS:
        valid = ", ".join(BOOLEAN_FUNCTION_SETS.keys())
        raise ValueError(
            f"Conjunto de funciones inválido: '{name}'. "
            f"Opciones válidas: {valid}"
        )
    return deepcopy(BOOLEAN_FUNCTION_SETS[name])


def get_boolean_terminals() -> list:
    return deepcopy(BOOLEAN_TERMINALS)


def get_regression_function_set(name: str) -> list:
    if name not in REGRESSION_FUNCTION_SETS:
        valid = ", ".join(REGRESSION_FUNCTION_SETS.keys())
        raise ValueError(
            f"Conjunto de funciones inválido: '{name}'. "
            f"Opciones válidas: {valid}"
        )
    return deepcopy(REGRESSION_FUNCTION_SETS[name])


def get_regression_terminals() -> list:
    return deepcopy(REGRESSION_TERMINALS)


def get_function_arity(function_name: str) -> int:
    if function_name not in FUNCTION_ARITY:
        raise ValueError(f"Aridad desconocida para la función: {function_name}")
    return FUNCTION_ARITY[function_name]