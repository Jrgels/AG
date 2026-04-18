from problems.symbolic_regression_problem import SymbolicRegressionProblem
from gp.initialization import ramped_half_and_half

problem = SymbolicRegressionProblem(
    data_path="data/RegSymb_v1.csv",
    function_set_name="F3",
    size_penalty_lambda=0.0,
)

print(problem.describe())

population = ramped_half_and_half(
    population_size=5,
    function_set=problem.get_function_set(),
    terminal_set=problem.get_terminal_set(),
    max_init_depth=3,
)

for i, tree in enumerate(population, start=1):
    result = problem.evaluate_tree(tree)
    print(f"\nÁrbol {i}")
    print("Infix:", tree.to_infix())
    print("Tamaño:", tree.size())
    print("Profundidad:", tree.depth())
    print("Fitness:", result["fitness"])
    print("MSE:", result["mse"])