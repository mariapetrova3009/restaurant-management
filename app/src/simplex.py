import enum
import math
import time

import numpy as np

from models import (
    MONEY_TOLERANCE,
    QUANTITY_TOLERANCE,
    get_dishes,
    recipe_matrix,
    scenario_demand,
)


DEFAULT_EPS = 1e-9
DEFAULT_MAX_ITERATIONS = 10_000
INTEGER_MOVE_LIMIT = 40
INTEGER_RESTORATION_LIMIT = 120
GAP_TOLERANCE = 1e-6
_SENSE_FLIP = {"<=": ">=", ">=": "<=", "=": "="}


class SimplexStatus(enum.Enum):
    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    ITERATION_LIMIT = "iteration_limit"
    NUMERICAL_ERROR = "numerical_error"
    INVALID_INPUT = "invalid_input"
    INTEGER_NOT_FOUND = "integer_not_found"


class SimplexError(Exception):
    """Base error that carries a simplex status."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class InvalidInputError(SimplexError, ValueError):
    def __init__(self, message):
        super().__init__(SimplexStatus.INVALID_INPUT, message)


class InfeasibleError(SimplexError, ValueError):
    def __init__(self, message="Производственная задача несовместна"):
        super().__init__(SimplexStatus.INFEASIBLE, message)


class UnboundedError(SimplexError, ValueError):
    def __init__(self, message="Целевая функция не ограничена сверху"):
        super().__init__(SimplexStatus.UNBOUNDED, message)


class IterationLimitError(SimplexError, RuntimeError):
    def __init__(self, message="Достигнут предел итераций симплекс-метода"):
        super().__init__(SimplexStatus.ITERATION_LIMIT, message)


class NumericalError(SimplexError, RuntimeError):
    def __init__(self, message="Численная ошибка симплекс-метода"):
        super().__init__(SimplexStatus.NUMERICAL_ERROR, message)


class IntegerNotFoundError(SimplexError, ValueError):
    def __init__(self, message):
        super().__init__(SimplexStatus.INTEGER_NOT_FOUND, message)


def _pivot(table, basis, row, column):
    pivot = table[row, column]
    table[row] /= pivot
    for i in range(table.shape[0]):
        if i != row:
            table[i] -= table[i, column] * table[row]
    basis[row] = column


def _solve_tableau(table, basis, eps, max_iter, iterations):
    """
    Maximize the tableau objective. Bland's rule selects pivots.

    Args:
        table: Simplex tableau, objective in the last row.
        basis: Column index of the basic variable in each row.
        eps: Numerical tolerance.
        max_iter: Iteration budget for the whole solve.
        iterations: Iterations already spent.

    Returns:
        Updated iteration count and a status name.
    """
    rows = table.shape[0] - 1
    history = [float(table[-1, -1])]
    while iterations < max_iter:
        negative = np.where(table[-1, :-1] < -eps)[0]
        if len(negative) == 0:
            return iterations, history, SimplexStatus.OPTIMAL.value
        column = int(negative[0])
        possible = np.where(table[:rows, column] > eps)[0]
        if len(possible) == 0:
            return iterations, history, SimplexStatus.UNBOUNDED.value
        ratios = table[possible, -1] / table[possible, column]
        min_ratio = np.min(ratios)
        candidates = possible[np.abs(ratios - min_ratio) <= eps]
        row = int(min(candidates, key=lambda index: basis[int(index)]))
        if abs(table[row, column]) <= eps:
            return iterations, history, SimplexStatus.NUMERICAL_ERROR.value
        _pivot(table, basis, row, column)
        iterations += 1
        history.append(float(table[-1, -1]))
    if np.any(table[-1, :-1] < -eps):
        return iterations, history, SimplexStatus.ITERATION_LIMIT.value
    return iterations, history, SimplexStatus.OPTIMAL.value


def _raise_for_status(status):
    if status == SimplexStatus.UNBOUNDED.value:
        raise UnboundedError()
    if status == SimplexStatus.ITERATION_LIMIT.value:
        raise IterationLimitError()
    if status == SimplexStatus.NUMERICAL_ERROR.value:
        raise NumericalError()


def _read_solution(table, basis, columns, eps):
    solution = np.zeros(columns)
    for i, basic in enumerate(basis):
        if basic < columns:
            solution[basic] = table[i, -1]
    solution[np.abs(solution) < eps] = 0
    solution[solution < 0] = 0
    return solution


def _slack_basis_simplex(c, A, b, eps, max_iter):
    rows, columns = A.shape
    table = np.zeros((rows + 1, columns + rows + 1))
    table[:rows, :columns] = A
    table[:rows, columns:columns + rows] = np.eye(rows)
    table[:rows, -1] = b
    table[-1, :columns] = -c
    basis = list(range(columns, columns + rows))
    iterations, history, status = _solve_tableau(
        table, basis, eps, max_iter, 0
    )
    _raise_for_status(status)
    solution = _read_solution(table, basis, columns, eps)
    return {
        "x": solution,
        "value": float(c @ solution),
        "iterations": iterations,
        "history": history,
        "status": SimplexStatus.OPTIMAL.value,
        "phase_one_iterations": 0,
    }


def _two_phase_simplex(c, A, b, senses, eps, max_iter):
    rows, columns = A.shape
    normalized = []
    for i in range(rows):
        row = np.array(A[i], dtype=float)
        rhs = float(b[i])
        sense = senses[i]
        if rhs < -eps:
            row *= -1
            rhs = -rhs
            sense = _SENSE_FLIP[sense]
        normalized.append((row, max(rhs, 0.0), sense))

    slack_of = {}
    surplus_of = {}
    artificial_of = {}
    cursor = columns
    for i, (_, _, sense) in enumerate(normalized):
        if sense == "<=":
            slack_of[i] = cursor
            cursor += 1
        elif sense == ">=":
            surplus_of[i] = cursor
            cursor += 1
            artificial_of[i] = cursor
            cursor += 1
        elif sense == "=":
            artificial_of[i] = cursor
            cursor += 1
        else:
            raise InvalidInputError(f"Unsupported constraint sense: {sense}")

    width = cursor
    table = np.zeros((rows + 1, width + 1))
    basis = [0] * rows
    for i, (row, rhs, sense) in enumerate(normalized):
        table[i, :columns] = row
        table[i, -1] = rhs
        if sense == "<=":
            table[i, slack_of[i]] = 1
            basis[i] = slack_of[i]
        elif sense == ">=":
            table[i, surplus_of[i]] = -1
            table[i, artificial_of[i]] = 1
            basis[i] = artificial_of[i]
        else:
            table[i, artificial_of[i]] = 1
            basis[i] = artificial_of[i]

    # Phase I maximizes the negative sum of artificial variables.
    for artificial in artificial_of.values():
        table[-1, artificial] = 1
    for i, artificial in artificial_of.items():
        table[-1] -= table[-1, artificial] * table[i]

    iterations, _, status = _solve_tableau(table, basis, eps, max_iter, 0)
    _raise_for_status(status)
    phase_one = iterations
    feasibility_tolerance = max(eps, 1e-8)
    if table[-1, -1] < -feasibility_tolerance:
        raise InfeasibleError()

    artificials = set(artificial_of.values())
    keep_rows = []
    for i in range(rows):
        if basis[i] not in artificials:
            keep_rows.append(i)
            continue
        if abs(table[i, -1]) > feasibility_tolerance:
            raise InfeasibleError()
        replacement = None
        for column in range(width):
            if column in artificials or abs(table[i, column]) <= eps:
                continue
            replacement = column
            break
        if replacement is None:
            continue
        _pivot(table, basis, i, replacement)
        keep_rows.append(i)

    keep_columns = [column for column in range(width) if column not in artificials]
    reduced = table[np.ix_(keep_rows + [rows], keep_columns + [width])].copy()
    column_map = {old: new for new, old in enumerate(keep_columns)}
    reduced_basis = [column_map[basis[i]] for i in keep_rows]
    if not keep_rows:
        # Every constraint was redundant. With x >= 0 the problem is unbounded
        # when any structural coefficient is positive.
        if np.any(np.asarray(c, dtype=float) > eps):
            raise UnboundedError()
        solution = np.zeros(columns)
        return {
            "x": solution,
            "value": float(c @ solution),
            "iterations": iterations,
            "history": [0.0],
            "status": SimplexStatus.OPTIMAL.value,
            "phase_one_iterations": phase_one,
        }

    reduced[-1, :] = 0
    reduced[-1, :columns] = -c
    for i, basic in enumerate(reduced_basis):
        coefficient = reduced[-1, basic]
        if abs(coefficient) > eps:
            reduced[-1] -= coefficient * reduced[i]

    iterations, history, status = _solve_tableau(
        reduced, reduced_basis, eps, max_iter, iterations
    )
    _raise_for_status(status)
    solution = _read_solution(reduced, reduced_basis, columns, eps)
    return {
        "x": solution,
        "value": float(c @ solution),
        "iterations": iterations,
        "history": history,
        "status": SimplexStatus.OPTIMAL.value,
        "phase_one_iterations": phase_one,
    }


def _satisfies(c, A, b, senses, solution, eps):
    if np.any(solution < -eps) or not np.all(np.isfinite(solution)):
        return False
    for row, rhs, sense in zip(A, b, senses):
        value = float(np.dot(row, solution))
        if sense == "<=" and value > rhs + 1e-6:
            return False
        if sense == ">=" and value < rhs - 1e-6:
            return False
        if sense == "=" and abs(value - rhs) > 1e-6:
            return False
    return abs(float(c @ solution) - float(c @ np.maximum(solution, 0))) <= 1e-6


def simplex(c, A, b, eps=DEFAULT_EPS, max_iter=DEFAULT_MAX_ITERATIONS, senses=None):
    """
    Solve a linear program by the simplex method.

    The default form is maximization of c x subject to A x <= b and x >= 0.
    A nonnegative right-hand side with only <= constraints uses the slack basis
    directly. Any other system, including a negative right-hand side, is solved
    by a two-phase method. Phase I minimizes the sum of artificial variables.
    Phase II optimizes the original objective from a feasible basis.

    Args:
        c: Objective coefficients for a maximization problem.
        A: Constraint matrix.
        b: Right-hand side.
        eps: Tolerance for optimality and ratios.
        max_iter: Iteration budget of both phases together.
        senses: Constraint directions, each "<=", ">=" or "=".

    Returns:
        Original variables, objective value, iterations and status.

    Example:
        simplex([1, 1], [[1, 1]], [1])
    """
    c = np.array(c, dtype=float)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    if A.ndim != 2:
        raise InvalidInputError("Матрица A должна быть двумерной")
    rows, columns = A.shape
    if columns == 0 or rows == 0:
        raise InvalidInputError("Пустая задача")
    if len(c) != columns or len(b) != rows:
        raise InvalidInputError("Размеры данных не совпадают")
    if not (
        np.all(np.isfinite(c))
        and np.all(np.isfinite(A))
        and np.all(np.isfinite(b))
    ):
        raise InvalidInputError("Все значения должны быть конечными")
    if type(max_iter) is not int or max_iter <= 0:
        raise InvalidInputError("Лимит итераций должен быть положительным")
    if senses is None:
        senses = ["<="] * rows
    if len(senses) != rows or any(sense not in _SENSE_FLIP for sense in senses):
        raise InvalidInputError("Некорректный тип ограничения")

    if all(sense == "<=" for sense in senses) and np.all(b >= -eps):
        result = _slack_basis_simplex(c, A, np.maximum(b, 0), eps, max_iter)
    else:
        result = _two_phase_simplex(c, A, b, senses, eps, max_iter)
    if not _satisfies(c, A, b, senses, result["x"], eps):
        raise NumericalError("Решение не удовлетворяет ограничениям")
    return result


def check_plan(data, menu, stocks, portions):
    """
    Check a production plan against menu, kitchen and stock limits.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        stocks: Available kilograms by product id.
        portions: Portions aligned with menu.

    Returns:
        True when the plan is feasible for those limits.
    """
    settings = data["settings"]
    if len(menu) != len(portions):
        return False
    if len(menu) > settings["menu_limit"]:
        return False
    if len(set(menu)) != len(menu):
        return False
    portions = np.array(portions, dtype=float)
    if not np.all(np.isfinite(portions)):
        return False
    if np.any(portions < -QUANTITY_TOLERANCE):
        return False
    if np.any(np.abs(portions - np.round(portions)) > QUANTITY_TOLERANCE):
        return False
    if np.sum(portions) > settings["kitchen_capacity"] + QUANTITY_TOLERANCE:
        return False
    used = recipe_matrix(data, menu) @ portions
    stock_vector = np.array([
        stocks[product["id"]] for product in data["products"]
    ])
    return bool(np.all(used <= stock_vector + QUANTITY_TOLERANCE))


def expected_revenue(data, menu, portions, scenarios=None):
    """
    Expected sales revenue over the demand distribution.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        portions: Prepared portions aligned with menu.
        scenarios: Demand scenarios. Price is not part of this expectation.

    Returns:
        Expected revenue in rubles. This is not revenue at mean demand.
    """
    if not menu:
        return 0.0
    dishes = get_dishes(data)
    if scenarios is None:
        scenarios = data["demand_scenarios"]
    prices = np.array([dishes[dish_id]["price"] for dish_id in menu])
    revenue = 0.0
    for scenario in scenarios:
        sold = np.minimum(portions, scenario_demand(data, menu, scenario))
        revenue += scenario["probability"] * float(np.dot(prices, sold))
    return float(revenue)


def remaining_stocks(data, menu, stocks, portions):
    """
    Stock left after cooking.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        stocks: Available kilograms by product id.
        portions: Prepared portions aligned with menu.

    Returns:
        Nonnegative leftover kilograms by product id.
    """
    used = recipe_matrix(data, menu) @ np.array(portions, dtype=float)
    return {
        product["id"]: max(0.0, stocks[product["id"]] - used[i])
        for i, product in enumerate(data["products"])
    }


def holding_cost(data, stocks):
    """
    Storage cost of a stock vector.

    Args:
        data: Restaurant configuration.
        stocks: Kilograms by product id.

    Returns:
        Rubles charged for keeping the stock for one day.
    """
    return sum(
        product["holding_cost"] * stocks[product["id"]]
        for product in data["products"]
    )


def plan_value(data, menu, stocks, portions, scenarios=None):
    """
    Expected revenue minus storage of the closing stock.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        stocks: Available kilograms by product id.
        portions: Prepared portions aligned with menu.
        scenarios: Demand scenarios.

    Returns:
        Value of the production subproblem, excluding purchases and fixed costs.
    """
    revenue = expected_revenue(data, menu, portions, scenarios)
    remaining = remaining_stocks(data, menu, stocks, portions)
    return revenue - holding_cost(data, remaining)


def _neighbors(portions):
    candidates = []
    count = len(portions)
    for index in range(count):
        if portions[index] > 0:
            decreased = portions.copy()
            decreased[index] -= 1
            candidates.append(decreased)
        increased = portions.copy()
        increased[index] += 1
        candidates.append(increased)
    for source in range(count):
        if portions[source] == 0:
            continue
        for target in range(count):
            if source == target:
                continue
            swapped = portions.copy()
            swapped[source] -= 1
            swapped[target] += 1
            candidates.append(swapped)
    return candidates


def improve_integer_plan(
    data,
    menu,
    stocks,
    portions,
    scenarios,
    available_for_holding,
    move_limit=INTEGER_MOVE_LIMIT,
):
    """
    Restore feasibility and improve an integer production plan locally.

    The neighborhood is one added portion, one removed portion, or a swap of
    one portion between two dishes. This is a heuristic. A zero gap to the
    linear relaxation is the only optimality certificate produced here.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        stocks: Available kilograms by product id.
        portions: Starting integer plan.
        scenarios: Demand scenarios.
        available_for_holding: Storage budget, or infinity when it is absent.
        move_limit: Maximum improving moves after feasibility is restored.

    Returns:
        Improved integer vector, or None when no feasible plan was found.
    """
    matrix = recipe_matrix(data, menu)
    stock_vector = np.array([
        stocks[product["id"]] for product in data["products"]
    ])
    holding_rates = np.array([
        product["holding_cost"] for product in data["products"]
    ])
    savings = holding_rates @ matrix
    base_holding = float(holding_rates @ stock_vector)
    capacity = data["settings"]["kitchen_capacity"]
    objective_cache = {}

    def violation(candidate):
        if np.any(candidate < 0):
            return 1e9
        score = max(0, int(np.sum(candidate)) - capacity)
        excess = matrix @ candidate - stock_vector
        score += float(np.sum(np.maximum(excess, 0)))
        if math.isfinite(available_for_holding):
            holding = base_holding - float(savings @ candidate)
            score += max(0.0, holding - available_for_holding)
        return score

    def feasible(candidate):
        return (
            violation(candidate) <= MONEY_TOLERANCE
            and check_plan(data, menu, stocks, candidate)
        )

    def objective(candidate):
        key = tuple(int(value) for value in candidate)
        if key not in objective_cache:
            objective_cache[key] = plan_value(
                data, menu, stocks, candidate, scenarios
            )
        return objective_cache[key]

    current = np.array(portions, dtype=int)
    for _ in range(INTEGER_RESTORATION_LIMIT):
        if feasible(current):
            break
        current_violation = violation(current)
        replacement = None
        best_violation = current_violation
        for candidate in _neighbors(current):
            candidate_violation = violation(candidate)
            if candidate_violation < best_violation - 1e-9:
                best_violation = candidate_violation
                replacement = candidate
        if replacement is None:
            break
        current = replacement
    if not feasible(current):
        return None

    for _ in range(move_limit):
        best_value = objective(current)
        replacement = None
        for candidate in _neighbors(current):
            if not feasible(candidate):
                continue
            value = objective(candidate)
            if value > best_value + 1e-8:
                best_value = value
                replacement = candidate
        if replacement is None:
            break
        current = replacement
    return current


def _integer_starts(continuous):
    floor_plan = np.floor(continuous + 1e-9).astype(int)
    ceil_plan = np.ceil(continuous - 1e-9).astype(int)
    rounded = np.floor(continuous + 0.5 + 1e-9).astype(int)
    starts = [floor_plan, rounded, ceil_plan]
    unique = []
    seen = set()
    for start in starts:
        key = tuple(int(value) for value in start)
        if key not in seen:
            seen.add(key)
            unique.append(start)
    return unique


def optimize_production(
    data,
    menu,
    stocks,
    available_for_holding=None,
    scenarios=None,
):
    """
    Choose portions for a fixed menu.

    Expected revenue is linearized by sales variables for every demand
    scenario. The storage budget is a constraint of the linear program:

    sum_i h_i (S_i - sum_j a_ij x_j) <= B_h.

    The continuous optimum is then turned into an integer plan by local
    search. If the gap to the relaxation is not zero, the integer plan is
    heuristic. Failure to find an integer plan is not a proof of infeasibility.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers, without duplicates.
        stocks: Kilograms available after purchasing.
        available_for_holding: Rubles left for storage. None means no limit.
        scenarios: Demand scenarios used in the expectation.

    Returns:
        Portions, expected revenue, storage cost, relaxation value and gap.
    """
    if scenarios is None:
        scenarios = data["demand_scenarios"]
    if len(menu) > data["settings"]["menu_limit"]:
        raise InvalidInputError("Превышен размер меню")
    if len(set(menu)) != len(menu):
        raise InvalidInputError("В меню есть повторяющиеся блюда")
    if available_for_holding is None:
        available_for_holding = float("inf")
    if (
        isinstance(available_for_holding, bool)
        or not isinstance(available_for_holding, (int, float))
        or math.isnan(available_for_holding)
        or available_for_holding < 0
    ):
        raise InvalidInputError("Недостаточно средств на обязательные расходы")
    for product in data["products"]:
        amount = stocks[product["id"]]
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or amount < 0
        ):
            raise InvalidInputError("Некорректные запасы")

    if not menu:
        cost = holding_cost(data, stocks)
        if cost > available_for_holding + MONEY_TOLERANCE:
            raise InfeasibleError("Недостаточно средств на хранение")
        return {
            "portions": {},
            "expected_revenue": 0.0,
            "holding_cost": cost,
            "value": -cost,
            "iterations": 0,
            "simplex_seconds": 0.0,
            "history": [0.0],
            "remaining_stocks": stocks.copy(),
            "status": SimplexStatus.OPTIMAL.value,
            "lp_value": -cost,
            "integer_value": -cost,
            "gap_percent": 0.0,
        }

    dishes = get_dishes(data)
    dish_count = len(menu)
    scenario_count = len(scenarios)
    matrix = recipe_matrix(data, menu)
    stock_vector = np.array([
        stocks[product["id"]] for product in data["products"]
    ])
    prices = np.array([dishes[dish_id]["price"] for dish_id in menu])
    holding_rates = np.array([
        product["holding_cost"] for product in data["products"]
    ])
    variable_count = dish_count + dish_count * scenario_count
    objective = np.zeros(variable_count)
    objective[:dish_count] = holding_rates @ matrix
    for scenario_index, scenario in enumerate(scenarios):
        start = dish_count + scenario_index * dish_count
        objective[start:start + dish_count] = scenario["probability"] * prices

    constraints = []
    rhs = []
    for ingredient in range(len(stock_vector)):
        row = np.zeros(variable_count)
        row[:dish_count] = matrix[ingredient]
        constraints.append(row)
        rhs.append(stock_vector[ingredient])

    capacity = np.zeros(variable_count)
    capacity[:dish_count] = 1
    constraints.append(capacity)
    rhs.append(data["settings"]["kitchen_capacity"])

    for scenario_index, scenario in enumerate(scenarios):
        demand = scenario_demand(data, menu, scenario)
        for dish_index in range(dish_count):
            sales_index = dish_count + scenario_index * dish_count + dish_index
            cooked_limit = np.zeros(variable_count)
            cooked_limit[sales_index] = 1
            cooked_limit[dish_index] = -1
            constraints.append(cooked_limit)
            rhs.append(0)
            demand_limit = np.zeros(variable_count)
            demand_limit[sales_index] = 1
            constraints.append(demand_limit)
            rhs.append(demand[dish_index])

    base_holding = float(holding_rates @ stock_vector)
    if math.isfinite(available_for_holding):
        # -sum_j (h·a)_j x_j <= B_h - h·S. The right-hand side may be negative.
        storage_limit = np.zeros(variable_count)
        storage_limit[:dish_count] = -(holding_rates @ matrix)
        constraints.append(storage_limit)
        rhs.append(available_for_holding - base_holding)

    started = time.perf_counter()
    relaxed = simplex(objective, constraints, rhs)
    simplex_seconds = time.perf_counter() - started
    continuous = relaxed["x"][:dish_count]
    relaxation_value = float(relaxed["value"] - base_holding)

    best_portions = None
    best_value = None
    for start in _integer_starts(continuous):
        improved = improve_integer_plan(
            data,
            menu,
            stocks,
            start,
            scenarios,
            available_for_holding,
        )
        if improved is None:
            continue
        value = plan_value(data, menu, stocks, improved, scenarios)
        if best_value is None or value > best_value + 1e-8:
            best_value = value
            best_portions = improved
    if best_portions is None:
        raise IntegerNotFoundError(
            "Не найдено допустимое целочисленное решение "
            "в пределах вычислительного бюджета"
        )

    remaining = remaining_stocks(data, menu, stocks, best_portions)
    revenue = expected_revenue(data, menu, best_portions, scenarios)
    cost = holding_cost(data, remaining)
    integer_value = revenue - cost
    gap = relaxation_value - integer_value
    if gap < -GAP_TOLERANCE:
        raise NumericalError(
            "Целочисленное решение превышает непрерывную релаксацию"
        )
    gap = max(0.0, gap)
    gap_percent = gap / max(abs(relaxation_value), DEFAULT_EPS) * 100
    status = (
        SimplexStatus.OPTIMAL.value
        if gap <= GAP_TOLERANCE
        else "heuristic"
    )
    return {
        "portions": {
            dish_id: int(best_portions[index])
            for index, dish_id in enumerate(menu)
        },
        "expected_revenue": revenue,
        "holding_cost": cost,
        "value": integer_value,
        "iterations": relaxed["iterations"],
        "simplex_seconds": simplex_seconds,
        "history": relaxed["history"],
        "remaining_stocks": remaining,
        "status": status,
        "lp_value": relaxation_value,
        "integer_value": integer_value,
        "gap_percent": gap_percent,
    }


if __name__ == "__main__":
    result = simplex(
        [450, 390],
        [
            [0.15, 0.15],
            [0.12, 0],
            [0, 0.12],
            [1, 0],
            [0, 1],
        ],
        [3, 3, 3, 25, 22],
    )
    print("Оптимальное решение:", result["x"])
    print("Значение функции:", result["value"])
    print("Количество итераций:", result["iterations"])
