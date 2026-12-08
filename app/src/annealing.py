import math
import random
from itertools import combinations

from models import DEFAULT_SEED, load_data, initial_state
from simplex import InfeasibleError, IntegerNotFoundError, optimize_production


ACCEPTANCE_EXPONENT_LIMIT = 700
INITIAL_SEARCH_ATTEMPTS = 100
_REJECTED_MENU = (InfeasibleError, IntegerNotFoundError)


def acceptance_probability(delta, temperature):
    """
    Metropolis probability for a maximization problem.

    Args:
        delta: Candidate value minus current value.
        temperature: Positive temperature.

    Returns:
        1 when the candidate is not worse, otherwise exp(delta / temperature).
    """
    if not math.isfinite(delta) or not math.isfinite(temperature):
        raise ValueError("Некорректные параметры")
    if temperature <= 0:
        raise ValueError("Температура должна быть положительной")
    if delta >= 0:
        return 1.0
    exponent = delta / temperature
    if exponent < -ACCEPTANCE_EXPONENT_LIMIT:
        return 0.0
    return math.exp(exponent)


def get_neighbor(menu, all_dishes, menu_limit, rng):
    """
    Build one neighboring menu by adding, removing or replacing a dish.

    Args:
        menu: Current dish identifiers.
        all_dishes: Identifiers that may enter the menu.
        menu_limit: Maximum menu size.
        rng: Random generator used only for this neighborhood.

    Returns:
        Sorted neighbor without duplicate dishes.
    """
    neighbor = list(menu)
    available = [dish for dish in all_dishes if dish not in neighbor]
    actions = []
    if len(neighbor) < menu_limit and available:
        actions.append("add")
    if neighbor:
        actions.append("remove")
    if neighbor and available:
        actions.append("replace")
    if not actions:
        return sorted(neighbor)

    action = rng.choice(actions)
    if action == "add":
        neighbor.append(rng.choice(available))
    elif action == "remove":
        neighbor.remove(rng.choice(neighbor))
    else:
        old_dish = rng.choice(neighbor)
        neighbor.remove(old_dish)
        neighbor.append(rng.choice(available))
    return sorted(neighbor)


def menu_penalty(data, menu, previous_menu):
    """
    Penalty for repeating dishes from the previous day.

    Args:
        data: Restaurant configuration.
        menu: Current dish identifiers.
        previous_menu: Dish identifiers served on the previous day.

    Returns:
        Rubles charged for each repeated dish.
    """
    repeated = set(menu) & set(previous_menu)
    return len(repeated) * data["settings"]["repeat_penalty"]


def evaluate_menu(
    data,
    menu,
    stocks,
    previous_menu,
    available_budget=None,
    scenarios=None,
):
    """
    Evaluate one menu by the production model.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        stocks: Kilograms available after purchasing.
        previous_menu: Previous day's menu.
        available_budget: Money left after purchases and the fixed daily cost.
        scenarios: Demand scenarios passed to production planning.

    Returns:
        Menu value, or None when this candidate is rejected.
        Rejection covers a proven infeasible plan and a heuristic that did
        not find an integer plan. Programming errors are not rejections.
    """
    penalty = menu_penalty(data, menu, previous_menu)
    if available_budget is None:
        available_for_holding = None
    else:
        available_for_holding = available_budget - penalty
        if available_for_holding < 0:
            return None
    try:
        production = optimize_production(
            data,
            list(menu),
            stocks,
            available_for_holding,
            scenarios,
        )
    except _REJECTED_MENU:
        return None
    return {
        "menu": list(menu),
        "production": production,
        "penalty": penalty,
        "value": production["value"] - penalty,
    }


def _annealing_parameter(explicit, config, key, default):
    if explicit is not None:
        return explicit
    if key in config:
        return config[key]
    return default


def annealing_parameters(
    data,
    initial_temperature=None,
    min_temperature=None,
    cooling_rate=None,
    iterations=None,
    patience=None,
):
    """
    Resolve annealing settings. Explicit arguments override the JSON file.

    Args:
        data: Restaurant configuration.
        initial_temperature: Starting temperature.
        min_temperature: Temperature that stops the search.
        cooling_rate: Geometric cooling factor.
        iterations: Maximum number of neighbor trials.
        patience: Iterations without a new incumbent before stopping.
            None disables this rule even if the caller passed nothing.

    Returns:
        Resolved temperature, cooling, iteration limit and patience.
    """
    config = data.get("settings", {}).get("annealing", {})
    initial_temperature = _annealing_parameter(
        initial_temperature, config, "initial_temperature", 1000
    )
    min_temperature = _annealing_parameter(
        min_temperature, config, "min_temperature", 1e-8
    )
    cooling_rate = _annealing_parameter(
        cooling_rate, config, "cooling_rate", 0.97
    )
    iterations = _annealing_parameter(iterations, config, "iterations", 300)
    if (
        isinstance(initial_temperature, bool)
        or not isinstance(initial_temperature, (int, float))
        or not math.isfinite(initial_temperature)
        or initial_temperature <= 0
    ):
        raise ValueError("Температура должна быть положительной")
    if (
        isinstance(min_temperature, bool)
        or not isinstance(min_temperature, (int, float))
        or not math.isfinite(min_temperature)
        or min_temperature <= 0
        or min_temperature >= initial_temperature
    ):
        raise ValueError("Некорректная минимальная температура")
    if (
        isinstance(cooling_rate, bool)
        or not isinstance(cooling_rate, (int, float))
        or not 0 < cooling_rate < 1
    ):
        raise ValueError("Коэффициент охлаждения должен быть между 0 и 1")
    if type(iterations) is not int or iterations <= 0:
        raise ValueError("Количество итераций должно быть положительным")
    if patience is None:
        patience = config.get("patience")
    if patience is not None and (type(patience) is not int or patience <= 0):
        raise ValueError("Лимит итераций без улучшения должен быть положительным")
    return (
        float(initial_temperature),
        float(min_temperature),
        float(cooling_rate),
        iterations,
        patience,
    )


def optimize_menu(
    data,
    stocks,
    previous_menu=None,
    available_budget=None,
    scenarios=None,
    initial_temperature=None,
    min_temperature=None,
    cooling_rate=None,
    iterations=None,
    patience=None,
    seed=None,
):
    """
    Search for a menu by simulated annealing.

    The incumbent is stored separately from the current solution, so accepting
    a worse neighbor does not discard the best menu. An infeasible neighbor is
    skipped. The same seed and state reproduce the search.

    Args:
        data: Restaurant configuration.
        stocks: Kilograms available after purchasing.
        previous_menu: Previous day's menu.
        available_budget: Money left for storage and the repetition penalty.
        scenarios: Demand scenarios.
        initial_temperature: Starting temperature. None reads the configuration.
        min_temperature: Lower temperature bound.
        cooling_rate: Geometric cooling factor.
        iterations: Maximum neighbor trials.
        patience: Stop after this many trials without a new incumbent.
        seed: Generator seed. None uses settings.seed. Zero is a valid seed.

    Returns:
        Best evaluated menu and search statistics. This is not a proof of
        the global optimum.
    """
    (
        initial_temperature,
        min_temperature,
        cooling_rate,
        iteration_limit,
        patience,
    ) = annealing_parameters(
        data,
        initial_temperature,
        min_temperature,
        cooling_rate,
        iterations,
        patience,
    )
    if seed is None:
        seed = data.get("settings", {}).get("seed", DEFAULT_SEED)
    if type(seed) is not int:
        raise ValueError("Invalid value at seed: expected an integer seed")
    if previous_menu is None:
        previous_menu = []

    rng = random.Random(seed)
    all_dishes = [dish["id"] for dish in data["dishes"]]
    menu_limit = data["settings"]["menu_limit"]
    cache = {}
    cache_hits = 0

    def evaluate(menu):
        nonlocal cache_hits
        key = tuple(menu)
        if key in cache:
            cache_hits += 1
            return cache[key]
        cache[key] = evaluate_menu(
            data,
            list(key),
            stocks,
            previous_menu,
            available_budget,
            scenarios,
        )
        return cache[key]

    current_menu = sorted(rng.sample(all_dishes, min(menu_limit, len(all_dishes))))
    current_result = evaluate(current_menu)
    if current_result is None:
        for _ in range(INITIAL_SEARCH_ATTEMPTS):
            menu_size = rng.randint(0, min(menu_limit, len(all_dishes)))
            current_menu = sorted(rng.sample(all_dishes, menu_size))
            current_result = evaluate(current_menu)
            if current_result is not None:
                break
    if current_result is None:
        raise IntegerNotFoundError(
            "Не найдено допустимое начальное меню в пределах числа попыток"
        )

    best_result = current_result
    temperature = initial_temperature
    history = [best_result["value"]]
    accepted_worse = 0
    idle = 0
    performed = 0
    stop_reason = "iteration_limit"

    for _ in range(iteration_limit):
        if temperature < min_temperature:
            stop_reason = "min_temperature"
            break
        neighbor_menu = get_neighbor(
            current_result["menu"], all_dishes, menu_limit, rng
        )
        neighbor_result = evaluate(neighbor_menu)
        performed += 1
        improved = False
        if neighbor_result is not None:
            delta = neighbor_result["value"] - current_result["value"]
            probability = acceptance_probability(delta, temperature)
            accepted = probability >= 1 or rng.random() < probability
            if accepted:
                current_result = neighbor_result
                if delta < 0:
                    accepted_worse += 1
                if current_result["value"] > best_result["value"]:
                    best_result = current_result
                    improved = True
        if improved:
            idle = 0
        else:
            idle += 1
        history.append(best_result["value"])
        temperature *= cooling_rate
        if patience is not None and idle >= patience:
            stop_reason = "patience"
            break

    return {
        "menu": best_result["menu"],
        "production": best_result["production"],
        "penalty": best_result["penalty"],
        "value": best_result["value"],
        "history": history,
        "iterations": performed,
        "evaluated_menus": len(cache),
        "accepted_worse": accepted_worse,
        "final_temperature": temperature,
        "cache_hits": cache_hits,
        "stop_reason": stop_reason,
    }


def enumerate_menus(
    data,
    stocks,
    previous_menu=None,
    available_budget=None,
    scenarios=None,
    include_empty=True,
):
    """
    Evaluate every menu whose size is within the configured limit.

    Args:
        data: Restaurant configuration.
        stocks: Kilograms available after purchasing.
        previous_menu: Previous day's menu.
        available_budget: Money left for storage and the repetition penalty.
        scenarios: Demand scenarios.
        include_empty: Include the empty menu. For eight dishes and a limit
            of four, including the empty menu gives 163 combinations.

    Returns:
        The best value of the same evaluation function used by annealing.
        The maximum is exact for that function. It is not a certificate of
        the original integer problem when production planning is heuristic.
    """
    if previous_menu is None:
        previous_menu = []
    dishes = [dish["id"] for dish in data["dishes"]]
    limit = min(data["settings"]["menu_limit"], len(dishes))
    best = None
    feasible = 0
    evaluated = 0
    smallest = 0 if include_empty else 1
    for size in range(smallest, limit + 1):
        for combo in combinations(dishes, size):
            evaluated += 1
            result = evaluate_menu(
                data,
                list(combo),
                stocks,
                previous_menu,
                available_budget,
                scenarios,
            )
            if result is None:
                continue
            feasible += 1
            if best is None or result["value"] > best["value"] + 1e-9:
                best = result
    return {
        "best": best,
        "evaluated": evaluated,
        "feasible": feasible,
    }


if __name__ == "__main__":
    data = load_data()
    state = initial_state(data)
    result = optimize_menu(data, state["stocks"])
    print("Лучшее найденное меню:")
    for dish in data["dishes"]:
        if dish["id"] in result["menu"]:
            print(dish["name"])
    print("\nЗначение целевой функции:", round(result["value"], 2))
    print("Рассмотрено вариантов меню:", result["evaluated_menus"])
    print("Принято ухудшающих решений:", result["accepted_worse"])
