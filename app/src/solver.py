import math
import time

from models import (
    MONEY_TOLERANCE,
    QUANTITY_TOLERANCE,
    daily_profit,
    expected_prices,
    get_products,
    resolve_seed,
    scenario_multiplier,
)
from bellman import forecast_consumption, optimize_purchases
from annealing import evaluate_menu, menu_penalty, optimize_menu
from simplex import (
    InfeasibleError,
    IntegerNotFoundError,
    check_plan,
    holding_cost,
    remaining_stocks,
)


def build_consumption_forecast(data, state):
    """
    Forecast ingredient use without calling the optimizers.

    A dish is ranked by expected margin times expected demand. Margin uses
    expected purchase prices and is only a ranking signal: those prices are
    not subtracted again when the day's profit is calculated. The repetition
    penalty lowers the rank. Portions cannot exceed kitchen capacity or the
    number that warehouse capacity can support.

    Args:
        data: Restaurant configuration.
        state: Current restaurant state.

    Returns:
        One consumption dictionary for each remaining day.
    """
    unit_costs = expected_prices(data)
    products = get_products(data)
    previous = set(state.get("previous_menu") or [])
    penalty = data["settings"]["repeat_penalty"]
    kitchen = data["settings"]["kitchen_capacity"]
    scored = []
    for dish in data["dishes"]:
        margin = dish["price"] - sum(
            amount * unit_costs[product_id]
            for product_id, amount in dish["recipe"].items()
        )
        expected_demand = sum(
            scenario["probability"]
            * math.floor(
                dish["demand"] * scenario_multiplier(scenario) + 1e-9
            )
            for scenario in data["demand_scenarios"]
        )
        utility = margin * expected_demand
        if dish["id"] in previous:
            utility -= penalty
        max_portions = kitchen
        for product_id, amount in dish["recipe"].items():
            max_portions = min(
                max_portions,
                math.floor(products[product_id]["max_stock"] / amount + 1e-9),
            )
        if margin <= 0 or max_portions <= 0:
            continue
        scored.append((utility, expected_demand, max_portions, dish["id"]))

    scored.sort(reverse=True)
    portions = {}
    capacity = kitchen
    for _, expected_demand, max_portions, dish_id in scored:
        if len(portions) >= data["settings"]["menu_limit"] or capacity <= 0:
            break
        count = min(math.ceil(expected_demand), capacity, max_portions)
        if count <= 0:
            continue
        portions[dish_id] = count
        capacity -= count

    consumption = forecast_consumption(data, portions)
    remaining_days = data["settings"]["days"] - state["day"] + 1
    return [consumption.copy() for _ in range(remaining_days)]


def build_price_forecast(data, state, current_prices):
    """
    Use today's known prices and the expectation for later days.

    Args:
        data: Restaurant configuration.
        state: Current restaurant state.
        current_prices: Purchase prices already revealed for today.

    Returns:
        A price dictionary for each remaining day.
    """
    remaining_days = data["settings"]["days"] - state["day"] + 1
    average_prices = expected_prices(data)
    forecast = [current_prices.copy()]
    for _ in range(remaining_days - 1):
        forecast.append(average_prices.copy())
    return forecast


def calculate_purchase_cost(purchases, prices):
    """
    Cost of a purchase plan at known prices.

    Args:
        purchases: Kilograms by product id.
        prices: Rubles per kilogram by product id.

    Returns:
        Total purchase cost in rubles.
    """
    return sum(
        amount * prices[product_id]
        for product_id, amount in purchases.items()
    )


def _marginal_values(data, unit_prices):
    values = {product["id"]: 0.0 for product in data["products"]}
    for dish in data["dishes"]:
        margin = dish["price"] - sum(
            amount * unit_prices.get(product_id, 0.0)
            for product_id, amount in dish["recipe"].items()
        )
        if margin <= 0:
            continue
        for product_id, amount in dish["recipe"].items():
            values[product_id] = max(values[product_id], margin / amount)
    return values


def _path_shortage(stock, purchases, demands):
    shortage = 0.0
    current = stock
    for purchase, demand in zip(purchases, demands):
        available = current + purchase
        covered = min(available, demand)
        shortage += demand - covered
        current = available - covered
    return shortage


def adjust_purchases(data, state, purchase_result, prices, forecast):
    """
    Fit today's Bellman purchases into the shared budget.

    This is a heuristic, not an exact solution of the joint purchasing
    problem. A one-step reduction is scored by lost margin, or by the lost
    price advantage when the reduction creates no forecast shortage, divided
    by the money it frees. After the budget holds, one-step increases restore
    part of the Bellman plan when they still fit and have positive value.

    Args:
        data: Restaurant configuration.
        state: Restaurant state before purchasing.
        purchase_result: Output of optimize_purchases.
        prices: Today's known purchase prices.
        forecast: Forecast consumption by day.

    Returns:
        Purchase quantities for today.
    """
    step = data["settings"]["purchase_step"]
    products = get_products(data)
    original = dict(purchase_result["today"])
    purchases = dict(original)
    future = {
        product_id: [day["purchase"] for day in result["plan"][1:]]
        for product_id, result in purchase_result["products"].items()
    }
    demands = {
        product_id: [day.get(product_id, 0.0) for day in forecast]
        for product_id in purchases
    }
    marginal = _marginal_values(data, prices)
    future_prices = expected_prices(data)
    available_budget = state["budget"] - data["settings"]["daily_cost"]
    if available_budget < -MONEY_TOLERANCE:
        raise ValueError("Недостаточно денег на ежедневные расходы")

    def within_budget(plan):
        stocks = {
            product_id: state["stocks"][product_id] + plan.get(product_id, 0.0)
            for product_id in state["stocks"]
        }
        reserved = calculate_purchase_cost(plan, prices) + holding_cost(data, stocks)
        return reserved <= available_budget + MONEY_TOLERANCE

    def sequence(product_id, today):
        return [today, *future[product_id]]

    def loss(product_id, before_amount, after_amount):
        before = _path_shortage(
            state["stocks"][product_id],
            sequence(product_id, before_amount),
            demands[product_id],
        )
        after = _path_shortage(
            state["stocks"][product_id],
            sequence(product_id, after_amount),
            demands[product_id],
        )
        extra_shortage = after - before
        if extra_shortage > QUANTITY_TOLERANCE:
            return extra_shortage * marginal[product_id]
        return step * max(0.0, future_prices[product_id] - prices[product_id])

    while not within_budget(purchases):
        candidates = []
        for product_id, amount in purchases.items():
            if amount < step - QUANTITY_TOLERANCE:
                continue
            delta_c = step * (
                prices[product_id] + products[product_id]["holding_cost"]
            )
            delta_f = loss(product_id, amount, amount - step)
            ratio = delta_f / delta_c if delta_c > MONEY_TOLERANCE else math.inf
            candidates.append((ratio, -delta_c, product_id))
        if not candidates:
            break
        _, _, product_id = min(candidates)
        purchases[product_id] = max(0.0, purchases[product_id] - step)

    while True:
        candidates = []
        for product_id, amount in purchases.items():
            if amount >= original[product_id] - QUANTITY_TOLERANCE:
                continue
            increased = amount + step
            if (
                state["stocks"][product_id] + increased
                > products[product_id]["max_stock"] + QUANTITY_TOLERANCE
            ):
                continue
            trial = dict(purchases)
            trial[product_id] = increased
            if not within_budget(trial):
                continue
            delta_f = loss(product_id, increased, amount)
            if delta_f <= MONEY_TOLERANCE:
                continue
            delta_c = step * (
                prices[product_id] + products[product_id]["holding_cost"]
            )
            candidates.append((delta_f / delta_c, product_id))
        if not candidates:
            break
        _, product_id = max(candidates)
        purchases[product_id] += step

    for product_id in purchases:
        purchases[product_id] = max(
            0.0, round(purchases[product_id] / step) * step
        )
    return purchases


def apply_purchases(stocks, purchases):
    """
    Add purchases to the current stock.

    Args:
        stocks: Kilograms by product id.
        purchases: Kilograms purchased by product id.

    Returns:
        Stock after purchasing, before cooking.
    """
    return {
        product_id: amount + purchases.get(product_id, 0.0)
        for product_id, amount in stocks.items()
    }


def operation_costs(
    data,
    stocks,
    menu,
    portions,
    purchases,
    prices,
    previous_menu,
):
    """
    Shared cost breakdown for the optimizer, the game and experiments.

    Args:
        data: Restaurant configuration.
        stocks: Kilograms after purchasing.
        menu: Dish identifiers.
        portions: Prepared portions by dish id.
        purchases: Purchased kilograms by product id.
        prices: Today's purchase prices.
        previous_menu: Previous day's menu.

    Returns:
        Purchase, storage, penalty, fixed cost and whether the plan is feasible.
    """
    counts = [portions.get(dish_id, 0) for dish_id in menu]
    feasible = check_plan(data, menu, stocks, counts)
    if menu:
        remaining = remaining_stocks(data, menu, stocks, counts)
    else:
        remaining = dict(stocks)
    storage = holding_cost(data, remaining)
    penalty = menu_penalty(data, menu, previous_menu)
    daily_cost = data["settings"]["daily_cost"]
    purchase_cost = calculate_purchase_cost(purchases, prices)
    return {
        "purchase_cost": purchase_cost,
        "holding_cost": storage,
        "penalty": penalty,
        "daily_cost": daily_cost,
        "expenses": purchase_cost + storage + daily_cost + penalty,
        "remaining_stocks": remaining,
        "feasible": feasible,
    }


def _validate_prices(data, current_prices):
    if not isinstance(current_prices, dict):
        raise ValueError("Некорректные закупочные цены")
    for product in data["products"]:
        price = current_prices.get(product["id"])
        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not math.isfinite(price)
            or price <= 0
        ):
            raise ValueError(f"Некорректная цена продукта {product['id']}")


def _forecast_shortage(state, purchases, forecast):
    today = forecast[0]
    return {
        product_id: max(
            0.0,
            today.get(product_id, 0.0)
            - state["stocks"][product_id]
            - purchases.get(product_id, 0.0),
        )
        for product_id in state["stocks"]
    }


def solve_day(data, state, current_prices, seed=None):
    """
    Recommend purchases, a menu and portions for one day.

    Demand is not an input. Today's purchase prices are known. Future purchase
    prices enter only through their expectation. The three methods are applied
    in sequence; the combination is not a global optimum of the week.

    Args:
        data: Restaurant configuration.
        state: Restaurant state at the beginning of the day.
        current_prices: Purchase prices revealed before the decision.
        seed: Annealing seed. None uses the configuration seed. Zero is kept.

    Returns:
        Purchases, menu, portions, expected profit and algorithm statistics.
    """
    if seed is None:
        seed = resolve_seed(None, data)
    elif type(seed) is not int:
        raise ValueError("Invalid value at seed: expected an integer seed")
    _validate_prices(data, current_prices)
    if state["day"] < 1 or state["day"] > data["settings"]["days"]:
        raise ValueError("Некорректный игровой день")

    consumption_forecast = build_consumption_forecast(data, state)
    price_forecast = build_price_forecast(data, state, current_prices)
    started = time.perf_counter()
    purchase_result = optimize_purchases(
        data, state, consumption_forecast, price_forecast
    )
    bellman_seconds = time.perf_counter() - started
    purchases = adjust_purchases(
        data, state, purchase_result, current_prices, consumption_forecast
    )
    purchase_cost = calculate_purchase_cost(purchases, current_prices)
    stocks = apply_purchases(state["stocks"], purchases)
    available_budget = (
        state["budget"] - purchase_cost - data["settings"]["daily_cost"]
    )
    if available_budget < -MONEY_TOLERANCE:
        raise ValueError("Недостаточно денег на ежедневные расходы")

    started = time.perf_counter()
    try:
        menu_result = optimize_menu(
            data,
            stocks,
            previous_menu=state["previous_menu"],
            available_budget=available_budget,
            seed=seed,
        )
    except (InfeasibleError, IntegerNotFoundError):
        empty = evaluate_menu(
            data,
            [],
            stocks,
            state["previous_menu"],
            available_budget,
        )
        if empty is None:
            raise
        menu_result = {
            **empty,
            "history": [empty["value"]],
            "iterations": 0,
            "evaluated_menus": 1,
            "accepted_worse": 0,
            "final_temperature": None,
            "cache_hits": 0,
            "stop_reason": "fallback_empty_menu",
        }
    annealing_seconds = time.perf_counter() - started

    production = menu_result["production"]
    costs = operation_costs(
        data,
        stocks,
        menu_result["menu"],
        production["portions"],
        purchases,
        current_prices,
        state["previous_menu"],
    )
    if not costs["feasible"]:
        raise ValueError("Недопустимый план приготовления")
    if costs["expenses"] > state["budget"] + MONEY_TOLERANCE:
        raise ValueError("Недостаточно средств для выполнения плана")

    expected_profit = daily_profit(
        production["expected_revenue"],
        costs["purchase_cost"],
        costs["holding_cost"],
        costs["daily_cost"],
        costs["penalty"],
    )
    return {
        "purchases": purchases,
        "purchase_cost": costs["purchase_cost"],
        "stocks_after_purchase": stocks,
        "menu": menu_result["menu"],
        "portions": production["portions"],
        "expected_revenue": production["expected_revenue"],
        "expected_profit": expected_profit,
        "holding_cost": costs["holding_cost"],
        "penalty": costs["penalty"],
        "remaining_stocks": costs["remaining_stocks"],
        "forecast_shortage": _forecast_shortage(
            state, purchases, consumption_forecast
        ),
        "bellman_states": purchase_result["states"],
        "bellman_shortage": purchase_result["total_shortage"],
        "annealing_iterations": menu_result["iterations"],
        "evaluated_menus": menu_result["evaluated_menus"],
        "simplex_iterations": production["iterations"],
        "solution_status": production["status"],
        "lp_value": production["lp_value"],
        "integer_value": production["integer_value"],
        "gap_percent": production["gap_percent"],
        "algorithm_measurements": {
            "bellman": (bellman_seconds, purchase_result["total_cost"]),
            "annealing": (annealing_seconds, menu_result["value"]),
            "simplex": (
                production["simplex_seconds"],
                production["history"][-1],
            ),
        },
        "history": menu_result["history"],
    }
