import math
from functools import lru_cache

from models import GRAMS_PER_KILOGRAM


COST_TOLERANCE = 1e-9


def to_grams(amount):
    """
    Convert kilograms to integer grams.

    Args:
        amount: Quantity in kilograms.

    Returns:
        Nearest integer number of grams.
    """
    return round(amount * GRAMS_PER_KILOGRAM)


def _better(shortage, cost, best_shortage, best_cost):
    if shortage != best_shortage:
        return shortage < best_shortage
    return cost < best_cost - COST_TOLERANCE


def optimize_product_purchases(
    initial_stock,
    demands,
    prices,
    holding_cost,
    max_stock,
    purchase_step=0.5,
    shortage_penalty=None,
):
    """
    Optimal purchase plan for one ingredient by dynamic programming.

    When shortage_penalty is None, the criterion is lexicographic:
    minimize total unmet forecast, then minimize purchase and holding cost.
    A numeric penalty is rubles per kilogram of unmet forecast and is used
    only inside this subproblem. It is not subtracted from restaurant profit.

    The terminal value is zero. Closing stock has no salvage value; its
    holding cost is already charged on the transition into the next state.

    Args:
        initial_stock: Stock before the first decision, kilograms.
        demands: Forecast consumption for each remaining day.
        prices: Purchase price for each remaining day.
        holding_cost: Rubles per kilogram stored to the next day.
        max_stock: Warehouse capacity in kilograms.
        purchase_step: Purchase quantum in kilograms.
        shortage_penalty: None for lexicographic comparison, otherwise
            rubles per kilogram of forecast shortage.

    Returns:
        Plan, monetary cost, total shortage and the number of DP states.
    """
    if len(demands) != len(prices) or not demands:
        raise ValueError("Некорректные данные по дням")

    values = [
        initial_stock,
        holding_cost,
        max_stock,
        purchase_step,
        *demands,
        *prices,
    ]
    if shortage_penalty is not None:
        values.append(shortage_penalty)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Некорректные параметры закупок")
    if purchase_step <= 0:
        raise ValueError("Шаг закупки должен быть положительным")
    if initial_stock > max_stock:
        raise ValueError("Превышена вместимость склада")
    if any(price <= 0 for price in prices):
        raise ValueError("Цена должна быть положительной")

    days = len(demands)
    initial_grams = to_grams(initial_stock)
    max_grams = to_grams(max_stock)
    step = to_grams(purchase_step)
    if step <= 0:
        raise ValueError("Слишком маленький шаг закупки")
    demand_grams = [to_grams(demand) for demand in demands]
    decisions = {}

    @lru_cache(maxsize=None)
    def value(day, stock):
        if day == days:
            return (0, 0.0)

        demand = demand_grams[day]
        price = prices[day]
        best = None
        max_packages = (max_grams - stock) // step
        for packages in range(max_packages + 1):
            purchase = packages * step
            available = stock + purchase
            covered = min(available, demand)
            shortage = demand - covered
            remaining = available - covered
            purchase_cost = purchase / GRAMS_PER_KILOGRAM * price
            storage_cost = remaining / GRAMS_PER_KILOGRAM * holding_cost
            future_shortage, future_cost = value(day + 1, remaining)
            total_shortage = shortage + future_shortage
            monetary = purchase_cost + storage_cost + future_cost
            if shortage_penalty is None:
                rank = (total_shortage, monetary, purchase)
            else:
                objective = monetary + shortage_penalty * (
                    total_shortage / GRAMS_PER_KILOGRAM
                )
                rank = (0, objective, purchase)
            if best is None or _better(rank[0], rank[1], best[0], best[1]):
                best = rank
                decisions[(day, stock)] = purchase
        purchase = decisions[(day, stock)]
        available = stock + purchase
        covered = min(available, demand)
        remaining = available - covered
        future_shortage, future_cost = value(day + 1, remaining)
        monetary = (
            purchase / GRAMS_PER_KILOGRAM * price
            + remaining / GRAMS_PER_KILOGRAM * holding_cost
            + future_cost
        )
        return ((demand - covered) + future_shortage, monetary)

    total_shortage, minimum_cost = value(0, initial_grams)
    plan = []
    stock = initial_grams
    for day in range(days):
        purchase = decisions[(day, stock)]
        demand = demand_grams[day]
        available = stock + purchase
        covered = min(available, demand)
        remaining = available - covered
        purchase_cost = purchase / GRAMS_PER_KILOGRAM * prices[day]
        storage_cost = remaining / GRAMS_PER_KILOGRAM * holding_cost
        plan.append({
            "day": day + 1,
            "initial_stock": stock / GRAMS_PER_KILOGRAM,
            "purchase": purchase / GRAMS_PER_KILOGRAM,
            "demand": demand / GRAMS_PER_KILOGRAM,
            "covered": covered / GRAMS_PER_KILOGRAM,
            "shortage": (demand - covered) / GRAMS_PER_KILOGRAM,
            "remaining_stock": remaining / GRAMS_PER_KILOGRAM,
            "purchase_cost": purchase_cost,
            "holding_cost": storage_cost,
            "total_cost": purchase_cost + storage_cost,
        })
        stock = remaining

    return {
        "plan": plan,
        "total_cost": minimum_cost,
        "total_shortage": total_shortage / GRAMS_PER_KILOGRAM,
        "states": value.cache_info().currsize,
    }


def forecast_consumption(data, portions):
    """
    Convert a portion plan into ingredient consumption.

    Args:
        data: Restaurant configuration.
        portions: Portions by dish id.

    Returns:
        Kilograms required of each product.
    """
    consumption = {product["id"]: 0.0 for product in data["products"]}
    for dish in data["dishes"]:
        count = portions.get(dish["id"], 0)
        for product_id, amount in dish["recipe"].items():
            consumption[product_id] += count * amount
    return consumption


def _shortage_penalty(data):
    policy = data["settings"].get("shortage_policy", "lexicographic")
    if policy == "lexicographic":
        return None
    return float(policy)


def optimize_purchases(data, state, forecast, price_forecast):
    """
    Solve an independent Bellman problem for every product.

    Args:
        data: Restaurant configuration.
        state: Restaurant state with current stocks.
        forecast: Consumption by product for each remaining day.
        price_forecast: Purchase prices by product for each remaining day.

    Returns:
        Per-product plans and today's purchase proposal.
        The shared budget is not enforced here.
    """
    penalty = _shortage_penalty(data)
    results = {}
    for product in data["products"]:
        product_id = product["id"]
        result = optimize_product_purchases(
            initial_stock=state["stocks"][product_id],
            demands=[day.get(product_id, 0) for day in forecast],
            prices=[day[product_id] for day in price_forecast],
            holding_cost=product["holding_cost"],
            max_stock=product["max_stock"],
            purchase_step=data["settings"]["purchase_step"],
            shortage_penalty=penalty,
        )
        results[product_id] = result

    return {
        "products": results,
        "today": {
            product_id: result["plan"][0]["purchase"]
            for product_id, result in results.items()
        },
        "today_cost": sum(
            result["plan"][0]["purchase_cost"] for result in results.values()
        ),
        "total_cost": sum(result["total_cost"] for result in results.values()),
        "total_shortage": sum(
            result["total_shortage"] for result in results.values()
        ),
        "states": sum(result["states"] for result in results.values()),
    }


if __name__ == "__main__":
    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 200, 300],
        holding_cost=10,
        max_stock=10,
        purchase_step=1,
    )
    print("Оптимальный план закупок:\n")
    for day in result["plan"]:
        print(
            f"День {day['day']}: "
            f"закупка {day['purchase']} кг, "
            f"остаток {day['remaining_stock']} кг, "
            f"расходы {day['total_cost']:.2f} руб."
        )
    print("\nОбщие расходы:", result["total_cost"], "руб.")
    print("Количество состояний:", result["states"])
