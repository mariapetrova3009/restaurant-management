"""Independent checks for the first day and the automatic week.

Purchases and the menu come from the game solver. Production plans are then
enumerated without the simplex method. Menu enumeration uses the same
evaluation function as annealing, with purchases held fixed.
"""

import math
import statistics
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from annealing import enumerate_menus, optimize_menu
from game import RestaurantGame
from models import (
    daily_profit,
    expected_price_multiplier,
    get_dishes,
    scenario_multiplier,
)
from solver import build_consumption_forecast, solve_day


FIGURES = Path(__file__).resolve().parents[2] / "docs" / "figures"
NODE_LIMIT = 8_000_000
GRAMS = 1000


def _grams(amount):
    return int(round(amount * GRAMS))


def _demand(dish, scenario, scale=1.0):
    return math.floor(
        dish["demand"] * scenario_multiplier(scenario) * scale + 1e-9
    )


def _revenue_table(dish, scenarios, capacity, scale=1.0):
    table = [0.0]
    for count in range(1, capacity + 1):
        expected = 0.0
        for scenario in scenarios:
            sold = min(count, _demand(dish, scenario, scale))
            expected += scenario["probability"] * dish["price"] * sold
        table.append(expected)
    return table


def enumerate_production(
    data,
    menu,
    stocks,
    capacity,
    holding_budget,
    scale=1.0,
    incumbent=None,
    objective="expected",
):
    """
    Maximize expected revenue minus storage over integer portion vectors.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers. Purchases and this menu stay fixed.
        stocks: Kilograms available after purchasing.
        capacity: Kitchen capacity.
        holding_budget: Maximum storage cost.
        scale: Extra multiplier applied to every demand scenario.
        incumbent: Optional feasible portion list used only to prune.

    Returns:
        Best expectation plan, best maximin plan and whether the search
        finished. An unfinished search is not a proof of optimality.
    """
    dishes = [get_dishes(data)[dish_id] for dish_id in menu]
    products = data["products"]
    scenarios = data["demand_scenarios"]
    count = len(dishes)
    recipe = [
        [_grams(dish["recipe"].get(product["id"], 0)) for product in products]
        for dish in dishes
    ]
    stock = [_grams(stocks[product["id"]]) for product in products]
    rates = [product["holding_cost"] for product in products]
    save = [
        sum(rates[index] * grams / GRAMS for index, grams in enumerate(row))
        for row in recipe
    ]
    revenue = [
        _revenue_table(dish, scenarios, capacity, scale) for dish in dishes
    ]
    scenario_revenue = []
    for scenario in scenarios:
        column = []
        for dish in dishes:
            demand = _demand(dish, scenario, scale)
            column.append([
                dish["price"] * min(portions, demand)
                for portions in range(capacity + 1)
            ])
        scenario_revenue.append(column)
    initial_holding = sum(
        rate * grams / GRAMS for rate, grams in zip(rates, stock)
    )
    suffix_price = [0.0] * (count + 1)
    suffix_save = [0.0] * (count + 1)
    for index in range(count - 1, -1, -1):
        suffix_price[index] = max(dishes[index]["price"], suffix_price[index + 1])
        suffix_save[index] = max(save[index], suffix_save[index + 1])

    best_expected = None
    best_guaranteed = None
    state = {"nodes": 0, "complete": True}

    def consider(plan, revenue_value, scenario_values, holding):
        nonlocal best_expected, best_guaranteed
        if holding > holding_budget + 1e-6:
            return
        expected = revenue_value - holding
        worst = min(scenario_values) - holding
        expected_row = (plan, expected, worst, holding, revenue_value)
        guaranteed_row = (plan, worst, expected, holding, tuple(scenario_values))
        if best_expected is None or expected > best_expected[1] + 1e-6:
            best_expected = expected_row
        if best_guaranteed is None or worst > best_guaranteed[1] + 1e-6:
            best_guaranteed = guaranteed_row

    if incumbent is not None:
        used = [0] * len(products)
        feasible = sum(incumbent) <= capacity
        for dish_index, portions in enumerate(incumbent):
            for product_index, grams in enumerate(recipe[dish_index]):
                used[product_index] += portions * grams
        feasible = feasible and all(
            used[index] <= stock[index] for index in range(len(products))
        )
        if feasible:
            revenue_value = sum(
                revenue[index][portions]
                for index, portions in enumerate(incumbent)
            )
            scenario_values = [
                sum(
                    scenario_revenue[scenario_index][dish_index][portions]
                    for dish_index, portions in enumerate(incumbent)
                )
                for scenario_index in range(len(scenarios))
            ]
            leftover = initial_holding - sum(
                portions * save[index]
                for index, portions in enumerate(incumbent)
            )
            consider(tuple(incumbent), revenue_value, scenario_values, leftover)

    def rec(index, cap, left, revenue_value, saved, scenario_values, plan):
        state["nodes"] += 1
        if state["nodes"] > NODE_LIMIT:
            state["complete"] = False
            return
        if index == count:
            consider(tuple(plan), revenue_value, scenario_values, initial_holding - saved)
            return
        holding_now = initial_holding - saved
        individual = 0.0
        room = cap
        for dish_index in range(index, count):
            limit = room
            for product_index, grams in enumerate(recipe[dish_index]):
                if grams:
                    limit = min(limit, left[product_index] // grams)
            individual += revenue[dish_index][limit]
        min_holding = max(0.0, holding_now - cap * suffix_save[index])
        if objective == "expected":
            upper = revenue_value + min(cap * suffix_price[index], individual)
            upper -= min_holding
            known = -1e100 if best_expected is None else best_expected[1]
        else:
            upper = min(scenario_values) + cap * suffix_price[index] - min_holding
            known = -1e100 if best_guaranteed is None else best_guaranteed[1]
        if upper <= known + 1e-6:
            return
        limit = cap
        for product_index, grams in enumerate(recipe[index]):
            if grams:
                limit = min(limit, left[product_index] // grams)
        for portions in range(limit, -1, -1):
            if state["nodes"] > NODE_LIMIT:
                state["complete"] = False
                return
            nxt = left
            if portions:
                nxt = left.copy()
                for product_index, grams in enumerate(recipe[index]):
                    nxt[product_index] -= portions * grams
            nxt_scenarios = scenario_values
            if portions:
                nxt_scenarios = [
                    value + scenario_revenue[scenario_index][index][portions]
                    for scenario_index, value in enumerate(scenario_values)
                ]
            plan.append(portions)
            rec(
                index + 1,
                cap - portions,
                nxt,
                revenue_value + revenue[index][portions],
                saved + portions * save[index],
                nxt_scenarios,
                plan,
            )
            plan.pop()

    started = perf_counter()
    rec(0, capacity, stock, 0.0, 0.0, [0.0] * len(scenarios), [])
    elapsed = perf_counter() - started
    return {
        "expected": best_expected,
        "guaranteed": best_guaranteed,
        "nodes": state["nodes"],
        "complete": state["complete"],
        "seconds": elapsed,
    }


def _play_week(seed):
    started = perf_counter()
    game = RestaurantGame(seed=seed)
    days = []
    while not game.finished:
        opening_budget = game.state["budget"]
        prices = dict(game.current_prices)
        recommendation = game.get_recommendation()
        result = game.play_day(
            recommendation["purchases"],
            recommendation["menu"],
            recommendation["portions"],
        )
        days.append({
            "opening_budget": opening_budget,
            "prices": prices,
            "recommendation": recommendation,
            "result": result,
            "closing_stocks": dict(game.state["stocks"]),
        })
    elapsed = perf_counter() - started
    return game, days, elapsed


def _profit_of_plan(data, recommendation, scale):
    dishes = get_dishes(data)
    menu = recommendation["menu"]
    portions = recommendation["portions"]
    expected = 0.0
    for scenario in data["demand_scenarios"]:
        revenue = 0.0
        for dish_id in menu:
            sold = min(
                portions[dish_id],
                _demand(dishes[dish_id], scenario, scale),
            )
            revenue += dishes[dish_id]["price"] * sold
        expected += scenario["probability"] * revenue
    return daily_profit(
        expected,
        recommendation["purchase_cost"],
        recommendation["holding_cost"],
        data["settings"]["daily_cost"],
        recommendation["penalty"],
    )


def _reoptimize(data, state, prices, **changes):
    edited = deepcopy(data)
    for key, value in changes.items():
        if key == "budget":
            state = {**state, "budget": value}
        elif key == "kitchen_capacity":
            edited["settings"]["kitchen_capacity"] = value
        elif key == "max_stock_factor":
            for product in edited["products"]:
                reduced = product["max_stock"] * value
                current = state["stocks"][product["id"]]
                product["max_stock"] = max(current, reduced)
        elif key == "demand_factor":
            for dish in edited["dishes"]:
                dish["demand"] = max(0, math.floor(dish["demand"] * value))
        elif key == "price_factor":
            prices = {
                product_id: price * value
                for product_id, price in prices.items()
            }
        else:
            raise ValueError(key)
    result = solve_day(edited, state, prices, seed=0)
    return result


def _write_figures(days, history, sensitivity_rows, criteria):
    FIGURES.mkdir(parents=True, exist_ok=True)
    budgets = [day["result"]["budget"] for day in days]
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(budgets) + 1), budgets, marker="o")
    plt.xlabel("День")
    plt.ylabel("Бюджет, руб.")
    plt.title("Бюджет при автоматическом прохождении, seed 42")
    plt.tight_layout()
    plt.savefig(FIGURES / "week_budget.png", dpi=120)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(range(len(history)), history)
    plt.xlabel("Итерация")
    plt.ylabel("Лучшее значение, руб.")
    plt.title("Сходимость отжига в первый день")
    plt.tight_layout()
    plt.savefig(FIGURES / "annealing_first_day.png", dpi=120)
    plt.close()

    labels = [row[0] for row in sensitivity_rows]
    values = [row[1] for row in sensitivity_rows]
    plt.figure(figsize=(8, 4))
    plt.barh(labels, values)
    plt.xlabel("Ожидаемая прибыль, руб.")
    plt.title("Чувствительность первого дня")
    plt.tight_layout()
    plt.savefig(FIGURES / "sensitivity.png", dpi=120)
    plt.close()

    names = ["Ожидание:\nсредняя", "Ожидание:\nхудший спрос", "Максимин:\nсредняя", "Максимин:\nхудший спрос"]
    values = [
        criteria["expected_profit"],
        criteria["expected_worst"],
        criteria["guaranteed_expected"],
        criteria["guaranteed_profit"],
    ]
    plt.figure(figsize=(7, 4))
    plt.bar(names, values)
    plt.ylabel("Прибыль, руб.")
    plt.title("Критерии при фиксированных закупке и меню")
    plt.tight_layout()
    plt.savefig(FIGURES / "criteria_comparison.png", dpi=120)
    plt.close()


def main():
    """
    Run the first-day checks and the reproducible week.

    Returns:
        None. Prints the report and writes figures next to the documentation.
    """
    game = RestaurantGame(seed=42)
    data = game.data
    recommendation = game.get_recommendation()
    print("E[множитель цены] =", expected_price_multiplier(data))
    print("День 1, цены:", game.price_scenario["id"], game.current_prices)
    print("Закупки:", recommendation["purchases"])
    print("Стоимость закупок:", round(recommendation["purchase_cost"], 2))
    print("Меню:", recommendation["menu"])
    print("Порции:", recommendation["portions"])
    print("Ожидаемая выручка:", round(recommendation["expected_revenue"], 2))
    print("Ожидаемая прибыль:", round(recommendation["expected_profit"], 2))
    print("Хранение:", round(recommendation["holding_cost"], 2))
    print(
        "ЛП:", round(recommendation["lp_value"], 4),
        "целое:", round(recommendation["integer_value"], 4),
        "разрыв %:", round(recommendation["gap_percent"], 6),
        "статус:", recommendation["solution_status"],
    )
    print("Дефицит прогноза, кг:", recommendation["forecast_shortage"])
    forecast = build_consumption_forecast(data, game.state)
    print("Прогноз потребления, день 1, кг:", {
        key: round(value, 4) for key, value in forecast[0].items() if value
    })

    menu = recommendation["menu"]
    stocks = recommendation["stocks_after_purchase"]
    capacity = data["settings"]["kitchen_capacity"]
    holding_budget = (
        game.state["budget"]
        - recommendation["purchase_cost"]
        - data["settings"]["daily_cost"]
        - recommendation["penalty"]
    )
    incumbent = [recommendation["portions"][dish_id] for dish_id in menu]
    search = enumerate_production(
        data, menu, stocks, capacity, holding_budget,
        incumbent=incumbent, objective="expected",
    )
    print(
        "Перебор производства:",
        "узлов", search["nodes"],
        "полный" if search["complete"] else "прерван",
        f"{search['seconds']:.3f} с",
    )
    if search["expected"] is not None:
        plan, value, worst, holding, revenue = search["expected"]
        print(
            "Лучший по ожиданию план:", dict(zip(menu, plan)),
            "E[R]-H =", round(value, 4),
            "min(R)-H =", round(worst, 4),
        )
        print(
            "Совпадение с симплексной доработкой:",
            abs(value - recommendation["integer_value"]) <= 1e-4,
        )
    guaranteed_search = enumerate_production(
        data, menu, stocks, capacity, holding_budget, objective="guaranteed",
    )
    print(
        "Перебор максимина:",
        "узлов", guaranteed_search["nodes"],
        "полный" if guaranteed_search["complete"] else "прерван",
        f"{guaranteed_search['seconds']:.3f} с",
    )
    guaranteed = guaranteed_search["guaranteed"]
    if guaranteed is not None:
        plan, worst, expected, holding, revenues = guaranteed
        print(
            "Максиминный план:", dict(zip(menu, plan)),
            "min(R)-H =", round(worst, 4),
            "E[R]-H =", round(expected, 4),
            "выручка по сценариям:", tuple(round(item, 2) for item in revenues),
        )

    started = perf_counter()
    enumerated = enumerate_menus(
        data,
        stocks,
        game.state["previous_menu"],
        game.state["budget"] - recommendation["purchase_cost"] - data["settings"]["daily_cost"],
    )
    enum_seconds = perf_counter() - started
    print(
        "Перебор меню:", enumerated["evaluated"],
        "допустимых", enumerated["feasible"],
        f"{enum_seconds:.3f} с",
        "лучшее", round(enumerated["best"]["value"], 4),
        enumerated["best"]["menu"],
    )
    annealing_value = recommendation["history"][-1]
    gap = enumerated["best"]["value"] - annealing_value
    print(
        "Отжиг первого дня:", round(annealing_value, 4),
        "абсолютный разрыв", round(gap, 4),
        "относительный %",
        round(gap / max(abs(enumerated["best"]["value"]), 1e-9) * 100, 6),
    )

    seed_values = []
    unique_menus = set()
    for seed in (0, 1, 7, 42, 100, 123, 2024, 999):
        result = optimize_menu(
            data,
            stocks,
            previous_menu=game.state["previous_menu"],
            available_budget=(
                game.state["budget"]
                - recommendation["purchase_cost"]
                - data["settings"]["daily_cost"]
            ),
            seed=seed,
        )
        seed_values.append(result["value"])
        unique_menus.add(tuple(sorted(result["menu"])))
        print(
            "Отжиг seed", seed,
            round(result["value"], 4),
            "меню", result["evaluated_menus"],
            result["stop_reason"],
        )
    best_known = enumerated["best"]["value"]
    reached = sum(abs(value - best_known) <= 1e-4 for value in seed_values)
    print(
        "Отжиг по seed: лучшее", round(max(seed_values), 4),
        "худшее", round(min(seed_values), 4),
        "среднее", round(statistics.fmean(seed_values), 4),
        "ст. откл.", round(statistics.stdev(seed_values), 4),
        "достигли перебора", reached, "из", len(seed_values),
        "разных меню", len(unique_menus),
    )

    fixed_low = _profit_of_plan(data, recommendation, 0.8)
    fixed_high = _profit_of_plan(data, recommendation, 1.2)
    print("Фиксированный план, спрос 0.8:", round(fixed_low, 2))
    print("Фиксированный план, спрос 1.2:", round(fixed_high, 2))
    state = {
        "day": 1,
        "budget": game.state["budget"],
        "stocks": dict(game.state["stocks"]),
        "previous_menu": list(game.state["previous_menu"]),
    }
    prices = dict(game.current_prices)
    reopt_rows = []
    for label, changes in (
        ("база", {}),
        ("спрос x1.2", {"demand_factor": 1.2}),
        ("спрос x0.8", {"demand_factor": 0.8}),
        ("цены x1.2", {"price_factor": 1.2}),
        ("цены x0.8", {"price_factor": 0.8}),
        ("бюджет 5500", {"budget": 5500}),
        ("склад x0.5", {"max_stock_factor": 0.5}),
        ("кухня 60", {"kitchen_capacity": 60}),
    ):
        try:
            result = _reoptimize(data, state, prices, **changes)
        except (ValueError, RuntimeError) as error:
            print("Повторная оптимизация,", label, "не выполнена:", error)
            continue
        reopt_rows.append((label, result["expected_profit"], result))
        print(
            "Повторная оптимизация,", label,
            round(result["expected_profit"], 2),
            result["menu"],
            result["portions"],
            "статус", result["solution_status"],
            "дефицит", result["bellman_shortage"],
            "закупки", round(result["purchase_cost"], 2),
        )

    week_game, days, week_seconds = _play_week(42)
    print(f"Неделя: {week_seconds:.3f} с, solver_runs={week_game.solver_runs}")
    total = 0.0
    for day in days:
        result = day["result"]
        total += result["profit"]
        print(
            f"День {result['day']}: бюджет {day['opening_budget']:.2f} -> "
            f"{result['budget']:.2f}; сценарий {result['scenario']}; "
            f"закупки {day['recommendation']['purchases']}; "
            f"меню {result['menu']}; порции {result['portions']}; "
            f"E[P]={day['recommendation']['expected_profit']:.2f}; "
            f"факт {result['profit']:.2f}; продано {result['sold']}"
        )
    summary = week_game.get_summary()
    print(
        "Итог:", round(summary["total_profit"], 2),
        "бюджет", round(summary["final_budget"], 2),
        "баланс",
        abs(summary["final_budget"] - (30000 + total)) < 1e-6,
    )
    _, repeat_days, _ = _play_week(42)
    same = all(
        left["result"]["profit"] == right["result"]["profit"]
        and left["result"]["scenario"] == right["result"]["scenario"]
        and left["recommendation"]["purchases"] == right["recommendation"]["purchases"]
        and left["recommendation"]["menu"] == right["recommendation"]["menu"]
        and left["recommendation"]["portions"] == right["recommendation"]["portions"]
        for left, right in zip(days, repeat_days)
    )
    print("Повтор seed 42 совпал:", same)

    criteria = {
        "expected_profit": recommendation["expected_profit"],
        "expected_worst": None,
        "guaranteed_expected": None,
        "guaranteed_profit": None,
    }
    if search["expected"] is not None and guaranteed_search["guaranteed"] is not None:
        purchase = recommendation["purchase_cost"]
        daily = data["settings"]["daily_cost"]
        penalty = recommendation["penalty"]
        criteria["expected_profit"] = search["expected"][1] - purchase - daily - penalty
        criteria["expected_worst"] = search["expected"][2] - purchase - daily - penalty
        criteria["guaranteed_expected"] = (
            guaranteed_search["guaranteed"][2] - purchase - daily - penalty
        )
        criteria["guaranteed_profit"] = (
            guaranteed_search["guaranteed"][1] - purchase - daily - penalty
        )
        print(
            "Прибыль плана ожидания:", round(criteria["expected_profit"], 2),
            "прибыль максиминного плана в худшем сценарии:",
            round(criteria["guaranteed_profit"], 2),
        )
    sensitivity_rows = [
        ("план, спрос 0.8", fixed_low),
        ("план, спрос 1.2", fixed_high),
    ]
    sensitivity_rows.extend((label, value) for label, value, _ in reopt_rows)
    _write_figures(days, recommendation["history"], sensitivity_rows, criteria)

    log_path = FIGURES / "experiment_log.txt"
    print("Фигуры и журнал:", FIGURES)


if __name__ == "__main__":
    main()
