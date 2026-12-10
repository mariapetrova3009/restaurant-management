import sys
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from models import load_data, initial_state
from solver import solve_day
from simplex import check_plan


def test_solver():

    data = load_data()

    state = initial_state(data)

    prices = {
        product["id"]: product["price"]
        for product in data["products"]
    }

    result = solve_day(
        data,
        state,
        prices
    )

    assert len(result["menu"]) <= 4

    assert result["purchase_cost"] >= 0

    assert result["bellman_states"] > 0

    assert result["annealing_iterations"] > 0

    assert result["simplex_iterations"] >= 0


def test_solver_budget():

    data = load_data()

    state = initial_state(data)

    prices = {
        product["id"]: product["price"]
        for product in data["products"]
    }

    result = solve_day(
        data,
        state,
        prices
    )

    expenses = (
        result["purchase_cost"]
        + result["holding_cost"]
        + result["penalty"]
        + data["settings"]["daily_cost"]
    )

    assert expenses <= state["budget"] + 1e-8


def test_solver_production():

    data = load_data()

    state = initial_state(data)

    prices = {
        product["id"]: product["price"]
        for product in data["products"]
    }

    result = solve_day(
        data,
        state,
        prices
    )

    portions = [
        result["portions"][dish_id]
        for dish_id in result["menu"]
    ]

    assert check_plan(
        data,
        result["menu"],
        result["stocks_after_purchase"],
        portions
    )


def test_expected_profit():

    data = load_data()

    state = initial_state(data)

    prices = {
        product["id"]: product["price"]
        for product in data["products"]
    }

    result = solve_day(data, state, prices)

    expected = (
        result["expected_revenue"]
        - result["purchase_cost"]
        - result["holding_cost"]
        - result["penalty"]
        - data["settings"]["daily_cost"]
    )

    assert result["expected_profit"] == pytest.approx(expected)


def _budget_data():
    return {
        "settings": {
            "days": 1,
            "initial_budget": 1050,
            "kitchen_capacity": 100,
            "menu_limit": 2,
            "daily_cost": 0,
            "repeat_penalty": 0,
            "purchase_step": 1,
            "seed": 1,
            "shortage_policy": "lexicographic",
            "annealing": {
                "initial_temperature": 10,
                "min_temperature": 1,
                "cooling_rate": 0.5,
                "iterations": 5,
            },
        },
        "products": [
            {
                "id": "cheap",
                "name": "Cheap",
                "price": 10,
                "initial_stock": 0,
                "holding_cost": 0,
                "max_stock": 20,
            },
            {
                "id": "premium",
                "name": "Premium",
                "price": 100,
                "initial_stock": 0,
                "holding_cost": 0,
                "max_stock": 20,
            },
        ],
        "dishes": [
            {
                "id": "filler",
                "name": "Filler",
                "price": 30,
                "demand": 10,
                "recipe": {"cheap": 1},
            },
            {
                "id": "luxury",
                "name": "Luxury",
                "price": 500,
                "demand": 10,
                "recipe": {"premium": 1},
            },
        ],
        "price_scenarios": [
            {"id": "p", "name": "P", "probability": 1, "multiplier": 1}
        ],
        "demand_scenarios": [
            {"id": "d", "name": "D", "probability": 1, "multiplier": 1}
        ],
    }


def test_budget_keeps_the_profitable_ingredient():
    from models import validate_data, initial_state

    data = _budget_data()
    validate_data(data)
    result = solve_day(
        data,
        initial_state(data),
        {"cheap": 10, "premium": 100},
        seed=1,
    )
    assert result["purchases"]["premium"] == 10
    assert result["purchases"]["cheap"] == 5
    assert result["purchase_cost"] == pytest.approx(1050)


def test_future_prices_use_the_expectation():
    from models import expected_prices, load_data, initial_state
    from solver import build_price_forecast

    data = load_data()
    state = initial_state(data)
    current = {product["id"]: product["price"] for product in data["products"]}
    forecast = build_price_forecast(data, state, current)
    assert forecast[0] == current
    assert forecast[1] == expected_prices(data)
    assert forecast[1]["chicken"] == pytest.approx(350 * 1.0125)


def test_expected_revenue_is_not_revenue_at_mean_demand():
    from models import load_data, initial_state
    from simplex import expected_revenue
    import math

    data = load_data()
    menu = ["chicken_pasta"]
    portions = [22]
    revenue = expected_revenue(data, menu, portions)
    manual = 0
    for scenario in data["demand_scenarios"]:
        demand = math.floor(25 * scenario["multiplier"] + 1e-9)
        manual += scenario["probability"] * min(22, demand) * 450
    assert revenue == pytest.approx(manual)
    mean_multiplier = sum(
        scenario["probability"] * scenario["multiplier"]
        for scenario in data["demand_scenarios"]
    )
    mean_sales = min(22, math.floor(25 * mean_multiplier + 1e-9)) * 450
    assert revenue != pytest.approx(mean_sales)