import sys
from pathlib import Path

import numpy as np
import pytest


# Добавляем папку src для импорта функций
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from models import load_data, initial_state

from simplex import (
    simplex,
    optimize_production,
    check_plan
)


# Проверка примера из математической постановки
def test_manual_example():
    result = simplex(
        c=[450, 390],
        A=[
            [0.15, 0.15],
            [0.12, 0],
            [0, 0.12],
            [1, 0],
            [0, 1]
        ],
        b=[3, 3, 3, 25, 22]
    )

    assert np.allclose(result["x"], [20, 0])
    assert np.isclose(result["value"], 9000)


# Проверка простой задачи линейного программирования
def test_simple_problem():
    result = simplex(
        c=[3, 2],
        A=[
            [1, 1],
            [1, 0],
            [0, 1]
        ],
        b=[4, 2, 3]
    )

    assert np.allclose(result["x"], [2, 2])
    assert np.isclose(result["value"], 10)


# Проверка задачи с нулевыми ресурсами
def test_zero_resources():
    result = simplex(
        c=[3, 2],
        A=[[1, 1]],
        b=[0]
    )

    assert np.allclose(result["x"], [0, 0])
    assert np.isclose(result["value"], 0)


# Проверка неограниченной задачи
def test_unbounded_problem():
    with pytest.raises(ValueError):
        simplex(
            c=[1],
            A=[[-1]],
            b=[1]
        )


# Проверка вырожденной задачи
def test_degenerate_problem():
    result = simplex(
        c=[1, 1],
        A=[
            [1, 0],
            [0, 1],
            [1, 1]
        ],
        b=[1, 1, 1]
    )

    assert np.isclose(result["value"], 1)


# Проверка загрузки данных ресторана
def test_load_data():
    data = load_data()

    assert len(data["products"]) == 6
    assert len(data["dishes"]) == 8
    assert data["settings"]["days"] == 7


# Проверка допустимости производственного плана
def test_restaurant_plan():
    data = load_data()
    state = initial_state(data)

    menu = [
        "chicken_pasta",
        "chicken_rice",
        "tomato_pasta"
    ]

    result = optimize_production(
        data,
        menu,
        state["stocks"]
    )

    portions = [
        result["portions"][dish_id]
        for dish_id in menu
    ]

    assert check_plan(
        data,
        menu,
        state["stocks"],
        portions
    )

    assert result["expected_revenue"] > 0

    assert sum(portions) <= 100


# Проверка пустого меню
def test_empty_menu():
    data = load_data()
    state = initial_state(data)

    result = optimize_production(
        data,
        [],
        state["stocks"]
    )

    assert result["expected_revenue"] == 0
    assert result["portions"] == {}


# Проверка ограничения бюджета хранения
def test_holding_budget():
    data = load_data()
    state = initial_state(data)

    with pytest.raises(ValueError):
        optimize_production(
            data,
            [],
            state["stocks"],
            available_for_holding=0
        )


def test_negative_right_hand_side():
    result = simplex([1], [[-1], [1]], [-1, 5])
    assert np.allclose(result["x"], [5])
    assert result["value"] == pytest.approx(5)
    assert result["status"] == "optimal"
    assert result["phase_one_iterations"] > 0


def test_greater_than_constraint():
    result = simplex(
        [1, 1],
        [[1, 1], [1, 0], [0, 1]],
        [1, 2, 2],
        senses=[">=", "<=", "<="],
    )
    assert np.allclose(result["x"], [2, 2])
    assert result["value"] == pytest.approx(4)


def test_equality_constraint():
    result = simplex(
        [1],
        [[1], [1]],
        [3, 5],
        senses=["=", "<="],
    )
    assert np.allclose(result["x"], [3])
    assert result["value"] == pytest.approx(3)


def test_infeasible_problem():
    from simplex import InfeasibleError

    with pytest.raises(InfeasibleError):
        simplex([1], [[1], [-1]], [1, -2])


def test_redundant_equality_does_not_hide_an_unbounded_objective():
    from simplex import UnboundedError

    with pytest.raises(UnboundedError):
        simplex([1], [[0]], [0], senses=["="])
    result = simplex([-2], [[0]], [0], senses=["="])
    assert np.allclose(result["x"], [0])
    assert result["value"] == pytest.approx(0)


def test_dependent_equalities():
    result = simplex(
        [1],
        [[1], [2]],
        [1, 2],
        senses=["=", "="],
    )
    assert np.allclose(result["x"], [1])
    assert result["value"] == pytest.approx(1)


def test_bland_rule_avoids_cycling():
    result = simplex(
        [0.75, -20, 0.5, -6],
        [
            [0.25, -8, -1, 9],
            [0.5, -12, -0.5, 3],
            [0, 0, 1, 0],
        ],
        [0, 0, 1],
    )
    assert result["iterations"] < 100
    assert np.allclose(result["x"], [1, 0, 1, 0])
    assert result["value"] == pytest.approx(1.25)


def test_unbounded_status_is_distinct_from_infeasible():
    from simplex import InfeasibleError, UnboundedError

    with pytest.raises(UnboundedError):
        simplex([1], [[-1]], [0])
    with pytest.raises(InfeasibleError):
        simplex([1], [[1], [1]], [2, 1], senses=[">=", "<="])


def test_holding_budget_forces_feasible_mix():
    data = {
        "settings": {
            "days": 1,
            "initial_budget": 1000,
            "kitchen_capacity": 1,
            "menu_limit": 2,
            "daily_cost": 0,
            "repeat_penalty": 0,
            "purchase_step": 1,
            "seed": 1,
        },
        "products": [
            {
                "id": "chicken",
                "name": "Chicken",
                "price": 1,
                "initial_stock": 1,
                "holding_cost": 0,
                "max_stock": 5,
            },
            {
                "id": "cheese",
                "name": "Cheese",
                "price": 1,
                "initial_stock": 1,
                "holding_cost": 100,
                "max_stock": 5,
            },
        ],
        "dishes": [
            {
                "id": "plain",
                "name": "Plain",
                "price": 500,
                "demand": 5,
                "recipe": {"chicken": 1},
            },
            {
                "id": "rich",
                "name": "Rich",
                "price": 50,
                "demand": 5,
                "recipe": {"cheese": 1},
            },
        ],
        "price_scenarios": [
            {"id": "p", "name": "P", "probability": 1, "multiplier": 1}
        ],
        "demand_scenarios": [
            {"id": "d", "name": "D", "probability": 1, "multiplier": 1}
        ],
    }
    result = optimize_production(
        data,
        ["plain", "rich"],
        {"chicken": 1, "cheese": 1},
        available_for_holding=10,
    )
    assert result["portions"] == {"plain": 0, "rich": 1}
    assert result["holding_cost"] <= 10
    assert result["integer_value"] <= result["lp_value"] + 1e-6
    assert result["status"] == "heuristic"
    assert result["gap_percent"] == pytest.approx(
        (result["lp_value"] - result["integer_value"])
        / abs(result["lp_value"])
        * 100
    )


def test_swap_improves_when_addition_is_blocked():
    from simplex import improve_integer_plan

    data = {
        "settings": {
            "days": 1,
            "initial_budget": 100,
            "kitchen_capacity": 2,
            "menu_limit": 2,
            "daily_cost": 0,
            "repeat_penalty": 0,
            "purchase_step": 1,
            "seed": 1,
        },
        "products": [
            {
                "id": "flour",
                "name": "Flour",
                "price": 1,
                "initial_stock": 2,
                "holding_cost": 0,
                "max_stock": 5,
            }
        ],
        "dishes": [
            {
                "id": "low",
                "name": "Low",
                "price": 10,
                "demand": 2,
                "recipe": {"flour": 1},
            },
            {
                "id": "high",
                "name": "High",
                "price": 100,
                "demand": 2,
                "recipe": {"flour": 1},
            },
        ],
        "price_scenarios": [
            {"id": "p", "name": "P", "probability": 1, "multiplier": 1}
        ],
        "demand_scenarios": [
            {"id": "d", "name": "D", "probability": 1, "multiplier": 1}
        ],
    }
    stocks = {"flour": 2}
    scenarios = data["demand_scenarios"]
    improved = improve_integer_plan(
        data, ["low", "high"], stocks, [2, 0], scenarios, float("inf")
    )
    assert list(improved) == [0, 2]


def test_restaurant_gap_and_nonnegative_portions():
    data = load_data()
    state = initial_state(data)
    menu = ["chicken_pasta", "chicken_rice", "tomato_pasta"]
    result = optimize_production(data, menu, state["stocks"])
    assert result["integer_value"] <= result["lp_value"] + 1e-6
    assert all(count >= 0 for count in result["portions"].values())
    assert sum(result["portions"].values()) <= 100
    assert result["holding_cost"] >= 0
