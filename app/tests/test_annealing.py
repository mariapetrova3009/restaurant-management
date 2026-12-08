import sys
import random
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from models import load_data, initial_state

from simplex import check_plan

from annealing import (
    get_neighbor,
    menu_penalty,
    optimize_menu
)


# Проверка генерации соседних решений
def test_neighbor():

    all_dishes = ["a", "b", "c", "d", "e"]

    menu = ["a", "b"]

    rng = random.Random(42)

    for _ in range(100):

        menu = get_neighbor(
            menu,
            all_dishes,
            3,
            rng
        )

        assert len(menu) <= 3

        assert len(menu) == len(set(menu))

        assert set(menu).issubset(all_dishes)


# Проверка штрафа за повторение блюд
def test_menu_penalty():

    data = load_data()

    result = menu_penalty(
        data,
        ["a", "b", "c"],
        ["a", "b"]
    )

    assert result == 200


# Проверка допустимости найденного меню
def test_menu_limit():

    data = load_data()
    state = initial_state(data)

    result = optimize_menu(
        data,
        state["stocks"]
    )

    assert len(result["menu"]) <= 4

    assert len(result["menu"]) == len(
        set(result["menu"])
    )


# Проверка воспроизводимости
def test_reproducibility():

    data = load_data()
    state = initial_state(data)

    first = optimize_menu(
        data,
        state["stocks"],
        seed=42
    )

    second = optimize_menu(
        data,
        state["stocks"],
        seed=42
    )

    assert first["menu"] == second["menu"]

    assert first["value"] == second["value"]


# Проверка истории лучших решений
def test_history():

    data = load_data()
    state = initial_state(data)

    result = optimize_menu(
        data,
        state["stocks"],
        iterations=100
    )

    history = result["history"]

    assert len(history) == 101

    for i in range(1, len(history)):

        assert history[i] >= history[i - 1]


# Проверка производственного плана
def test_production_plan():

    data = load_data()
    state = initial_state(data)

    result = optimize_menu(
        data,
        state["stocks"]
    )

    menu = result["menu"]

    portions = [
        result["production"]["portions"][dish]
        for dish in menu
    ]

    assert check_plan(
        data,
        menu,
        state["stocks"],
        portions
    )


# Проверка некорректной температуры
def test_invalid_temperature():

    data = load_data()
    state = initial_state(data)

    with pytest.raises(ValueError):

        optimize_menu(
            data,
            state["stocks"],
            initial_temperature=0
        )


def test_neighbor_actions_and_cooling():
    data = load_data()
    state = initial_state(data)
    result = optimize_menu(
        data,
        state["stocks"],
        iterations=30,
        seed=1,
        initial_temperature=1000,
        cooling_rate=0.97,
        min_temperature=1e-8,
    )
    assert result["iterations"] == 30
    assert result["final_temperature"] == pytest.approx(1000 * (0.97 ** 30))
    assert result["stop_reason"] == "iteration_limit"
    assert len(result["menu"]) == len(set(result["menu"]))
    assert result["cache_hits"] >= 0
    assert result["evaluated_menus"] <= 31 + 100

    actions = set()
    menu = ["a", "b"]
    rng = random.Random(1)
    for _ in range(200):
        neighbor = get_neighbor(menu, ["a", "b", "c", "d"], 3, rng)
        if len(neighbor) > len(menu):
            actions.add("add")
        elif len(neighbor) < len(menu):
            actions.add("remove")
        elif neighbor != sorted(menu):
            actions.add("replace")
        menu = neighbor
    assert actions == {"add", "remove", "replace"}


def test_annealing_does_not_exceed_full_enumeration():
    from annealing import enumerate_menus

    data = load_data()
    small = {
        "settings": dict(data["settings"]),
        "products": data["products"][:2],
        "dishes": data["dishes"][:3],
        "price_scenarios": data["price_scenarios"],
        "demand_scenarios": data["demand_scenarios"],
    }
    small["settings"]["menu_limit"] = 2
    small["settings"]["annealing"] = {
        "initial_temperature": 100,
        "min_temperature": 1e-6,
        "cooling_rate": 0.8,
        "iterations": 40,
    }
    stocks = {
        product["id"]: product["initial_stock"]
        for product in small["products"]
    }
    known = {product["id"] for product in small["products"]}
    for dish in small["dishes"]:
        dish["recipe"] = {
            product_id: amount
            for product_id, amount in dish["recipe"].items()
            if product_id in known
        } or {"chicken": 0.1}
    exhaustive = enumerate_menus(small, stocks)
    found = optimize_menu(small, stocks, seed=1, iterations=40)
    assert exhaustive["evaluated"] == 1 + 3 + 3
    assert found["value"] <= exhaustive["best"]["value"] + 1e-6


def test_same_seed_is_reproducible_and_zero_seed_runs():
    data = load_data()
    state = initial_state(data)
    first = optimize_menu(data, state["stocks"], seed=0, iterations=20)
    second = optimize_menu(data, state["stocks"], seed=0, iterations=20)
    assert first["menu"] == second["menu"]
    assert first["value"] == second["value"]


def test_infeasible_menu_is_rejected_without_hiding_type_errors():
    from annealing import evaluate_menu
    from simplex import InvalidInputError

    data = load_data()
    state = initial_state(data)
    assert evaluate_menu(
        data,
        ["chicken_pasta"],
        state["stocks"],
        [],
        available_budget=-1,
    ) is None
    with pytest.raises(InvalidInputError):
        evaluate_menu(
            data,
            [dish["id"] for dish in data["dishes"][:5]],
            state["stocks"],
            [],
        )
    with pytest.raises(TypeError):
        optimize_menu(data, None, iterations=1, seed=1)


def test_unfound_initial_menu_is_not_proven_infeasible(monkeypatch):
    import annealing
    from simplex import InfeasibleError, IntegerNotFoundError

    data = load_data()
    state = initial_state(data)

    def no_integer_plan(*args, **kwargs):
        raise IntegerNotFoundError("целочисленный план не найден")

    monkeypatch.setattr(annealing, "optimize_production", no_integer_plan)
    assert annealing.evaluate_menu(
        data, ["chicken_pasta"], state["stocks"], []
    ) is None
    with pytest.raises(IntegerNotFoundError, match="начальное меню") as caught:
        optimize_menu(data, state["stocks"], seed=1, iterations=1)
    assert not isinstance(caught.value, InfeasibleError)


def test_proven_infeasible_candidate_is_still_rejected(monkeypatch):
    import annealing
    from simplex import InfeasibleError

    data = load_data()
    state = initial_state(data)

    def infeasible(*args, **kwargs):
        raise InfeasibleError("несовместна")

    monkeypatch.setattr(annealing, "optimize_production", infeasible)
    assert annealing.evaluate_menu(
        data, ["chicken_pasta"], state["stocks"], []
    ) is None