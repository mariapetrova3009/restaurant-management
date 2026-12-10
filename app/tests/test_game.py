import sys
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from game import RestaurantGame


def test_initial_state():

    game = RestaurantGame()

    assert game.state["day"] == 1

    assert game.state["budget"] == 30000

    assert not game.finished


def test_play_day():

    game = RestaurantGame()

    result = game.play_automatic_day()

    assert result["day"] == 1

    assert game.state["day"] == 2

    assert game.state["budget"] == pytest.approx(
        30000 + result["profit"]
    )


def test_invalid_purchase():

    game = RestaurantGame()

    with pytest.raises(ValueError):

        game.play_day(
            purchases={"chicken": -1},
            menu=[],
            portions={}
        )


def test_invalid_production():

    game = RestaurantGame()

    with pytest.raises(ValueError):

        game.play_day(
            purchases={},
            menu=["chicken_pasta"],
            portions={"chicken_pasta": 1000}
        )


def test_full_game():

    game = RestaurantGame(seed=42)

    while not game.finished:

        game.play_automatic_day()

    summary = game.get_summary()

    assert summary["days_played"] == 7

    assert summary["final_budget"] == pytest.approx(
        summary["initial_budget"]
        + summary["total_profit"]
    )

    assert game.finished

    assert all(
        amount >= 0
        for amount in game.state["stocks"].values()
    )


def test_finished_game():

    game = RestaurantGame()

    while not game.finished:

        game.play_automatic_day()

    with pytest.raises(ValueError):

        game.play_automatic_day()


def test_week_with_no_sales_is_a_loss():
    game = RestaurantGame()

    for _ in range(7):
        game.play_day({}, [], {})

    summary = game.get_summary()
    assert summary["outcome"] == "loss"
    assert summary["total_profit"] == -11445


def test_week_ends_when_even_minimum_expenses_are_unaffordable():
    game = RestaurantGame()
    purchases = {
        product["id"]: product["max_stock"] - product["initial_stock"]
        for product in game.data["products"]
    }
    purchases["chicken"] -= 3

    game.play_day(purchases, [], {})
    for _ in range(4):
        game.play_day({}, [], {})

    summary = game.get_summary()
    assert game.finished
    assert summary["outcome"] == "bankruptcy"
    assert summary["days_played"] == 5
    assert summary["final_budget"] > game.data["settings"]["daily_cost"]


def test_recommendation_uses_stock_when_full_storage_is_unaffordable():
    game = RestaurantGame()
    game.state["budget"] = game.data["settings"]["daily_cost"] + 60

    recommendation = game.get_recommendation()
    assert not any(recommendation["purchases"].values())
    assert game.validate_decision(
        recommendation["purchases"], recommendation["menu"], recommendation["portions"]
    )


def test_seed_zero_and_explicit_seed_override_configuration():
    import copy
    from models import load_data

    first = RestaurantGame(seed=0)
    second = RestaurantGame(seed=0)
    assert first.price_scenario["id"] == second.price_scenario["id"]
    assert first._demand_scenario["id"] == second._demand_scenario["id"]

    data = copy.deepcopy(load_data())
    data["settings"]["seed"] = 7
    configured = RestaurantGame(data=data)
    overridden = RestaurantGame(seed=42, data=copy.deepcopy(data))
    assert configured.base_seed == 7
    assert overridden.base_seed == 42
    configured.play_day({}, [], {})
    overridden.play_day({}, [], {})
    assert configured.price_scenario["id"] != overridden.price_scenario["id"]


def test_recommendations_do_not_consume_scenario_generators():
    quiet = RestaurantGame(seed=42)
    noisy = RestaurantGame(seed=42)
    for _ in range(4):
        noisy.get_recommendation()
    assert noisy.solver_runs == 1
    assert noisy.recommendation_cache_hits == 3
    assert quiet._demand_scenario["id"] == noisy._demand_scenario["id"]
    assert quiet.price_scenario["id"] == noisy.price_scenario["id"]
    quiet_result = quiet.play_day({}, [], {})
    noisy_result = noisy.play_day({}, [], {})
    assert quiet_result["profit"] == pytest.approx(noisy_result["profit"])
    assert quiet.price_scenario["id"] == noisy.price_scenario["id"]
    assert quiet._demand_scenario["id"] == noisy._demand_scenario["id"]


def test_recommendation_cache_is_isolated_and_invalidated():
    game = RestaurantGame(seed=42)
    first = game.get_recommendation()
    first["purchases"]["chicken"] = 999
    second = game.get_recommendation()
    assert second["purchases"]["chicken"] != 999
    assert game.solver_runs == 1

    game.state["budget"] -= 1
    game.get_recommendation()
    assert game.solver_runs == 2
    game.state["stocks"]["chicken"] += 0.5
    game.get_recommendation()
    assert game.solver_runs == 3
    game.current_prices["chicken"] += 1
    game.get_recommendation()
    assert game.solver_runs == 4
    game.data["settings"]["menu_limit"] = 3
    game.get_recommendation()
    assert game.solver_runs == 5
    game.data["demand_scenarios"][0]["probability"] = 0.2
    game.get_recommendation()
    assert game.solver_runs == 6
    game.data["dishes"][0]["price"] += 1
    game.get_recommendation()
    assert game.solver_runs == 7


def test_price_does_not_determine_demand_for_seed_42():
    game = RestaurantGame(seed=42)
    coupled = {
        "low_price": "high_demand",
        "normal_price": "normal_demand",
        "high_price": "low_demand",
    }
    pairs = []
    while not game.finished:
        pairs.append((game.price_scenario["id"], game._demand_scenario["id"]))
        game.play_day({}, [], {})
    assert pairs[1] == ("low_price", "normal_demand")
    assert coupled[pairs[1][0]] != pairs[1][1]


def test_player_and_algorithm_use_the_same_demand():
    game = RestaurantGame(seed=3)
    recommendation = game.get_recommendation()
    result = game.play_day(
        recommendation["purchases"],
        recommendation["menu"],
        recommendation["portions"],
    )
    assert result["profit"] == pytest.approx(result["algorithm_profit"])
    assert result["demand_scenario"] in {
        scenario["id"] for scenario in game.data["demand_scenarios"]
    }
    assert "expected_algorithm_profit" in result
    manual = (
        result["revenue"]
        - result["purchase_cost"]
        - result["holding_cost"]
        - result["daily_cost"]
        - result["penalty"]
    )
    assert result["profit"] == pytest.approx(manual)
