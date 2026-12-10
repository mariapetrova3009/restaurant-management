import sys
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from achievements import (
    calculate_efficiency,
    calculate_stars,
    get_achievements
)

from game import RestaurantGame


def test_efficiency():

    assert calculate_efficiency(
        8000, 10000
    ) == pytest.approx(80)


def test_efficiency_above_100():

    assert calculate_efficiency(
        12000, 10000
    ) == pytest.approx(120)


def test_negative_profit():

    assert calculate_efficiency(
        -1000, 10000
    ) == 0


def test_zero_algorithm_profit():

    assert calculate_efficiency(
        1000, 0
    ) is None


def test_stars():

    assert calculate_stars(100) == 3

    assert calculate_stars(80) == 2

    assert calculate_stars(60) == 1

    assert calculate_stars(30) == 0

    assert calculate_stars(None) == 0


def test_first_day_achievement():

    history = [{
        "profit": 1000,
        "sold": {"pasta": 10}
    }]

    achievements = get_achievements(history)

    names = [
        achievement["name"]
        for achievement in achievements
    ]

    assert "Первый рабочий день" in names


def test_automatic_day_efficiency():

    game = RestaurantGame(seed=42)

    result = game.play_automatic_day()

    assert result["algorithm_profit"] == pytest.approx(
        result["profit"]
    )

    assert result["efficiency"] == pytest.approx(100)

    assert result["stars"] == 3


def test_comparison_does_not_change_state():

    game = RestaurantGame(seed=42)

    budget = game.state["budget"]

    stocks = game.state["stocks"].copy()

    recommendation = game.get_recommendation()

    game.evaluate_recommendation(
        recommendation
    )

    assert game.state["budget"] == budget

    assert game.state["stocks"] == stocks

    assert game.state["day"] == 1

    assert game.history == []