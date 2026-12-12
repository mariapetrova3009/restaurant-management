import sys
import math

from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from tutorial import (
    check_bellman_answer,
    check_simplex_answer,
    check_annealing_answer,
    acceptance_probability,
    check_question,
    question_bank,
)


def test_bellman_optimal():

    result = check_bellman_answer([6, 0, 0])

    assert result["player_cost"] == pytest.approx(660)

    assert result["success"]


def test_bellman_not_optimal():

    result = check_bellman_answer([2, 2, 2])

    assert result["player_cost"] == pytest.approx(1200)

    assert not result["success"]


def test_bellman_invalid():

    with pytest.raises(ValueError):

        check_bellman_answer([0, 0, 0])


def test_simplex_optimal():

    result = check_simplex_answer([20, 0])

    assert result["player_value"] == pytest.approx(9000)

    assert result["success"]


def test_simplex_not_optimal():

    result = check_simplex_answer([10, 10])

    assert result["player_value"] == pytest.approx(8400)

    assert not result["success"]


def test_simplex_invalid():

    with pytest.raises(ValueError):

        check_simplex_answer([20, 20])


def test_annealing_answer():

    result = check_annealing_answer([
        "chicken_pasta",
        "chicken_rice"
    ])

    assert result["player_value"] > 0

    assert result["algorithm_value"] > 0


def test_annealing_invalid():

    with pytest.raises(ValueError):

        check_annealing_answer([])


def test_acceptance_probability():

    probability = acceptance_probability(
        current=100,
        candidate=90,
        temperature=10
    )

    assert probability == pytest.approx(
        math.exp(-1)
    )


def test_acceptance_improvement():

    assert acceptance_probability(
        current=100,
        candidate=110,
        temperature=10
    ) == 1


def test_question():

    assert check_question(
        "bellman", 1
    )["correct"]

    assert not check_question(
        "bellman", 0
    )["correct"]

    for method in ("bellman", "simplex", "annealing"):
        for index, question in enumerate(question_bank(method)):
            assert check_question(
                method, question["correct"], index
            )["correct"]
            assert not check_question(
                method, (question["correct"] + 1) % 3, index
            )["correct"]