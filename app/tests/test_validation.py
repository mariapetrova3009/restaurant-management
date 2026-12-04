import copy
import math
import sys
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from models import load_data, validate_data


def _data():
    return copy.deepcopy(load_data())


def test_distributions_factor_into_nine_pairs():
    data = load_data()
    price_total = sum(item["probability"] for item in data["price_scenarios"])
    demand_total = sum(item["probability"] for item in data["demand_scenarios"])
    assert price_total == pytest.approx(1)
    assert demand_total == pytest.approx(1)
    joint = [
        price["probability"] * demand["probability"]
        for price in data["price_scenarios"]
        for demand in data["demand_scenarios"]
    ]
    assert len(joint) == 9
    assert sum(joint) == pytest.approx(1)
    assert data["settings"]["seed"] == 42


def test_missing_section():
    data = _data()
    del data["demand_scenarios"]
    with pytest.raises(ValueError, match="Missing required field: demand_scenarios"):
        validate_data(data)


def test_missing_nested_field():
    data = _data()
    del data["settings"]["initial_budget"]
    with pytest.raises(
        ValueError, match="Missing required field: settings.initial_budget"
    ):
        validate_data(data)


def test_wrong_section_type():
    data = _data()
    data["products"] = {}
    with pytest.raises(ValueError, match="Invalid type at products"):
        validate_data(data)


def test_string_instead_of_number():
    data = _data()
    data["products"][0]["price"] = "350"
    with pytest.raises(ValueError, match="products\\[0\\].price"):
        validate_data(data)


def test_bool_instead_of_number():
    data = _data()
    data["settings"]["daily_cost"] = True
    with pytest.raises(ValueError, match="settings.daily_cost"):
        validate_data(data)


def test_negative_holding_cost():
    data = _data()
    data["products"][2]["holding_cost"] = -1
    with pytest.raises(
        ValueError,
        match="Invalid value at products\\[2\\].holding_cost: "
        "expected a non-negative number",
    ):
        validate_data(data)


def test_nan_and_infinity():
    data = _data()
    data["products"][0]["price"] = math.nan
    with pytest.raises(ValueError, match="products\\[0\\].price"):
        validate_data(data)
    data = _data()
    data["products"][0]["price"] = math.inf
    with pytest.raises(ValueError, match="products\\[0\\].price"):
        validate_data(data)


def test_duplicate_identifier():
    data = _data()
    data["products"][1]["id"] = data["products"][0]["id"]
    with pytest.raises(ValueError, match="Duplicate product id"):
        validate_data(data)


def test_unknown_ingredient():
    data = _data()
    data["dishes"][0]["recipe"]["truffle"] = 0.1
    with pytest.raises(ValueError, match="unknown ingredient"):
        validate_data(data)


def test_probability_sum():
    data = _data()
    data["demand_scenarios"][0]["probability"] = 0.2
    with pytest.raises(
        ValueError, match="Demand scenario probabilities must sum to 1"
    ):
        validate_data(data)


def test_invalid_seed_and_zero_seed():
    data = _data()
    data["settings"]["seed"] = 1.5
    with pytest.raises(ValueError, match="settings.seed"):
        validate_data(data)
    data = _data()
    data["settings"]["seed"] = 0
    validate_data(data)


def test_invalid_purchase_step():
    data = _data()
    data["settings"]["purchase_step"] = 0
    with pytest.raises(ValueError, match="settings.purchase_step"):
        validate_data(data)


def test_quantities_must_match_integer_grams():
    data = _data()
    data["settings"]["purchase_step"] = 0.5004
    with pytest.raises(ValueError, match="settings.purchase_step"):
        validate_data(data)
    data = _data()
    data["products"][0]["initial_stock"] = 1.0004
    with pytest.raises(ValueError, match="initial_stock"):
        validate_data(data)
    data = _data()
    data["products"][0]["max_stock"] = 20.0004
    with pytest.raises(ValueError, match="max_stock"):
        validate_data(data)
    data = _data()
    ingredient = next(iter(data["dishes"][0]["recipe"]))
    data["dishes"][0]["recipe"][ingredient] = 0.1504
    with pytest.raises(ValueError, match="recipe"):
        validate_data(data)
    data = _data()
    data["settings"]["purchase_step"] = 0.5
    data["products"][0]["initial_stock"] = 3
    data["dishes"][0]["recipe"][ingredient] = 0.15
    validate_data(data)


def test_demand_multiplier_may_be_zero_and_price_multiplier_may_not():
    data = _data()
    data["demand_scenarios"][0]["multiplier"] = 0
    validate_data(data)
    data = _data()
    data["price_scenarios"][0]["multiplier"] = 0
    with pytest.raises(ValueError, match=r"price_scenarios\[0\].multiplier"):
        validate_data(data)


def test_positive_kilograms_must_round_to_at_least_one_gram():
    for tiny in (1e-10, 1e-9):
        data = _data()
        data["settings"]["purchase_step"] = tiny
        with pytest.raises(ValueError, match="settings.purchase_step"):
            validate_data(data)
    data = _data()
    data["settings"]["purchase_step"] = 0.001
    validate_data(data)


def test_stock_above_capacity():
    data = _data()
    data["products"][0]["initial_stock"] = 100
    with pytest.raises(ValueError, match="warehouse capacity"):
        validate_data(data)


def test_invalid_annealing_temperature():
    data = _data()
    data["settings"]["annealing"]["min_temperature"] = 5000
    with pytest.raises(ValueError, match="min_temperature"):
        validate_data(data)
