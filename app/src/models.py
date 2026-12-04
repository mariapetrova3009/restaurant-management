import json
import math
from pathlib import Path

import numpy as np


DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "restaurant.json"
)

DEFAULT_SEED = 42
PROBABILITY_TOLERANCE = 1e-8
MONEY_TOLERANCE = 1e-8
QUANTITY_TOLERANCE = 1e-8
GRAMS_PER_KILOGRAM = 1000
SEED_MODULUS = 2_147_483_647

# Stable stream identifiers. Do not use hash(): it is not stable across processes.
_STREAM_IDS = {
    "price": 1,
    "demand": 2,
    "annealing": 3,
    "tutorial": 4,
}


def load_data(path=DATA_PATH):
    """
    Load and validate the restaurant configuration.

    Args:
        path: Path to the JSON file.

    Returns:
        Validated configuration dictionary.

    Example:
        data = load_data()
    """
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    validate_data(data)
    return data


def resolve_seed(explicit, data):
    """
    Choose the master seed.

    Args:
        explicit: Seed passed by the caller. None means "not provided".
            Zero is a valid seed and is not replaced.
        data: Restaurant configuration.

    Returns:
        Integer seed. An explicit value wins, then settings.seed, then 42.
    """
    if explicit is not None:
        if type(explicit) is not int:
            raise ValueError(
                "Invalid value at seed: expected an integer seed"
            )
        return explicit
    settings = data.get("settings", {})
    if isinstance(settings, dict) and "seed" in settings:
        return settings["seed"]
    return DEFAULT_SEED


def derived_seed(base_seed, stream, day=0):
    """
    Build a reproducible seed for one random stream.

    Args:
        base_seed: Master seed, including zero.
        stream: One of price, demand, annealing, tutorial.
        day: Game day mixed into the annealing stream.

    Returns:
        Non-negative integer accepted by random.Random.
    """
    if stream not in _STREAM_IDS:
        raise ValueError(f"Unknown random stream: {stream}")
    if type(base_seed) is not int or type(day) is not int:
        raise ValueError("Seed and day must be integers")
    mixed = (base_seed % SEED_MODULUS) * 1_000_003
    mixed += _STREAM_IDS[stream] * 1_000_003
    mixed += day * 97
    return mixed % SEED_MODULUS


def _require(mapping, key, path):
    if not isinstance(mapping, dict):
        raise ValueError(f"Invalid type at {path}: expected an object")
    if key not in mapping:
        full = f"{path}.{key}" if path else key
        raise ValueError(f"Missing required field: {full}")
    return mapping[key]


def _check_number(value, path, minimum=0, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"Invalid value at {path}: expected a finite number"
        )
    if positive and value <= 0:
        raise ValueError(
            f"Invalid value at {path}: expected a positive number"
        )
    if value < minimum:
        raise ValueError(
            f"Invalid value at {path}: expected a non-negative number"
        )


def _check_kilograms(value, path, positive=False):
    """
    Require a quantity that Bellman can store as integer grams.

    Args:
        value: Quantity in kilograms.
        path: Configuration path used in the error message.
        positive: Reject a quantity that becomes zero grams.

    Returns:
        None. Raises ValueError when rounding to grams would change the value
        or a required positive quantity rounds to zero grams.
    """
    _check_number(value, path, positive=positive)
    grams = round(value * GRAMS_PER_KILOGRAM)
    if positive and grams <= 0:
        raise ValueError(
            f"Invalid value at {path}: expected at least 0.001 kg"
        )
    if abs(value - grams / GRAMS_PER_KILOGRAM) > 1e-9:
        raise ValueError(
            f"Invalid value at {path}: expected a multiple of 0.001 kg"
        )


def _check_int(value, path, minimum):
    if isinstance(value, bool) or type(value) is not int or value < minimum:
        raise ValueError(
            f"Invalid value at {path}: expected an integer >= {minimum}"
        )


def _check_identifier(value, path, seen, label):
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"Invalid value at {path}: expected a non-empty string"
        )
    if value in seen:
        raise ValueError(f"Duplicate {label}: {value}")
    seen.add(value)


def _check_probability_distribution(items, path):
    if not isinstance(items, list) or not items:
        raise ValueError(
            f"Invalid value at {path}: expected a non-empty array"
        )
    total = 0.0
    seen = set()
    for index, item in enumerate(items):
        item_path = f"{path}[{index}]"
        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid type at {item_path}: expected an object"
            )
        _check_identifier(
            _require(item, "id", item_path),
            f"{item_path}.id",
            seen,
            "scenario id",
        )
        name = _require(item, "name", item_path)
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"Invalid value at {item_path}.name: expected a non-empty string"
            )
        probability = _require(item, "probability", item_path)
        _check_number(probability, f"{item_path}.probability")
        if probability > 1:
            raise ValueError(
                f"Invalid value at {item_path}.probability: expected a probability"
            )
        multiplier = _require(item, "multiplier", item_path)
        _check_number(
            multiplier,
            f"{item_path}.multiplier",
            positive=path == "price_scenarios",
        )
        total += probability
    if abs(total - 1) > PROBABILITY_TOLERANCE:
        if path == "demand_scenarios":
            raise ValueError("Demand scenario probabilities must sum to 1")
        if path == "price_scenarios":
            raise ValueError("Price scenario probabilities must sum to 1")
        raise ValueError(f"{path} probabilities must sum to 1")


def _check_annealing(settings):
    if "annealing" not in settings:
        return
    annealing = settings["annealing"]
    if not isinstance(annealing, dict):
        raise ValueError("Invalid type at settings.annealing: expected an object")
    initial = _require(annealing, "initial_temperature", "settings.annealing")
    minimum = _require(annealing, "min_temperature", "settings.annealing")
    rate = _require(annealing, "cooling_rate", "settings.annealing")
    iterations = _require(annealing, "iterations", "settings.annealing")
    _check_number(
        initial, "settings.annealing.initial_temperature", positive=True
    )
    _check_number(
        minimum, "settings.annealing.min_temperature", positive=True
    )
    _check_number(rate, "settings.annealing.cooling_rate", positive=True)
    if rate >= 1:
        raise ValueError(
            "Invalid value at settings.annealing.cooling_rate: "
            "expected a number between 0 and 1"
        )
    if minimum >= initial:
        raise ValueError(
            "Invalid value at settings.annealing.min_temperature: "
            "expected a temperature below initial_temperature"
        )
    _check_int(iterations, "settings.annealing.iterations", 1)
    if "patience" in annealing and annealing["patience"] is not None:
        _check_int(annealing["patience"], "settings.annealing.patience", 1)


def validate_data(data):
    """
    Validate the restaurant JSON configuration.

    Args:
        data: Parsed JSON object.

    Returns:
        None. Raises ValueError with the path of the invalid field.

    Example:
        validate_data({"settings": {}, "products": []})
    """
    if not isinstance(data, dict):
        raise ValueError("Invalid type at root: expected an object")

    required = (
        "settings",
        "products",
        "dishes",
        "price_scenarios",
        "demand_scenarios",
    )
    for key in required:
        if key not in data:
            raise ValueError(f"Missing required field: {key}")

    settings = data["settings"]
    products = data["products"]
    dishes = data["dishes"]
    if not isinstance(settings, dict):
        raise ValueError("Invalid type at settings: expected an object")
    if not isinstance(products, list):
        raise ValueError("Invalid type at products: expected an array")
    if not isinstance(dishes, list):
        raise ValueError("Invalid type at dishes: expected an array")
    if not products:
        raise ValueError("Invalid value at products: expected a non-empty array")
    if not dishes:
        raise ValueError("Invalid value at dishes: expected a non-empty array")

    for key in ("initial_budget", "daily_cost", "repeat_penalty"):
        _check_number(_require(settings, key, "settings"), f"settings.{key}")
    for key in ("days", "kitchen_capacity", "menu_limit"):
        _check_int(_require(settings, key, "settings"), f"settings.{key}", 1)

    _check_kilograms(
        _require(settings, "purchase_step", "settings"),
        "settings.purchase_step",
        positive=True,
    )
    if "seed" in settings:
        if type(settings["seed"]) is not int:
            raise ValueError(
                "Invalid value at settings.seed: expected an integer seed"
            )
    if settings["menu_limit"] > len(dishes):
        raise ValueError(
            "Invalid value at settings.menu_limit: "
            "menu size exceeds the number of dishes"
        )
    policy = settings.get("shortage_policy", "lexicographic")
    if policy != "lexicographic":
        _check_number(policy, "settings.shortage_policy")
    _check_annealing(settings)

    product_ids = set()
    for index, product in enumerate(products):
        path = f"products[{index}]"
        if not isinstance(product, dict):
            raise ValueError(f"Invalid type at {path}: expected an object")
        _check_identifier(
            _require(product, "id", path), f"{path}.id", product_ids, "product id"
        )
        name = _require(product, "name", path)
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"Invalid value at {path}.name: expected a non-empty string"
            )
        _check_number(
            _require(product, "price", path), f"{path}.price", positive=True
        )
        _check_kilograms(
            _require(product, "initial_stock", path), f"{path}.initial_stock"
        )
        _check_kilograms(
            _require(product, "max_stock", path), f"{path}.max_stock"
        )
        _check_number(
            _require(product, "holding_cost", path), f"{path}.holding_cost"
        )
        if product["initial_stock"] > product["max_stock"] + QUANTITY_TOLERANCE:
            raise ValueError(
                f"Invalid value at {path}.initial_stock: "
                "stock exceeds warehouse capacity"
            )

    dish_ids = set()
    for index, dish in enumerate(dishes):
        path = f"dishes[{index}]"
        if not isinstance(dish, dict):
            raise ValueError(f"Invalid type at {path}: expected an object")
        _check_identifier(
            _require(dish, "id", path), f"{path}.id", dish_ids, "dish id"
        )
        name = _require(dish, "name", path)
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"Invalid value at {path}.name: expected a non-empty string"
            )
        _check_number(
            _require(dish, "price", path), f"{path}.price", positive=True
        )
        _check_int(_require(dish, "demand", path), f"{path}.demand", 0)
        recipe = _require(dish, "recipe", path)
        if not isinstance(recipe, dict) or not recipe:
            raise ValueError(
                f"Invalid value at {path}.recipe: expected a non-empty object"
            )
        for product_id, amount in recipe.items():
            if product_id not in product_ids:
                raise ValueError(
                    f"Invalid value at {path}.recipe.{product_id}: "
                    "unknown ingredient"
                )
            _check_kilograms(
                amount, f"{path}.recipe.{product_id}", positive=True
            )

    _check_probability_distribution(data["price_scenarios"], "price_scenarios")
    _check_probability_distribution(data["demand_scenarios"], "demand_scenarios")


def initial_state(data):
    """
    Build the restaurant state at the start of day 1.

    Args:
        data: Validated configuration.

    Returns:
        State dictionary with day, budget, stocks and an empty menu history.
    """
    stocks = {
        product["id"]: product["initial_stock"]
        for product in data["products"]
    }
    return {
        "day": 1,
        "budget": data["settings"]["initial_budget"],
        "stocks": stocks,
        "previous_menu": [],
        "total_profit": 0,
    }


def get_products(data):
    """
    Index products by identifier.

    Args:
        data: Restaurant configuration.

    Returns:
        Mapping from product id to product record.
    """
    return {product["id"]: product for product in data["products"]}


def get_dishes(data):
    """
    Index dishes by identifier.

    Args:
        data: Restaurant configuration.

    Returns:
        Mapping from dish id to dish record.
    """
    return {dish["id"]: dish for dish in data["dishes"]}


def scenario_multiplier(scenario):
    """
    Read a scenario multiplier.

    Args:
        scenario: Price or demand scenario. Accepts multiplier,
            and the legacy demand_multiplier or price_multiplier keys.

    Returns:
        Multiplier. A demand multiplier may be zero. A price multiplier is positive.
    """
    if "multiplier" in scenario:
        return scenario["multiplier"]
    if "demand_multiplier" in scenario:
        return scenario["demand_multiplier"]
    return scenario["price_multiplier"]


def recipe_matrix(data, menu):
    """
    Build the ingredient consumption matrix for a menu.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers in column order.

    Returns:
        Array of shape (products, dishes) with kilograms per portion.
    """
    products = data["products"]
    dishes = get_dishes(data)
    matrix = np.zeros((len(products), len(menu)))
    for i, product in enumerate(products):
        for j, dish_id in enumerate(menu):
            matrix[i, j] = dishes[dish_id]["recipe"].get(product["id"], 0)
    return matrix


def scenario_demand(data, menu, scenario):
    """
    Compute integer demand for each menu dish in one scenario.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        scenario: Demand scenario.

    Returns:
        Integer array of portions. Demand is rounded down.
    """
    dishes = get_dishes(data)
    multiplier = scenario_multiplier(scenario)
    demands = [
        math.floor(dishes[dish_id]["demand"] * multiplier + 1e-9)
        for dish_id in menu
    ]
    return np.array(demands, dtype=int)


def scenario_prices(data, scenario):
    """
    Compute purchase prices for one realized price scenario.

    Args:
        data: Restaurant configuration.
        scenario: Price scenario known before the purchasing decision.

    Returns:
        Mapping from product id to rubles per kilogram.
    """
    multiplier = scenario_multiplier(scenario)
    return {
        product["id"]: product["price"] * multiplier
        for product in data["products"]
    }


def expected_price_multiplier(data):
    """
    Expected purchase-price multiplier.

    Args:
        data: Restaurant configuration.

    Returns:
        E[C] / base price, equal to the sum of probability times multiplier.
    """
    return sum(
        scenario["probability"] * scenario_multiplier(scenario)
        for scenario in data["price_scenarios"]
    )


def expected_prices(data):
    """
    Expected future purchase prices.

    Args:
        data: Restaurant configuration.

    Returns:
        Mapping from product id to E[price].
    """
    multiplier = expected_price_multiplier(data)
    return {
        product["id"]: product["price"] * multiplier
        for product in data["products"]
    }


def daily_profit(revenue, purchase_cost, holding, daily_cost, penalty):
    """
    Daily cash result. Shortage penalties are not included.

    Args:
        revenue: Money received from sales.
        purchase_cost: Money spent on purchases this day.
        holding: Storage cost of the closing stock.
        daily_cost: Fixed daily expenses.
        penalty: Menu repetition penalty.

    Returns:
        Profit in rubles: revenue minus all four cost terms.
    """
    return revenue - purchase_cost - holding - daily_cost - penalty


def realized_sales(data, menu, portions, demand_scenario):
    """
    Sales after the demand scenario is revealed.

    Args:
        data: Restaurant configuration.
        menu: Dish identifiers.
        portions: Prepared portions by dish id.
        demand_scenario: Realized demand scenario.

    Returns:
        Pair of sold portions by dish and total revenue.
    """
    dishes = get_dishes(data)
    multiplier = scenario_multiplier(demand_scenario)
    sold = {}
    revenue = 0.0
    for dish_id in menu:
        dish = dishes[dish_id]
        demand = math.floor(dish["demand"] * multiplier + 1e-9)
        count = min(portions.get(dish_id, 0), demand)
        sold[dish_id] = count
        revenue += count * dish["price"]
    return sold, revenue


if __name__ == "__main__":
    data = load_data()
    state = initial_state(data)
    print("Данные успешно загружены")
    print("Количество продуктов:", len(data["products"]))
    print("Количество блюд:", len(data["dishes"]))
    print("Начальный бюджет:", state["budget"])
    print("Начальные запасы:", state["stocks"])
    print("E[множитель цены]:", expected_price_multiplier(data))
