import sys
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from bellman import optimize_product_purchases


# Проверка выгодной закупки заранее
def test_purchase_in_advance():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 200, 300],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    assert result["total_cost"] == pytest.approx(660)

    assert result["plan"][0]["purchase"] == 6
    assert result["plan"][1]["purchase"] == 0
    assert result["plan"][2]["purchase"] == 0


# Проверка одинаковых цен
def test_constant_prices():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 100, 100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    purchases = [
        day["purchase"]
        for day in result["plan"]
    ]

    assert purchases == [2, 2, 2]

    assert result["total_cost"] == pytest.approx(600)


# Проверка использования начального запаса
def test_initial_stock():

    result = optimize_product_purchases(
        initial_stock=4,
        demands=[2, 2],
        prices=[100, 100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    assert result["plan"][0]["purchase"] == 0
    assert result["plan"][1]["purchase"] == 0

    assert result["total_cost"] == pytest.approx(20)


# Проверка отсутствия потребности
def test_zero_demand():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[0, 0, 0],
        prices=[100, 100, 100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    assert result["total_cost"] == 0


# Проверка вместимости склада
def test_storage_limit():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 200, 300],
        holding_cost=10,
        max_stock=4,
        purchase_step=1
    )

    assert result["total_cost"] == pytest.approx(840)

    for day in result["plan"]:

        available = (
            day["initial_stock"]
            + day["purchase"]
        )

        assert available <= 4

        assert day["remaining_stock"] >= 0


# Проверка невозможной задачи
def test_impossible_demand():
    result = optimize_product_purchases(
        initial_stock=0,
        demands=[10],
        prices=[100],
        holding_cost=10,
        max_stock=5,
        purchase_step=1,
    )

    assert result["plan"][0]["purchase"] == 5
    assert result["plan"][0]["shortage"] == 5
    assert result["plan"][0]["remaining_stock"] == 0
    assert result["total_shortage"] == 5
    assert result["total_cost"] == pytest.approx(500)


# Проверка дробного шага закупки
def test_fractional_purchase():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[0.7],
        prices=[100],
        holding_cost=10,
        max_stock=5,
        purchase_step=0.5
    )

    assert result["plan"][0]["purchase"] == 1

    assert result["plan"][0]["remaining_stock"] == (
        pytest.approx(0.3)
    )

    assert result["total_cost"] == pytest.approx(103)


def _enumerate_purchases(initial, demands, prices, holding, max_stock, step):
    best = None

    def search(day, stock, cost, shortage, plan):
        nonlocal best
        if day == len(demands):
            candidate = (shortage, round(cost, 6), tuple(plan))
            if best is None or candidate < best:
                best = candidate
            return
        packages = int((max_stock - stock) / step + 1e-9)
        for count in range(packages + 1):
            purchase = count * step
            available = stock + purchase
            covered = min(available, demands[day])
            remaining = available - covered
            search(
                day + 1,
                remaining,
                cost + purchase * prices[day] + remaining * holding,
                shortage + demands[day] - covered,
                plan + [purchase],
            )

    search(0, initial, 0, 0, [])
    return best


def test_dynamic_programming_matches_enumeration():
    cases = [
        (0, [2, 2, 2], [100, 200, 300], 10, 10, 1),
        (0, [0, 0], [50, 80], 5, 4, 1),
        (1, [2, 1], [40, 40], 3, 3, 1),
        (0, [4], [20], 1, 2, 1),
    ]
    for initial, demands, prices, holding, limit, step in cases:
        result = optimize_product_purchases(
            initial, demands, prices, holding, limit, step
        )
        shortage, cost, plan = _enumerate_purchases(
            initial, demands, prices, holding, limit, step
        )
        assert [day["purchase"] for day in result["plan"]] == list(plan)
        direct_cost = sum(
            day["purchase_cost"] + day["holding_cost"] for day in result["plan"]
        )
        assert result["total_cost"] == pytest.approx(cost)
        assert result["total_cost"] == pytest.approx(direct_cost)
        assert result["total_shortage"] == pytest.approx(shortage)


def test_last_day_does_not_buy_extra_stock():
    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2],
        prices=[100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1,
    )
    assert result["plan"][0]["purchase"] == 2
    assert result["plan"][0]["remaining_stock"] == 0


def test_zero_penalty_allows_shortage_but_lexicographic_covers_demand():
    covered = optimize_product_purchases(
        initial_stock=0,
        demands=[2],
        prices=[100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1,
    )
    ignored = optimize_product_purchases(
        initial_stock=0,
        demands=[2],
        prices=[100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1,
        shortage_penalty=0,
    )
    assert covered["plan"][0]["purchase"] == 2
    assert ignored["plan"][0]["purchase"] == 0
    assert ignored["total_cost"] == 0


def test_purchase_plan_respects_stock_balance():
    result = optimize_product_purchases(
        initial_stock=1,
        demands=[2, 2],
        prices=[30, 40],
        holding_cost=5,
        max_stock=6,
        purchase_step=1,
    )
    stock = 1
    for day in result["plan"]:
        assert day["initial_stock"] == pytest.approx(stock)
        available = stock + day["purchase"]
        assert available <= 6
        assert day["purchase"] == pytest.approx(round(day["purchase"]))
        assert day["remaining_stock"] == pytest.approx(
            available - min(available, day["demand"])
        )
        stock = day["remaining_stock"]
