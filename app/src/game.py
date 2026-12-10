import copy
import math
import random

from achievements import (
    calculate_efficiency,
    calculate_stars,
    get_achievements,
)
from models import (
    MONEY_TOLERANCE,
    QUANTITY_TOLERANCE,
    daily_profit,
    derived_seed,
    get_dishes,
    get_products,
    initial_state,
    load_data,
    realized_sales,
    resolve_seed,
    scenario_prices,
    validate_data,
)
from simplex import check_plan, holding_cost
from solver import apply_purchases, operation_costs, solve_day


class RestaurantGame:
    """One restaurant week. Price and demand are sampled independently."""

    def __init__(self, seed=None, data=None):
        """
        Start a game.

        Args:
            seed: Master seed. None reads the configuration. Zero is valid.
            data: Optional configuration. None loads restaurant.json.
        """
        if data is None:
            self.data = load_data()
        else:
            validate_data(data)
            self.data = data
        self.base_seed = resolve_seed(seed, self.data)
        self.state = initial_state(self.data)
        self._price_rng = random.Random(derived_seed(self.base_seed, "price"))
        self._demand_rng = random.Random(derived_seed(self.base_seed, "demand"))
        self.history = []
        self.price_scenario = None
        self.current_prices = None
        self._demand_scenario = None
        self.finished = False
        self.solver_runs = 0
        self.recommendation_cache_hits = 0
        self._recommendation_cache = None
        self.start_day()

    def _sample(self, scenarios, rng):
        return rng.choices(
            scenarios,
            weights=[scenario["probability"] for scenario in scenarios],
            k=1,
        )[0]

    def annealing_seed(self):
        """
        Reproducible annealing seed for the current day.

        Returns:
            Integer seed derived from the master seed and the day.
            Repeated recommendations do not advance the price or demand streams.
        """
        return derived_seed(self.base_seed, "annealing", self.state["day"])

    def start_day(self):
        """
        Reveal today's purchase prices and draw the hidden demand scenario.

        The demand scenario is not part of the recommendation and is not shown
        until the day is resolved.
        """
        settings = self.data["settings"]
        if (
            self.state["day"] > settings["days"]
            or self.state["budget"] + MONEY_TOLERANCE < self.minimum_daily_expenses()
        ):
            self.finished = True
            self.price_scenario = None
            self.current_prices = None
            self._demand_scenario = None
            return

        self.price_scenario = self._sample(
            self.data["price_scenarios"], self._price_rng
        )
        self.current_prices = scenario_prices(self.data, self.price_scenario)
        self._demand_scenario = self._sample(
            self.data["demand_scenarios"], self._demand_rng
        )
        self._recommendation_cache = None

    def minimum_daily_expenses(self):
        """
        Lower bound on the cash required to finish a day.

        Returns:
            Fixed cost plus storage that cannot be avoided even at full output.
        """
        settings = self.data["settings"]
        storage_rates = {
            product["id"]: product["holding_cost"]
            for product in self.data["products"]
        }
        max_saving_per_portion = max(
            sum(
                storage_rates[product] * amount
                for product, amount in dish["recipe"].items()
            )
            for dish in self.data["dishes"]
        )
        storage = holding_cost(self.data, self.state["stocks"])
        minimum_storage = max(
            0,
            storage - settings["kitchen_capacity"] * max_saving_per_portion,
        )
        return settings["daily_cost"] + minimum_storage

    def _recommendation_key(self):
        settings = self.data["settings"]
        annealing = settings.get("annealing", {})
        return (
            self.state["day"],
            round(self.state["budget"], 6),
            tuple(sorted(
                (product_id, round(amount, 6))
                for product_id, amount in self.state["stocks"].items()
            )),
            tuple(self.state["previous_menu"]),
            tuple(sorted(
                (product_id, round(price, 6))
                for product_id, price in self.current_prices.items()
            )),
            self.base_seed,
            settings["purchase_step"],
            settings["menu_limit"],
            settings["kitchen_capacity"],
            settings["daily_cost"],
            settings["repeat_penalty"],
            settings.get("shortage_policy", "lexicographic"),
            tuple(sorted(
                (key, value)
                for key, value in annealing.items()
                if value is not None
            )),
            tuple(
                (scenario["id"], scenario["probability"], scenario["multiplier"])
                for scenario in self.data["price_scenarios"]
            ),
            tuple(
                (scenario["id"], scenario["probability"], scenario["multiplier"])
                for scenario in self.data["demand_scenarios"]
            ),
            settings["days"],
            tuple(
                (
                    product["id"],
                    product["price"],
                    product["holding_cost"],
                    product["max_stock"],
                )
                for product in self.data["products"]
            ),
            tuple(
                (
                    dish["id"],
                    dish["price"],
                    dish["demand"],
                    tuple(sorted(dish["recipe"].items())),
                )
                for dish in self.data["dishes"]
            ),
        )

    def get_recommendation(self):
        """
        Return the optimizer recommendation for the current morning state.

        Returns:
            A copy of the cached recommendation. Changing the copy does not
            change the cache, and a repeated call does not run the optimizer
            again or advance the demand generator.
        """
        if self.finished:
            raise ValueError("Игра завершена")
        key = self._recommendation_key()
        if (
            self._recommendation_cache is not None
            and self._recommendation_cache[0] == key
        ):
            self.recommendation_cache_hits += 1
            return copy.deepcopy(self._recommendation_cache[1])
        self.solver_runs += 1
        result = solve_day(
            self.data,
            self.state,
            self.current_prices,
            seed=self.annealing_seed(),
        )
        self._recommendation_cache = (key, result)
        return copy.deepcopy(result)

    def validate_decision(self, purchases, menu, portions):
        """
        Reject a player decision that breaks a game constraint.

        Args:
            purchases: Kilograms by product id.
            menu: Dish identifiers.
            portions: Prepared portions by dish id.

        Returns:
            True when the decision is feasible.
        """
        products = get_products(self.data)
        dishes = get_dishes(self.data)
        step = self.data["settings"]["purchase_step"]
        if any(product_id not in products for product_id in purchases):
            raise ValueError("Неизвестный продукт")
        if any(dish_id not in dishes for dish_id in menu):
            raise ValueError("Неизвестное блюдо")
        for product_id, amount in purchases.items():
            if (
                isinstance(amount, bool)
                or not isinstance(amount, (int, float))
                or not math.isfinite(amount)
                or amount < 0
            ):
                raise ValueError("Некорректная закупка")
            if abs(amount / step - round(amount / step)) > QUANTITY_TOLERANCE:
                raise ValueError("Нарушен размер шага закупки")
            total = self.state["stocks"][product_id] + amount
            if total > products[product_id]["max_stock"] + QUANTITY_TOLERANCE:
                raise ValueError("Превышена вместимость склада")
        if any(dish_id not in menu for dish_id in portions):
            raise ValueError("Нельзя готовить блюда вне меню")

        stocks = apply_purchases(self.state["stocks"], purchases)
        costs = operation_costs(
            self.data,
            stocks,
            menu,
            portions,
            purchases,
            self.current_prices,
            self.state["previous_menu"],
        )
        if not costs["feasible"]:
            raise ValueError("Недопустимый план приготовления")
        if costs["expenses"] > self.state["budget"] + MONEY_TOLERANCE:
            raise ValueError("Недостаточно средств для выполнения плана")
        if not check_plan(
            self.data,
            menu,
            stocks,
            [portions.get(dish_id, 0) for dish_id in menu],
        ):
            raise ValueError("Недопустимый план приготовления")
        return True

    def _actual_profit(self, menu, portions, purchase_cost, holding, penalty):
        _, revenue = realized_sales(
            self.data, menu, portions, self._demand_scenario
        )
        return daily_profit(
            revenue,
            purchase_cost,
            holding,
            self.data["settings"]["daily_cost"],
            penalty,
        )

    def evaluate_recommendation(self, recommendation):
        """
        Actual profit of a recommendation under the demand already drawn.

        Args:
            recommendation: Result previously returned for this morning state.

        Returns:
            Realized profit, not the expected profit stored in the recommendation.
        """
        return self._actual_profit(
            recommendation["menu"],
            recommendation["portions"],
            recommendation["purchase_cost"],
            recommendation["holding_cost"],
            recommendation["penalty"],
        )

    def play_day(self, purchases, menu, portions):
        """
        Resolve the committed plan after revealing demand.

        Args:
            purchases: Kilograms by product id.
            menu: Dish identifiers.
            portions: Prepared portions by dish id.

        Returns:
            The day's financial result. Player and algorithm profits both use
            the same revealed demand scenario.
        """
        if self.finished:
            raise ValueError("Игра уже завершена")
        self.validate_decision(purchases, menu, portions)
        algorithm_profit = None
        try:
            recommendation = self.get_recommendation()
            algorithm_profit = self.evaluate_recommendation(recommendation)
        except ValueError:
            algorithm_profit = None

        stocks = apply_purchases(self.state["stocks"], purchases)
        costs = operation_costs(
            self.data,
            stocks,
            menu,
            portions,
            purchases,
            self.current_prices,
            self.state["previous_menu"],
        )
        sold, revenue = realized_sales(
            self.data, menu, portions, self._demand_scenario
        )
        profit = daily_profit(
            revenue,
            costs["purchase_cost"],
            costs["holding_cost"],
            costs["daily_cost"],
            costs["penalty"],
        )
        efficiency = None
        if algorithm_profit is not None:
            efficiency = calculate_efficiency(profit, algorithm_profit)
        price_name = self.price_scenario["name"]
        demand_name = self._demand_scenario["name"].lower()
        result = {
            "day": self.state["day"],
            "scenario": f"{price_name}, {demand_name}",
            "price_scenario": self.price_scenario["id"],
            "demand_scenario": self._demand_scenario["id"],
            "purchases": purchases.copy(),
            "menu": list(menu),
            "portions": portions.copy(),
            "sold": sold,
            "revenue": revenue,
            "purchase_cost": costs["purchase_cost"],
            "holding_cost": costs["holding_cost"],
            "daily_cost": costs["daily_cost"],
            "penalty": costs["penalty"],
            "profit": profit,
            "budget": self.state["budget"] + profit,
            "remaining_stocks": costs["remaining_stocks"].copy(),
            "algorithm_profit": algorithm_profit,
            "expected_algorithm_profit": (
                None if algorithm_profit is None else recommendation["expected_profit"]
            ),
            "efficiency": efficiency,
            "stars": calculate_stars(efficiency),
        }
        self.history.append(result)
        self.state["budget"] += profit
        self.state["total_profit"] += profit
        self.state["stocks"] = costs["remaining_stocks"]
        self.state["previous_menu"] = list(menu)
        self.state["day"] += 1
        self.start_day()
        return result

    def play_automatic_day(self):
        """
        Play the cached recommendation for the current day.

        Returns:
            The same result structure as a manual day.
        """
        recommendation = self.get_recommendation()
        return self.play_day(
            recommendation["purchases"],
            recommendation["menu"],
            recommendation["portions"],
        )

    def get_summary(self):
        """
        Summarize the days already played.

        Returns:
            Budget identity, stars, efficiency and the end-of-game outcome.
        """
        total_stars = sum(day.get("stars", 0) for day in self.history)
        efficiencies = [
            day["efficiency"]
            for day in self.history
            if day.get("efficiency") is not None
        ]
        average_efficiency = (
            sum(efficiencies) / len(efficiencies) if efficiencies else None
        )
        outcome = None
        if self.finished:
            if len(self.history) < self.data["settings"]["days"]:
                outcome = "bankruptcy"
            else:
                profit = round(self.state["total_profit"], 2)
                if profit > 0:
                    outcome = "victory"
                elif profit < 0:
                    outcome = "loss"
                else:
                    outcome = "break_even"
        return {
            "outcome": outcome,
            "days_played": len(self.history),
            "initial_budget": self.data["settings"]["initial_budget"],
            "final_budget": self.state["budget"],
            "total_profit": self.state["total_profit"],
            "total_revenue": sum(day["revenue"] for day in self.history),
            "total_sold": sum(sum(day["sold"].values()) for day in self.history),
            "total_stars": total_stars,
            "max_stars": len(self.history) * 3,
            "average_efficiency": average_efficiency,
            "achievements": get_achievements(self.history),
        }
