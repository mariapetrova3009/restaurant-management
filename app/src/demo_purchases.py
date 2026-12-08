from models import load_data, initial_state

from bellman import (
    optimize_purchases,
    forecast_consumption
)


data = load_data()
state = initial_state(data)

# Пример прогнозируемого плана приготовления
portions = {
    "chicken_pasta": 20,
    "chicken_rice": 15,
    "tomato_pasta": 20,
    "cheese_potatoes": 15
}

# Прогноз потребления продуктов на один день
daily_consumption = forecast_consumption(
    data,
    portions
)

# Прогноз на семь дней
forecast = [
    daily_consumption.copy()
    for _ in range(data["settings"]["days"])
]

# Условный пример изменения закупочных цен
multipliers = [
    0.9,
    1.0,
    1.15,
    1.0,
    0.9,
    1.15,
    1.0
]

price_forecast = []

for multiplier in multipliers:

    prices = {}

    for product in data["products"]:

        prices[product["id"]] = (
            product["price"] * multiplier
        )

    price_forecast.append(prices)


result = optimize_purchases(
    data,
    state,
    forecast,
    price_forecast
)

print("Рекомендуемые закупки на сегодня:\n")

for product in data["products"]:

    amount = result["today"][product["id"]]

    print(f"{product['name']}: {amount:.2f} кг")

print(
    "\nСтоимость закупок сегодня:",
    round(result["today_cost"], 2),
    "руб."
)

print(
    "Расходы на весь период:",
    round(result["total_cost"], 2),
    "руб."
)

print(
    "Количество рассмотренных состояний:",
    result["states"]
)

print("\nПодробный план закупок курицы:")

for day in result["products"]["chicken"]["plan"]:

    print(
        f"День {day['day']}: "
        f"закупка {day['purchase']:.2f} кг, "
        f"остаток {day['remaining_stock']:.2f} кг"
    )