from models import load_data, initial_state, get_dishes
from simplex import optimize_production


data = load_data()
state = initial_state(data)
dishes = get_dishes(data)

menu = [
    "chicken_pasta",
    "chicken_rice",
    "tomato_pasta",
    "cheese_potatoes"
]

result = optimize_production(
    data,
    menu,
    state["stocks"]
)

print("План приготовления:\n")

for dish_id, count in result["portions"].items():
    name = dishes[dish_id]["name"]
    print(f"{name}: {count} порций")

print(
    "\nОжидаемая выручка:",
    round(result["expected_revenue"], 2),
    "руб."
)

print(
    "Стоимость хранения:",
    round(result["holding_cost"], 2),
    "руб."
)

print(
    "Количество итераций:",
    result["iterations"]
)

print("\nОставшиеся продукты:")

for product in data["products"]:
    amount = result["remaining_stocks"][product["id"]]

    print(f"{product['name']}: {amount:.2f} кг")