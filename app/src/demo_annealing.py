from pathlib import Path

import matplotlib.pyplot as plt

from models import load_data, initial_state, get_dishes
from annealing import optimize_menu


data = load_data()
state = initial_state(data)
dishes = get_dishes(data)

result = optimize_menu(
    data,
    state["stocks"]
)

print("Лучшее найденное меню:\n")

for dish_id in result["menu"]:

    count = result["production"]["portions"][dish_id]

    print(
        f"{dishes[dish_id]['name']}: "
        f"{count} порций"
    )

print(
    "\nОжидаемая выручка:",
    round(result["production"]["expected_revenue"], 2)
)

print(
    "Стоимость хранения:",
    round(result["production"]["holding_cost"], 2)
)

print(
    "Штраф за повторение:",
    result["penalty"]
)

print(
    "Значение целевой функции:",
    round(result["value"], 2)
)

print(
    "Рассмотрено меню:",
    result["evaluated_menus"]
)

print(
    "Принято ухудшений:",
    result["accepted_worse"]
)

plt.figure(figsize=(9, 5))

plt.plot(result["history"])

plt.xlabel("Номер итерации")

plt.ylabel("Лучшее значение целевой функции, руб.")

plt.title("Сходимость метода имитации отжига")

plt.grid(alpha=0.3)

plt.tight_layout()

output_dir = (
    Path(__file__).resolve().parents[1]
    / "results"
)

output_dir.mkdir(exist_ok=True)

plt.savefig(
    output_dir / "annealing_convergence.png",
    dpi=150
)

plt.show()