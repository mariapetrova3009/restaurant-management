from game import RestaurantGame


game = RestaurantGame(seed=42)

print("=" * 50)
print("УПРАВЛЕНИЕ РЕСТОРАНОМ")
print("=" * 50)

while not game.finished:

    recommendation = game.get_recommendation()
    result = game.play_day(
        recommendation["purchases"],
        recommendation["menu"],
        recommendation["portions"]
    )

    print(f"\nДень {result['day']}")

    measurements = recommendation["algorithm_measurements"]
    stages = (
        ("Беллман", "bellman", "bellman_states", "состояний"),
        ("Имитация отжига", "annealing", "annealing_iterations", "итераций"),
        ("Симплекс-метод", "simplex", "simplex_iterations", "итераций"),
    )
    for name, key, count_key, unit in stages:
        duration, value = measurements[key]
        print(
            f"{name}: {duration * 1000:.3f} мс, "
            f"{recommendation[count_key]} {unit}, цель {value:.4f} руб."
        )
    print(f"Отжиг: оценено меню — {recommendation['evaluated_menus']}")
    print("Проверка ограничений: итоговые закупка, меню и порции допустимы")

    print("Сценарий:", result["scenario"])

    print(
        "Приготовлено:",
        sum(result["portions"].values())
    )

    print(
        "Продано:",
        sum(result["sold"].values())
    )

    print(
        "Выручка:",
        round(result["revenue"], 2)
    )

    print(
        "Закупки:",
        round(result["purchase_cost"], 2)
    )

    print(
        "Хранение:",
        round(result["holding_cost"], 2)
    )

    print(
        "Прибыль:",
        round(result["profit"], 2)
    )

    print(
        "Текущий бюджет:",
        round(result["budget"], 2)
    )

    print("-" * 50)


summary = game.get_summary()

print("\nИТОГИ ИГРЫ")

print(
    "Начальный бюджет:",
    summary["initial_budget"]
)

print(
    "Конечный бюджет:",
    round(summary["final_budget"], 2)
)

print(
    "Итоговая прибыль:",
    round(summary["total_profit"], 2)
)

print(
    "Всего продано порций:",
    summary["total_sold"]
)
