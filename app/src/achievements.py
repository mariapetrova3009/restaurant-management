import math


# Оценка результата игрока относительно алгоритма
def calculate_efficiency(player_profit, algorithm_profit):

    if not math.isfinite(player_profit):
        raise ValueError("Некорректная прибыль игрока")

    if not math.isfinite(algorithm_profit):
        raise ValueError("Некорректная прибыль алгоритма")

    if algorithm_profit <= 0:
        return None

    return max(
        0,
        player_profit / algorithm_profit * 100
    )


# Количество звёзд за игровой день
def calculate_stars(efficiency):

    if efficiency is None:
        return 0

    if efficiency >= 95:
        return 3

    if efficiency >= 75:
        return 2

    if efficiency >= 50:
        return 1

    return 0


# Оценка качества решения
def efficiency_message(efficiency):

    if efficiency is None:
        return "Результат оценивается по прибыли"

    if efficiency > 100:
        return "Вы превзошли результат алгоритма!"

    if efficiency >= 95:
        return "Отличное управление рестораном!"

    if efficiency >= 75:
        return "Хороший результат!"

    if efficiency >= 50:
        return "Стратегию можно улучшить"

    return "Попробуйте рекомендации алгоритмов"


# Получение игровых достижений
def get_achievements(history):

    achievements = []

    if not history:
        return achievements

    total_profit = sum(
        day["profit"]
        for day in history
    )

    total_sold = sum(
        sum(day["sold"].values())
        for day in history
    )

    if len(history) >= 1:

        achievements.append({
            "name": "Первый рабочий день",
            "description": "Завершён первый день работы"
        })

    if total_profit >= 50000:

        achievements.append({
            "name": "Успешный управляющий",
            "description": "Прибыль достигла 50 000 рублей"
        })

    if total_profit >= 100000:

        achievements.append({
            "name": "Ресторанный бизнес",
            "description": "Прибыль достигла 100 000 рублей"
        })

    if total_sold >= 300:

        achievements.append({
            "name": "Популярный ресторан",
            "description": "Продано не менее 300 порций"
        })

    if any(
        day.get("efficiency") is not None
        and day["efficiency"] > 100
        for day in history
    ):

        achievements.append({
            "name": "Мастер оптимизации",
            "description": "Результат игрока лучше алгоритма"
        })

    if len(history) >= 7:

        achievements.append({
            "name": "Успешная неделя",
            "description": "Завершены семь игровых дней"
        })

    if len(history) >= 7 and all(
        day["profit"] > 0
        for day in history
    ):

        achievements.append({
            "name": "Стабильный бизнес",
            "description": "Каждый игровой день принёс прибыль"
        })

    return achievements