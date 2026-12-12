from models import load_data, initial_state
from simplex import simplex
from bellman import optimize_product_purchases
from annealing import (
    acceptance_probability as metropolis_probability,
    evaluate_menu,
    optimize_menu,
)


# Обучающее задание по методу Беллмана
def bellman_task():

    return {
        "demands": [2, 2, 2],
        "prices": [100, 200, 300],
        "holding_cost": 10,
        "initial_stock": 0,
        "max_stock": 10
    }


# Проверка решения игрока по методу Беллмана
def check_bellman_answer(purchases):

    task = bellman_task()

    if len(purchases) != 3:
        raise ValueError("Необходимо указать закупки на три дня")

    stock = task["initial_stock"]

    total_cost = 0
    days = []

    for i in range(3):

        purchase = purchases[i]

        if type(purchase) is not int or purchase < 0:
            raise ValueError("Закупки должны быть целыми и неотрицательными")

        stock += purchase

        if stock > task["max_stock"]:
            raise ValueError(
                f"День {i + 1}: превышена вместимость склада"
            )

        if stock < task["demands"][i]:
            raise ValueError(
                f"День {i + 1}: недостаточно продуктов"
            )

        stock -= task["demands"][i]

        purchase_cost = purchase * task["prices"][i]

        storage_cost = stock * task["holding_cost"]

        total_cost += purchase_cost + storage_cost

        days.append({
            "day": i + 1,
            "stock": stock,
            "cost": purchase_cost + storage_cost
        })

    optimal = optimize_product_purchases(
        initial_stock=task["initial_stock"],
        demands=task["demands"],
        prices=task["prices"],
        holding_cost=task["holding_cost"],
        max_stock=task["max_stock"],
        purchase_step=1
    )

    optimal_cost = optimal["total_cost"]

    difference = total_cost - optimal_cost

    return {
        "player_cost": total_cost,
        "optimal_cost": optimal_cost,
        "difference": difference,
        "optimal_purchases": [
            day["purchase"]
            for day in optimal["plan"]
        ],
        "days": days,
        "success": abs(difference) < 1e-8
    }


# Обучающее задание по симплекс-методу
def simplex_task():

    return {
        "prices": [450, 390],
        "A": [
            [0.15, 0.15],
            [0.12, 0],
            [0, 0.12],
            [1, 0],
            [0, 1]
        ],
        "b": [3, 3, 3, 25, 22]
    }


# Проверка решения игрока по симплекс-методу
def check_simplex_answer(portions):

    task = simplex_task()

    if len(portions) != 2:
        raise ValueError("Необходимо указать количество двух блюд")

    for count in portions:

        if type(count) is not int or count < 0:
            raise ValueError("Количество порций должно быть целым")

    for row, limit in zip(task["A"], task["b"]):

        used = sum(
            coefficient * count
            for coefficient, count in zip(row, portions)
        )

        if used > limit + 1e-8:
            raise ValueError(
                "Превышены запасы продуктов или спрос"
            )

    player_value = sum(
        price * count
        for price, count in zip(
            task["prices"], portions
        )
    )

    optimal = simplex(
        task["prices"],
        task["A"],
        task["b"]
    )

    difference = optimal["value"] - player_value

    return {
        "player_value": player_value,
        "optimal_value": optimal["value"],
        "optimal_portions": optimal["x"].tolist(),
        "difference": difference,
        "success": abs(difference) < 1e-8
    }


# Обучающее задание по имитации отжига
def annealing_task():

    data = load_data()

    state = initial_state(data)

    return {
        "data": data,
        "stocks": state["stocks"],
        "menu_limit": data["settings"]["menu_limit"]
    }


# Проверка выбранного игроком меню
def check_annealing_answer(menu):

    task = annealing_task()

    data = task["data"]

    dish_ids = {
        dish["id"]
        for dish in data["dishes"]
    }

    if not menu:
        raise ValueError("Выберите хотя бы одно блюдо")

    if len(menu) > task["menu_limit"]:
        raise ValueError("Превышен размер меню")

    if len(menu) != len(set(menu)):
        raise ValueError("В меню есть повторяющиеся блюда")

    if not set(menu).issubset(dish_ids):
        raise ValueError("Неизвестное блюдо")

    player = evaluate_menu(
        data,
        menu,
        task["stocks"],
        previous_menu=[]
    )

    algorithm = optimize_menu(
        data,
        task["stocks"],
        previous_menu=[],
        seed=42
    )

    difference = (
        algorithm["value"] - player["value"]
    )

    return {
        "player_value": player["value"],
        "algorithm_value": algorithm["value"],
        "algorithm_menu": algorithm["menu"],
        "difference": difference,
        "success": difference <= 1e-8
    }


# Вероятность принятия ухудшающего решения
def acceptance_probability(current, candidate, temperature):
    """
    Probability of accepting a candidate menu value.

    Args:
        current: Value of the current solution.
        candidate: Value of the neighbor.
        temperature: Positive temperature.

    Returns:
        Metropolis probability for maximization.
    """
    return metropolis_probability(candidate - current, temperature)


# Вопросы для проверки понимания методов
QUESTIONS = {

    "bellman": {
        "question": "Что учитывает метод Беллмана?",
        "answers": [
            "Только расходы текущего дня",
            "Текущие и будущие расходы",
            "Только количество продуктов"
        ],
        "correct": 1,
        "explanation": (
            "Метод Беллмана учитывает текущие затраты "
            "и оптимальные затраты будущих этапов."
        ),
        "follow_ups": [
            {
                "question": "Что является состоянием в задаче закупки?",
                "answers": [
                    "Цена блюда",
                    "Запас продукта перед закупкой",
                    "Число гостей",
                ],
                "correct": 1,
                "explanation": (
                    "Состояние — запас до закупки. "
                    "Управление — объём закупки."
                ),
            },
            {
                "question": "Чему равна функция Беллмана после последнего дня?",
                "answers": [
                    "Цене остатка",
                    "Нулю: остаток не продаётся",
                    "Прогнозному спросу",
                ],
                "correct": 1,
                "explanation": (
                    "Терминальное условие равно нулю. "
                    "Ликвидационной стоимости остатков нет."
                ),
            },
            {
                "question": "Если прогноз больше вместимости склада?",
                "answers": [
                    "Алгоритм останавливается с ошибкой",
                    "Покрывается доступная часть, остальное — дефицит",
                    "Закупка превышает вместимость",
                ],
                "correct": 1,
                "explanation": (
                    "Дефицит прогноза минимизируется, "
                    "затем минимизируются затраты. "
                    "Этот штраф не вычитается из прибыли."
                ),
            },
        ],
    },

    "simplex": {
        "question": "Для каких задач применяется симплекс-метод?",
        "answers": [
            "Для задач линейного программирования",
            "Для любых нелинейных функций",
            "Только для случайных процессов"
        ],
        "correct": 0,
        "explanation": (
            "Симплекс-метод решает задачи "
            "линейного программирования."
        ),
        "follow_ups": [
            {
                "question": "Какой столбец входит в базис по правилу Бланда?",
                "answers": [
                    "С наибольшим коэффициентом",
                    "С наименьшим номером среди улучшающих",
                    "Случайный допустимый столбец",
                ],
                "correct": 1,
                "explanation": (
                    "Правило Бланда выбирает наименьший номер "
                    "и не зацикливается на вырожденных задачах."
                ),
            },
            {
                "question": "Когда решение задачи максимизации оптимально?",
                "answers": [
                    "В строке цели нет отрицательных оценок",
                    "Правая часть отрицательна",
                    "В базисе осталась искусственная переменная",
                ],
                "correct": 0,
                "explanation": (
                    "Если все оценки неотрицательны, "
                    "ввод новой переменной не увеличивает цель."
                ),
            },
            {
                "question": "Зачем нужна первая фаза симплекс-метода?",
                "answers": [
                    "Чтобы сразу получить целые порции",
                    "Чтобы найти допустимый начальный базис",
                    "Чтобы повысить температуру отжига",
                ],
                "correct": 1,
                "explanation": (
                    "Первая фаза ищет допустимое решение. "
                    "Если искусственные переменные не обнуляются, "
                    "система несовместна."
                ),
            },
        ],
    },

    "annealing": {
        "question": "Зачем отжиг принимает ухудшающие решения?",
        "answers": [
            "Чтобы быстрее остановить поиск",
            "Чтобы увеличить температуру",
            "Чтобы иметь возможность выйти из локального оптимума"
        ],
        "correct": 2,
        "explanation": (
            "Принятие ухудшений позволяет исследовать "
            "другие области пространства решений."
        ),
        "follow_ups": [
            {
                "question": "Чему равно изменение цели, если новое меню хуже на 10?",
                "answers": ["10", "−10", "0"],
                "correct": 1,
                "explanation": "ΔF = F(новое) − F(текущее). Ухудшение даёт отрицательное ΔF.",
            },
            {
                "question": "При ΔF = −10 и T = 10 вероятность принятия равна",
                "answers": ["1", "exp(−1)", "0"],
                "correct": 1,
                "explanation": "Для максимизации P = exp(ΔF / T) = exp(−1).",
            },
            {
                "question": "Как температура влияет на принятие ухудшения?",
                "answers": [
                    "При охлаждении вероятность падает",
                    "При охлаждении вероятность растёт",
                    "Температура не влияет на вероятность",
                ],
                "correct": 0,
                "explanation": (
                    "Чем ниже температура, тем меньше "
                    "вероятность принять ухудшающее меню."
                ),
            },
        ],
    },
}


def question_bank(method):
    """
    Return the main question and the short follow-up questions.

    Args:
        method: bellman, simplex or annealing.

    Returns:
        List of question dictionaries in display order.
    """
    question = QUESTIONS[method]
    return [question, *question.get("follow_ups", [])]


def check_question(method, answer, index=0):
    """
    Check one tutorial question.

    Args:
        method: bellman, simplex or annealing.
        answer: Selected answer index.
        index: Position in the question bank. Zero is the original question.

    Returns:
        Whether the answer is correct and the explanation.
    """
    question = question_bank(method)[index]
    return {
        "correct": answer == question["correct"],
        "explanation": question["explanation"],
    }