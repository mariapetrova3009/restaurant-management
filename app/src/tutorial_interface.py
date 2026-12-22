from tutorial import (
    bellman_task,
    simplex_task,
    annealing_task,
    check_bellman_answer,
    check_simplex_answer,
    check_annealing_answer,
    check_question,
    question_bank,
    QUESTIONS
)


from palette import BROWN, CREAM, DARK_GREEN, GOLD, GREEN, RED, WHITE


class TutorialInterface:

    def __init__(self, interface):

        self.ui = interface

        self.method = None

        self.purchases = [0, 0, 0]

        self.portions = [0, 0]

        self.menu = []

        self.result = None

        self.hint = False

        self.question_result = None

        self.question_index = 0

        self.completed = set()

        self.task = annealing_task()

    def start(self, method):

        self.method = method

        self.purchases = [0, 0, 0]

        self.portions = [0, 0]

        self.menu = []

        self.result = None

        self.hint = False

        self.question_result = None

        self.question_index = 0

        self.ui.change_page("tutorial_task")

    def show_hint(self):

        self.hint = not self.hint

    def change_purchase(self, index, direction):

        self.purchases[index] = max(
            0,
            min(10, self.purchases[index] + direction)
        )

        self.result = None
        self.ui.error = ""

    def change_portion(self, index, direction):

        self.portions[index] = max(
            0,
            min(30, self.portions[index] + direction)
        )

        self.result = None
        self.ui.error = ""

    def toggle_dish(self, dish_id):

        if dish_id in self.menu:

            self.menu.remove(dish_id)

        elif len(self.menu) < self.task["menu_limit"]:

            self.menu.append(dish_id)

        else:

            limit = self.task["menu_limit"]
            self.ui.show_error(f"Можно выбрать не более {limit} блюд")

            return

        self.result = None
        self.ui.error = ""

    def check_answer(self):

        try:

            if self.method == "bellman":

                self.result = check_bellman_answer(
                    self.purchases
                )

            elif self.method == "simplex":

                self.result = check_simplex_answer(
                    self.portions
                )

            else:

                self.result = check_annealing_answer(
                    self.menu
                )

            self.ui.error = ""
            self.ui.audio.play("success" if self.result["success"] else "error")

        except ValueError as error:

            self.result = None
            self.ui.show_error(str(error))

    def draw_menu(self):
        ui = self.ui
        ui.draw_background("restaurant")
        ui.text("Школа управляющего", 40, 40, ui.title_font, CREAM)
        ui.text("Три практических уровня по методам оптимизации",
                40, 97, ui.font, WHITE)

        levels = [
            ("bellman", "buyer", "Закупщик", "Метод Беллмана",
             "Спланируйте выгодные закупки"),
            ("simplex", "chef", "Шеф-повар", "Симплекс-метод",
             "Распределите ресурсы кухни"),
            ("annealing", "manager", "Управляющий", "Имитация отжига",
             "Составьте выгодное меню")
        ]

        for i, (method, character, title, subtitle, description) in enumerate(levels):
            x = 40 + i * 405
            ui.card(x, 145, 390, 515)
            size = (245, 306)
            ui.draw_image(ui.assets.character(character, size), x + 72, 157, size)
            ui.text(title, x + 20, 471, ui.medium_font)
            ui.text(subtitle, x + 20, 504, ui.font, GREEN)
            ui.text(description, x + 20, 533, ui.small_font)
            completed = method in self.completed
            ui.text("✓  Пройден" if completed else "Не пройден", x + 20, 562,
                    ui.small_font, GREEN if completed else BROWN)
            ui.button(
                "Начать уровень", x + 20, 598, 350, 44,
                lambda m=method: self.start(m), GOLD
            )

        ui.button("Назад", 40, 700, 200, 55,
                  lambda: ui.change_page("main_menu"), BROWN)

    def draw_task(self):
        background = {"bellman": "market", "simplex": "kitchen", "annealing": "restaurant"}
        self.ui.draw_background(background[self.method])
        self.ui.card(20, 16, 1240, 196 if self.method != "annealing" else 148, CREAM)

        if self.method == "bellman":

            self.draw_bellman()

        elif self.method == "simplex":

            self.draw_simplex()

        else:

            self.draw_annealing()

        self.draw_controls()

    def draw_bellman(self):

        ui = self.ui

        task = bellman_task()

        ui.text(
            "Уровень 1. Метод Беллмана",
            40, 30,
            ui.title_font
        )

        ui.text(
            "Закупите продукты на три дня с минимальными расходами.",
            40, 95
        )

        ui.text(
            "Потребность — 2 кг в день. Хранение — 10 руб. за кг.",
            40, 130
        )

        ui.text(
            "Вместимость склада — 10 кг. Начальный запас — 0 кг.",
            40, 160
        )

        for i in range(3):

            x = 40 + i * 405

            ui.card(x, 220, 385, 250)

            ui.text(
                f"День {i + 1}",
                x + 25, 240,
                ui.medium_font
            )

            ui.text(
                f"Цена: {task['prices'][i]} руб./кг",
                x + 25, 290
            )

            ui.text(
                "Потребность: 2 кг",
                x + 25, 330
            )

            ui.button(
                "-",
                x + 35, 390, 50, 45,
                lambda index=i:
                    self.change_purchase(index, -1)
            )

            ui.text(
                f"{self.purchases[i]} кг",
                x + 190, 412,
                ui.medium_font,
                center=True
            )

            ui.button(
                "+",
                x + 300, 390, 50, 45,
                lambda index=i:
                    self.change_purchase(index, 1)
            )

        if self.hint:

            ui.card(40, 481, 1200, 44, CREAM)
            ui.text(
                "Подсказка: сравните будущий рост цен с расходами на хранение.",
                40, 495,
                ui.small_font,
                GREEN
            )

        if self.result is not None:

            self.draw_result(
                "Ваши расходы",
                self.result["player_cost"],
                "Минимальные расходы",
                self.result["optimal_cost"]
            )

    def draw_simplex(self):

        ui = self.ui

        ui.text(
            "Уровень 2. Симплекс-метод",
            40, 30,
            ui.title_font
        )

        ui.text(
            "Приготовьте блюда так, чтобы получить максимальную выручку.",
            40, 95
        )

        ui.text(
            "Запасы: курица — 3 кг, рис — 3 кг, макароны — 3 кг.",
            40, 130
        )

        ui.text(
            "Остальные ингредиенты имеются в достаточном количестве.",
            40, 160
        )

        ui.text(
            "Спрос: до 25 порций пасты и до 22 порций риса с курицей.",
            40, 187, ui.small_font
        )

        dishes = [
            (
                "Паста с курицей",
                "450 руб.",
                "0.15 кг курицы, 0.12 кг макарон"
            ),
            (
                "Рис с курицей",
                "390 руб.",
                "0.15 кг курицы, 0.12 кг риса"
            )
        ]

        for i, dish in enumerate(dishes):

            x = 40 + i * 610

            ui.card(x, 220, 590, 250)

            ui.text(
                dish[0],
                x + 25, 245,
                ui.medium_font
            )

            ui.text(
                "Цена: " + dish[1],
                x + 25, 290
            )

            ui.text(
                dish[2],
                x + 25, 330
            )

            ui.button(
                "-",
                x + 40, 390, 50, 45,
                lambda index=i:
                    self.change_portion(index, -1)
            )

            ui.text(
                f"{self.portions[i]} порций",
                x + 290, 412,
                ui.medium_font,
                center=True
            )

            ui.button(
                "+",
                x + 495, 390, 50, 45,
                lambda index=i:
                    self.change_portion(index, 1)
            )

        if self.hint:

            ui.card(40, 481, 1200, 44, CREAM)
            ui.text(
                "Подсказка: оба блюда требуют одинаковое количество курицы.",
                40, 495,
                ui.small_font,
                GREEN
            )

        if self.result is not None:

            self.draw_result(
                "Ваша выручка",
                self.result["player_value"],
                "Максимальная выручка",
                self.result["optimal_value"]
            )

    def draw_annealing(self):

        ui = self.ui

        ui.text(
            "Уровень 3. Имитация отжига",
            40, 30,
            ui.title_font
        )

        limit = self.task["menu_limit"]
        ui.text(
            f"Выберите от одного до {limit} блюд с максимальной ожидаемой выгодой.",
            40, 90
        )

        ui.text(
            f"Выбрано блюд: {len(self.menu)} из {limit}",
            40, 125
        )

        dishes = self.task["data"]["dishes"]

        for i, dish in enumerate(dishes):

            column = i % 4
            row = i // 4

            x = 40 + column * 305
            y = 180 + row * 150

            selected = dish["id"] in self.menu

            ui.card(x, y, 285, 135, CREAM if selected else WHITE, selected)

            ui.text(
                dish["name"],
                x + 15, y + 15,
                ui.small_font
            )

            ui.text(
                f"{dish['price']} руб. | Базовый спрос: {dish['demand']}",
                x + 15, y + 50,
                ui.small_font
            )

            ui.button(
                "Убрать" if selected else "Выбрать",
                x + 15, y + 90, 255, 30,
                lambda did=dish["id"]:
                    self.toggle_dish(did),
                BROWN if selected else GREEN
            )

        if self.hint:

            ui.card(40, 481, 1200, 44, CREAM)
            ui.text(
                "Подсказка: учитывайте не только цену, но и расход общих ресурсов.",
                40, 495,
                ui.small_font,
                GREEN
            )

        if self.result is not None:

            self.draw_result(
                "Ваше решение",
                self.result["player_value"],
                "Результат отжига",
                self.result["algorithm_value"]
            )

    def draw_result(
        self,
        player_label,
        player_value,
        algorithm_label,
        algorithm_value
    ):

        ui = self.ui

        ui.card(40, 535, 1200, 110)

        ui.text(
            f"{player_label}: {player_value:.2f} руб.",
            60, 550
        )

        ui.text(
            f"{algorithm_label}: {algorithm_value:.2f} руб.",
            60, 585
        )

        if self.result["success"]:

            message = "Отличный результат!"

            color = GREEN

        else:

            message = "Попробуйте улучшить решение"

            color = BROWN

        ui.text(
            message,
            760, 570,
            ui.medium_font,
            color
        )

    def draw_controls(self):

        ui = self.ui

        ui.button(
            "Назад",
            40, 700, 160, 55,
            lambda: ui.change_page("tutorial_menu"),
            BROWN
        )

        ui.button(
            "Подсказка",
            220, 700, 200, 55,
            self.show_hint,
            BROWN
        )

        ui.button(
            "Проверить решение",
            440, 700, 350, 55,
            self.check_answer
        )

        if self.result is not None:

            ui.button(
                "Проверка знаний",
                810, 700, 430, 55,
                lambda: ui.change_page("tutorial_question")
            )

    def answer_question(self, answer):

        self.question_result = check_question(
            self.method,
            answer,
            self.question_index,
        )

        correct = self.question_result["correct"]
        self.ui.audio.play("success" if correct else "error")
        last = self.question_index == len(question_bank(self.method)) - 1
        if correct and last:
            self.completed.add(self.method)

    def next_question(self):

        self.question_index += 1
        self.question_result = None

    def draw_question(self):

        ui = self.ui

        bank = question_bank(self.method)
        question = bank[self.question_index]
        ui.draw_background("restaurant")
        ui.card(100, 28, 1080, 76, (*DARK_GREEN, 245))

        ui.text(
            f"Проверка знаний · {self.question_index + 1}/{len(bank)}",
            640, 66,
            ui.title_font, CREAM,
            center=True
        )

        ui.card(100, 140, 1080, 500)

        ui.text(
            question["question"],
            640, 190,
            ui.medium_font,
            center=True
        )

        for i, answer in enumerate(question["answers"]):

            ui.button(
                answer,
                200, 260 + i * 90, 880, 60,
                lambda index=i:
                    self.answer_question(index)
            )

        if self.question_result is not None:

            correct = self.question_result["correct"]

            ui.text(
                "Правильно!" if correct else "Попробуйте ещё раз",
                640, 550,
                ui.medium_font,
                GREEN if correct else RED,
                center=True
            )

            ui.text(
                self.question_result["explanation"],
                640, 600,
                ui.small_font,
                center=True
            )

        ui.button(
            "Назад",
            40, 700, 200, 55,
            lambda: ui.change_page("tutorial_task"),
            BROWN
        )

        if (
            self.question_result is not None
            and self.question_result["correct"]
            and self.question_index < len(question_bank(self.method)) - 1
        ):

            ui.button(
                "Следующий вопрос",
                900, 700, 340, 55,
                self.next_question,
                GOLD
            )

        if (
            self.question_result is not None
            and self.question_result["correct"]
            and self.question_index == len(question_bank(self.method)) - 1
        ):

            ui.button(
                "К списку уровней",
                900, 700, 340, 55,
                lambda: ui.change_page("tutorial_menu")
            )
