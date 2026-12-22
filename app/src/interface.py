import math
from collections import deque

import pygame

from game import RestaurantGame
from models import get_dishes, load_data, recipe_matrix, scenario_demand
from simplex import optimize_production
from annealing import optimize_menu, menu_penalty
from solver import apply_purchases, calculate_purchase_cost
from achievements import efficiency_message
from animations import progress, smooth_progress
from assets import Assets
from audio import AudioManager
from palette import BEIGE, BROWN, CREAM, DARK_GREEN, GOLD, GREEN, RED, WHITE
from tutorial_interface import TutorialInterface

# Размер игрового окна
WIDTH = 1280
HEIGHT = 800
FPS = 60
FADE_MS = 240
COOKING_MS = 1800
TOAST_MS = 3000
GAME_STAGES = {"purchases", "menu", "production", "day_result", "final_result"}
VOLUME_TRACKS = (
    ("music", pygame.Rect(350, 270, 420, 36)),
    ("effects", pygame.Rect(350, 454, 420, 36)),
)

class RestaurantInterface:

    def __init__(self):
       
        pygame.display.init()
        pygame.font.init()

        self.assets = Assets()
        self.screen = pygame.display.set_mode(
            (WIDTH, HEIGHT)
        )

        pygame.display.set_caption(
            "Управление рестораном"
        )

        self.overlays = {}
        self.clock = pygame.time.Clock()
        self.audio = AudioManager()
        self.now = pygame.time.get_ticks()
        self.frame_ms = 0
        self.page_started = self.now
        self.result_started = self.now
        self.fade = pygame.Surface((WIDTH, HEIGHT))
        self.fade.fill(DARK_GREEN)
        self.hover = {}
        self.capacity_fill = 0.0
        self.settings_return = "main_menu"
        self.volume_drag = None
        self.achievement_names = set()
        self.achievement_queue = deque()
        self.toast = None
        self.toast_elapsed = 0

        self.font = pygame.font.SysFont(("Arial", "DejaVu Sans", "Liberation Sans"), 20)
        self.small_font = pygame.font.SysFont(("Arial", "DejaVu Sans", "Liberation Sans"), 16)
        self.medium_font = pygame.font.SysFont(
            ("Arial", "DejaVu Sans", "Liberation Sans"), 26, bold=True
        )
        self.title_font = pygame.font.SysFont(
            ("Georgia", "DejaVu Serif", "Arial"), 38, bold=True
        )
        self.large_font = pygame.font.SysFont(
            ("Georgia", "DejaVu Serif", "Arial"), 54, bold=True
        )

        self.running = True

        self.page = "main_menu"

        self.buttons = []
        self.error = ""

        self.game = None

        self.purchases = {}
        self.menu = []
        self.portions = {}

        self.recommendation = None
        self.last_result = None
        self.tutorial = TutorialInterface(self)

    # Отрисовка текста
    def text(
        self,
        text,
        x,
        y,
        font=None,
        color=BROWN,
        center=False
    ):

        if font is None:
            font = self.font

        surface = font.render(
            str(text),
            True,
            color
        )

        rect = surface.get_rect()

        if center:
            rect.center = (x, y)
        else:
            rect.topleft = (x, y)

        self.screen.blit(surface, rect)

    def draw_background(self, name, shade=145):
        self.screen.fill(DARK_GREEN)
        self.draw_image(self.assets.background(name), 0, 0)
        if shade:
            if shade not in self.overlays:
                overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                overlay.fill((*BROWN, shade))
                self.overlays[shade] = overlay
            self.screen.blit(self.overlays[shade], (0, 0))

    def draw_image(self, image, x, y, size=None):
        if size is not None:
            pygame.draw.rect(
                self.screen, BEIGE, (x, y, *size), border_radius=10
            )
        if image is not None:
            self.screen.blit(image, (x, y))

    def translucent_rect(self, rect, color, radius):
        surface = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(surface, color, surface.get_rect(), border_radius=radius)
        self.screen.blit(surface, rect)

    # Карточка с мягкой тенью и рамкой.
    def card(self, x, y, width, height, color=WHITE, selected=False):
        rect = pygame.Rect(x, y, width, height)
        self.translucent_rect(rect.move(0, 6).inflate(6, 4), (24, 18, 13, 24), 16)
        self.translucent_rect(rect.move(0, 3), (24, 18, 13, 44), 14)
        if len(color) == 4:
            self.translucent_rect(rect, color, 14)
        else:
            pygame.draw.rect(self.screen, color, rect, border_radius=14)
        pygame.draw.rect(
            self.screen, GOLD, rect, width=3 if selected else 1, border_radius=14
        )
        return rect

    def button(self, text, x, y, width, height, action, color=GREEN, font=None):
        rect = pygame.Rect(x, y, width, height)
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        key = tuple(rect)
        level = self.hover.get(key, 0)
        step = self.frame_ms / 140
        level = min(1, level + step) if hovered else max(0, level - step)
        self.hover[key] = level
        fill = tuple(min(255, round(c + 18 * level)) for c in color)
        self.translucent_rect(rect.move(0, 3), (24, 18, 13, 55), 10)
        pygame.draw.rect(self.screen, fill, rect, border_radius=10)
        pygame.draw.rect(
            self.screen, GOLD, rect, width=2 if level > 0.5 else 1, border_radius=10
        )
        self.text(
            text, rect.centerx, rect.centery, font,
            color=BROWN if color == GOLD else WHITE, center=True
        )
        self.buttons.append((rect, action))

    def draw_counter(self, x, y, width, value, decrease, increase):
        self.button("−", x, y, 40, 36, decrease)
        self.text(value, x + width // 2, y + 18, center=True)
        self.button("+", x + width - 40, y, 40, 36, increase)

    def draw_stage(self, background, title, method, detail):
        self.draw_background(background)
        self.draw_header(title)
        self.text(method, 40, 118, self.medium_font, CREAM)
        self.text(detail, 40, 151, self.small_font, WHITE)

    # Форматирование денежных значений
    def money(self, value):

        return (
            f"{value:,.2f}"
            .replace(",", " ")
            + " руб."
        )

    def change_page(self, page, sound=None):
        if page != self.page:
            if sound is None and page in GAME_STAGES and self.page in GAME_STAGES:
                sound = "transition"
            if sound:
                self.audio.play(sound)
            self.page = page
            self.page_started = pygame.time.get_ticks()
            self.buttons.clear()
            self.hover.clear()
            self.volume_drag = None
            if page == "production":
                self.capacity_fill = 0.0
        self.error = ""

    def show_error(self, message):
        self.error = message
        self.audio.play("error")

    def open_settings(self):
        self.settings_return = self.page
        self.change_page("settings")

    def set_volume_at(self, kind, x):
        track = dict(VOLUME_TRACKS)[kind]
        setter = getattr(self.audio, f"set_{kind}_volume")
        setter((x - track.left) * 100 / (track.width - 1))

    # Начало новой игры
    def new_game(self):

        self.game = RestaurantGame()
        self.last_result = None
        self.achievement_names.clear()
        self.achievement_queue.clear()
        self.toast = None
        self.toast_elapsed = 0

        self.reset_decisions()

        self.change_page("purchases")

    # Сброс решений перед новым днём
    def reset_decisions(self):

        self.purchases = {
            product["id"]: 0
            for product in self.game.data["products"]
        }

        self.menu = []
        self.portions = {}
        self.recommendation = None
        self.error = ""


    # Отрисовка звезды
    def draw_star(self, x, y, radius, filled):

        points = []

        for i in range(10):

            angle = (
                math.pi / 5 * i
                - math.pi / 2
            )

            current_radius = (
                radius
                if i % 2 == 0
                else radius * 0.45
            )

            points.append((
                x + math.cos(angle) * current_radius,
                y + math.sin(angle) * current_radius
            ))

        color = GOLD if filled else BEIGE

        pygame.draw.polygon(
            self.screen,
            color,
            points
        )

    
    # Главное меню
    def draw_main_menu(self):
        self.draw_background("restaurant", shade=0)
        self.card(48, 56, 526, 688, (*DARK_GREEN, 234))
        self.text("Управление", 88, 119, self.large_font, CREAM)
        self.text("рестораном", 88, 183, self.large_font, CREAM)
        pygame.draw.line(self.screen, GOLD, (88, 268), (534, 268))
        self.button("Начать игру", 88, 303, 446, 54, self.new_game, GOLD)
        self.button(
            "Школа управляющего", 88, 370, 446, 54,
            lambda: self.change_page("tutorial_menu"), DARK_GREEN
        )
        self.button(
            "Правила игры", 88, 437, 446, 54,
            lambda: self.change_page("rules"), DARK_GREEN
        )
        self.button("Настройки", 88, 504, 446, 54, self.open_settings, DARK_GREEN)
        self.button("Выход", 88, 571, 446, 54, self.quit_game, BROWN)
        self.text("Методы оптимизации • ИТМО", 88, 685, self.small_font, BEIGE)

    def draw_settings(self):
        self.draw_background("restaurant")
        self.card(210, 56, 860, 590, (*DARK_GREEN, 244))
        self.text("Настройки звука", 252, 85, self.title_font, CREAM)

        for (kind, track), title in zip(VOLUME_TRACKS, ("Фоновая музыка", "Звуковые эффекты")):
            enabled = getattr(self.audio, f"{kind}_enabled")
            volume = getattr(self.audio, f"{kind}_volume")
            toggle = getattr(self.audio, f"toggle_{kind}")
            self.card(250, track.y - 92, 780, 160)
            self.text(title, 278, track.y - 68, self.medium_font)
            self.button(
                "Включено" if enabled else "Выключено", 827, track.y - 71, 176, 44,
                toggle, GREEN if enabled else BROWN
            )
            self.text("0%", 302, track.y + 8, self.small_font)
            self.text("100%", 785, track.y + 8, self.small_font)
            bar = pygame.Rect(track.x, track.centery - 4, track.w, 8)
            pygame.draw.rect(self.screen, BEIGE, bar, border_radius=4)
            fill = round((track.w - 1) * volume / 100)
            if fill:
                pygame.draw.rect(self.screen, GREEN, (bar.x, bar.y, fill, 8), border_radius=4)
            pygame.draw.circle(self.screen, BROWN, (bar.x + fill, bar.centery), 10)
            pygame.draw.circle(self.screen, GOLD, (bar.x + fill, bar.centery), 8)
            self.text(f"{volume}%", 951, track.centery, self.medium_font, center=True)

        label = "Главное меню" if self.settings_return == "main_menu" else "Вернуться в игру"
        self.button(label, 250, 552, 280, 55,
                    lambda: self.change_page(self.settings_return), GOLD)

    # Правила игры
    def draw_rules(self):

        self.text(
            "Правила игры",
            50, 40,
            self.title_font
        )

        self.card(
            50, 120, 1180, 580
        )

        settings = (self.game.data if self.game else load_data())["settings"]
        rules = [
            "Вы управляете небольшим рестораном.",
            f"Стартовый бюджет — {int(settings['initial_budget'])} рублей.",
            f"Игра продолжается {settings['days']} игровых дней.",
            "",
            "Каждый день состоит из трёх этапов:",
            "",
            "1. Закупка продуктов — метод Беллмана.",
            "2. Составление меню — имитация отжига.",
            "3. Приготовление блюд — симплекс-метод.",
            "",
            f"В меню может быть не более {settings['menu_limit']} блюд.",
            f"Кухня может приготовить до {settings['kitchen_capacity']} порций в день.",
            "Спрос и закупочные цены могут изменяться.",
            "",
            "Используйте рекомендации алгоритмов",
            "или принимайте решения самостоятельно.",
            "",
            "Победа — прибыль за семь дней. Убыток — поражение. Нулевая прибыль — безубыточность.",
            "Если бюджет меньше минимальных обязательных расходов, ресторан закрывается досрочно."
        ]

        for i, line in enumerate(rules):

            self.text(
                line,
                80,
                145 + i * 27
            )

        self.button(
            "Назад",
            50, 725, 200, 50,
            lambda: self.change_page("main_menu"),
            BROWN
        )

    # Верхняя панель и прогресс ресторанной недели.
    def draw_header(self, title, day=None):
        self.card(20, 20, 1240, 78, (*DARK_GREEN, 245))
        self.text(title, 40, 43, self.medium_font, WHITE)
        current_day = self.game.state["day"] if day is None else day
        completed_days = len(self.game.history)
        days = self.game.data["settings"]["days"]
        self.text(f"День {min(current_day, days)} из {days}", 485, 49,
                  self.small_font, CREAM)
        for number in range(1, days + 1):
            x = 599 + (number - 1) * 40
            completed = number <= completed_days
            current = number == current_day and not completed
            fill = GOLD if current else GREEN if completed else DARK_GREEN
            pygame.draw.circle(self.screen, fill, (x, 59), 15)
            pygame.draw.circle(
                self.screen, GOLD if completed or current else BEIGE,
                (x, 59), 15, width=1
            )
            self.text(number, x, 59, self.small_font,
                      BROWN if current else CREAM, center=True)
        self.text(
            f"Бюджет: {self.money(self.game.state['budget'])}",
            863, 50, self.small_font, WHITE
        )

        if self.page in GAME_STAGES:
            self.button("Звук", 1141, 39, 99, 40, self.open_settings,
                        DARK_GREEN, self.small_font)

    # Получение запасов после закупки
    def current_stocks(self):

        return apply_purchases(
            self.game.state["stocks"],
            self.purchases
        )

    # Стоимость текущей закупки
    def purchase_cost(self):

        return calculate_purchase_cost(
            self.purchases,
            self.game.current_prices
        )

    # Изменение количества закупаемого продукта
    def change_purchase(self, product_id, direction):

        step = self.game.data["settings"]["purchase_step"]

        current = self.purchases[product_id]

        new_amount = max(
            0,
            current + direction * step
        )

        product = next(
            product
            for product in self.game.data["products"]
            if product["id"] == product_id
        )

        stock = self.game.state["stocks"][product_id]

        if (
            stock + new_amount
            > product["max_stock"] + 1e-8
        ):

            self.show_error("Превышена вместимость склада")

            return

        self.purchases[product_id] = new_amount

        self.error = ""

        self.recommendation = None

    # Рекомендации Беллмана
    def recommend_purchases(self):

        try:

            result = self.game.get_recommendation()

            self.purchases = result["purchases"].copy()

            self.recommendation = result

            self.error = ""

        except ValueError as error:

            self.show_error(str(error))

    # Переход к составлению меню
    def confirm_purchases(self):

        daily_cost = (
            self.game.data["settings"]["daily_cost"]
        )

        expenses = self.purchase_cost() + daily_cost

        if expenses > self.game.state["budget"] + 1e-8:

            self.show_error("Недостаточно денег на закупку и обязательные расходы")

            return

        self.change_page("menu", sound="purchase")

    # Экран закупки продуктов
    def draw_purchases(self):
        self.draw_stage(
            "market", "Закупка продуктов", "Метод Беллмана",
            "Выберите количество продуктов для закупки."
        )

        for i, product in enumerate(self.game.data["products"]):
            x = 40 + (i % 3) * 405
            y = 188 + (i // 3) * 208
            self.card(x, y, 390, 190)
            product_id = product["id"]
            size = (150, 150)
            self.draw_image(self.assets.product(product_id, size), x + 220, y + 20, size)
            self.text(product["name"], x + 16, y + 22, self.medium_font)
            price = self.game.current_prices[product_id]
            stock = self.game.state["stocks"][product_id]
            self.text(f"{self.money(price)} / кг", x + 16, y + 60)
            self.text(f"На складе: {stock:.2f} кг", x + 16, y + 89, self.small_font)
            self.draw_counter(
                x + 16, y + 131, 184, f"{self.purchases[product_id]:.1f} кг",
                lambda pid=product_id: self.change_purchase(pid, -1),
                lambda pid=product_id: self.change_purchase(pid, 1)
            )

        self.card(40, 606, 1200, 44, (*DARK_GREEN, 245))
        self.text(f"Стоимость закупки: {self.money(self.purchase_cost())}",
                  58, 615, self.medium_font, CREAM)
        self.button("Рекомендация Беллмана", 40, 700, 330, 55, self.recommend_purchases)
        self.button("Перейти к меню", 910, 700, 330, 55, self.confirm_purchases, GOLD)

    # Выбор блюда
    def toggle_dish(self, dish_id):

        if dish_id in self.menu:

            self.menu.remove(dish_id)

            self.portions.pop(dish_id, None)

        elif (
            len(self.menu)
            < self.game.data["settings"]["menu_limit"]
        ):

            self.menu.append(dish_id)

            self.portions[dish_id] = 0

        else:

            limit = self.game.data["settings"]["menu_limit"]
            self.show_error(f"В меню можно выбрать не более {limit} блюд")

            return

        self.error = ""

    # Рекомендации метода отжига
    def recommend_menu(self):

        available_budget = (
            self.game.state["budget"]
            - self.purchase_cost()
            - self.game.data["settings"]["daily_cost"]
        )

        try:

            result = optimize_menu(
                self.game.data,
                self.current_stocks(),
                previous_menu=(
                    self.game.state["previous_menu"]
                ),
                available_budget=available_budget,
                seed=self.game.annealing_seed()
            )

            self.menu = result["menu"].copy()

            self.portions = (
                result["production"]["portions"].copy()
            )

            self.error = ""

        except ValueError as error:

            self.show_error(str(error))

    # Экран составления меню
    def draw_menu(self):
        limit = self.game.data["settings"]["menu_limit"]
        self.draw_stage(
            "restaurant", "Составление меню", "Имитация отжига",
            f"Выбрано блюд: {len(self.menu)} из {limit}"
        )
        data = self.game.data
        dish_ids = [dish["id"] for dish in data["dishes"]]
        expected_demand = sum(
            scenario["probability"] * scenario_demand(data, dish_ids, scenario)
            for scenario in data["demand_scenarios"]
        )

        for i, dish in enumerate(data["dishes"]):
            x = 40 + (i % 4) * 305
            y = 181 + (i // 4) * 238
            dish_id = dish["id"]
            selected = dish_id in self.menu
            self.card(x, y, 285, 224, CREAM if selected else WHITE, selected)
            size = (261, 107)
            self.draw_image(self.assets.dish(dish_id, size), x + 12, y + 12, size)
            self.text(dish["name"], x + 13, y + 126)
            self.text(
                f"{dish['price']} руб.  ·  Спрос ≈ {expected_demand[i]:.1f}",
                x + 13, y + 153, self.small_font
            )
            self.button(
                "✓  Выбрано · убрать" if selected else "Выбрать",
                x + 12, y + 181, 261, 32,
                lambda did=dish_id: self.toggle_dish(did),
                GOLD if selected else GREEN
            )

        self.button("Назад", 40, 700, 170, 55,
                    lambda: self.change_page("purchases"), BROWN)
        self.button("Рекомендация отжига", 350, 700, 330, 55, self.recommend_menu)
        self.button("Перейти на кухню", 910, 700, 330, 55,
                    lambda: self.change_page("production"), GOLD)

    # Изменение количества порций
    def change_portions(self, dish_id, direction):

        count = self.portions.get(dish_id, 0)
        capacity = self.game.data["settings"]["kitchen_capacity"]

        self.portions[dish_id] = max(
            0,
            min(capacity, count + direction)
        )

        self.error = ""

    # Рекомендация симплекс-метода
    def recommend_production(self):

        penalty = menu_penalty(
            self.game.data,
            self.menu,
            self.game.state["previous_menu"]
        )

        available_budget = (
            self.game.state["budget"]
            - self.purchase_cost()
            - self.game.data["settings"]["daily_cost"]
            - penalty
        )

        try:

            result = optimize_production(
                self.game.data,
                self.menu,
                self.current_stocks(),
                available_for_holding=available_budget
            )

            self.portions = (
                result["portions"].copy()
            )

            self.error = ""

        except ValueError as error:

            self.show_error(str(error))

    # Экран приготовления блюд
    def draw_production(self):
        self.draw_stage(
            "kitchen", "Приготовление блюд", "Симплекс-метод",
            "Укажите количество порций каждого блюда."
        )

        data = self.game.data
        dishes = get_dishes(data)
        for i, dish_id in enumerate(self.menu):
            dish = dishes[dish_id]
            y = 189 + i * 99
            self.card(40, y, 700, 88)
            size = (86, 68)
            self.draw_image(self.assets.dish(dish_id, size), 50, y + 10, size)
            self.text(dish["name"], 150, y + 15, self.medium_font)
            self.text(f"{dish['price']} руб. за порцию", 150, y + 53, self.small_font)
            self.draw_counter(
                526, y + 26, 190, f"{self.portions.get(dish_id, 0)} шт.",
                lambda did=dish_id: self.change_portions(did, -1),
                lambda did=dish_id: self.change_portions(did, 1)
            )

        if not self.menu:
            self.card(40, 189, 700, 88)
            self.text("Меню пустое. Можно вернуться и выбрать блюда.", 60, 219)

        self.card(760, 189, 480, 385)
        self.text("Запасы кухни", 782, 210, self.medium_font)
        self.text("Продукт", 782, 256, self.small_font)
        self.text("Доступно, кг", 958, 256, self.small_font)
        self.text("Остаток, кг", 1095, 256, self.small_font)
        stocks = self.current_stocks()
        counts = [self.portions.get(dish_id, 0) for dish_id in self.menu]
        used = recipe_matrix(data, self.menu) @ counts

        for i, product in enumerate(data["products"]):
            amount = stocks[product["id"]]
            balance = amount - used[i]
            shortage = balance < -1e-8
            y = 286 + i * 43
            pygame.draw.rect(
                self.screen, (245, 221, 213) if shortage else CREAM,
                (776, y, 448, 34), border_radius=7
            )
            color = RED if shortage else BROWN
            self.text(product["name"], 787, y + 6, color=color)
            self.text(f"{amount:.2f}", 965, y + 6, color=color)
            self.text(f"−{abs(balance):.2f}  дефицит" if shortage else f"{max(0, balance):.2f}",
                      1098, y + 7, self.small_font, color)

        total = sum(counts)
        capacity = data["settings"]["kitchen_capacity"]
        over_limit = total > capacity
        self.card(40, 594, 1200, 62)
        label = f"Мощность кухни · {total} / {capacity} порций"
        if over_limit:
            label += " · превышена"
        self.text(label, 58, 614, color=RED if over_limit else BROWN)
        track = pygame.Rect(580, 618, 640, 14)
        pygame.draw.rect(self.screen, BEIGE, track, border_radius=7)
        target = min(total / capacity, 1)
        self.capacity_fill += (target - self.capacity_fill) * progress(self.frame_ms, 150)
        filled = round(track.width * self.capacity_fill)
        if filled:
            pygame.draw.rect(
                self.screen, RED if over_limit else GREEN,
                (track.x, track.y, filled, track.height), border_radius=7
            )

        self.button("Назад", 40, 700, 170, 55, lambda: self.change_page("menu"), BROWN)
        self.button("Рекомендация симплекс-метода", 300, 700, 400, 55,
                    self.recommend_production)
        self.button("Завершить день", 910, 700, 330, 55, self.finish_day, GOLD)

    # Расчёт выполняется один раз, до начала визуального приготовления.
    def finish_day(self):
        if self.page != "production":
            return
        try:
            self.last_result = self.game.play_day(self.purchases, self.menu, self.portions)
        except ValueError as error:
            self.show_error(str(error))
            return

        for achievement in self.game.get_summary()["achievements"]:
            name = achievement["name"]
            if name not in self.achievement_names:
                self.achievement_names.add(name)
                self.achievement_queue.append(achievement)
        self.change_page("cooking", sound="cooking")

    def draw_cooking(self):
        self.draw_background("kitchen")
        self.card(150, 155, 980, 494, (*DARK_GREEN, 239))
        self.text("Ресторан готовится к открытию", 640, 226,
                  self.title_font, CREAM, center=True)

        dishes = get_dishes(self.game.data)
        menu = self.last_result["menu"]
        size = (194, 166)
        start_x = (WIDTH - (len(menu) * 214 - 20)) // 2
        for i, dish_id in enumerate(menu):
            x = start_x + 214 * i
            self.draw_image(self.assets.dish(dish_id, size), x, 295, size)
            self.text(dishes[dish_id]["name"], x + size[0] // 2, 485,
                      self.small_font, CREAM, center=True)

        track = pygame.Rect(265, 553, 750, 14)
        pygame.draw.rect(self.screen, BEIGE, track, border_radius=7)
        fill = round(track.width * smooth_progress(self.now - self.page_started, COOKING_MS))
        if fill:
            pygame.draw.rect(self.screen, GOLD, (track.x, track.y, fill, track.h),
                             border_radius=7)

    def next_day(self):
        if self.page != "day_result":
            return
        if self.game.finished:
            outcome = self.game.get_summary()["outcome"]
            sound = "victory" if outcome == "victory" else "transition"
            self.change_page("final_result", sound=sound)
        else:
            self.reset_decisions()
            self.change_page("purchases")

    def update_animations(self):
        now = pygame.time.get_ticks()
        self.frame_ms = now - self.now
        self.now = now

        if self.page == "cooking" and now - self.page_started >= COOKING_MS:
            self.result_started = now
            sound = "coins" if self.last_result["profit"] > 0 else "transition"
            self.change_page("day_result", sound=sound)

        if self.page not in {"day_result", "final_result"}:
            return
        if self.toast is not None:
            self.toast_elapsed += self.frame_ms
            if self.toast_elapsed >= TOAST_MS:
                self.toast = None
        delay = 800 if self.page == "day_result" else 1850
        if self.toast is None and self.achievement_queue and now - self.page_started >= delay:
            self.toast = self.achievement_queue.popleft()
            self.toast_elapsed = 0
            self.audio.play("achievement")

    def draw_achievement_toast(self):
        if self.toast is None or self.page not in {"day_result", "final_result"}:
            return
        visibility = smooth_progress(min(self.toast_elapsed, TOAST_MS - self.toast_elapsed), 260)
        x = 40 - round(24 * (1 - visibility))
        area = pygame.Rect(x - 5, 680, 480, 102)
        before = self.screen.subsurface(area).copy()
        self.card(x, 685, 460, 86, (*DARK_GREEN, 247))
        self.draw_star(x + 35, 726, 17, True)
        self.text("Новое достижение", x + 68, 692, self.small_font, GOLD)
        self.text(self.toast["name"], x + 68, 713, self.font, CREAM)
        self.text(self.toast["description"], x + 68, 741, self.small_font, WHITE)
        self.fade_region(area, before, visibility)

    def fade_region(self, area, previous, visibility):
        # Восстанавливаем фон поверх панели с убывающей непрозрачностью.
        previous.set_alpha(round(255 * (1 - visibility)))
        self.screen.blit(previous, area)

    # Экран результатов дня
    def draw_day_result(self):

        result = self.last_result
        elapsed = self.now - self.result_started
        shown_profit = round(result["profit"] * smooth_progress(elapsed, 1050), 2) or 0

        self.draw_background("restaurant")
        self.draw_header(f"Итоги дня {result['day']}", day=result["day"])
        self.text(f"Рыночная ситуация: {result['scenario']}", 40, 107,
                  self.font, CREAM)

        # Финансовые результаты
        self.card(
            40, 135, 650, 380
        )

        rows = [
            ("Выручка", result["revenue"]),
            ("Закупки", result["purchase_cost"]),
            ("Хранение", result["holding_cost"]),
            ("Ежедневные расходы", result["daily_cost"]),
            ("Штраф за повторение", result["penalty"]),
            ("Прибыль", shown_profit),
            ("Текущий бюджет", result["budget"])
        ]

        for i, (label, value) in enumerate(rows):

            y = 155 + i * 48

            if label == "Прибыль":
                pygame.draw.rect(
                    self.screen, CREAM, (55, y - 7, 620, 40), border_radius=8
                )
            self.text(label, 65, y)

            color = BROWN

            if label == "Прибыль":

                color = GREEN if result["profit"] >= 0 else RED

            self.text(
                self.money(value),
                390, y,
                self.font,
                color
            )

        # Сравнение с алгоритмами
        panel = pygame.Rect(710, 133, 536, 393)
        visibility = smooth_progress(elapsed - 90, 420)
        before = self.screen.subsurface(panel).copy() if visibility < 1 else None
        self.card(
            715, 135, 525, 380,
            CREAM
        )

        self.text(
            "Эффективность управления",
            740, 155,
            self.medium_font
        )

        for i in range(3):

            x = 850 + i * 125
            self.draw_star(x, 240, 45, False)
            if i < result["stars"]:
                appear = smooth_progress(elapsed - 380 - i * 180, 220)
                if appear:
                    self.draw_star(x, 240, max(1, round(45 * appear)), True)

        self.text(
            "Ваша прибыль: "
            + self.money(shown_profit),
            740, 310, color=GREEN if result["profit"] >= 0 else RED
        )

        algorithm_profit = result["algorithm_profit"]

        if algorithm_profit is not None:

            self.text(
                "Прибыль алгоритмов: "
                + self.money(algorithm_profit),
                740, 350
            )

        if result["efficiency"] is not None:

            self.text(
                f"Эффективность: "
                f"{result['efficiency']:.1f}%",
                740, 395,
                self.medium_font,
                GREEN
            )

        self.text(
            efficiency_message(
                result["efficiency"]
            ),
            740, 450,
            self.small_font,
            BROWN
        )

        if before is not None:
            self.fade_region(panel, before, visibility)

        # Информация о продажах
        self.card(
            40, 535, 1200, 120
        )

        self.text(
            "Продажи за день",
            60, 550,
            self.medium_font
        )

        dishes = get_dishes(self.game.data)
        if not result["menu"]:
            self.text("Продаж не было", 60, 596, self.small_font)

        for i, dish_id in enumerate(result["menu"]):

            x = 60 + i * 300

            prepared = result["portions"].get(
                dish_id, 0
            )

            sold = result["sold"][dish_id]

            self.text(
                dishes[dish_id]["name"],
                x, 590,
                self.small_font
            )

            self.text(
                f"Продано {sold} из {prepared}",
                x, 620,
                self.small_font,
                GREEN
            )

        label = (
            "Итоги игры"
            if self.game.finished
            else "Следующий день"
        )

        self.button(
            label,
            900, 700, 340, 55,
            self.next_day, GOLD
        )

    # Экран итогов игры
    def draw_final_result(self):

        summary = self.game.get_summary()

        self.draw_background("restaurant")
        title = {
            "victory": "Победа · прибыльная неделя",
            "loss": "Поражение · убыточная неделя",
            "break_even": "Неделя без прибыли и убытка",
            "bankruptcy": "Поражение · ресторан закрыт"
        }[summary["outcome"]]
        self.draw_header(title, day=summary["days_played"])

        # Итоговые показатели
        panel = pygame.Rect(35, 116, 1211, 544)
        visibility = smooth_progress(self.now - self.page_started - 80, 500)
        before = self.screen.subsurface(panel).copy() if visibility < 1 else None
        self.card(
            40, 120, 600, 530
        )

        rows = [
            (
                "Начальный бюджет",
                self.money(summary["initial_budget"])
            ),
            (
                "Конечный бюджет",
                self.money(summary["final_budget"])
            ),
            (
                "Общая выручка",
                self.money(summary["total_revenue"])
            ),
            (
                "Итоговая прибыль",
                self.money(summary["total_profit"])
            ),
            (
                "Продано порций",
                str(summary["total_sold"])
            ),
            (
                "Получено звёзд",
                f"{summary['total_stars']} / "
                f"{summary['max_stars']}"
            )
        ]

        for i, (label, value) in enumerate(rows):

            y = 155 + i * 75

            self.text(
                label,
                65, y,
                self.small_font
            )

            color = RED if label == "Итоговая прибыль" and summary["total_profit"] < 0 else GREEN
            self.text(value, 65, y + 25, self.medium_font, color)
            if label == "Получено звёзд":
                self.draw_star(205, y + 39, 15, True)

        # Достижения игрока
        self.card(
            665, 120, 575, 530,
            CREAM
        )

        self.text(
            "Ваши достижения",
            690, 145,
            self.medium_font,
            BROWN
        )

        achievements = summary["achievements"]

        if not achievements:
            self.text("Достижений пока нет", 690, 195, self.small_font)

        for i, achievement in enumerate(achievements):

            y = 195 + i * 60

            self.draw_star(
                710,
                y + 15,
                17,
                True
            )

            self.text(
                achievement["name"],
                745, y,
                self.font,
                GREEN
            )

            self.text(
                achievement["description"],
                745, y + 25,
                self.small_font
            )

        if before is not None:
            self.fade_region(panel, before, visibility)

        self.button(
            "Играть снова",
            548, 700, 330, 55,
            self.new_game, GOLD
        )

        self.button(
            "Главное меню",
            910, 700, 330, 55,
            lambda: self.change_page("main_menu"),
            BROWN
        )

    # Вывод сообщения об ошибке
    def draw_error(self):

        if self.error:
            self.card(40, 662, 1200, 29, (255, 233, 226))
            self.text(self.error, 54, 668, self.small_font, RED)

    # Отрисовка текущего экрана
    def draw(self):

        self.screen.fill(CREAM)

        self.buttons = []

        pages = {
            "main_menu": self.draw_main_menu,
            "settings": self.draw_settings,
            "cooking": self.draw_cooking,
            "rules": self.draw_rules,
            "purchases": self.draw_purchases,
            "menu": self.draw_menu,
            "production": self.draw_production,
            "day_result": self.draw_day_result,
            "final_result": self.draw_final_result,

            "tutorial_menu": self.tutorial.draw_menu,
            "tutorial_task": self.tutorial.draw_task,
            "tutorial_question": self.tutorial.draw_question
        }

        pages[self.page]()

        self.draw_error()
        self.draw_achievement_toast()
        visibility = smooth_progress(self.now - self.page_started, FADE_MS)
        if visibility < 1:
            self.fade.set_alpha(round(175 * (1 - visibility)))
            self.screen.blit(self.fade, (0, 0))

        pygame.display.flip()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_game()
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.volume_drag = None
            elif event.type == pygame.MOUSEMOTION and self.volume_drag:
                self.set_volume_at(self.volume_drag, event.pos[0])
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.running:
                if self.page == "settings":
                    for kind, track in VOLUME_TRACKS:
                        if track.collidepoint(event.pos):
                            self.volume_drag = kind
                            self.set_volume_at(kind, event.pos[0])
                            break

                for rect, action in self.buttons:
                    if rect.collidepoint(event.pos):
                        self.audio.play("click")
                        action()
                        break

    def quit_game(self):
        self.running = False

    def run(self):
        try:
            while self.running:
                self.handle_events()
                if self.running:
                    self.update_animations()
                    self.draw()
                    self.clock.tick(FPS)
        finally:
            self.audio.stop()
            pygame.quit()
