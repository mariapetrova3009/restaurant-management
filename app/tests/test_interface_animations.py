import sys
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import pygame
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio import AudioManager
from interface import COOKING_MS, TOAST_MS, VOLUME_TRACKS, RestaurantInterface
from tutorial import QUESTIONS, question_bank


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    ticks = [1000]
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: ticks[0])
    interface = RestaurantInterface()

    def advance(ms):
        ticks[0] += ms
        interface.update_animations()
        interface.draw()

    yield interface, advance
    interface.audio.stop()
    pygame.quit()


def test_week_calculated_once_with_animated_results(ui, monkeypatch):
    interface, advance = ui
    events = []
    monkeypatch.setattr(interface.audio, "play", events.append)
    interface.new_game()

    for day in range(1, 8):
        if day > 1:
            interface.recommend_purchases()
        interface.confirm_purchases()
        assert interface.page == "menu"
        if day > 1:
            interface.recommend_menu()
        interface.change_page("production")
        if day > 1:
            interface.recommend_production()

        if day == 2:
            plan = interface.portions.copy()
            interface.portions[interface.menu[0]] = 101
            interface.finish_day()
            assert interface.page == "production"
            assert len(interface.game.history) == 1
            assert events[-1] == "error"
            interface.portions = plan

        interface.finish_day()
        assert interface.page == "cooking"
        assert len(interface.game.history) == day
        state = deepcopy(interface.game.state)
        result = deepcopy(interface.last_result)
        interface.finish_day()
        interface.next_day()
        advance(500)
        assert interface.page == "cooking"
        advance(COOKING_MS - 501)
        assert interface.page == "cooking"
        advance(1)
        assert interface.page == "day_result"
        advance(525)
        advance(525)
        pending = len(interface.achievement_queue) + int(interface.toast is not None)
        for _ in range(pending + 1):
            advance(TOAST_MS)
        assert not interface.toast and not interface.achievement_queue
        assert interface.game.state == state
        assert interface.last_result == result
        assert interface.game.history[-1] == result
        interface.next_day()

    assert interface.page == "final_result"
    advance(200)
    advance(500)
    assert events.count("purchase") == events.count("cooking") == 7
    assert events.count("coins") == sum(day["profit"] > 0 for day in interface.game.history)
    assert interface.game.history[0]["profit"] < 0
    assert events.count("achievement") == len(interface.game.get_summary()["achievements"])
    assert events.count("victory") == 1


def test_controls_and_tutorial_feedback(ui, monkeypatch):
    interface, advance = ui
    events = []
    monkeypatch.setattr(interface.audio, "play", events.append)
    advance(250)
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(100, 525)))
    interface.handle_events()
    assert interface.page == "settings"
    assert events == ["click"]
    advance(250)

    _, track = VOLUME_TRACKS[0]
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=track.topleft))
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(track.right + 50, track.y)))
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=track.center))
    interface.handle_events()
    assert interface.audio.music_volume == 100
    assert interface.volume_drag is None
    interface.audio.toggle_music()
    interface.new_game()
    assert interface.audio.music_volume == 100
    assert not interface.audio.music_enabled

    for method in QUESTIONS:
        interface.tutorial.start(method)
        interface.tutorial.show_hint()
        interface.tutorial.check_answer()
        advance(120)
        interface.change_page("tutorial_question")
        for index, item in enumerate(question_bank(method)):
            interface.tutorial.answer_question((item["correct"] + 1) % 3)
            assert events[-1] == "error"
            advance(120)
            interface.tutorial.answer_question(item["correct"])
            assert events[-1] == "success"
            advance(120)
            if index < len(question_bank(method)) - 1:
                interface.tutorial.next_question()
        assert method in interface.tutorial.completed
    assert interface.tutorial.completed == set(QUESTIONS)


def test_new_screens_layout_and_hover(ui, monkeypatch):
    interface, advance = ui
    labels = []
    original_text = interface.text

    def check_text(value, x, y, font=None, *args, center=False, **kwargs):
        rect = pygame.Rect((x, y), (font or interface.font).size(str(value)))
        if center:
            rect.center = (x, y)
        assert interface.screen.get_rect().contains(rect)
        for label in labels:
            assert not label.colliderect(rect), (interface.page, label, rect, value)
        labels.append(rect)
        return original_text(value, x, y, font, *args, center=center, **kwargs)

    monkeypatch.setattr(interface, "text", check_text)
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (100, 320))
    advance(35)
    assert 0 < interface.hover[(88, 303, 446, 54)] < 1
    labels.clear()
    advance(250)
    assert interface.hover[(88, 303, 446, 54)] == 1

    def frame(ms=250):
        labels.clear()
        advance(ms)
        for (a, _), (b, _) in combinations(interface.buttons, 2):
            assert not a.colliderect(b)

    interface.open_settings()
    frame()
    interface.new_game()
    frame()
    interface.recommend_purchases()
    interface.confirm_purchases()
    interface.recommend_menu()
    frame()
    interface.change_page("production")
    interface.recommend_production()
    frame(35)
    assert 0 < interface.capacity_fill < sum(interface.portions.values()) / 100
    interface.finish_day()
    frame(900)
    frame(900)
    frame(900)
    frame(260)
    assert interface.toast is not None


@pytest.mark.parametrize("driver", ["dummy", "unavailable_for_test"])
def test_game_starts_without_audio(monkeypatch, tmp_path, driver):
    pygame.quit()
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", driver)
    monkeypatch.setattr("interface.AudioManager", lambda: AudioManager(tmp_path))
    interface = RestaurantInterface()
    try:
        assert not interface.audio.music_started
        interface.draw()
        interface.new_game()
        interface.audio.play("purchase")
        interface.draw()
    finally:
        interface.audio.stop()
        pygame.quit()


def test_profit_and_stars_are_revealed_over_time(ui, monkeypatch):
    interface, advance = ui
    interface.new_game()
    interface.recommend_purchases()
    interface.confirm_purchases()
    interface.recommend_menu()
    interface.change_page("production")
    interface.recommend_production()
    interface.finish_day()

    amounts = []
    stars = []
    original_text = interface.text
    original_star = interface.draw_star

    def record_text(value, x, y, *args, **kwargs):
        if (x, y) == (390, 395):
            amounts.append(value)
        return original_text(value, x, y, *args, **kwargs)

    def record_star(x, y, radius, filled):
        if filled and y == 240:
            stars.append(x)
        return original_star(x, y, radius, filled)

    monkeypatch.setattr(interface, "text", record_text)
    monkeypatch.setattr(interface, "draw_star", record_star)
    advance(COOKING_MS)
    assert amounts == [interface.money(0)]
    assert not stars

    advance(500)
    assert amounts[-1] not in {interface.money(0), interface.money(interface.last_result["profit"])}
    assert interface.last_result["stars"] >= 2
    assert stars == [850]

    stars.clear()
    advance(600)
    assert amounts[-1] == interface.money(interface.last_result["profit"])
    assert len(stars) == interface.last_result["stars"]


def test_kitchen_capacity_limits_portion_input(ui):
    interface, _advance = ui
    interface.new_game()
    interface.game.data["settings"]["kitchen_capacity"] = 120
    dish_id = interface.game.data["dishes"][0]["id"]
    interface.menu = [dish_id]
    interface.portions = {dish_id: 100}

    interface.change_portions(dish_id, 1)
    assert interface.portions[dish_id] == 101
    interface.portions[dish_id] = 120
    interface.change_portions(dish_id, 1)
    assert interface.portions[dish_id] == 120


def test_purchase_confirmation_allows_using_stock_to_reduce_storage_cost(ui):
    interface, advance = ui
    interface.new_game()
    interface.game.state["budget"] = interface.game.data["settings"]["daily_cost"] + 60

    interface.confirm_purchases()
    assert interface.page == "menu"
    interface.recommend_menu()
    assert interface.menu
    interface.change_page("production")
    interface.recommend_production()
    interface.finish_day()
    advance(COOKING_MS)

    assert interface.page == "day_result"
    assert interface.last_result["holding_cost"] <= 60
