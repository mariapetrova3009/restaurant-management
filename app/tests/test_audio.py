import sys
from pathlib import Path
from unittest.mock import Mock

import pygame
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio import AudioManager


@pytest.fixture
def dummy_audio(monkeypatch):
    pygame.mixer.quit()
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    yield
    pygame.mixer.quit()


def test_music_and_all_effects(dummy_audio):
    audio = AudioManager()
    assert audio.music_started
    assert audio.music_volume == 25
    assert audio.effects_volume == 40
    assert pygame.mixer.music.get_busy()

    audio.toggle_music()
    assert not audio.music_enabled
    assert not pygame.mixer.music.get_busy()
    audio.set_music_volume(80)
    audio.toggle_music()
    assert pygame.mixer.music.get_busy()
    assert pygame.mixer.music.get_volume() == pytest.approx(0.8, abs=0.01)

    for name in ("click", "success", "error", "coins", "achievement",
                 "purchase", "cooking", "victory", "transition"):
        audio.play(name)
        assert audio.sounds[name].get_length() > 0
    click = audio.sounds["click"]
    audio.set_effects_volume(65)
    audio.play("click")
    assert audio.sounds["click"] is click
    assert audio.channels["click"].get_busy()
    assert audio.channels["click"].get_volume() == pytest.approx(0.65, abs=0.01)

    audio.toggle_effects()
    assert not any(channel.get_busy() for channel in audio.channels.values())
    assert pygame.mixer.music.get_busy()
    audio.play("click")
    assert not audio.channels["click"].get_busy()
    audio.toggle_effects()
    audio.play("click")
    assert audio.channels["click"].get_busy()
    audio.stop()
    assert not pygame.mixer.music.get_busy()
    assert not any(channel.get_busy() for channel in audio.channels.values())


def test_missing_and_unreadable_audio(dummy_audio, tmp_path, monkeypatch):
    (tmp_path / "sounds").mkdir()
    (tmp_path / "sounds" / "broken.wav").write_text("повреждённый файл")
    audio = AudioManager(tmp_path)
    assert not audio.music_started
    audio.toggle_music()
    audio.toggle_music()

    loader = Mock(wraps=pygame.mixer.Sound)
    monkeypatch.setattr(pygame.mixer, "Sound", loader)
    for name in ("missing", "broken"):
        audio.play(name)
        audio.play(name)
        assert audio.sounds[name] is None
    assert loader.call_count == 2
    audio.stop()


def test_no_audio_device(monkeypatch):
    pygame.mixer.quit()
    monkeypatch.setenv("SDL_AUDIODRIVER", "unavailable_for_test")
    audio = AudioManager()
    assert not audio.channels
    assert not audio.music_started
    audio.toggle_music()
    audio.toggle_effects()
    audio.set_music_volume(105)
    audio.set_effects_volume(-5)
    assert audio.music_volume == 100
    assert audio.effects_volume == 0
    audio.play("click")
    audio.stop()
