from pathlib import Path

import pygame

from assets import ASSETS_PATH


class AudioManager:
    def __init__(self, assets_path: Path = ASSETS_PATH):
        self.assets_path = assets_path
        self.music_volume = 25
        self.effects_volume = 40
        self.music_enabled = True
        self.effects_enabled = True
        self.sounds = {}
        self.music_loaded = False
        self.music_started = False
        self.channels = {}

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            # Быстрые щелчки и основные события используют разные каналы.
            self.channels = {
                "click": pygame.mixer.Channel(0),
                "event": pygame.mixer.Channel(1),
            }
        except pygame.error:
            return

        try:
            pygame.mixer.music.load(str(self.assets_path / "music" / "background.mp3"))
            self.music_loaded = True
        except (OSError, pygame.error):
            return
        self.set_music_volume(self.music_volume)
        self.start_music()

    def start_music(self):
        if self.music_loaded and self.music_enabled and not self.music_started:
            try:
                pygame.mixer.music.play(-1)
                self.music_started = True
            except pygame.error:
                self.music_loaded = False

    def set_music_volume(self, value):
        self.music_volume = max(0, min(100, round(value)))
        if self.music_loaded:
            pygame.mixer.music.set_volume(self.music_volume / 100)

    def set_effects_volume(self, value):
        self.effects_volume = max(0, min(100, round(value)))
        for channel in self.channels.values():
            channel.set_volume(self.effects_volume / 100)

    def toggle_music(self):
        self.music_enabled = not self.music_enabled
        if self.music_started:
            if self.music_enabled:
                pygame.mixer.music.unpause()
            else:
                pygame.mixer.music.pause()
        else:
            self.start_music()

    def toggle_effects(self):
        self.effects_enabled = not self.effects_enabled
        if not self.effects_enabled:
            for channel in self.channels.values():
                channel.stop()

    def play(self, name):
        if not self.channels or not self.effects_enabled or not self.effects_volume:
            return

        if name not in self.sounds:
            try:
                path = self.assets_path / "sounds" / f"{name}.wav"
                self.sounds[name] = pygame.mixer.Sound(str(path))
            except (OSError, pygame.error):
                self.sounds[name] = None

        sound = self.sounds[name]
        if sound is not None:
            channel = self.channels["click" if name == "click" else "event"]
            channel.play(sound)
            channel.set_volume(self.effects_volume / 100)

    def stop(self):
        if self.music_started:
            pygame.mixer.music.stop()
            self.music_started = False
        for channel in self.channels.values():
            channel.stop()
