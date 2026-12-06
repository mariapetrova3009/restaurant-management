from pathlib import Path

import pygame


ASSETS_PATH = Path(__file__).resolve().parents[1] / "assets"
IMAGES_PATH = ASSETS_PATH / "images"


class Assets:

    def __init__(self):
        self.images = {}

    def load_image(self, path, size=None, radius=0):
        key = (path, size, radius)
        if key in self.images:
            return self.images[key]

        if size is None:
            try:
                image = pygame.image.load(str(IMAGES_PATH / path)).convert_alpha()
            except (OSError, pygame.error):
                image = None
        else:
            original = self.load_image(path)
            image = None
            if original is not None:
                # Заполняем рамку с обрезкой по центру, сохраняя пропорции.
                width, height = original.get_size()
                scale = max(size[0] / width, size[1] / height)
                scaled = pygame.transform.smoothscale(
                    original, (round(width * scale), round(height * scale))
                )
                image = pygame.Surface(size, pygame.SRCALPHA)
                image.blit(scaled, scaled.get_rect(center=image.get_rect().center))
                if radius:
                    mask = pygame.Surface(size, pygame.SRCALPHA)
                    pygame.draw.rect(
                        mask, (255, 255, 255, 255), mask.get_rect(),
                        border_radius=radius
                    )
                    image.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)

        self.images[key] = image
        return image

    def product(self, product_id, size=(100, 100)):
        return self.load_image(f"products/{product_id}.png", size, 10)

    def dish(self, dish_id, size=(120, 120)):
        return self.load_image(f"dishes/{dish_id}.png", size, 10)

    def background(self, name, size=(1280, 800)):
        return self.load_image(f"backgrounds/{name}.png", size)

    def character(self, name, size=(200, 250)):
        return self.load_image(f"characters/{name}.png", size, 10)
