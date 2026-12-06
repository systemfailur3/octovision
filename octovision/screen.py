"""Screen backends.

Everything the runner needs from a screen is three methods: grab, click, scroll.
That keeps the engine independent from how the pixels are produced.
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np


class Screen(Protocol):
    def grab(self) -> np.ndarray: ...
    def click(self, x: int, y: int) -> None: ...
    def scroll(self, amount: int) -> None: ...


class DesktopScreen:
    """The real desktop through pyautogui (imported lazily so tests need no display)."""

    def __init__(self, move_duration: float = 0.18):
        import pyautogui

        self._pg = pyautogui
        self.move_duration = move_duration

    def grab(self) -> np.ndarray:
        return cv2.cvtColor(np.array(self._pg.screenshot()), cv2.COLOR_RGB2BGR)

    def click(self, x: int, y: int) -> None:
        self._pg.moveTo(x, y, duration=self.move_duration)
        self._pg.click()

    def scroll(self, amount: int) -> None:
        self._pg.scroll(amount)


class BrowserScreen:
    """A headless browser page as the screen (Playwright).

    Same vision-only approach as on the desktop: the runner never touches the DOM,
    it only sees pixels and clicks coordinates. Useful for demos and for running
    flows in CI without a display.
    """

    def __init__(self, page):
        self.page = page

    def grab(self) -> np.ndarray:
        png = self.page.screenshot()
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

    def click(self, x: int, y: int) -> None:
        self.page.mouse.click(x, y)

    def scroll(self, amount: int) -> None:
        self.page.mouse.wheel(0, -amount)


class ImageScreen:
    """Fake screen backed by a static image. Records clicks instead of making them."""

    def __init__(self, image: np.ndarray):
        self.image = image
        self.clicks: list[tuple[int, int]] = []
        self.scrolls: list[int] = []

    def grab(self) -> np.ndarray:
        return self.image.copy()

    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))

    def scroll(self, amount: int) -> None:
        self.scrolls.append(amount)
