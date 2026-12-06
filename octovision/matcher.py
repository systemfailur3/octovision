"""Template matching on top of OpenCV."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

Region = tuple[int, int, int, int]  # x, y, width, height


@dataclass(frozen=True)
class Match:
    name: str
    score: float
    found: bool
    x: int = 0  # centre of the match, screen coordinates
    y: int = 0
    box: Region | None = None  # where the best candidate was, even if below threshold
    dimmed: bool = False       # shape matched, but the area is much darker than the template


class TemplateMatcher:
    """Loads PNG templates from a folder (cached) and finds them on a screenshot."""

    def __init__(self, templates_dir: str | Path, min_brightness: float = 0.85):
        """`min_brightness`: matched area must be at least this bright relative to the
        template. TM_CCOEFF_NORMED ignores brightness, so without this check a button
        behind a dark modal overlay still scores ~1.0 and the click lands on the overlay.
        Set to 0 to disable."""
        self.dir = Path(templates_dir)
        self.min_brightness = min_brightness
        self._cache: dict[str, np.ndarray | None] = {}

    def load(self, name: str) -> np.ndarray | None:
        if name not in self._cache:
            path = self.dir / f"{name}.png"
            img = cv2.imread(str(path)) if path.exists() else None
            if img is None:
                log.error("template not found or unreadable: %s", path)
            self._cache[name] = img
        return self._cache[name]

    def match(
        self,
        screen_bgr: np.ndarray,
        name: str,
        confidence: float = 0.7,
        region: Region | None = None,
    ) -> Match:
        """Best match of `name` on the screen.

        `region` limits the search to part of the screen. It is faster and stops a
        look-alike button elsewhere on the page from winning.
        """
        tmpl = self.load(name)
        if tmpl is None:
            return Match(name, 0.0, False)

        ox = oy = 0
        haystack = screen_bgr
        if region:
            x, y, w, h = region
            ox, oy = max(x, 0), max(y, 0)
            haystack = screen_bgr[oy:y + h, ox:x + w]

        th, tw = tmpl.shape[:2]
        if th > haystack.shape[0] or tw > haystack.shape[1]:
            return Match(name, 0.0, False)

        res = cv2.matchTemplate(haystack, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        left, top = loc[0] + ox, loc[1] + oy
        box = (left, top, tw, th)
        if score < confidence:
            return Match(name, float(score), False, box=box)

        if self.min_brightness:
            area = haystack[loc[1]:loc[1] + th, loc[0]:loc[0] + tw]
            ratio = (float(area.mean()) + 1) / (float(tmpl.mean()) + 1)
            if ratio < self.min_brightness:
                return Match(name, float(score), False, box=box, dimmed=True)

        return Match(name, float(score), True, left + tw // 2, top + th // 2, box)


def annotate(
    screen_bgr: np.ndarray, matches: list[Match], click: tuple[int, int] | None = None
) -> np.ndarray:
    """Draw match boxes and scores onto a copy of the screenshot.

    Green box: found. Red dashed box: best candidate, but below the threshold.
    """
    out = screen_bgr.copy()
    scale = max(out.shape[1] / 1280, 1.0)
    thick = max(int(2 * scale), 2)
    font_scale = 0.5 * scale

    for m in matches:
        if not m.box:
            continue
        x, y, w, h = m.box
        color = (80, 200, 60) if m.found else (60, 60, 230)
        if m.found:
            cv2.rectangle(out, (x, y), (x + w, y + h), color, thick)
        else:
            step = int(10 * scale)
            for i in range(x, x + w, step * 2):
                cv2.line(out, (i, y), (min(i + step, x + w), y), color, thick)
                cv2.line(out, (i, y + h), (min(i + step, x + w), y + h), color, thick)
            for j in range(y, y + h, step * 2):
                cv2.line(out, (x, j), (x, min(j + step, y + h)), color, thick)
                cv2.line(out, (x + w, j), (x + w, min(j + step, y + h)), color, thick)

        label = f"{m.name} {m.score:.2f}" + (" dimmed" if m.dimmed else "")
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ly = y - 6 if y - th - 10 > 0 else y + h + th + 8
        lx = max(min(x, out.shape[1] - tw - 12), 0)  # keep the label inside the frame
        cv2.rectangle(out, (lx, ly - th - 6), (lx + tw + 10, ly + base - 2), color, -1)
        cv2.putText(out, label, (lx + 5, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)

    if click:
        r = int(14 * scale)
        cv2.circle(out, click, r, (0, 140, 255), thick)
        cv2.circle(out, click, max(r // 4, 2), (0, 140, 255), -1)
    return out
