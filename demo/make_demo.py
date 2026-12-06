"""Build the demo: capture templates, run the flow in a headless browser, record a GIF.

    pip install playwright pillow && playwright install chromium
    python demo/make_demo.py

Outputs docs/demo.gif, docs/check.png and demo/report.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from octovision import BrowserScreen, Runner, Step, TemplateMatcher, annotate  # noqa: E402

DEMO = ROOT / "demo"
TEMPLATES = DEMO / "templates"
DOCS = ROOT / "docs"
PAGE = (DEMO / "wizard.html").as_uri()
VIEWPORT = {"width": 1100, "height": 680}


def capture_templates(browser) -> None:
    """Crop each button from the rendered page, in the state where it is visible."""
    TEMPLATES.mkdir(exist_ok=True)
    page = browser.new_page(viewport=VIEWPORT)
    page.goto(PAGE)
    shots = [
        ("new_upload", "#new-upload", None),
        ("opt_video", "#opt-video", "#new-upload"),
        ("next_btn", "#next-1", "#opt-video"),
        ("got_it", "#got-it", "#next-1"),
        ("aud_world", "#aud-world", "#got-it"),
        ("publish", "#publish", "#aud-world"),
        ("done_check", ".check", "#publish"),
    ]
    for name, selector, click_first in shots:
        if click_first:
            page.click(click_first)
            page.wait_for_timeout(350)
        page.locator(selector).screenshot(path=str(TEMPLATES / f"{name}.png"))
    page.close()


def caption(img: Image.Image, text: str, sub: str = "") -> Image.Image:
    """Dark status bar under the frame, so the GIF explains itself."""
    bar = 54
    out = Image.new("RGB", (img.width, img.height + bar), (15, 23, 42))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    try:
        big = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        big = small = ImageFont.load_default()
    d.text((20, img.height + 16), text, fill=(255, 255, 255), font=big)
    if sub:
        w = d.textlength(text, font=big)
        d.text((20 + w + 16, img.height + 19), sub, fill=(148, 163, 184), font=small)
    return out


def record_run(browser) -> dict:
    page = browser.new_page(viewport=VIEWPORT)
    page.goto(PAGE)
    screen = BrowserScreen(page)
    frames: list[Image.Image] = []
    status = {"step": "", "recover": False, "blocked": None}

    def to_pil(bgr):
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def on_event(kind, text):
        if kind == "progress":
            status["step"] = text
        elif kind == "recover":
            status["recover"] = True

    def on_click(shot, match, point):
        if status["recover"]:
            status["blocked"] = shot
            label, sub = f"{status['step']}", "popup in the way, closing it and retrying"
            status["recover"] = False
        else:
            label, sub = f"{status['step']}", f"found '{match.name}' (score {match.score:.2f}), clicking"
        frames.append(caption(to_pil(annotate(shot, [match], click=point)), label, sub))

    raw = json.loads((DEMO / "flow.json").read_text())
    steps = [Step.from_dict(s) for s in raw["steps"]]
    runner = Runner(screen, TemplateMatcher(TEMPLATES), tuple(raw["popup_closers"]),
                    poll=0.15, on_event=on_event, on_click=on_click)

    first = screen.grab()
    frames.append(caption(to_pil(first), "OctoVision", "sees only pixels: no DOM, no selectors"))
    result = runner.run(steps)
    final = screen.grab()
    last = runner.matcher.match(final, "done_check", 0.7)
    took = f"{len(result.steps)} steps in {result.seconds:.1f}s"
    frames.append(caption(to_pil(annotate(final, [last])), "done", took))

    # `check` illustration: the moment the step was blocked by the popup
    blocked = status["blocked"] if status["blocked"] is not None else first
    m = TemplateMatcher(TEMPLATES)
    cv2.imwrite(str(DOCS / "check.png"), annotate(blocked, [
        m.match(blocked, "aud_world", 0.72),
        m.match(blocked, "publish", 0.72),
        m.match(blocked, "got_it", 0.7),
    ]))

    durations = [900] + [1300] * (len(frames) - 2) + [2600]
    frames = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    frames[0].save(DOCS / "demo.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)
    page.close()
    return result.to_dict()


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        capture_templates(browser)
        report = record_run(browser)
        browser.close()
    (DEMO / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
