"""End-to-end: run the demo flow in a headless browser, pixels only.

Templates are captured fresh in the same environment first: fonts and
anti-aliasing differ between machines, and template matching is not
font-independent. Skipped when Playwright or its Chromium build is missing.
"""
import json
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")

from octovision import BrowserScreen, Runner, Step, TemplateMatcher  # noqa: E402

DEMO = Path(__file__).resolve().parent.parent / "demo"


def test_demo_wizard_end_to_end(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(DEMO))
    import make_demo

    monkeypatch.setattr(make_demo, "TEMPLATES", tmp_path)

    flow = json.loads((DEMO / "flow.json").read_text())
    steps = [Step.from_dict(s) for s in flow["steps"]]
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # browser binary missing
            pytest.skip(f"chromium not available: {exc}")
        make_demo.capture_templates(browser)
        page = browser.new_page(viewport={"width": 1100, "height": 680})
        page.goto((DEMO / "wizard.html").as_uri())
        runner = Runner(BrowserScreen(page), TemplateMatcher(tmp_path),
                        tuple(flow["popup_closers"]), poll=0.1, speed=3)
        result = runner.run(steps)
        summary = page.inner_text("#summary")
        browser.close()

    assert result.ok, result.error
    assert summary == "Short video · Worldwide"
    assert sum(s.recovered for s in result.steps) >= 1  # the popup was handled
