import json

import cv2
import numpy as np
import pytest

from octovision import ImageScreen, Runner, Step, TemplateMatcher, annotate


def make_screen(patches: dict[str, tuple[int, int]], size=(400, 600)):
    """Gray 'screen' with random-noise patches, so every match is unambiguous."""
    rng = np.random.default_rng(1)
    screen = np.full((*size, 3), 128, np.uint8)
    tmpls = {}
    for name, (x, y) in patches.items():
        patch = rng.integers(0, 255, (30, 60, 3), dtype=np.uint8)
        screen[y:y + 30, x:x + 60] = patch
        tmpls[name] = patch
    return screen, tmpls


@pytest.fixture
def env(tmp_path):
    screen, tmpls = make_screen({"ok_btn": (100, 50), "close_x": (400, 300)})
    for name, img in tmpls.items():
        cv2.imwrite(str(tmp_path / f"{name}.png"), img)
    ghost = np.random.default_rng(9).integers(0, 255, (30, 60, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "ghost.png"), ghost)
    return ImageScreen(screen), TemplateMatcher(tmp_path)


def runner(screen, matcher, **kw):
    return Runner(screen, matcher, sleep=lambda s: None, **kw)


def test_match_returns_centre_and_box(env):
    screen, matcher = env
    m = matcher.match(screen.grab(), "ok_btn", 0.9)
    assert m.found and (m.x, m.y) == (130, 65) and m.box == (100, 50, 60, 30)


def test_region_excludes_matches_outside_it(env):
    screen, matcher = env
    shot = screen.grab()
    assert matcher.match(shot, "ok_btn", 0.9, region=(80, 30, 120, 80)).found
    assert not matcher.match(shot, "ok_btn", 0.9, region=(300, 200, 300, 200)).found


def test_region_match_reports_screen_coordinates(env):
    screen, matcher = env
    m = matcher.match(screen.grab(), "close_x", 0.9, region=(350, 250, 200, 120))
    assert (m.x, m.y) == (430, 315)


def test_missing_template_is_not_found(env):
    screen, matcher = env
    assert not matcher.match(screen.grab(), "nope").found


def test_step_clicks_with_offset(env):
    screen, matcher = env
    report = runner(screen, matcher).run_step(Step("ok", "ok_btn", offset=(5, -3)))
    assert report.status == "clicked" and screen.clicks == [(135, 62)]
    assert report.score > 0.99 and report.attempts == 1


def test_optional_step_is_skipped(env):
    screen, matcher = env
    res = runner(screen, matcher).run([Step("g", "ghost", attempts=2), Step("ok", "ok_btn")])
    assert res.ok and res.skipped == ["g"] and res.completed == ["ok"]


def test_required_step_aborts_run_and_keeps_its_report(env):
    screen, matcher = env
    res = runner(screen, matcher).run(
        [Step("g", "ghost", attempts=2, required=True), Step("ok", "ok_btn")])
    assert not res.ok and res.error == "required step failed: g"
    assert [s.status for s in res.steps] == ["failed"] and res.steps[0].attempts == 2
    assert screen.clicks == []


def test_popup_recovery_between_retries(env):
    screen, matcher = env
    r = runner(screen, matcher, popup_closers=("close_x",))
    report = r.run_step(Step("g", "ghost", attempts=1, retries=2))
    assert report.status == "skipped" and report.recovered == 2
    assert screen.clicks.count((430, 315)) == 2


def test_scroll_while_searching(env):
    screen, matcher = env
    runner(screen, matcher).run_step(Step("g", "ghost", attempts=5, scroll=True))
    assert len(screen.scrolls) == 3  # attempts 3, 4 and 5


def test_stop_prevents_clicks(env):
    screen, matcher = env
    r = runner(screen, matcher)
    r.stop()
    assert not r.run([Step("ok", "ok_btn")]).ok and screen.clicks == []


def test_click_hook_sees_every_click(env):
    screen, matcher = env
    seen = []
    r = runner(screen, matcher, on_click=lambda shot, m, pt: seen.append((m.name, pt)))
    r.run([Step("ok", "ok_btn")])
    assert seen == [("ok_btn", (130, 65))]


def test_report_is_json_serialisable(env):
    screen, matcher = env
    res = runner(screen, matcher).run([Step("ok", "ok_btn"), Step("g", "ghost", attempts=1)])
    data = json.loads(json.dumps(res.to_dict()))
    assert [s["status"] for s in data["steps"]] == ["clicked", "skipped"]


def test_step_from_dict_ignores_unknown_keys():
    s = Step.from_dict({"name": "a", "region": [1, 2, 3, 4], "comment": "x"})
    assert s.template == "a" and s.region == (1, 2, 3, 4)


def test_annotate_draws_without_touching_input(env):
    screen, matcher = env
    shot = screen.grab()
    ms = [matcher.match(shot, "ok_btn"), matcher.match(shot, "ghost")]
    out = annotate(shot, ms, click=(130, 65))
    assert out.shape == shot.shape and not np.array_equal(out, shot)
    assert np.array_equal(shot, screen.grab())


def test_assert_only_step_does_not_click(env):
    screen, matcher = env
    report = runner(screen, matcher).run_step(Step("ok", "ok_btn", click=False))
    assert report.status == "seen" and screen.clicks == []


def test_dimmed_match_is_rejected(env):
    """A button under a dark modal overlay keeps its shape score but must not be clicked."""
    screen, matcher = env
    dark = (screen.grab().astype(np.float32) * 0.45).astype(np.uint8)
    m = matcher.match(dark, "ok_btn", 0.9)
    assert m.score > 0.95 and not m.found and m.dimmed

    lenient = TemplateMatcher(matcher.dir, min_brightness=0)
    assert lenient.match(dark, "ok_btn", 0.9).found


def test_capture_saves_a_template_the_matcher_finds(tmp_path):
    from octovision.__main__ import capture_template

    screen, _ = make_screen({"save_btn": (200, 120)})
    path = capture_template(screen, (200, 120, 60, 30), tmp_path, "save_btn")
    assert path.exists()
    m = TemplateMatcher(tmp_path).match(screen, "save_btn", 0.9)
    assert m.found and (m.x, m.y) == (230, 135)


def test_capture_refuses_bad_regions_and_overwrites(tmp_path):
    from octovision.__main__ import capture_template

    screen, _ = make_screen({"a": (10, 10)})
    with pytest.raises(ValueError):
        capture_template(screen, (580, 10, 60, 30), tmp_path, "edge")
    with pytest.raises(ValueError):
        capture_template(screen, (10, 10, 0, 30), tmp_path, "empty")
    capture_template(screen, (10, 10, 60, 30), tmp_path, "a")
    with pytest.raises(FileExistsError):
        capture_template(screen, (10, 10, 60, 30), tmp_path, "a")
    capture_template(screen, (10, 10, 60, 30), tmp_path, "a", force=True)
