"""Step runner: find a template, click it, retry, recover from popups."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from .matcher import Match, Region, TemplateMatcher
from .screen import Screen

log = logging.getLogger(__name__)
EventHook = Callable[[str, str], None]                      # (kind, text)
ClickHook = Callable[[np.ndarray, Match, tuple[int, int]], None]  # (screen, match, click point)


class StepFailed(RuntimeError):
    def __init__(self, message: str, report: StepReport | None = None):
        super().__init__(message)
        self.report = report


@dataclass
class Step:
    name: str
    template: str
    confidence: float = 0.72
    attempts: int = 8          # screenshots per search
    retries: int = 1           # how many searches before giving up
    retry_wait: float = 1.0
    required: bool = False     # True -> abort the run if this step fails
    offset: tuple[int, int] = (0, 0)  # click offset from the match centre
    region: Region | None = None      # search only inside this rectangle
    scroll: bool = False       # scroll down while searching (from the 3rd attempt)
    click: bool = True         # False -> only wait until it is visible (an assertion)
    wait_after: float = 0.8

    @classmethod
    def from_dict(cls, raw: dict) -> Step:
        known = {f.name for f in fields(cls)}
        data = {k: v for k, v in raw.items() if k in known}
        for key in ("offset", "region"):
            if data.get(key) is not None:
                data[key] = tuple(data[key])
        data.setdefault("template", data.get("name"))
        return cls(**data)


@dataclass
class StepReport:
    name: str
    status: str            # clicked | seen | skipped | failed
    score: float = 0.0
    attempts: int = 0
    recovered: int = 0     # popups closed while looking for this step
    seconds: float = 0.0


@dataclass
class RunResult:
    ok: bool
    steps: list[StepReport] = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0

    @property
    def completed(self) -> list[str]:
        return [s.name for s in self.steps if s.status in ("clicked", "seen")]

    @property
    def skipped(self) -> list[str]:
        return [s.name for s in self.steps if s.status == "skipped"]

    def to_dict(self) -> dict:
        return asdict(self)


class Runner:
    def __init__(
        self,
        screen: Screen,
        matcher: TemplateMatcher,
        popup_closers: tuple[str, ...] = (),
        speed: float = 1.0,
        poll: float = 0.4,
        on_event: EventHook | None = None,
        on_click: ClickHook | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.screen, self.matcher = screen, matcher
        self.popup_closers = popup_closers
        self.speed, self.poll = max(speed, 0.1), poll
        self.on_event = on_event or (lambda kind, text: None)
        self.on_click = on_click
        self._sleep_fn = sleep
        self._stop = threading.Event()
        self._running = threading.Event()
        self._running.set()

    # control, safe to call from another thread (a hotkey, a chat bot command)
    def stop(self) -> None:
        self._stop.set()
        self._running.set()

    def pause(self) -> None:
        self._running.clear()

    def resume(self) -> None:
        self._running.set()

    def _sleep(self, seconds: float) -> None:
        self._sleep_fn(seconds / self.speed)

    def _emit(self, kind: str, text: str) -> None:
        log.log(logging.ERROR if kind == "error" else logging.INFO, "[%s] %s", kind, text)
        self.on_event(kind, text)

    def _click(self, shot: np.ndarray, m: Match, point: tuple[int, int]) -> None:
        if self.on_click:
            self.on_click(shot, m, point)
        self.screen.click(*point)

    def _find(self, step: Step, report: StepReport) -> tuple[Match, np.ndarray] | None:
        for attempt in range(1, step.attempts + 1):
            if self._stop.is_set():
                return None
            self._running.wait()
            report.attempts += 1
            shot = self.screen.grab()
            m = self.matcher.match(shot, step.template, step.confidence, step.region)
            report.score = max(report.score, m.score)
            if m.found:
                return m, shot
            if step.scroll and attempt >= 3:
                self.screen.scroll(-250)
            self._sleep(self.poll)
        return None

    def _dismiss_popups(self) -> bool:
        """Recovery: click the first known popup-closer that is on screen."""
        shot = self.screen.grab()
        for name in self.popup_closers:
            m = self.matcher.match(shot, name, 0.70)
            if m.found:
                self._emit("recover", f"closing popup '{name}' ({m.score:.2f})")
                self._click(shot, m, (m.x, m.y))
                self._sleep(0.8)
                return True
        return False

    def run_step(self, step: Step) -> StepReport:
        report = StepReport(step.name, "skipped")
        t0 = time.perf_counter()
        try:
            for attempt in range(1, step.retries + 1):
                if self._stop.is_set():
                    return report
                found = self._find(step, report)
                if found:
                    m, shot = found
                    if step.click:
                        self._click(shot, m, (m.x + step.offset[0], m.y + step.offset[1]))
                        report.status = "clicked"
                    else:
                        report.status = "seen"
                    self._emit("step", f"{step.name} {report.status} ({m.score:.2f})")
                    self._sleep(step.wait_after)
                    return report
                if self._dismiss_popups():
                    report.recovered += 1
                if attempt < step.retries:
                    self._emit("wait", f"{step.name}: retry {attempt + 1}/{step.retries}")
                    self._sleep(step.retry_wait)
            if step.required:
                report.status = "failed"
                raise StepFailed(f"required step failed: {step.name}", report)
            self._emit("warn", f"{step.name}: not found, skipped")
            return report
        finally:
            report.seconds = round(time.perf_counter() - t0, 3)
            report.score = round(report.score, 3)

    def run(self, steps: list[Step]) -> RunResult:
        result = RunResult(ok=True)
        t0 = time.perf_counter()
        self._emit("start", f"{len(steps)} steps")
        try:
            for i, step in enumerate(steps, 1):
                if self._stop.is_set():
                    result.ok, result.error = False, "stopped"
                    self._emit("stop", "stopped by user")
                    return result
                self._emit("progress", f"{i}/{len(steps)} {step.name}")
                try:
                    result.steps.append(self.run_step(step))
                except StepFailed as exc:
                    result.steps.append(exc.report or StepReport(step.name, "failed"))
                    result.ok, result.error = False, str(exc)
                    self._emit("error", str(exc))
                    return result
            self._emit("done", f"clicked {len(result.completed)}, skipped {len(result.skipped)}")
            return result
        finally:
            result.seconds = round(time.perf_counter() - t0, 3)
