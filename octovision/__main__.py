from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

from .matcher import TemplateMatcher, annotate
from .notifier import TelegramNotifier
from .runner import Runner, Step
from .screen import DesktopScreen


def load_flow(path: str) -> tuple[list[Step], tuple[str, ...]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Step.from_dict(s) for s in raw["steps"]], tuple(raw.get("popup_closers", []))


def cmd_run(args) -> int:
    steps, closers = load_flow(args.flow)
    runner = Runner(
        DesktopScreen(), TemplateMatcher(args.templates), closers,
        speed=args.speed, on_event=TelegramNotifier.from_env() if args.notify else None,
    )
    result = runner.run(steps)
    if args.report:
        Path(args.report).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return 0 if result.ok else 1


def cmd_check(args) -> int:
    """Dry run: score every template of the flow against one screenshot. No clicks."""
    steps, closers = load_flow(args.flow)
    shot = cv2.imread(args.screenshot)
    if shot is None:
        print(f"cannot read {args.screenshot}")
        return 2

    matcher, results = TemplateMatcher(args.templates), []
    wanted = {s.template: s for s in steps}
    for name in dict.fromkeys([s.template for s in steps] + list(closers)):
        step = wanted.get(name)
        conf = step.confidence if step else 0.7
        m = matcher.match(shot, name, conf, step.region if step else None)
        results.append(m)
        print(f"{'OK  ' if m.found else 'MISS'} {name:<24} score={m.score:.2f} need>={conf}")

    if args.annotate:
        cv2.imwrite(args.annotate, annotate(shot, results))
        print(f"annotated screenshot -> {args.annotate}")
    return 0 if all(m.found for m in results) else 1


def main() -> int:
    p = argparse.ArgumentParser(prog="octovision")
    p.add_argument("--templates", default="templates")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a flow on the real screen")
    r.add_argument("flow")
    r.add_argument("--speed", type=float, default=1.0)
    r.add_argument("--report", help="write a JSON run report here")
    r.add_argument("--notify", action="store_true", help="Telegram notifications (env vars)")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("check", help="score templates against a screenshot, no clicks")
    c.add_argument("flow")
    c.add_argument("screenshot")
    c.add_argument("--annotate", help="save the screenshot with match boxes drawn on it")
    c.set_defaults(fn=cmd_check)

    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
