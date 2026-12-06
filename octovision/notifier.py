"""Optional Telegram notifications. Credentials come from environment variables only."""
from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)
NOTIFY_KINDS = {"done", "error"}


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str, kinds: set[str] = NOTIFY_KINDS):
        self.token, self.chat_id, self.kinds = token, chat_id, kinds

    @classmethod
    def from_env(cls) -> TelegramNotifier | None:
        token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
        return cls(token, chat) if token and chat else None

    def __call__(self, kind: str, text: str) -> None:
        if kind not in self.kinds:
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": self.chat_id, "text": f"[{kind}] {text}"}).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as r:
                json.load(r)
        except Exception as exc:  # a failed notification must never kill the run
            log.warning("telegram notify failed: %s", exc)
