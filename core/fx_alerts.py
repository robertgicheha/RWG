"""
Alerts for the live bot. Two independent channels, both optional:

  Telegram    the bot reports what it can see (trades, halts, errors).
  Heartbeat   the bot pings an outside monitor while it is healthy. The monitor
              alerts you when the pings STOP: VPS down, bot dead or hung, MT5
              offline. A dead machine cannot send its own alert.

Nothing here may raise into the trading loop, and the bot token and ping URL
are secrets: they are never written to a log.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Callable

import requests

logger = logging.getLogger("fx_alerts")

REPEAT_SECONDS = 3600
ALWAYS_SEND = ("TRADE CLOSED",)                  # never treated as a repeat
UNHEALTHY = ("error", "mt5_offline", "trading_blocked")


def telegram_call(token: str, method: str, data: dict | None = None) -> tuple[bool, object]:
    """(True, result) or (False, why). `why` never contains the token."""
    try:
        res = requests.post(f"https://api.telegram.org/bot{token}/{method}", data=data or {}, timeout=10)
        body = res.json()
    except Exception as e:       # the exception text can include the URL, and so the token
        return False, f"could not reach Telegram ({type(e).__name__})"
    if body.get("ok"):
        return True, body.get("result")
    return False, f"Telegram refused: {body.get('error_code', res.status_code)} {body.get('description', '')}"


def send_telegram(token: str, chat: str, text: str) -> tuple[bool, object]:
    return telegram_call(token, "sendMessage", {"chat_id": chat, "text": f"[FX trend] {text}"[:4000]})


def make_notifier(token: str | None, chat: str | None,
                  clock: Callable[[], float] = time.monotonic) -> Callable[[str], None]:
    """A message that only differs from a recent one in its numbers (a retried order at a
    new price) is sent at most once an hour. A message that failed to send is not counted."""
    sent: dict[str, float] = {}

    def notify(msg: str) -> None:
        if not (token and chat):
            return
        key = msg if msg.startswith(ALWAYS_SEND) else re.sub(r"\d+(\.\d+)?", "#", msg)
        now = clock()
        if not msg.startswith(ALWAYS_SEND) and now - sent.get(key, -REPEAT_SECONDS) < REPEAT_SECONDS:
            return
        ok, why = send_telegram(token, chat, msg)
        if ok:
            sent[key] = now
        else:
            logger.warning("alert not sent: %s", why)
    return notify


def ping_monitor(url: str | None) -> tuple[bool, str]:
    if not url:
        return False, "HEALTHCHECK_URL is not set"
    try:
        res = requests.get(url, timeout=10)
    except Exception as e:
        return False, f"could not reach the monitor ({type(e).__name__})"
    return (True, "ok") if res.ok else (False, f"monitor answered HTTP {res.status_code}")


def make_heartbeat(url: str | None) -> Callable[[str | None], None]:
    """Call once per poll with the cycle's `skipped` value. Pings only when healthy."""
    failing = False

    def beat(state: str | None) -> None:
        nonlocal failing
        if not url or state in UNHEALTHY:
            return
        ok, why = ping_monitor(url)
        if not ok and not failing:
            logger.warning("heartbeat ping failed: %s", why)
        failing = not ok
    return beat
