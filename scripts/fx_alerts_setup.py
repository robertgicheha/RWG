"""
Set up and test the bot's alerts. Reads .env; never prints the token or ping URL.

  python scripts/fx_alerts_setup.py --find-chat-id   # after messaging your new bot once
  python scripts/fx_alerts_setup.py --test           # send a test alert and a test ping

--test sends one ping to the monitor, which marks the check as up. If the bot is
not running, expect a "down" alert once the monitor's grace time passes.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from dotenv import load_dotenv

from core.fx_alerts import ping_monitor, send_telegram, telegram_call


def chats(updates: list) -> dict:
    """{chat id: name} from Telegram's getUpdates result."""
    found = {}
    for u in updates:
        chat = (u.get("message") or u.get("my_chat_member") or {}).get("chat")
        if chat:
            found[chat["id"]] = chat.get("title") or chat.get("username") or chat.get("first_name", "")
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--find-chat-id", action="store_true")
    g.add_argument("--test", action="store_true")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")

    if args.find_chat_id:
        if not token:
            print("Set TELEGRAM_BOT_TOKEN in .env first.")
            return 1
        ok, result = telegram_call(token, "getUpdates")
        if not ok:
            print(result)
            return 1
        found = chats(result)
        if not found:
            print("No chats yet. In Telegram, open your bot, send it any message, then run this again.")
            return 1
        for cid, name in found.items():
            print(f"TELEGRAM_CHAT_ID={cid}    ({name})")
        print("Put the line for YOUR chat in .env (without the name in brackets).")
        return 0

    failed = False
    if token and chat:
        ok, why = send_telegram(token, chat, "Test alert: Telegram is working.")
        print("Telegram: " + ("sent. Check your phone." if ok else str(why)))
        failed = not ok
    else:
        print("Telegram: not set up (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID).")
        failed = True
    ok, why = ping_monitor(os.environ.get("HEALTHCHECK_URL"))
    print("Heartbeat monitor: " + ("ping accepted." if ok else why))
    return 1 if failed or not ok else 0


if __name__ == "__main__":
    sys.exit(main())
