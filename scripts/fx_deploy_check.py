"""
Check the settings before starting the bots on a (new) Windows server.

  python scripts/fx_deploy_check.py
  python scripts/fx_deploy_check.py --other C:\\bots\\Wamucheha-Bot   # a second bot on this machine

Reads the .env files only: it does not connect to MT5, send orders or change anything,
and never prints a password, token, link or account number. Exit code 1 if anything FAILs.
"""
from __future__ import annotations

import argparse
import ntpath
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
PINGS = ("HEALTHCHECK_URL",)
OTHER_PINGS = ("ENGINE_HEALTHCHECK_URL", "GOLD_HEALTHCHECK_URL")


def load(folder: Path) -> dict[str, str]:
    return {k: (v or "").strip() for k, v in dotenv_values(folder / ".env").items()}


def _terminal(env: dict) -> str:
    return ntpath.normcase(ntpath.normpath(env.get("MT5_TERMINAL_PATH", "").strip('"')))


def check_env(name: str, env: dict, exists=lambda p: Path(p).is_file()) -> list[tuple[str, str]]:
    out = []
    for key in ("MT5_LOGIN", "MT5_PASSWORD", "MT5_SERVER"):
        if not env.get(key) or env[key].startswith("your_"):
            out.append(("FAIL", f"{name}: {key} is not filled in"))
    if env.get("MT5_RPC_HOST"):
        out.append(("FAIL", f"{name}: MT5_RPC_HOST is set. It is for Linux; leave it empty on Windows."))
    path = env.get("MT5_TERMINAL_PATH", "").strip('"')
    if not path:
        out.append(("FAIL", f"{name}: MT5_TERMINAL_PATH is not set, so the bot may attach to any terminal"))
    elif not exists(path):
        out.append(("FAIL", f"{name}: no file at MT5_TERMINAL_PATH"))
    if not (env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID")):
        out.append(("WARN", f"{name}: Telegram alerts are not set up"))
    return out


def check_pair(env: dict, other: dict) -> list[tuple[str, str]]:
    out = []
    if env.get("MT5_LOGIN") and env.get("MT5_LOGIN") == other.get("MT5_LOGIN") \
            and env.get("MT5_SERVER") == other.get("MT5_SERVER"):
        out.append(("FAIL", "both bots use the same MT5 account: they share money, margin and loss limits"))
    if env.get("MT5_TERMINAL_PATH") and _terminal(env) == _terminal(other):
        out.append(("FAIL", "both bots use the same MT5 terminal: install a second one in its own folder"))
    token = env.get("TELEGRAM_BOT_TOKEN")
    if token and token == other.get("TELEGRAM_BOT_TOKEN"):
        out.append(("WARN", "both projects use the same Telegram bot: harder to tell their alerts apart"))
    if other.get("LIVE_TRADING", "").lower() == "true":
        out.append(("FAIL", "other bot: LIVE_TRADING=true, which means REAL MONEY"))
    if other.get("MT5_DEMO_ORDERS", "").lower() == "true":
        out.append(("NOTE", "other bot: MT5_DEMO_ORDERS=true, so its engine SENDS ORDERS to the MT5 demo "
                            "account even with LIVE_TRADING=false"))
    return out


def check_pings(env: dict, other: dict | None) -> list[tuple[str, str]]:
    wanted = [("this bot", env, k) for k in PINGS]
    if other is not None:
        wanted += [("other bot", other, k) for k in OTHER_PINGS]
    out, seen = [], {}
    for name, source, key in wanted:
        url = source.get(key)
        if not url:
            out.append(("WARN", f"{name}: {key} is not set, so nothing tells you if it goes silent"))
        elif url in seen:
            out.append(("FAIL", f"{key} repeats {seen[url]}: one healthy bot would hide another's outage. "
                                "Make one monitor check per bot."))
        else:
            seen[url] = key
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--other", type=Path, help="folder of a second bot on this machine")
    args = ap.parse_args()
    folders = [ROOT] + ([args.other] if args.other else [])
    missing = [f for f in folders if not (f / ".env").is_file()]
    if missing:
        for f in missing:
            print(f"FAIL  no .env in {f}")
        return 1
    env = load(ROOT)
    other = load(args.other) if args.other else None
    results = check_env("this bot", env)
    if other is not None:
        results += check_env("other bot", other) + check_pair(env, other)
    results += check_pings(env, other)
    for level, text in results:
        print(f"{level:5} {text}")
    failed = sum(level == "FAIL" for level, _ in results)
    print(f"\n{failed} problem(s) to fix." if failed else "\nNo blocking problems found in the settings.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
