"""
Restart the FX trend bot if it should be running but is not (crash, reboot, failed
MT5 connection at startup). Run it every few minutes from Windows Task Scheduler:
see scripts/install_fx_watchdog.ps1.

The bot writes data/fx_trend.autorun.json (with the flags it was started with)
while it is meant to run. A deliberate stop (dashboard Stop, STOP file, kill
switch, Ctrl+C) removes it, and then this script does nothing. It never adds
flags of its own, so it cannot turn a dry-run into real orders.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from core.fx_trend_supervisor import BotSupervisor


def check(root: Path, popen=subprocess.Popen) -> str:
    sup = BotSupervisor(root)
    try:
        args = [str(a) for a in json.loads(sup.autorun_file.read_text())["args"]]
    except (OSError, ValueError, KeyError, TypeError):
        return "nothing to do: the bot is not meant to be running"
    if sup.running():
        return "running"
    if sup.stop_file.exists():
        return "nothing to do: a stop is pending"
    sup.console_log.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"creationflags": 0x00000008 | 0x00000200} if sys.platform == "win32" else {"start_new_session": True}
    with open(sup.console_log, "ab") as log:
        popen([sys.executable, str(sup.script), *args], cwd=root, stdout=log, stderr=log,
              stdin=subprocess.DEVNULL, **kwargs)
    message = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} watchdog restarted the bot {args}"
    with open(sup.console_log.with_name("fx_watchdog.log"), "a", encoding="utf-8") as log:
        log.write(message + "\n")
    return message


if __name__ == "__main__":
    result = check(ROOT)
    if sys.stdout:           # pythonw.exe has no console
        print(result)
