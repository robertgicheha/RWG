"""Collect fills from the broker and send-time quotes from the journal, then write the cost report."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from strategy.fx_costs import build_report, to_markdown
from strategy.fx_trend_backtest import BtConfig

JSON_FILE = "data/fx_trend_costs.json"
MD_FILE = "data/fx_trend_costs.md"


def generate(broker, journal, model: BtConfig | None = None, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    data = broker.cost_data(now - timedelta(days=400))
    report = build_report(data["fills"], journal.executions(), data["open_positions"],
                          model, data["server_now"])
    account = broker.account_summary()
    report.update(generated=now.isoformat(timespec="seconds"),
                  server=account.get("server"), currency=account.get("currency"))
    return report


def write(report: dict, base: Path | str) -> Path:
    base = Path(base)
    for name, text in ((JSON_FILE, json.dumps(report, indent=2, default=float)),
                       (MD_FILE, to_markdown(report))):
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    return base / MD_FILE
