"""
Real trading costs vs the backtest's assumptions. Read-only: sends no orders.

  python scripts/fx_cost_report.py              # report from the MT5 account
  python scripts/fx_cost_report.py --backtest   # also rerun the backtest with measured costs

Writes data/fx_trend_costs.md (and .json, shown on the dashboard's Costs tab).
The running bot refreshes the same files every hour; it keeps no --backtest section.
"""
import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))

from core import fx_cost_report
from core.fx_trend_autotrain import _load
from core.fx_trend_broker import MT5Broker
from core.fx_trend_journal import Journal
from run_fx_trend_backtest import live_settings, load_csv_dir
from strategy.fx_autotrain import apply_signal_params
from strategy.fx_costs import measured_model, to_markdown
from strategy.fx_trend import TrendParams
from strategy.fx_trend_backtest import BtConfig, run_backtest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "fx_trend.yaml")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv-dir", type=Path, default=ROOT / "data" / "fx_daily")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    y = yaml.safe_load(args.config.read_text(encoding="utf-8"))["fx_trend"]
    strategy, risk = live_settings(args.config)
    assumed = BtConfig(**risk)
    broker = MT5Broker(
        magic=y["magic"], suffix=y.get("symbol_suffix", ""),
        login=int(os.environ.get("MT5_LOGIN", "0") or 0),
        password=os.environ.get("MT5_PASSWORD", ""), server=os.environ.get("MT5_SERVER", ""),
        terminal_path=os.environ.get("MT5_TERMINAL_PATH", ""))
    if not broker.connect(attempts=2):
        sys.exit("Could not connect to MT5.")
    try:
        report = fx_cost_report.generate(broker, Journal(ROOT / y["schedule"]["journal_file"]),
                                         assumed)
    finally:
        broker.shutdown()

    if args.backtest:
        params = TrendParams(**strategy)
        adopted = _load(ROOT / "data" / "fx_trend_model.json").get("params")
        if adopted:
            params = apply_signal_params(params, adopted)
        frames = load_csv_dir(args.csv_dir, y["pairs"])
        measured, used = measured_model(report, assumed)
        report["backtest"] = {
            "replaced": used,
            "assumed": run_backtest(frames, params, replace(assumed))["stats"],
            "measured": run_backtest(frames, params, measured)["stats"],
        }

    path = fx_cost_report.write(report, ROOT)
    print(to_markdown(report))
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
