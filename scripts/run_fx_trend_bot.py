"""
Run the daily FX trend bot against MT5.

  python scripts/run_fx_trend_bot.py                 # dry-run loop (default, no orders)
  python scripts/run_fx_trend_bot.py --once          # one cycle, then exit
  python scripts/run_fx_trend_bot.py --send-orders   # real orders, DEMO accounts only
  python scripts/run_fx_trend_bot.py --send-orders --allow-live --i-understand-the-risk
  python scripts/run_fx_trend_bot.py --reset-breaker  # unlock after reviewing the losses

Control (the admin dashboard does this for you):
  data/fx_trend.STOP  -> graceful exit, positions stay open
  data/fx_trend.KILL  -> flatten this bot's positions, then exit

Env: MT5_LOGIN, MT5_PASSWORD, MT5_SERVER (same as the main bot),
     TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (optional alerts),
     HEALTHCHECK_URL (optional outside monitor: alerts you when the bot or machine goes silent).
     Test both with python scripts/fx_alerts_setup.py --test
Logs: data/logs/fx_trend.log (INFO+), data/logs/fx_trend_errors.log (WARNING+).
"""
import argparse
import json
import logging
import logging.handlers
import os
import sys
import time
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))

from core.fx_alerts import make_heartbeat, make_notifier
from core.fx_trend_autotrain import AutoTrainConfig, AutoTrainer
from core.fx_trend_broker import MT5Broker
from core.fx_trend_runner import FxTrendRunner, RunnerConfig
from core.fx_trend_supervisor import bot_alive
from strategy.fx_autotrain import TrainSettings
from strategy.fx_trend import TrendParams
from strategy.fx_trend_backtest import BtConfig

log = logging.getLogger("fx_trend_bot")


def setup_logging():
    d = ROOT / "data" / "logs"
    d.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(),
              logging.handlers.RotatingFileHandler(d / "fx_trend.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"),
              logging.handlers.RotatingFileHandler(d / "fx_trend_errors.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")):
        h.setFormatter(fmt)
        if getattr(h, "baseFilename", "").endswith("fx_trend_errors.log"):
            h.setLevel(logging.WARNING)
        root.addHandler(h)


def interruptible_sleep(seconds: float, stop_file: Path, kill_file: Path) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if stop_file.exists() or kill_file.exists():
            return
        time.sleep(2)


def write_heartbeat(path: Path, beat: dict) -> None:
    """Never let a locked file (antivirus, dashboard) take the bot down."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(beat))
        tmp.replace(path)
    except OSError as e:
        log.warning("heartbeat not written: %s", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "fx_trend.yaml"))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--send-orders", action="store_true", help="disable dry-run")
    ap.add_argument("--allow-live", action="store_true")
    ap.add_argument("--i-understand-the-risk", action="store_true")
    ap.add_argument("--reset-breaker", action="store_true",
                    help="unlock the circuit breaker (applies on the bot's next poll)")
    args = ap.parse_args()
    if args.reset_breaker:
        flag = ROOT / RunnerConfig.breaker_reset_file
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text(datetime.now(timezone.utc).isoformat(timespec="seconds"))
        print("Breaker reset requested. Review why it locked before trading on.")
        return
    setup_logging()

    # .env (MT5 / Telegram creds) if python-dotenv is available
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    y = yaml.safe_load(open(args.config))["fx_trend"]
    sch, rk = y["schedule"], y["risk"]
    cfg = RunnerConfig(
        pairs=y["pairs"], params=TrendParams(**y["strategy"]), dry_run=not args.send_orders,
        max_open_positions=rk["max_open_positions"], max_net_per_currency=rk["max_net_per_currency"],
        daily_loss_halt_pct=rk["daily_loss_halt_pct"], weekly_loss_halt_pct=rk["weekly_loss_halt_pct"],
        max_spread_pips=rk["max_spread_pips"], max_lots_per_order=rk["max_lots_per_order"],
        **{k: rk[k] for k in ("entry_window_hours", "exit_spread_wait_hours", "pair_lag_wait_minutes")
           if k in rk},
        **{k: rk[k] for k in ("max_consecutive_losses", "pause_after_losses", "pause_days",
                              "pause_risk_factor", "max_drawdown_halt_pct") if k in rk},
        reinvest_pct=y.get("capital", {}).get("reinvest_pct", 100.0),
        starting_capital=y.get("capital", {}).get("starting_capital", 0.0),
        kill_file=sch["kill_file"], state_file=sch["state_file"],
        snapshot_file=sch.get("snapshot_file", "data/fx_trend_snapshot.json"),
        journal_file=sch.get("journal_file", "data/fx_trend.db"),
    )
    if y.get("dry_run") is False and not args.send_orders:
        log.info("config says dry_run=false but --send-orders not passed: staying in dry-run.")

    broker = MT5Broker(
        magic=y["magic"], suffix=y.get("symbol_suffix", ""),
        login=int(os.environ.get("MT5_LOGIN", "0") or 0),
        password=os.environ.get("MT5_PASSWORD", ""), server=os.environ.get("MT5_SERVER", ""),
        terminal_path=os.environ.get("MT5_TERMINAL_PATH", ""))
    stop_file, kill_file = ROOT / "data" / "fx_trend.STOP", ROOT / cfg.kill_file
    pid_file, hb = ROOT / "data" / "fx_trend.pid", ROOT / sch["heartbeat_file"]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    # Single instance: two copies would fight over the heartbeat/snapshot (and, with orders on,
    # could open duplicate positions). Watch the running one with the dashboard or data/logs/fx_trend.log.
    try:
        other = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        other = 0
    if other and other != os.getpid() and bot_alive(other, pid_file):
        msg = (f"Bot already running (pid {other}). Not starting a second copy. "
               f"Use the dashboard Control tab to stop/restart it, or tail data\\logs\\fx_trend.log.")
        log.error(msg)
        sys.exit(msg)
    # Claim the slot BEFORE connecting: connect can retry for minutes, and a second copy
    # started meanwhile must be turned away.
    pid_file.write_text(str(os.getpid()))
    stop_file.unlink(missing_ok=True)

    notify = make_notifier(os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID"))
    if not broker.connect():
        pid_file.unlink(missing_ok=True)
        if broker.account_conflict:      # repeats on every watchdog restart until it is fixed
            notify(f"NOT STARTED: {broker.account_conflict}")
        log.error("MT5 connection failed.")
        sys.exit(broker.account_conflict or "MT5 connection failed.")

    beat = make_heartbeat(None if args.once else os.environ.get("HEALTHCHECK_URL"))
    if not cfg.dry_run and not broker.is_demo():
        if not (args.allow_live and args.i_understand_the_risk):
            pid_file.unlink(missing_ok=True)
            log.error("REFUSING to send orders on a LIVE account.")
            sys.exit("REFUSING to send orders on a LIVE account. Validate on demo for 2-3 months first; "
                     "then pass --allow-live --i-understand-the-risk.")
        notify("WARNING: running with REAL MONEY.")

    runner = FxTrendRunner(broker, cfg, notify=notify, base_dir=ROOT)
    auto = dict(y.get("autotrain") or {})
    gates = TrainSettings(**auto.pop("gates", {}))
    bt_risk = {k: v for k, v in rk.items() if k in {f.name for f in fields(BtConfig)}}
    bt = BtConfig(**bt_risk, **(y.get("costs") or {}))
    runner.cost_model = bt
    trainer = AutoTrainer(runner, AutoTrainConfig(settings=gates, **auto), bt,
                          background=not args.once)
    msg = f"started ({'DRY-RUN' if cfg.dry_run else 'ORDERS ENABLED'}), pairs={cfg.pairs}"
    log.info(msg)
    notify(msg)
    runner._event("lifecycle", msg)
    autorun = ROOT / "data" / "fx_trend.autorun.json"
    if not args.once:      # tells scripts/fx_watchdog.py to restart us after a crash or reboot
        autorun.write_text(json.dumps({"args": sys.argv[1:]}))
    online, last_error = True, None
    try:
        while True:
            if stop_file.exists():
                log.info("STOP file found: exiting, positions left open.")
                runner._event("lifecycle", "graceful stop requested, positions left open")
                autorun.unlink(missing_ok=True)
                break
            if broker.ensure_connected():
                if not online:
                    online = True
                    log.info("MT5 connection restored")
                    notify("MT5 connection restored")
                trainer.poll(datetime.now(timezone.utc))
                try:
                    result = runner.tick()
                    last_error = None
                except Exception as e:  # never die silently, never die from one bad cycle
                    result = {"skipped": "error"}
                    if str(e) != last_error:      # report each new problem once, not every poll
                        last_error = str(e)
                        log.exception("cycle failed")
                        runner._event("error", f"cycle failed: {e}", level="ERROR")
                        notify(f"CYCLE ERROR: {e}")
            else:
                result = {"skipped": "mt5_offline"}
                if online:
                    online = False
                    why = broker.account_conflict or "MT5 is offline"
                    msg = f"{why} Nothing is sent until this clears. Stops stay at the broker."
                    log.error(msg)
                    runner._event("error", msg, level="ERROR")
                    notify(msg)
            write_heartbeat(hb, {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "pid": os.getpid(), "mode": "dry_run" if cfg.dry_run else "orders",
                                 "last_result": result.get("skipped") or "acted",
                                 "equity": result.get("equity")})
            beat(result.get("skipped"))
            if result.get("skipped") == "kill_switch":
                autorun.unlink(missing_ok=True)
                break
            if args.once:
                break
            interruptible_sleep(sch["poll_seconds"], stop_file, kill_file)
    except KeyboardInterrupt:      # Ctrl+C is a deliberate stop
        autorun.unlink(missing_ok=True)
        log.info("interrupted: exiting, positions left open.")
    finally:
        pid_file.unlink(missing_ok=True)
        notify("stopped")
        runner._event("lifecycle", "bot process exited")
        broker.shutdown() if hasattr(broker, "shutdown") else None


if __name__ == "__main__":
    main()
