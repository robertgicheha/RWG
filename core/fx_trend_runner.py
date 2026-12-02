"""
Live runner for the daily FX trend-following bot.

tick()      -> called every poll interval (cheap): refreshes the dashboard
               snapshot, syncs closed trades, then run_once().
run_once()  -> one decision cycle, acting at most once per new closed daily bar.
               Idempotent: restarts and polling can never double-trade.

Pipeline (mirrors the backtest, strategy/fx_trend_backtest.py):
  closed daily bars -> compute_indicators (pure) -> exits / stop trailing
  -> risk gates -> sizing from the stop -> orders (with SL attached)

Safety rails (all on by default):
  * dry_run=True: logs what it WOULD do, sends nothing
  * every order carries a stop-loss at send time
  * only touches positions with its own magic number
  * kill switch file: next cycle flattens and stops
  * circuit breakers: pause after a short losing streak; lock new entries at the
    streak limit or max drawdown until a human resets them
  * stale prices or an unreadable account: do nothing and retry
  * daily / weekly loss halts, max positions, per-currency exposure cap,
    spread guard, lots rounded DOWN so risk is never exceeded
  * broker positions are the source of truth each cycle (reconciliation)
  * rollover patience: while the spread is too wide (normal just after the daily
    open) entries and signal exits WAIT and are retried each poll, instead of
    being dropped or filled at a bad price. Both waits have a deadline.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from core import fx_cost_report
from core.fx_trend_analytics import flip_analysis, running_stats, signal_levels, strength
from core.fx_trend_broker import Broker, Position
from core.fx_trend_journal import Journal
from strategy.fx_risk import (
    RiskLimits, entry_block_reason, halt_reason, in_cooldown, in_loss_pause, lock_reason,
    loss_streak, net_exposure, risk_multiplier, sizing_equity, streak_has_room,
)
from strategy.fx_trend import (
    TrendParams, compute_indicators, currency_legs, initial_stop, trail_stop,
)

logger = logging.getLogger("fx_trend_runner")

TRADE_SYNC_SECONDS = 300
COST_REPORT_SECONDS = 3600


@dataclass
class RunnerConfig:
    pairs: list[str] = field(default_factory=lambda: [
        "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "EURJPY", "GBPJPY"])
    params: TrendParams = field(default_factory=TrendParams)
    dry_run: bool = True
    history_bars: int = 400
    max_open_positions: int = 6
    max_net_per_currency: int = 3
    daily_loss_halt_pct: float = 2.0
    weekly_loss_halt_pct: float = 4.0
    max_consecutive_losses: int = 0
    pause_after_losses: int = 0
    pause_days: int = 5
    pause_risk_factor: float = 0.5
    max_drawdown_halt_pct: float = 0.0
    max_data_age_days: int = 5       # newest closed daily bar older than this = stale (covers holidays)
    entry_window_hours: float = 12.0      # no entries later than this after the daily bar opened
    exit_spread_wait_hours: float = 3.0   # a signal exit waits this long for the spread, then closes anyway
    pair_lag_wait_minutes: float = 120.0  # wait this long for every pair's new daily bar
    breaker_reset_file: str = "data/fx_trend.RESET_BREAKER"
    trading_capital_file: str = "data/fx_trend_trading_capital.json"   # written by the dashboard
    max_spread_pips: float = 3.0
    max_lots_per_order: float = 1.0
    reinvest_pct: float = 100.0      # % of profit above starting capital that is reinvested in sizing
    starting_capital: float = 0.0    # 0 = use account equity at the first cycle
    kill_file: str = "data/fx_trend.KILL"
    state_file: str = "data/fx_trend_state.json"
    snapshot_file: str = "data/fx_trend_snapshot.json"
    journal_file: str = "data/fx_trend.db"


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def load_trading_limits(path: Path) -> tuple[float, float | None]:
    """(trading capital cap, risk_pct override) set from the dashboard. (0, None) = no override.
    Read on every cycle so a change applies at the next entry without a restart. Bad values
    are ignored rather than trusted."""
    d = _load(path)
    try:
        cap = float(d.get("amount") or 0.0)
    except (TypeError, ValueError):
        cap = 0.0
    try:
        risk = float(d["risk_pct"]) if d.get("risk_pct") else None
    except (TypeError, ValueError):
        risk = None
    cap = cap if cap == cap and cap > 0 else 0.0
    risk = risk if risk is not None and 0 < risk <= 5 else None
    return cap, risk


def _load_state(path: Path, attempts: int = 5) -> dict:
    """The state holds the circuit-breaker lock and the starting capital. A missing file is a
    fresh start; an unreadable one must STOP trading, not silently become a fresh start."""
    for attempt in range(attempts):
        try:
            state = json.loads(path.read_text())
            if isinstance(state, dict):
                return state
            raise ValueError("not a JSON object")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            if attempt == attempts - 1:
                raise RuntimeError(f"state file {path} unreadable ({e}). Not trading. Repair or "
                                   "restore it; deleting it also clears any breaker lock.") from e
            time.sleep(0.2)
    return {}


def _save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, indent=2, default=str))
        fh.flush()
        os.fsync(fh.fileno())       # survive a power cut: never rename a half-written file
    _replace(tmp, path)


def _replace(tmp: Path, path: Path, attempts: int = 8) -> None:
    """Atomic rename that waits out Windows locks (dashboard reading, antivirus scanning)."""
    for attempt in range(attempts):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(0.1 * 2 ** attempt, 1.0))   # about 4.5s in total


class FxTrendRunner:
    def __init__(self, broker: Broker, cfg: RunnerConfig,
                 notify: Callable[[str], None] = lambda msg: None,
                 base_dir: Path | str = ".", journal: Journal | None = None):
        self.broker, self.cfg, self.notify = broker, cfg, notify
        self.base = Path(base_dir)
        self.journal = journal if journal is not None else Journal(self.base / cfg.journal_file)
        self._last_trade_sync: datetime | None = None
        self._last_cost_report: datetime | None = None
        self.cost_model = None               # the backtest's cost assumptions (BtConfig)
        if hasattr(broker, "on_execution"):
            broker.on_execution = self.journal.add_execution
        self._halted = False
        self._halt_msg: str | None = None
        self._blocked: str | None = None
        self.entry_hold: str | None = None   # why new entries are on hold (exits still run)

    # ------------------------------------------------------------------
    def _event(self, kind: str, msg: str, pair: str = "", level: str = "INFO") -> None:
        try:
            self.journal.add_event(kind, msg, pair, level)
        except Exception:
            logger.exception("journal write failed")

    def _act(self, kind: str, pair: str, msg: str) -> None:
        tag = "[DRY] " if self.cfg.dry_run else ""
        logger.info(tag + msg)
        self.notify(tag + msg)
        self._event(kind, tag + msg, pair)

    def _flatten(self, reason: str) -> list[str]:
        """Close everything this bot owns. Returns the pairs that could NOT be closed."""
        failed = []
        for pos in self.broker.positions():
            self._act("close", pos.pair, f"CLOSE {pos.pair} ({reason})")
            if not self.cfg.dry_run and not self.broker.close(pos):
                failed.append(pos.pair)
        return failed

    # ------------------------------------------------------------------
    def snapshot(self, now: datetime | None = None) -> dict:
        """Cheap live view for the dashboard (account + positions)."""
        now = now or datetime.now(timezone.utc)
        state = _load(self.base / self.cfg.state_file)
        positions = []
        for p in self.broker.positions():
            q = self.broker.quote(p.pair)
            px = (q.bid if p.side > 0 else q.ask) if q else None
            positions.append({
                "ticket": p.ticket, "pair": p.pair, "side": p.side, "volume": p.volume,
                "entry": p.entry, "sl": p.sl, "price": px, "profit": p.profit,
                "open_time": p.open_time,
                "dist_to_sl_pct": round(abs(px - p.sl) / px * 100, 3) if px and p.sl else None,
            })
        acct = self.broker.account_summary()
        base = state.get("starting_capital") or 0.0
        profit = (acct.get("equity", 0.0) - base) if base else 0.0
        r = min(max(self.cfg.reinvest_pct, 0.0), 100.0) / 100.0
        capital = {"starting_capital": base, "profit": round(profit, 2),
                   "reinvest_pct": self.cfg.reinvest_pct,
                   "reinvested": round(max(profit, 0.0) * r, 2),
                   "banked": round(max(profit, 0.0) * (1 - r), 2)}
        snap = {
            "capital": capital,
            "ts": now.isoformat(timespec="seconds"),
            "mode": "dry_run" if self.cfg.dry_run else "orders",
            "account": acct,
            "positions": positions,
            "floating_pnl": round(sum(p["profit"] for p in positions), 2),
            "last_bar": state.get("last_bar"),
            "halted": self._halted,
            "breaker": {"loss_streak": state.get("loss_streak", 0),
                        "locked": state.get("breaker_locked")},
            "pairs": self.cfg.pairs,
        }
        _save(self.base / self.cfg.snapshot_file, snap)
        return snap

    def sync_trades(self, now: datetime, force: bool = False) -> int | None:
        """Returns the number of trades read, or None if the history could not be read."""
        if not force and self._last_trade_sync and (now - self._last_trade_sync).total_seconds() < TRADE_SYNC_SECONDS:
            return 0
        self._last_trade_sync = now
        try:
            trades = self.broker.closed_trades(now - timedelta(days=400))
            known = {t["ticket"] for t in self.journal.trades(5000)}
            self.journal.upsert_trades(trades)
            self._announce_closed([t for t in trades if t["ticket"] not in known], now)
            return len(trades)
        except Exception:
            logger.exception("trade sync failed")
            return None

    def _announce_closed(self, new: list[dict], now: datetime) -> None:
        """After each newly closed trade: its P&L, total money made so far, and win rate."""
        if not new:
            return
        fresh = {t["ticket"] for t in new
                 if (t.get("close_time") or "") >= (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S")}
        for r in running_stats(self.journal.trades(5000)):       # oldest first
            if r["ticket"] in fresh:
                self._act("trade", r["pair"],
                          f"TRADE CLOSED {r['pair']} {'BUY' if r['side'] > 0 else 'SELL'} net {r['net']:+.2f} "
                          f"| total made {r['cum_pnl']:+.2f} | win rate {r['win_rate_pct']:.1f}% "
                          f"({r['wins']}/{r['n']})")

    def update_cost_report(self, now: datetime) -> None:
        """Real costs vs backtest assumptions, refreshed hourly. Never disturbs trading."""
        if not hasattr(self.broker, "cost_data"):
            return
        if self._last_cost_report and (now - self._last_cost_report).total_seconds() < COST_REPORT_SECONDS:
            return
        self._last_cost_report = now
        try:
            fx_cost_report.write(fx_cost_report.generate(self.broker, self.journal, self.cost_model, now), self.base)
        except Exception:
            logger.warning("cost report not updated", exc_info=True)

    def tick(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        try:
            self.snapshot(now)
        except PermissionError as e:   # only the dashboard view is stale; the next poll rewrites it
            logger.warning("snapshot not written, file locked: %s", e)
        except Exception:
            logger.exception("snapshot failed")
        self.sync_trades(now)          # handles its own errors
        result = self.run_once(now)
        self.update_cost_report(now)   # after run_once, so this cycle's fills are included
        return result

    def _write_candles(self, inds: dict, n: int = 150) -> None:
        """Recent daily OHLC + SMA per pair for the dashboard's candlestick charts."""
        try:
            out = {}
            for pair, ind in inds.items():
                t = ind.tail(n)
                out[pair] = [{"d": i.strftime("%Y-%m-%d"), "o": float(r["open"]), "h": float(r["high"]),
                              "l": float(r["low"]), "c": float(r["close"]),
                              "sma": None if r["sma"] != r["sma"] else float(r["sma"])}
                             for i, r in t.iterrows()]
            path = self.base / "data" / "fx_trend_candles.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out))
            _replace(tmp, path)
        except Exception:
            logger.exception("candle export failed")

    # ------------------------------------------------------------------
    def _apply_breaker_reset(self, state: dict, state_path: Path) -> None:
        """A human asked to unlock: forget the streak and restart the drawdown peak."""
        flag = self.base / self.cfg.breaker_reset_file
        if not flag.exists():
            return
        self.sync_trades(datetime.now(timezone.utc), force=True)
        state["streak_since"] = max((t.get("close_time") or "" for t in self.journal.trades(5000)), default="")
        for key in ("breaker_locked", "peak_equity", "loss_streak"):
            state.pop(key, None)
        _save(state_path, state)
        flag.unlink(missing_ok=True)
        self._act("breaker", "", "circuit breaker RESET by operator")

    def _loss_record(self, state: dict) -> tuple[int, datetime | None]:
        """(current losing streak, close time of the latest loss) since the last reset."""
        since = state.get("streak_since", "")
        done = [r for r in running_stats(self.journal.trades(5000)) if (r.get("close_time") or "") > since]
        streak = loss_streak(r["net"] for r in done)
        try:
            last = datetime.fromisoformat(done[-1]["close_time"]) if streak else None
        except (ValueError, TypeError):
            last = None
        return streak, last

    @staticmethod
    def _first_time(work: dict, key: str) -> bool:
        """True once per bar per key, so retries do not flood the logs."""
        if key in work["reported"]:
            return False
        work["reported"].append(key)
        return True

    def _skip_once(self, work: dict, pair: str, key: str, msg: str) -> None:
        if self._first_time(work, f"{pair}:{key}"):
            logger.info(msg)
            self._event("skip", msg, pair)

    def _wide_spread(self, pair: str) -> str | None:
        q = self.broker.quote(pair)
        if q is None:
            return "no quote"
        if q.spread_pips > self.cfg.max_spread_pips:
            return f"spread {q.spread_pips:.1f} pips > {self.cfg.max_spread_pips}"
        return None

    def _skip_cycle(self, summary: dict, why: str, msg: str) -> dict:
        """Do nothing and leave last_bar alone, so the next poll tries again."""
        logger.warning(msg)
        self._event("data", msg, level="WARNING")
        summary["skipped"] = why
        return summary

    def _trading_blocked(self) -> str | None:
        """Why MT5 would reject every order right now. Reported once per change, not every poll."""
        check = getattr(self.broker, "trade_block_reason", None)
        why = check() if check and not self.cfg.dry_run else None
        if why != self._blocked:
            self._blocked = why
            msg = (f"orders blocked: {why}. No orders sent; retrying each poll."
                   if why else "orders no longer blocked, trading resumes")
            logger.log(logging.ERROR if why else logging.INFO, msg)
            self.notify("FX trend bot: " + msg)
            self._event("order", msg, level="ERROR" if why else "INFO")
        return why

    # ------------------------------------------------------------------
    def run_once(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        cfg, p = self.cfg, self.cfg.params
        state_path = self.base / cfg.state_file
        summary = {"actions": [], "skipped": None}

        # ---- kill switch -------------------------------------------------
        if (self.base / cfg.kill_file).exists():
            failed = self._flatten("KILL SWITCH")
            if failed:       # keep running so the next poll tries again
                msg = f"KILL SWITCH INCOMPLETE: still open {failed}. Retrying; check MT5."
                logger.error(msg)
                self._event("kill", msg, level="ERROR")
                self.notify("FX trend bot: " + msg)
                summary["skipped"] = "kill_incomplete"
                return summary
            self._event("kill", "Kill switch active: flattened and stopped.", level="WARNING")
            self.notify("FX trend bot: kill switch active, flattened and stopped.")
            summary["skipped"] = "kill_switch"
            return summary

        state = _load_state(state_path)
        self._apply_breaker_reset(state, state_path)

        # ---- cheap new-bar probe (avoids downloading history every poll) --
        probes = [d for d in (self.broker.latest_bar_date(pair) for pair in cfg.pairs) if d]
        probe = max(probes, default=None)
        if probe and state.get("last_bar") and probe <= state["last_bar"]:
            summary["skipped"] = "already_processed"
            return summary

        if self._trading_blocked():
            summary["skipped"] = "trading_blocked"   # last_bar untouched: the bar is not consumed
            return summary

        # ---- data --------------------------------------------------------
        frames = {}
        oldest_ok = (now - timedelta(days=cfg.max_data_age_days)).strftime("%Y-%m-%d")
        for pair in cfg.pairs:
            df = self.broker.daily_bars(pair, cfg.history_bars)
            if len(df) and df.index[-1].strftime("%Y-%m-%d") < oldest_ok:
                msg = f"{pair}: STALE data (newest bar {df.index[-1]:%Y-%m-%d}), skipped"
                logger.warning(msg)
                self._event("data", msg, pair, "WARNING")
            elif len(df) >= p.warmup + 5:
                frames[pair] = df
            else:
                logger.warning("%s: only %d bars, skipped", pair, len(df))
                self._event("data", f"{pair}: only {len(df)} bars, skipped", pair, "WARNING")
        if not frames:
            summary["skipped"] = "no_data"
            self._event("data", "NO DATA from broker, nothing done", level="ERROR")
            self.notify("FX trend bot: NO DATA from broker, nothing done.")
            return summary

        latest_bar = max(df.index[-1] for df in frames.values()).strftime("%Y-%m-%d")
        if state.get("last_bar") == latest_bar:
            summary["skipped"] = "already_processed"
            return summary
        # a held pair without data cannot be managed: wait, do not consume the bar
        unmanaged = [pos.pair for pos in self.broker.positions() if pos.pair in cfg.pairs and pos.pair not in frames]
        if unmanaged:
            return self._skip_cycle(summary, "incomplete_data", f"no usable data for held pair(s) {unmanaged}")

        # ---- bookkeeping for this bar (survives retries and restarts) ------
        work = state.get("bar_work") or {}
        if work.get("bar") != latest_bar:
            work = {"bar": latest_bar, "first_seen": now.isoformat(), "held": None,
                    "opened": [], "closed": [], "timed_out": [], "reported": []}
            state["bar_work"] = work
            _save(state_path, state)
        waited_h = max(0.0, (now - datetime.fromisoformat(work["first_seen"])).total_seconds() / 3600.0)

        # a pair whose newest bar has not arrived yet would be judged on day-old prices
        lagging = {pair for pair, df in frames.items() if df.index[-1].strftime("%Y-%m-%d") < latest_bar}
        if lagging and waited_h * 60 < cfg.pair_lag_wait_minutes:
            summary["skipped"] = "waiting_for_pairs"
            if self._first_time(work, "lag"):
                logger.info("waiting for the %s bar of %s", latest_bar, sorted(lagging))
                _save(state_path, state)
            return summary

        # ---- loss halts --------------------------------------------------
        equity = self.broker.equity()
        if not equity or equity <= 0:
            return self._skip_cycle(summary, "bad_account", f"account equity unreadable ({equity})")
        if not state.get("starting_capital"):
            state["starting_capital"] = cfg.starting_capital or equity
            self._event("capital", f"starting capital set to {state['starting_capital']:.2f}")
        size_eq = sizing_equity(equity, state["starting_capital"], cfg.reinvest_pct)
        cap_amount, risk_override = load_trading_limits(self.base / cfg.trading_capital_file)
        if cap_amount:
            size_eq = min(size_eq, cap_amount)     # the bot never sizes trades off more than this
        iso = now.isocalendar()
        wk = f"{iso.year}-W{iso.week:02d}"
        if state.get("week") != wk:
            state["week"], state["week_start_equity"] = wk, equity
        prev_eq = state.get("prev_equity", equity)
        daily_pct = (equity / prev_eq - 1) * 100 if prev_eq else 0.0
        weekly_pct = (equity / state["week_start_equity"] - 1) * 100 if state.get("week_start_equity") else 0.0
        limits = RiskLimits(cfg.max_open_positions, cfg.max_net_per_currency,
                            cfg.daily_loss_halt_pct, cfg.weekly_loss_halt_pct,
                            cfg.max_consecutive_losses, cfg.pause_after_losses, cfg.pause_days,
                            cfg.pause_risk_factor, cfg.max_drawdown_halt_pct)
        why_halted = halt_reason(daily_pct, weekly_pct, limits)

        # ---- circuit breakers ----------------------------------------------
        history_ok = self.sync_trades(now, force=True) is not None
        waiting: set[str] = set()      # anything here: do not consume the bar, retry next poll
        streak, last_loss = self._loss_record(state)
        peak = max(state.get("peak_equity") or equity, equity)
        state.update(peak_equity=peak, loss_streak=streak)
        if not state.get("breaker_locked"):
            locked = lock_reason(streak, (equity / peak - 1) * 100, limits)
            if locked:
                state["breaker_locked"] = locked
                self._act("breaker", "", f"CIRCUIT BREAKER LOCKED: {locked}. No new entries until reset.")
        if state.get("breaker_locked"):
            why_halted = f"circuit breaker locked ({state['breaker_locked']}); reset required"
        elif in_loss_pause(streak, last_loss, now, limits):
            why_halted = f"pausing {limits.pause_days}d after {streak} losses in a row"
        elif not history_ok and (limits.max_consecutive_losses or limits.pause_after_losses):
            why_halted = "trade history unreadable, cannot check the losing streak"
            if waited_h < cfg.entry_window_hours:
                waiting.add("trade history")
        if why_halted is None:
            why_halted = self.entry_hold      # set by the auto-retrainer
        risk_pct = (risk_override or p.risk_pct) * risk_multiplier(streak, limits)
        halted = why_halted is not None
        self._halted = halted
        if halted and why_halted != self._halt_msg:
            msg = f"entries HALTED: {why_halted}"
            self.notify("FX trend bot: " + msg)
            self._event("halt", msg, level="WARNING")
        self._halt_msg = why_halted

        inds = {pair: compute_indicators(df, p) for pair, df in frames.items()}
        rows = {pair: ind.iloc[-1] for pair, ind in inds.items()}
        self._write_candles(inds)

        # ---- journal the analysis for the dashboard ------------------------
        sig_rows = []
        for pair, row in rows.items():
            up, dn = signal_levels(frames[pair]["close"], float(row["sma"]), p.mom_len)
            sig_rows.append({
                "pair": pair, "side": int(row["signal"]), "close": float(row["close"]),
                "sma": float(row["sma"]), "mom": float(row["mom"]), "atr": float(row["atr"]),
                "strength": strength(float(row["close"]), float(row["sma"]), float(row["atr"])),
                "up_level": up, "dn_level": dn,
                **flip_analysis(int(row["signal"]), float(row["close"]), float(row["atr"]), up, dn),
            })
        self.journal.add_signals(latest_bar, sig_rows)

        # ---- 1. manage existing positions ---------------------------------
        held = self.broker.positions()
        if work["held"] is None:
            work["held"] = sorted({pos.pair for pos in held})
        # positions in pairs no longer configured still count against every limit
        remaining: list[Position] = [pos for pos in held if pos.pair not in frames]
        exits_waiting = False
        for pos in (x for x in held if x.pair in frames):
            if pos.pair in work["opened"]:        # opened from this bar: nothing to manage yet
                remaining.append(pos)
                continue
            row = rows[pos.pair]
            bars_held = int((inds[pos.pair].index >= pos.open_time[:10]).sum()) if pos.open_time else 0
            timed_out = bool(p.max_hold_days) and bars_held >= p.max_hold_days
            if timed_out or bool(row["exit_long" if pos.side > 0 else "exit_short"]):
                why = f"held {bars_held} days" if timed_out else "exit rule"
                if timed_out and pos.pair not in work["timed_out"]:
                    work["timed_out"].append(pos.pair)
                wide = self._wide_spread(pos.pair)
                if wide is not None and waited_h < cfg.exit_spread_wait_hours:
                    exits_waiting = True
                    waiting.add(pos.pair)
                    self._skip_once(work, pos.pair, "exit",
                                    f"{pos.pair} exit waiting: {wide} (at most {cfg.exit_spread_wait_hours:g}h)")
                    remaining.append(pos)
                    continue
                msg = f"CLOSE {pos.pair} {'LONG' if pos.side > 0 else 'SHORT'} ({why})"
                if self._first_time(work, f"close:{pos.ticket}") or not cfg.dry_run:
                    self._act("close", pos.pair, msg)
                summary["actions"].append(("close", pos.pair))
                if not cfg.dry_run:
                    if not self.broker.close(pos):
                        self._event("order", f"CLOSE FAILED {pos.pair}", pos.pair, "ERROR")
                        summary.setdefault("failed", []).append(pos.pair)
                        remaining.append(pos)  # still exposed: keep counting it
                        continue
                if pos.pair not in work["closed"]:
                    work["closed"].append(pos.pair)
                    _save(state_path, state)
                continue
            base_sl = pos.sl or initial_stop(pos.side, pos.entry, row["atr"], p.atr_stop_mult)
            new_sl = (trail_stop(pos.side, base_sl, row["high"], row["low"], row["atr"], p.atr_stop_mult)
                      if p.trails else base_sl)      # a missing stop is always restored
            improved = (pos.sl == 0) or (new_sl > pos.sl if pos.side > 0 else new_sl < pos.sl)
            if improved:
                if self._first_time(work, f"trail:{pos.ticket}:{new_sl:.5f}"):
                    self._act("trail", pos.pair, f"TRAIL {pos.pair} SL {pos.sl:.5f} -> {new_sl:.5f}")
                summary["actions"].append(("trail", pos.pair))
                if not cfg.dry_run:
                    if self.broker.modify_sl(pos, new_sl):
                        pos.sl = new_sl
                    else:
                        self._event("order", f"SL MODIFY FAILED {pos.pair}", pos.pair, "ERROR")
                        if pos.sl == 0:      # no stop at all: keep retrying
                            summary.setdefault("failed", []).append(pos.pair)
            remaining.append(pos)

        # ---- 2. entries ----------------------------------------------------
        open_list = [(pos.pair, pos.side) for pos in remaining]
        open_pairs = {pair for pair, _ in open_list}
        net = net_exposure(open_list)
        # held when this bar began, gone now, and not closed by us = stopped out or closed
        # by hand: like the backtest, do not re-enter on the same bar
        gone = set(work["held"]) - {pos.pair for pos in held} - set(work["closed"])
        no_entry = set(work["opened"]) | set(work["timed_out"]) | gone | lagging

        def skip(pair, why, key):
            self._skip_once(work, pair, key, f"{pair} entry skipped: {why}")

        def lateness(pair) -> float:
            """Hours too late: the broker's clock catches a late start, ours a frozen market."""
            age = getattr(self.broker, "bar_age_hours", None)
            return max(waited_h, (age(pair) if age else None) or 0.0)

        def defer(pair, why, key):
            """A temporary obstacle: retry on later polls until the entry window closes."""
            if lateness(pair) < cfg.entry_window_hours:
                waiting.add(pair)
                self._skip_once(work, pair, key, f"{pair} entry waiting: {why}")
            else:
                skip(pair, f"{why}; entry window ({cfg.entry_window_hours:g}h) closed", key + ":final")

        # exits go first (as in the backtest): while one waits, its slot is not free yet
        if exits_waiting:
            waiting.add("entries")
        elif not halted:
            for pair, row in rows.items():
                want = int(row["signal"])
                if want == 0 or pair in open_pairs or pair in no_entry:
                    continue
                if not streak_has_room(streak, len(open_list), limits):
                    skip(pair, f"streak guard: {streak} losses + {len(open_list)} open positions, one more "
                               f"could pass {limits.max_consecutive_losses} losses in a row", "streak")
                    continue
                if not bool(row["entry_ok"]):
                    weak = abs(row["strength"]) < p.min_entry_strength_atr
                    skip(pair, f"signal too weak ({row['strength']:+.2f} ATR < {p.min_entry_strength_atr} required)"
                               if weak else "volatility too high", "filter")
                    continue
                if in_cooldown(self.journal.last_loss_close(pair), now, p.cooldown_days):
                    skip(pair, f"cooling down after a loss ({p.cooldown_days}d)", "cooldown")
                    continue
                blocked = entry_block_reason(pair, want, open_list, limits, net)
                if blocked:
                    skip(pair, blocked, "limit")
                    continue
                legs = currency_legs(pair, want)
                late = lateness(pair)
                if late >= cfg.entry_window_hours:
                    skip(pair, f"{late:.1f}h after the daily open, limit {cfg.entry_window_hours:g}h", "late")
                    continue
                q = self.broker.quote(pair)
                if q is None:
                    defer(pair, "no quote", "quote")
                    continue
                if q.spread_pips > cfg.max_spread_pips:
                    defer(pair, f"spread {q.spread_pips:.1f} pips > {cfg.max_spread_pips}", "spread")
                    continue
                entry = q.ask if want > 0 else q.bid
                stop = initial_stop(want, entry, row["atr"], p.atr_stop_mult)
                lots = min(self.broker.lots_for_risk(pair, want, size_eq * risk_pct / 100.0, entry, stop),
                           cfg.max_lots_per_order)
                if lots <= 0:
                    skip(pair, "risk-sized lot below broker minimum", "lots")
                    continue
                self._act("open", pair, f"OPEN {pair} {'LONG' if want > 0 else 'SHORT'} {lots} lots "
                                        f"@~{entry:.5f} SL {stop:.5f} (risk {risk_pct}%)")
                if not cfg.dry_run and self.broker.open(pair, want, lots, stop) is None:
                    self.notify(f"FX trend bot: ORDER FAILED {pair}")
                    self._event("order", f"OPEN FAILED {pair}", pair, "ERROR")
                    summary.setdefault("failed", []).append(pair)   # retried until the window closes
                    continue
                summary["actions"].append(("open", pair))
                work["opened"].append(pair)
                _save(state_path, state)     # at once: a crash must not lead to a second entry
                open_pairs.add(pair)
                open_list.append((pair, want))
                for c, s in legs.items():
                    net[c] = net.get(c, 0) + s

        # ---- persist ------------------------------------------------------
        # A waiting or failed order (e.g. a wide spread, or AutoTrading switched off) must not
        # consume the bar: leave last_bar unset so the next poll retries. bar_work stops
        # anything already done from being sent twice.
        state["last_run"] = now.isoformat(timespec="seconds")
        if waiting or summary.get("failed"):
            state.pop("last_bar", None)
            summary["retry"] = True
            if waiting:
                summary["skipped"] = "waiting"
        else:
            self.journal.add_cycle(latest_bar, equity, daily_pct, weekly_pct, halted, len(open_pairs),
                                   "halted" if halted else "ok")
            state.update(prev_equity=equity, last_bar=latest_bar)
        _save(state_path, state)
        self.sync_trades(now, force=True)
        summary["equity"] = equity
        return summary
