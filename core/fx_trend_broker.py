"""
Thin MT5 adapter for the FX trend bot (core/fx_trend_runner.py).

The runner only sees the small `Broker` surface below, so tests can swap in a
fake. All positions this bot opens carry a magic number; it only ever looks at,
modifies or closes positions with that magic, never your manual trades or the
other bots' positions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

import pandas as pd

from core.mt5_client import get_mt5

logger = logging.getLogger("fx_trend_broker")


class BrokerUnavailable(RuntimeError):
    """MT5 could not answer. Never treat this as "no positions" or "no trades"."""


@dataclass
class Position:
    ticket: int
    pair: str          # normalised, no broker suffix (EURUSD)
    side: int          # +1 long / -1 short
    volume: float
    entry: float
    sl: float
    profit: float = 0.0        # floating P&L, account currency
    open_time: str = ""


@dataclass
class Quote:
    bid: float
    ask: float
    pip: float

    @property
    def spread_pips(self) -> float:
        return (self.ask - self.bid) / self.pip if self.pip else 0.0


class Broker(Protocol):
    def connect(self) -> bool: ...
    def is_demo(self) -> bool: ...
    def equity(self) -> float: ...
    def account_summary(self) -> dict: ...
    def latest_bar_date(self, pair: str) -> str | None: ...
    def closed_trades(self, since: datetime) -> list[dict]: ...
    def daily_bars(self, pair: str, n: int) -> pd.DataFrame: ...
    def positions(self) -> list[Position]: ...
    def quote(self, pair: str) -> Quote | None: ...
    def lots_for_risk(self, pair: str, side: int, risk_amount: float,
                      entry: float, stop: float) -> float: ...
    def open(self, pair: str, side: int, lots: float, sl: float) -> int | None: ...
    def close(self, pos: Position) -> bool: ...
    def modify_sl(self, pos: Position, sl: float) -> bool: ...


class MT5Broker:
    def __init__(self, magic: int, suffix: str = "", login: int = 0, password: str = "",
                 server: str = "", deviation: int = 20, terminal_path: str = ""):
        self.magic, self.suffix, self.deviation = magic, suffix, deviation
        self.terminal_path = terminal_path   # pin to one terminal64.exe when several are installed
        self.login, self.password, self.server = login, password, server
        self.on_execution = None             # set by the runner to record send-time quotes
        self.account_conflict = ""           # set while the terminal is on someone else's account

    # -- helpers -----------------------------------------------------------
    def _sym(self, pair: str) -> str:
        return pair + self.suffix

    def _pair(self, symbol: str) -> str:
        return symbol[: len(symbol) - len(self.suffix)] if self.suffix and symbol.endswith(self.suffix) else symbol

    @staticmethod
    def _filling(mt5, info) -> int:
        if info.filling_mode & 1:
            return mt5.ORDER_FILLING_FOK
        if info.filling_mode & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    def _record(self, mt5, res, kind: str, pair: str, side: int, tick) -> None:
        """Save the quote an order was sent against. Must never disturb trading."""
        if not self.on_execution:
            return
        try:
            today = mt5.copy_rates_from_pos(self._sym(pair), mt5.TIMEFRAME_D1, 0, 1)
            self.on_execution({
                "order": int(res.order), "kind": kind, "pair": pair, "side": side,
                "bid": float(tick.bid), "ask": float(tick.ask),
                "day_open": float(today[0]["open"]) if today is not None and len(today) else None})
        except Exception:
            logger.exception("could not record execution quote for %s", pair)

    # -- Broker surface ----------------------------------------------------
    def connect(self, attempts: int = 6, wait_s: float = 15.0, timeout_ms: int = 30_000) -> bool:
        """Attach to the terminal. Right after a reboot or a terminal update the terminal is
        still starting and initialize() can block or fail, so wait with a timeout and retry
        instead of hanging forever or giving up on the first try.

        We log in only when the terminal has no account. A terminal already on a different
        account is never switched: another bot or a person may be using it."""
        import time as _time
        reported, self.account_conflict = self.account_conflict, ""
        for i in range(1, attempts + 1):
            try:
                mt5 = get_mt5()
                args = (self.terminal_path,) if self.terminal_path else ()
                if mt5.initialize(*args, timeout=timeout_ms):
                    if not self.login:
                        return True
                    acct = mt5.account_info()
                    current = int(getattr(acct, "login", 0) or 0)
                    if current and not self._our_account(acct):
                        self.account_conflict = (
                            f"the MT5 terminal is logged in to account {current} on {acct.server}, not the "
                            "account in .env. Not switching it, in case something else is using it. Give this "
                            "bot its own MT5 installation (MT5_TERMINAL_PATH), or if this terminal is only "
                            "for this bot, log it in to the right account by hand.")
                        if self.account_conflict != reported:      # not on every poll
                            logger.error(self.account_conflict)
                        mt5.shutdown()
                        return False             # waiting will not change whose terminal it is
                    if current or mt5.login(self.login, password=self.password, server=self.server):
                        return True
                    logger.error("MT5 login failed: %s", mt5.last_error())
                    mt5.shutdown()
                else:
                    logger.error("MT5 initialize failed: %s", mt5.last_error())
            except Exception as e:  # ImportError off-Windows, bridge down, ...
                logger.error("MT5 unavailable: %s", e)
            if i < attempts:
                logger.warning("MT5 not ready (attempt %d/%d), retrying in %.0fs", i, attempts, wait_s)
                _time.sleep(wait_s)
        return False

    def _our_account(self, acct) -> bool:
        return int(acct.login) == self.login and (not self.server or acct.server == self.server)

    def ensure_connected(self) -> bool:
        """True if the terminal is online and on our account. Otherwise try once to
        re-attach (terminal restarted or updated). False while it is on another account."""
        try:
            mt5 = get_mt5()
            term, acct = mt5.terminal_info(), mt5.account_info()
            if term and acct and (not self.login or self._our_account(acct)):
                self.account_conflict = ""
                return bool(getattr(term, "connected", True))  # offline: the terminal reconnects itself
        except Exception as e:
            logger.warning("MT5 connection check failed: %s", e)
        self.shutdown()
        return self.connect(attempts=1)

    def bar_age_hours(self, pair: str) -> float | None:
        """Hours since the forming daily bar opened, i.e. how late an entry would be
        compared with the backtest, which fills at that open. Both times are broker time."""
        mt5 = get_mt5()
        sym = self._sym(pair)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, 1)
        tick = mt5.symbol_info_tick(sym)
        if rates is None or len(rates) == 0 or not tick:
            return None
        return max(0.0, (int(tick.time) - int(rates[0]["time"])) / 3600.0)

    def shutdown(self) -> None:
        try:
            get_mt5().shutdown()
        except Exception:
            pass

    def is_demo(self) -> bool:
        mt5 = get_mt5()
        info = mt5.account_info()
        return bool(info) and getattr(info, "trade_mode", None) == getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)

    def trade_block_reason(self) -> str | None:
        """None if orders can be sent, else what has to be switched on."""
        mt5 = get_mt5()
        term, acct = mt5.terminal_info(), mt5.account_info()
        if not term or not acct:
            return "MT5 terminal or account not reachable"
        if not term.trade_allowed:
            return f"Algo Trading is OFF in the terminal at {term.path} (click the 'Algo Trading' toolbar button)"
        if not acct.trade_allowed:
            return "trading is disabled for this account (logged in with the investor password?)"
        if not acct.trade_expert:
            return "the broker has disabled automated trading for this account"
        return None

    def equity(self) -> float:
        info = get_mt5().account_info()
        return float(info.equity) if info else 0.0

    def account_summary(self) -> dict:
        info = get_mt5().account_info()
        if not info:
            return {}
        return {"login": int(info.login), "server": info.server, "balance": float(info.balance),
                "equity": float(info.equity), "margin": float(info.margin),
                "free_margin": float(info.margin_free), "currency": info.currency,
                "leverage": int(info.leverage)}

    def latest_bar_date(self, pair: str) -> str | None:
        """Cheap 1-bar probe so idle polling does not download full history."""
        mt5 = get_mt5()
        sym = self._sym(pair)
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 1, 1)
        if rates is None or len(rates) == 0:
            return None
        return pd.to_datetime(int(rates[0]["time"]), unit="s").strftime("%Y-%m-%d")

    def closed_trades(self, since: datetime) -> list[dict]:
        """Round-trips (entry deal + exit deal) for positions this bot OPENED.

        Only the entry deal is matched on magic: closing a position by hand in the
        terminal produces an exit deal with magic 0, and that loss must still count."""
        mt5 = get_mt5()
        from datetime import timedelta
        deals = mt5.history_deals_get(since, datetime.now(timezone.utc) + timedelta(days=1))
        if deals is None:        # an empty history is (), None means the request failed
            raise BrokerUnavailable(f"trade history unreadable: {mt5.last_error()}")
        by_pos: dict[int, list] = {}
        for d in deals:
            if getattr(d, "position_id", 0):
                by_pos.setdefault(int(d.position_id), []).append(d)
        out = []
        iso = lambda ts: datetime.fromtimestamp(int(ts), timezone.utc).isoformat(timespec="seconds")  # noqa: E731
        for pid, ds in by_pos.items():
            ins = [d for d in ds if d.entry == mt5.DEAL_ENTRY_IN]
            if not any(getattr(d, "magic", None) == self.magic for d in ins):
                continue  # not ours
            outs = [d for d in ds if d.entry != mt5.DEAL_ENTRY_IN]
            if not outs or sum(d.volume for d in outs) < sum(d.volume for d in ins) - 1e-8:
                continue  # still open, or only partly closed
            i, o = ins[0], outs[-1]
            out.append({
                "ticket": pid, "pair": self._pair(i.symbol),
                "side": 1 if i.type == mt5.DEAL_TYPE_BUY else -1,
                "volume": float(i.volume), "open_time": iso(i.time), "close_time": iso(o.time),
                "entry": float(i.price), "exit": float(o.price),
                "profit": float(sum(d.profit for d in ds)),
                "commission": float(sum(d.commission for d in ds)),
                "swap": float(sum(d.swap for d in ds)),
            })
        return out

    def cost_data(self, since: datetime) -> dict:
        """Every fill belonging to positions this bot opened, plus swap on the open ones.
        `notional` is in account currency at TODAY's conversion rate."""
        from datetime import timedelta
        mt5 = get_mt5()
        deals = mt5.history_deals_get(since, datetime.now(timezone.utc) + timedelta(days=1))
        if deals is None:
            raise BrokerUnavailable(f"trade history unreadable: {mt5.last_error()}")
        ours = {d.position_id for d in deals
                if d.position_id and d.entry == mt5.DEAL_ENTRY_IN and d.magic == self.magic}
        infos: dict = {}

        def info(symbol):
            if symbol not in infos:
                mt5.symbol_select(symbol, True)
                infos[symbol] = mt5.symbol_info(symbol)
            return infos[symbol]

        def notional(i, volume, price):
            return volume * price / i.trade_tick_size * i.trade_tick_value if i and i.trade_tick_size else 0.0

        fills = []
        for d in deals:
            if d.position_id not in ours:
                continue
            i = info(d.symbol)
            fills.append({
                "order": int(d.order), "position_id": int(d.position_id), "pair": self._pair(d.symbol),
                "side": 1 if d.type == mt5.DEAL_TYPE_BUY else -1,
                "is_entry": d.entry == mt5.DEAL_ENTRY_IN,
                "is_stop": d.reason == getattr(mt5, "DEAL_REASON_SL", 4),
                "volume": float(d.volume), "price": float(d.price),
                "pip": (i.point * 10 if i.digits in (3, 5) else i.point) if i else 0.0,
                "notional": notional(i, d.volume, d.price),
                "commission": float(d.commission), "swap": float(d.swap),
                "fee": float(getattr(d, "fee", 0.0) or 0.0), "time": int(d.time), "comment": d.comment or ""})
        open_positions, server_now = [], 0
        for p in mt5.positions_get() or ():
            if p.magic != self.magic:
                continue
            tick = mt5.symbol_info_tick(p.symbol)
            if tick:
                server_now = max(server_now, int(tick.time))     # broker server time, like deal times
            open_positions.append({"position_id": int(p.ticket), "swap": float(p.swap),
                                   "time": int(p.time),
                                   "notional": notional(info(p.symbol), p.volume, p.price_open)})
        if not server_now and fills:
            server_now = max(f["time"] for f in fills)
        return {"fills": fills, "open_positions": open_positions, "server_now": server_now}

    def daily_bars(self, pair: str, n: int) -> pd.DataFrame:
        """CLOSED daily bars only: start_pos=1 skips the still-forming bar."""
        mt5 = get_mt5()
        sym = self._sym(pair)
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 1, n)
        if rates is None or len(rates) == 0:
            logger.warning("no daily bars for %s: %s", sym, mt5.last_error())
            return pd.DataFrame(columns=["open", "high", "low", "close"])
        df = pd.DataFrame(rates)
        df.index = pd.to_datetime(df["time"], unit="s").dt.normalize()
        return df[["open", "high", "low", "close"]].sort_index()

    def positions(self) -> list[Position]:
        mt5 = get_mt5()
        held = mt5.positions_get()
        if held is None:         # no positions is (), None means the request failed
            raise BrokerUnavailable(f"positions unreadable: {mt5.last_error()}")
        out = []
        for p in held:
            if getattr(p, "magic", None) != self.magic:
                continue
            side = 1 if p.type == mt5.POSITION_TYPE_BUY else -1
            out.append(Position(int(p.ticket), self._pair(p.symbol), side, float(p.volume),
                                float(p.price_open), float(p.sl or 0.0),
                                float(getattr(p, "profit", 0.0) or 0.0) + float(getattr(p, "swap", 0.0) or 0.0),
                                datetime.fromtimestamp(int(p.time), timezone.utc).isoformat(timespec="seconds")
                                if getattr(p, "time", None) else ""))
        return out

    def quote(self, pair: str) -> Quote | None:
        mt5 = get_mt5()
        sym = self._sym(pair)
        tick, info = mt5.symbol_info_tick(sym), mt5.symbol_info(sym)
        if not tick or not info or tick.ask <= 0 or tick.bid <= 0:
            return None
        pip = info.point * 10 if info.digits in (3, 5) else info.point
        return Quote(float(tick.bid), float(tick.ask), float(pip))

    def lots_for_risk(self, pair: str, side: int, risk_amount: float,
                      entry: float, stop: float) -> float:
        """Exact sizing: ask MT5 what 1 lot loses between entry and stop, in
        account currency (it handles USD/JPY/cross conversion for us)."""
        mt5 = get_mt5()
        sym = self._sym(pair)
        info = mt5.symbol_info(sym)
        if not info or risk_amount <= 0:
            return 0.0
        otype = mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL
        pnl = mt5.order_calc_profit(otype, sym, 1.0, entry, stop)
        if pnl is None or pnl >= 0:
            return 0.0
        lots = risk_amount / abs(pnl)
        step = info.volume_step or 0.01
        lots = int(lots / step) * step                      # round DOWN: never exceed risk
        if lots < info.volume_min:
            return 0.0                                       # can't size small enough; skip
        return round(min(lots, info.volume_max), 8)

    def open(self, pair: str, side: int, lots: float, sl: float) -> int | None:
        mt5 = get_mt5()
        sym = self._sym(pair)
        info, tick = mt5.symbol_info(sym), mt5.symbol_info_tick(sym)
        if not info or not tick:
            return None
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": sym, "volume": float(lots),
            "type": mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL,
            "price": tick.ask if side > 0 else tick.bid,
            "sl": round(sl, info.digits), "deviation": self.deviation, "magic": self.magic,
            "comment": "fx_trend", "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(mt5, info),
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error("order_send failed %s %s: %s", sym, side, getattr(res, "comment", res))
            return None
        self._record(mt5, res, "open", pair, side, tick)
        return int(getattr(res, "order", 0) or 0)

    def close(self, pos: Position) -> bool:
        mt5 = get_mt5()
        sym = self._sym(pos.pair)
        info, tick = mt5.symbol_info(sym), mt5.symbol_info_tick(sym)
        if not info or not tick:
            return False
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": sym, "volume": float(pos.volume),
            "type": mt5.ORDER_TYPE_SELL if pos.side > 0 else mt5.ORDER_TYPE_BUY,
            "position": pos.ticket, "price": tick.bid if pos.side > 0 else tick.ask,
            "deviation": self.deviation, "magic": self.magic, "comment": "fx_trend_exit",
            "type_time": mt5.ORDER_TIME_GTC, "type_filling": self._filling(mt5, info),
        }
        res = mt5.order_send(req)
        ok = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
        if ok:
            self._record(mt5, res, "close", pos.pair, -pos.side, tick)
        else:
            logger.error("close failed %s #%s: %s", sym, pos.ticket, getattr(res, "comment", res))
        return ok

    def modify_sl(self, pos: Position, sl: float) -> bool:
        mt5 = get_mt5()
        sym = self._sym(pos.pair)
        info = mt5.symbol_info(sym)
        if not info:
            return False
        res = mt5.order_send({"action": mt5.TRADE_ACTION_SLTP, "symbol": sym,
                              "position": pos.ticket, "sl": round(sl, info.digits),
                              "magic": self.magic})
        return res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
