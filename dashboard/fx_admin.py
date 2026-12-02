"""
Admin dashboard for the FX trend bot.

  python -m dashboard.fx_admin                      # http://127.0.0.1:8090
  FX_ADMIN_TOKEN=<long random string> is REQUIRED; every /api call needs it.

Read:   overview, positions, trades, signals, analysis, predictive, backtest,
        events, logs, config
Control: start (dry-run / orders), stop (graceful), restart, flatten-and-stop,
         clear kill file

Security: binds to 127.0.0.1 by default (reach it over an SSH tunnel or put it
behind your reverse proxy with TLS). Token compare is constant-time; repeated
bad tokens lock that client out for a minute. Order-enabling and flatten
actions need a typed confirmation. The dashboard can never switch the bot to a
LIVE account: that requires CLI flags on the bot itself.
"""
from __future__ import annotations

import bisect
import hmac
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from core.fx_trend_analytics import net_of, performance, project_equity, running_stats
from core.fx_trend_journal import Journal
from core.fx_trend_supervisor import BotSupervisor

ROOT = Path(__file__).resolve().parent.parent
LOG_FILES = {"bot": "fx_trend.log", "errors": "fx_trend_errors.log", "console": "fx_trend_console.log"}
MAX_FAILS, LOCKOUT_S = 5, 60


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _age(iso: str | None) -> float | None:
    try:
        return round((datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds())
    except Exception:
        return None


def tail_lines(path: Path, n: int, needle: str = "", level: str = "") -> list[str]:
    """Last n matching lines without reading a huge file into memory."""
    if not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 1_500_000))
        text = f.read().decode("utf-8", errors="replace")
    lines = text.splitlines()
    if needle:
        lines = [ln for ln in lines if needle.lower() in ln.lower()]
    if level:
        order = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        keep = set(order[order.index(level):]) if level in order else set(order)
        lines = [ln for ln in lines if any(f" {lv} " in ln for lv in keep) or not ln[:4].isdigit()]
    return lines[-n:]


def trade_returns(trades: list[dict], cycles: list[dict]) -> list[float]:
    """Per-trade return as a fraction of equity at the time the trade closed."""
    bars = [c["bar"] or "" for c in cycles]
    out = []
    for t in sorted(trades, key=lambda t: t["close_time"] or ""):
        net = t["profit"] + (t.get("commission") or 0) + (t.get("swap") or 0)
        i = bisect.bisect_right(bars, (t["close_time"] or "")[:10]) - 1
        eq = cycles[i]["equity"] if 0 <= i < len(cycles) else (cycles[0]["equity"] if cycles else 0)
        if eq:
            out.append(net / eq)
    return out


def attribution(snap: dict, trades: list[dict]) -> dict | None:
    """Split the account's change since the starting capital into this bot's part and the rest.
    Equity covers the whole account; trades and floating P&L are this bot's only. The rest is
    other bots, manual trades, deposits or withdrawals, and entry fees on open trades."""
    start = (snap.get("capital") or {}).get("starting_capital")
    equity = (snap.get("account") or {}).get("equity")
    if not start or equity is None:
        return None
    closed = sum(net_of(t) for t in trades)
    floating = snap.get("floating_pnl") or 0.0
    change = equity - start
    return {"account_change": round(change, 2), "bot_closed": round(closed, 2),
            "bot_open": round(floating, 2), "bot_total": round(closed + floating, 2),
            "not_this_bot": round(change - closed - floating, 2)}


class CapitalBody(BaseModel):
    amount: float = 0.0               # trading capital cap in account currency; 0 = no cap
    risk_pct: float | None = None     # optional override of the per-trade risk %; None = config value


class EnvBody(BaseModel):
    updates: dict[str, str]


ENV_SECRET = ("PASSWORD", "TOKEN", "SECRET", "KEY")
ENV_LOCKED = {"FX_ADMIN_TOKEN"}      # changing it here would lock you out of the dashboard
ENV_KEY = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def _is_secret(key: str) -> bool:
    return any(w in key.upper() for w in ENV_SECRET)


def parse_env(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        t = line.strip()
        if t and not t.startswith("#") and "=" in t:
            k, v = t.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def apply_env(text: str, updates: dict[str, str]) -> str:
    """Rewrite KEY=value lines in place, keeping comments and order. Unknown keys are appended."""
    left, lines = dict(updates), []
    for line in text.splitlines():
        t = line.strip()
        k = t.split("=", 1)[0].strip() if t and not t.startswith("#") and "=" in t else None
        if k in left:
            lines.append(f"{k}={left.pop(k)}")
        else:
            lines.append(line)
    lines += [f"{k}={v}" for k, v in left.items()]
    return "\n".join(lines) + "\n"


class ControlBody(BaseModel):
    action: str
    mode: str = "dry_run"        # dry_run | orders
    confirm: str = ""


def min_amounts(root: Path, strat: dict, risk_pct: float) -> dict[str, float]:
    """ESTIMATE of the smallest trading amount at which a 0.01-lot trade fits inside the risk
    budget, per pair (USD account assumed). Loss at the stop for 0.01 lot (1,000 units) is
    atr_stop_mult x ATR x 1000, converted to USD; amount = that loss / risk fraction."""
    import pandas as pd
    out, px, frames = {}, {}, {}
    for f in (root / "data" / "fx_daily").glob("*.csv"):
        try:
            df = pd.read_csv(f).tail(40)
            df.columns = [c.lower() for c in df.columns]
            frames[f.stem.upper()] = df
            px[f.stem.upper()] = float(df["close"].iloc[-1])
        except Exception:
            continue
    mult = float(strat.get("atr_stop_mult", 2.0))
    for pair, df in frames.items():
        try:
            pc = df["close"].shift(1)
            tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
            dist = float(tr.tail(14).mean()) * mult
            quote = pair[3:]
            if quote == "USD":
                loss = dist * 1000
            elif quote in ("JPY", "CHF", "CAD"):
                loss = dist * 1000 / (px.get("USD" + quote) or px[pair])
            else:
                continue
            out[pair] = round(loss / (risk_pct / 100.0), 2)
        except Exception:
            continue
    return out


def create_app(root: Path | str = ROOT, token: str | None = None) -> FastAPI:
    root = Path(root)
    token = token if token is not None else os.environ.get("FX_ADMIN_TOKEN", "")
    if len(token) < 16:
        raise RuntimeError("Set FX_ADMIN_TOKEN to a random string of at least 16 characters.")

    app = FastAPI(title="FX Trend Bot Admin", docs_url=None, redoc_url=None, openapi_url=None)
    journal = Journal(root / "data" / "fx_trend.db")
    sup = BotSupervisor(root)
    fails: dict[str, list[float]] = {}

    def auth(request: Request):
        ip = request.client.host if request.client else "?"
        now = time.time()
        recent = [t for t in fails.get(ip, []) if now - t < LOCKOUT_S]
        fails[ip] = recent
        if len(recent) >= MAX_FAILS:
            raise HTTPException(429, "Too many failed attempts, try again in a minute")
        supplied = request.headers.get("x-admin-token") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            recent.append(now)
            raise HTTPException(401, "Invalid admin token")

    protected = [Depends(auth)]

    # ------------------------------------------------------------------ pages
    @app.get("/", response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / "templates" / "fx_admin.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"ok": True}

    # ------------------------------------------------------------------ reads
    @app.get("/api/overview", dependencies=protected)
    def overview():
        snap = _read_json(root / "data" / "fx_trend_snapshot.json", {}) or {}
        state = _read_json(root / "data" / "fx_trend_state.json", {}) or {}
        cycles, trades = journal.equity_series(5000), journal.trades(5000)
        perf = performance(trades, cycles)
        perf.pop("drawdown_series", None)
        last = cycles[-1] if cycles else {}
        errors = [e for e in journal.events(300, "ERROR")
                  if (_age(e["ts"]) or 1e9) < 86400]
        model = _read_json(root / "data" / "fx_trend_model.json", {}) or {}
        return {
            "model": {k: model.get(k) for k in ("trained_at", "changed_at", "failed_at", "reason",
                                                "no_edge", "pending", "proposal", "params")},
            "bot": sup.status(), "snapshot": snap, "snapshot_age_s": _age(snap.get("ts")),
            "state": state, "last_cycle": last, "performance": perf,
            "errors_24h": len(errors),
            "attribution": attribution(snap, trades),
            "equity": [{"t": c["bar"] or c["ts"][:10], "v": c["equity"]} for c in cycles[-1500:]],
            "events": journal.events(15),
        }

    @app.get("/api/positions", dependencies=protected)
    def positions():
        snap = _read_json(root / "data" / "fx_trend_snapshot.json", {}) or {}
        return {"ts": snap.get("ts"), "age_s": _age(snap.get("ts")), "mode": snap.get("mode"),
                "positions": snap.get("positions", []), "floating_pnl": snap.get("floating_pnl", 0)}

    @app.get("/api/trades", dependencies=protected)
    def trades(limit: int = Query(500, le=5000)):
        # Newest first, each row carrying the running total and win rate as of that trade.
        rows = running_stats(journal.trades(5000))
        return {"trades": rows[::-1][:limit]}

    @app.get("/api/signals", dependencies=protected)
    def signals(pair: str | None = None):
        if pair:
            return {"pair": pair, "history": journal.signal_history(pair)}
        return {"signals": journal.latest_signals()}

    @app.get("/api/candles", dependencies=protected)
    def candles(pair: str | None = None, n: int = Query(120, ge=10, le=150)):
        """Daily OHLC + SMA written by the bot each cycle. Without `pair`: market-watch summary."""
        data = _read_json(root / "data" / "fx_trend_candles.json", {}) or {}
        snap = _read_json(root / "data" / "fx_trend_snapshot.json", {}) or {}
        if pair:
            if pair not in data:
                raise HTTPException(404, f"no candles for {pair}")
            pos = [p for p in snap.get("positions", []) if p["pair"] == pair]
            return {"pair": pair, "bars": data[pair][-n:], "positions": pos}
        watch = []
        for sym, bars in data.items():
            if len(bars) < 2:
                continue
            last, prev = bars[-1]["c"], bars[-2]["c"]
            watch.append({"pair": sym, "last": last, "chg_pct": (last / prev - 1) * 100 if prev else 0.0,
                          "spark": [b["c"] for b in bars[-30:]]})
        return {"watch": watch}

    @app.get("/api/costs", dependencies=protected)
    def costs():
        return _read_json(root / "data" / "fx_trend_costs.json", {}) or {}

    @app.get("/api/analysis", dependencies=protected)
    def analysis():
        return performance(journal.trades(5000), journal.equity_series(5000))

    @app.get("/api/predictive", dependencies=protected)
    def predictive():
        sigs = journal.latest_signals()
        cycles, trades = journal.equity_series(5000), journal.trades(5000)
        rets, source = trade_returns(trades, cycles), "live trades"
        if len(rets) < 10:
            bt = _read_json(root / "data" / "fx_trend_backtest.json", {}) or {}
            if bt.get("trade_returns"):
                rets, source = bt["trade_returns"], f"backtest ({bt.get('source')}), too few live trades yet"
        proj = project_equity(rets) if rets else {"ok": False, "reason": "no trades or backtest yet"}
        proj["source"] = source
        snap = _read_json(root / "data" / "fx_trend_snapshot.json", {}) or {}
        net: dict[str, int] = {}
        for p in snap.get("positions", []):
            pair = p["pair"][:6]
            net[pair[:3]] = net.get(pair[:3], 0) + p["side"]
            net[pair[3:6]] = net.get(pair[3:6], 0) - p["side"]
        n = len(sigs) or 1
        regime = {
            "long": sum(s["side"] > 0 for s in sigs), "short": sum(s["side"] < 0 for s in sigs),
            "flat": sum(s["side"] == 0 for s in sigs),
            "trend_breadth_pct": round(100 * sum(s["side"] != 0 for s in sigs) / n),
            "avg_abs_strength_atr": round(sum(abs(s["strength"]) for s in sigs) / n, 2),
        }
        return {"flips": sigs, "projection": proj, "regime": regime, "currency_net": net,
                "disclaimer": "Statistical projections under a random-walk / bootstrapped-trades "
                              "assumption. They describe uncertainty, they do not forecast the market."}

    @app.get("/api/backtest", dependencies=protected)
    def backtest():
        return _read_json(root / "data" / "fx_trend_backtest.json", {}) or {}

    @app.get("/api/events", dependencies=protected)
    def events(limit: int = Query(200, le=2000), level: str | None = None):
        return {"events": journal.events(limit, level)}

    @app.get("/api/logs", dependencies=protected)
    def logs(file: str = "errors", lines: int = Query(200, le=2000), q: str = "", level: str = ""):
        if file not in LOG_FILES:
            raise HTTPException(400, f"file must be one of {list(LOG_FILES)}")
        path = root / "data" / "logs" / LOG_FILES[file]
        return {"file": file, "exists": path.exists(),
                "size": path.stat().st_size if path.exists() else 0,
                "lines": tail_lines(path, lines, q, level.upper())}

    @app.get("/api/config", dependencies=protected)
    def config():
        path = root / "config" / "fx_trend.yaml"
        text = path.read_text() if path.exists() else ""
        return {"yaml": text, "parsed": yaml.safe_load(text) if text else {}}

    # ------------------------------------------------------------------ trading amount
    cap_path = root / "data" / "fx_trend_trading_capital.json"

    @app.get("/api/capital", dependencies=protected)
    def get_capital():
        from core.fx_trend_runner import load_trading_limits
        amount, risk = load_trading_limits(cap_path)
        snap = _read_json(root / "data" / "fx_trend_snapshot.json", {}) or {}
        cfg = (yaml.safe_load((root / "config" / "fx_trend.yaml").read_text()) or {}).get("fx_trend", {})
        strat = cfg.get("strategy") or {}
        need = min_amounts(root, strat, float(risk or strat.get("risk_pct") or 0.5))
        return {"amount": amount, "risk_pct": risk,
                "config_risk_pct": strat.get("risk_pct"),
                "equity": (snap.get("account") or {}).get("equity"),
                "min_amount_by_pair": need,
                "min_amount": min(need.values()) if need else None}

    @app.post("/api/capital", dependencies=protected)
    def set_capital(body: CapitalBody, request: Request):
        amt = body.amount
        if not (amt == amt) or amt < 0 or amt > 1_000_000 or (0 < amt < 1):
            raise HTTPException(400, "Amount must be 0 (no cap) or between 1 and 1,000,000.")
        if body.risk_pct is not None and not (0.05 <= body.risk_pct <= 2.0):
            raise HTTPException(400, "Risk per trade must be between 0.05% and 2%.")
        cap_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cap_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"amount": amt, "risk_pct": body.risk_pct,
                                   "set_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
        os.replace(tmp, cap_path)          # the bot reads this every cycle: never leave it half-written
        journal.add_event("control", f"dashboard set trading capital={amt or 'no cap'} risk_pct="
                                     f"{body.risk_pct or 'config'} from "
                                     f"{request.client.host if request.client else '?'}", level="INFO")
        return {"ok": True, "amount": amt, "risk_pct": body.risk_pct}

    # ------------------------------------------------------------------ .env
    env_path = root / ".env"

    @app.get("/api/env", dependencies=protected)
    def get_env():
        vals = parse_env(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
        return {"items": [{"key": k, "secret": _is_secret(k), "locked": k in ENV_LOCKED,
                           "set": bool(v), "value": "" if _is_secret(k) else v}
                          for k, v in vals.items()]}

    @app.post("/api/env", dependencies=protected)
    def set_env(body: EnvBody, request: Request):
        text = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
        current, clean = parse_env(text), {}
        for k, v in body.updates.items():
            if not ENV_KEY.match(k):
                raise HTTPException(400, f"Invalid variable name {k!r}")
            if k in ENV_LOCKED:
                raise HTTPException(400, f"{k} can only be changed by editing .env on the server")
            if any(c in v for c in "\r\n\x00"):
                raise HTTPException(400, f"{k}: value must be a single line")
            if _is_secret(k) and v == "":
                continue                      # blank secret = keep the existing one
            if current.get(k) != v:
                clean[k] = v
        if clean:
            tmp = env_path.with_suffix(".tmp")
            tmp.write_text(apply_env(text, clean), encoding="utf-8")
            os.replace(tmp, env_path)
            journal.add_event("control", f".env updated from dashboard ({', '.join(sorted(clean))}) from "
                                         f"{request.client.host if request.client else '?'}; "
                                         "restart the bot to apply", level="WARNING")
        return {"ok": True, "changed": sorted(clean), "restart_needed": bool(clean)}

    # ------------------------------------------------------------------ control
    @app.post("/api/control", dependencies=protected)
    def control(body: ControlBody, request: Request):
        a, orders = body.action, body.mode == "orders"
        if a in ("start", "restart") and orders and body.confirm != "SEND ORDERS":
            raise HTTPException(400, 'Type "SEND ORDERS" to confirm enabling real order placement')
        if a == "flatten" and body.confirm != "FLATTEN":
            raise HTTPException(400, 'Type "FLATTEN" to confirm closing all of this bot\'s positions')
        actions = {
            "start": lambda: sup.start(orders), "stop": sup.stop, "restart": lambda: sup.restart(orders),
            "flatten": sup.flatten_and_stop, "clear_kill": sup.clear_kill,
        }
        if a not in actions:
            raise HTTPException(400, f"unknown action {a!r}")
        result = actions[a]()
        journal.add_event("control", f"dashboard action {a} ({body.mode}) from "
                                     f"{request.client.host if request.client else '?'}: {result['message']}",
                          level="INFO" if result.get("ok") else "WARNING")
        return JSONResponse({**result, "status": sup.status()}, status_code=200 if result.get("ok") else 409)

    return app


def main():
    import argparse
    import uvicorn
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("FX_ADMIN_PORT", "8090")))
    args = ap.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
