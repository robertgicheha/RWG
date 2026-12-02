import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from core.fx_trend_analytics import flip_analysis, p_touch, performance, project_equity, signal_levels
from core.fx_trend_journal import Journal
from core.fx_trend_supervisor import BotSupervisor, pid_alive
from dashboard.fx_admin import create_app, tail_lines, trade_returns

TOKEN = "t" * 24
H = {"X-Admin-Token": TOKEN}


def trade(i, profit, pair="EURUSD", month="2026-01"):
    return {"ticket": i, "pair": pair, "side": 1, "volume": 0.1, "open_time": f"{month}-01T00:00:00",
            "close_time": f"{month}-{(i % 27) + 1:02d}T00:00:00", "entry": 1.1, "exit": 1.11,
            "profit": profit, "commission": 0.0, "swap": 0.0}


# ---------------- analytics ----------------
def test_p_touch_monotonic_and_bounded():
    assert p_touch(0, 1, 5) == 1.0
    assert p_touch(1, 1, 5) > p_touch(3, 1, 5) > 0
    assert p_touch(1, 1, 20) > p_touch(1, 1, 5)
    assert p_touch(1, 0, 5) == 0.0


def test_flip_probabilities_ordered_by_distance():
    far = flip_analysis(1, 1.20, 0.005, 1.10, 1.05)
    near = flip_analysis(1, 1.101, 0.005, 1.10, 1.05)
    assert near["p_flip_5d"] > far["p_flip_5d"]
    flat = flip_analysis(0, 1.07, 0.005, 1.10, 1.05)
    assert flat["p_flip_5d"] <= flat["p_flip_20d"] <= 1.0


def test_signal_levels_bands():
    closes = pd.Series(np.linspace(1.0, 1.2, 200))
    up, dn = signal_levels(closes, sma=1.1, mom_len=90)
    assert up >= dn


def test_project_equity_needs_data_and_is_ordered():
    assert project_equity([0.01] * 5)["ok"] is False
    rng = np.random.default_rng(0)
    out = project_equity(list(rng.normal(0.002, 0.01, 80)), horizon_trades=30)
    assert out["ok"] and len(out["p50"]) == 30
    assert all(lo <= m <= hi for lo, m, hi in zip(out["p5"], out["p50"], out["p95"]))
    assert 0 <= out["prob_dd_gt_10pct"] <= out["prob_dd_gt_5pct"] <= 1


def test_performance_stats():
    trades = [trade(1, 100), trade(2, -50), trade(3, 30), trade(4, -20, "GBPUSD")]
    eq = [{"equity": 1000}, {"equity": 1100}, {"equity": 990}, {"equity": 1060}]
    p = performance(trades, eq)
    assert p["net_pnl"] == 60 and p["win_rate"] == 0.5 and p["profit_factor"] == pytest.approx(130 / 70, abs=0.01)
    assert p["max_drawdown_pct"] == pytest.approx(-10.0, abs=0.01)
    assert {r["pair"] for r in p["by_pair"]} == {"EURUSD", "GBPUSD"}
    assert performance([], [])["n_trades"] == 0


# ---------------- journal ----------------
def test_journal_roundtrip_and_replace(tmp_path):
    j = Journal(tmp_path / "x.db")
    row = dict(pair="EURUSD", side=1, close=1.1, sma=1.0, mom=0.05, atr=0.005, strength=2.0,
               up_level=1.05, dn_level=1.0, p_flip_5d=0.1, p_flip_20d=0.3)
    j.add_signals("2026-03-03", [row])
    j.add_signals("2026-03-03", [row, {**row, "pair": "GBPUSD"}])   # re-run replaces
    assert len(j.latest_signals()) == 2
    j.upsert_trades([trade(1, 5.0)]); j.upsert_trades([trade(1, 9.0)])
    assert [t["profit"] for t in j.trades()] == [9.0]
    j.add_event("x", "boom", level="ERROR")
    assert j.events(level="ERROR")[0]["message"] == "boom"


# ---------------- supervisor ----------------
def test_supervisor_status_and_flatten_when_stopped(tmp_path):
    s = BotSupervisor(tmp_path)
    st = s.status()
    assert st["running"] is False and st["health"] == "stopped"
    r = s.flatten_and_stop()
    assert r["ok"] and s.kill_file.exists()
    assert "kill file present" in s.start()["message"]       # refuses to start while killed
    s.clear_kill()
    assert not s.kill_file.exists()


def test_pid_alive_self_and_garbage():
    import os
    assert pid_alive(os.getpid()) and not pid_alive(0) and not pid_alive(-5)


def test_supervisor_start_reports_immediate_exit(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/run_fx_trend_bot.py").write_text("import sys; sys.exit(3)")
    r = BotSupervisor(tmp_path).start()
    assert r["ok"] is False and "exited immediately" in r["message"]


# ---------------- dashboard API ----------------
@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path, token=TOKEN)), tmp_path


def test_refuses_weak_token(tmp_path):
    with pytest.raises(RuntimeError):
        create_app(tmp_path, token="short")


def test_auth_required_and_lockout(client):
    c, _ = client
    assert c.get("/").status_code == 200 and c.get("/health").json() == {"ok": True}
    assert c.get("/api/overview").status_code == 401
    assert c.get("/api/overview", headers={"X-Admin-Token": "x" * 24}).status_code == 401
    assert c.get("/api/overview", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    for _ in range(6):
        c.get("/api/overview", headers={"X-Admin-Token": "bad"})
    assert c.get("/api/overview", headers=H).status_code == 429       # locked out even with right token


def test_empty_state_endpoints_work(client):
    c, _ = client
    for path in ["overview", "positions", "trades", "signals", "analysis", "predictive",
                 "backtest", "events", "logs?file=errors", "config"]:
        r = c.get(f"/api/{path}", headers=H)
        assert r.status_code == 200, path
    assert c.get("/api/predictive", headers=H).json()["projection"]["ok"] is False
    assert c.get("/api/logs?file=../../etc/passwd", headers=H).status_code == 400


def test_data_flows_to_dashboard(client):
    c, root = client
    j = Journal(root / "data/fx_trend.db")
    for i, eq in enumerate([1000, 1010, 1005]):
        j.add_cycle(f"2026-03-0{i + 1}", eq, 0.1, 0.2, False, 1)
    j.upsert_trades([trade(i, 10 if i % 3 else -8) for i in range(1, 25)])
    (root / "data/fx_trend_snapshot.json").write_text(json.dumps(
        {"ts": "2026-03-03T00:00:00+00:00", "mode": "dry_run", "positions":
         [{"pair": "EURUSD", "side": 1, "profit": 5.0}], "floating_pnl": 5.0, "account": {"equity": 1005}}))
    o = c.get("/api/overview", headers=H).json()
    assert o["performance"]["n_trades"] == 24 and o["snapshot"]["account"]["equity"] == 1005
    assert c.get("/api/positions", headers=H).json()["floating_pnl"] == 5.0
    pred = c.get("/api/predictive", headers=H).json()
    assert pred["projection"]["ok"] and pred["currency_net"] == {"EUR": 1, "USD": -1}


def test_candles_endpoint_and_runner_export(client, tmp_path_factory):
    c, root = client
    assert c.get("/api/candles", headers=H).json() == {"watch": []}              # empty before the first cycle
    assert c.get("/api/candles?pair=EURUSD", headers=H).status_code == 404
    bars = [{"d": f"2026-03-{i + 1:02d}", "o": 1.1, "h": 1.12, "l": 1.09, "c": 1.1 + i / 1000, "sma": 1.1} for i in range(12)]
    (root / "data/fx_trend_candles.json").write_text(json.dumps({"EURUSD": bars}))
    (root / "data/fx_trend_snapshot.json").write_text(json.dumps(
        {"positions": [{"pair": "EURUSD", "side": 1, "entry": 1.1, "sl": 1.05, "profit": 1.0}]}))
    w = c.get("/api/candles", headers=H).json()["watch"][0]
    assert w["pair"] == "EURUSD" and w["chg_pct"] > 0 and len(w["spark"]) == 12
    r = c.get("/api/candles?pair=EURUSD&n=10", headers=H).json()
    assert len(r["bars"]) == 10 and r["positions"][0]["sl"] == 1.05


def test_running_stats_total_and_win_rate_after_each_trade():
    from core.fx_trend_analytics import running_stats
    ts = [trade(1, 10), trade(2, -4), trade(3, 0), trade(4, 6)]
    for i, t in enumerate(ts, 1):
        t["close_time"] = f"2026-03-{i:02d}T00:00:00"
    r = running_stats(list(reversed(ts)))                    # input order must not matter
    assert [x["cum_pnl"] for x in r] == [10, 6, 6, 12]
    assert [x["win_rate_pct"] for x in r] == [100.0, 50.0, 33.3, 50.0]      # break-even is not a win
    assert [x["n"] for x in r] == [1, 2, 3, 4] and r[-1]["wins"] == 2


def test_trades_endpoint_newest_first_with_totals(client):
    c, root = client
    ts = [trade(i, p) for i, p in enumerate([10, -4, 6], 1)]
    for i, t in enumerate(ts, 1):
        t["close_time"] = f"2026-03-{i:02d}T00:00:00"
    Journal(root / "data/fx_trend.db").upsert_trades(ts)
    rows = c.get("/api/trades", headers=H).json()["trades"]
    assert rows[0]["cum_pnl"] == 12 and rows[0]["win_rate_pct"] == 66.7 and rows[-1]["n"] == 1


def test_runner_announces_closed_trade_with_totals(tmp_path):
    from datetime import datetime, timezone
    from core.fx_trend_runner import FxTrendRunner, RunnerConfig
    from tests.test_fx_trend_runner import FakeBroker, bars
    now = datetime(2026, 3, 4, tzinfo=timezone.utc)
    t = lambda k, p, d: {**trade(k, p), "close_time": f"2026-03-{d:02d}T10:00:00"}    # noqa: E731
    b = FakeBroker({"EURUSD": bars()})
    b.closed_trades = lambda since: [t(1, 10, 2), t(2, -4, 3)]
    rn = FxTrendRunner(b, RunnerConfig(pairs=["EURUSD"], dry_run=False), base_dir=tmp_path)
    rn.sync_trades(now, force=True)
    msgs = [e["message"] for e in rn.journal.events() if e["kind"] == "trade"]
    assert any("total made +6.00" in m and "win rate 50.0% (1/2)" in m for m in msgs)
    assert any("total made +10.00" in m and "win rate 100.0% (1/1)" in m for m in msgs)
    rn.sync_trades(now, force=True)                          # already known: no duplicate announcements
    assert len([e for e in rn.journal.events(50) if e["kind"] == "trade"]) == 2


def test_runner_writes_candles(tmp_path):
    from core.fx_trend_runner import FxTrendRunner, RunnerConfig
    from tests.test_fx_trend_runner import FakeBroker, NOW, bars
    FxTrendRunner(FakeBroker({"EURUSD": bars()}), RunnerConfig(pairs=["EURUSD"]), base_dir=tmp_path).run_once(NOW)
    data = json.loads((tmp_path / "data/fx_trend_candles.json").read_text())
    assert set(data["EURUSD"][-1]) == {"d", "o", "h", "l", "c", "sma"} and len(data["EURUSD"]) <= 150


def test_logs_tail_and_filter(client):
    c, root = client
    d = root / "data/logs"; d.mkdir(parents=True)
    (d / "fx_trend_errors.log").write_text(
        "2026-03-03 10:00:00 WARNING x: slow\n2026-03-03 10:01:00 ERROR x: boom\n2026-03-03 10:02:00 INFO x: ok\n")
    r = c.get("/api/logs?file=errors&level=ERROR", headers=H).json()
    assert r["lines"] == ["2026-03-03 10:01:00 ERROR x: boom"]
    assert tail_lines(d / "fx_trend_errors.log", 1) == ["2026-03-03 10:02:00 INFO x: ok"]
    assert tail_lines(d / "nope.log", 5) == []


def test_control_confirmations_and_audit(client):
    c, root = client
    body = lambda **k: {"action": "start", **k}   # noqa: E731
    assert c.post("/api/control", json=body(mode="orders"), headers=H).status_code == 400
    assert c.post("/api/control", json={"action": "flatten"}, headers=H).status_code == 400
    assert c.post("/api/control", json={"action": "nope"}, headers=H).status_code == 400
    assert c.post("/api/control", json={"action": "flatten", "confirm": "FLATTEN"}, headers=H).status_code == 200
    assert (root / "data/fx_trend.KILL").exists()
    r = c.post("/api/control", json={"action": "start"}, headers=H)
    assert r.status_code == 409 and "kill file" in r.json()["message"]       # refuses while killed
    assert c.post("/api/control", json={"action": "clear_kill"}, headers=H).status_code == 200
    kinds = [e["kind"] for e in Journal(root / "data/fx_trend.db").events()]
    assert kinds.count("control") >= 3                                       # every action is audited
    assert c.post("/api/control", json={"action": "stop"}).status_code == 401


def test_trade_returns_use_equity_at_close():
    cycles = [{"bar": "2026-01-01", "equity": 1000}, {"bar": "2026-02-01", "equity": 2000}]
    ts = [{"close_time": "2026-01-15T00:00:00", "profit": 10, "commission": 0, "swap": 0},
          {"close_time": "2026-02-15T00:00:00", "profit": 10, "commission": 0, "swap": 0}]
    assert trade_returns(ts, cycles) == [0.01, 0.005]


def test_failed_equity_reads_never_show_as_a_total_loss(client):
    c, root = client
    j = Journal(root / "data/fx_trend.db")
    for i, eq in enumerate([10_000, 0.0, 9_900]):
        j.add_cycle(f"2026-03-0{i + 1}", eq, 0.0, 0.0, False, 0)
    o = c.get("/api/overview", headers=H).json()
    assert [e["v"] for e in o["equity"]] == [10_000, 9_900]
    assert o["performance"]["max_drawdown_pct"] == -1.0


def test_account_loss_is_not_blamed_on_a_winning_bot(client):
    c, root = client
    Journal(root / "data/fx_trend.db").upsert_trades([trade(1, 12.0), trade(2, 8.0)])
    (root / "data/fx_trend_snapshot.json").write_text(json.dumps(
        {"capital": {"starting_capital": 10_000}, "account": {"equity": 9_890}, "floating_pnl": -5.0}))
    o = c.get("/api/overview", headers=H).json()
    a = o["attribution"]
    closed = o["performance"]["net_pnl"]
    assert o["performance"]["win_rate"] == 1.0 and a["bot_closed"] == closed > 0
    assert a["account_change"] == -110 and a["bot_total"] == round(closed - 5, 2)
    assert round(a["bot_total"] + a["not_this_bot"], 2) == a["account_change"]


def test_no_split_without_a_snapshot(client):
    c, _ = client
    assert c.get("/api/overview", headers=H).json()["attribution"] is None


# ---------------- trading amount ----------------
def test_trading_capital_roundtrip_and_validation(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "fx_trend.yaml").write_text("fx_trend:\n  strategy:\n    risk_pct: 0.5\n")
    c = TestClient(create_app(tmp_path, TOKEN))
    assert c.post("/api/capital", json={"amount": 10}).status_code == 401
    assert c.post("/api/capital", json={"amount": 0.5}, headers=H).status_code == 400
    assert c.post("/api/capital", json={"amount": -5}, headers=H).status_code == 400
    assert c.post("/api/capital", json={"amount": 10, "risk_pct": 9}, headers=H).status_code == 400
    assert c.post("/api/capital", json={"amount": 10, "risk_pct": 1.0}, headers=H).status_code == 200
    got = c.get("/api/capital", headers=H).json()
    assert got["amount"] == 10 and got["risk_pct"] == 1.0 and got["config_risk_pct"] == 0.5


def test_load_trading_limits_ignores_bad_files(tmp_path):
    from core.fx_trend_runner import load_trading_limits
    f = tmp_path / "c.json"
    assert load_trading_limits(f) == (0.0, None)
    f.write_text("{not json")
    assert load_trading_limits(f) == (0.0, None)
    f.write_text(json.dumps({"amount": "abc", "risk_pct": 50}))
    assert load_trading_limits(f) == (0.0, None)
    f.write_text(json.dumps({"amount": 25, "risk_pct": 0.75}))
    assert load_trading_limits(f) == (25.0, 0.75)


# ---------------- .env editor ----------------
def test_env_editor_masks_secrets_and_preserves_comments(tmp_path):
    (tmp_path / ".env").write_text("# note\nMT5_LOGIN=1\nMT5_PASSWORD=hunter2\nFX_ADMIN_TOKEN=" + TOKEN + "\n")
    c = TestClient(create_app(tmp_path, TOKEN))
    assert c.get("/api/env").status_code == 401
    items = {i["key"]: i for i in c.get("/api/env", headers=H).json()["items"]}
    assert items["MT5_PASSWORD"]["value"] == "" and items["MT5_PASSWORD"]["set"]
    assert "hunter2" not in c.get("/api/env", headers=H).text
    r = c.post("/api/env", json={"updates": {"MT5_LOGIN": "2", "MT5_PASSWORD": ""}}, headers=H).json()
    assert r["changed"] == ["MT5_LOGIN"]
    text = (tmp_path / ".env").read_text()
    assert "# note" in text and "MT5_LOGIN=2" in text and "MT5_PASSWORD=hunter2" in text
    assert c.post("/api/env", json={"updates": {"MT5_PASSWORD": "new"}}, headers=H).json()["changed"] == ["MT5_PASSWORD"]
    assert c.post("/api/env", json={"updates": {"FX_ADMIN_TOKEN": "x" * 20}}, headers=H).status_code == 400
    assert c.post("/api/env", json={"updates": {"bad key": "1"}}, headers=H).status_code == 400
    assert c.post("/api/env", json={"updates": {"A": "x\nB=1"}}, headers=H).status_code == 400
    assert c.post("/api/env", json={"updates": {"NEW_KEY": "v"}}, headers=H).status_code == 200
    assert "NEW_KEY=v" in (tmp_path / ".env").read_text()
