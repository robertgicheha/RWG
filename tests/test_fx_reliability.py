"""Failure modes that only show up live: rollover spreads, disconnects, late bars, bad files."""
import json
import os
from types import SimpleNamespace
from datetime import timedelta

import pytest

import core.fx_trend_broker as broker_mod
from core.fx_trend_broker import BrokerUnavailable, MT5Broker, Position
from core.fx_trend_supervisor import BotSupervisor, bot_alive
from scripts.fx_watchdog import check
from tests.test_fx_trend_runner import NOW, FakeBroker, bars, runner

LATER = NOW + timedelta(minutes=10)


def state(tmp_path):
    return json.loads((tmp_path / "data/fx_trend_state.json").read_text())


def test_wide_spread_waits_then_enters_exactly_once(tmp_path):
    b = FakeBroker({"EURUSD": bars()}, spread=0.0020)
    rn = runner(tmp_path, b)
    for minute in range(3):
        assert rn.run_once(NOW + timedelta(minutes=minute))["skipped"] == "waiting"
    assert not b.opened and "last_bar" not in state(tmp_path)
    assert sum("waiting" in e["message"] for e in rn.journal.events()) == 1     # no log flood
    b.spread = 0.0001
    rn.run_once(LATER)
    assert len(b.opened) == 1
    assert rn.run_once(LATER)["skipped"] == "already_processed" and len(b.opened) == 1
    assert len(rn.journal.equity_series()) == 1                                 # one cycle per bar


def test_entry_is_dropped_when_the_window_closes(tmp_path):
    b = FakeBroker({"EURUSD": bars()}, spread=0.0020)
    rn = runner(tmp_path, b, entry_window_hours=2)
    rn.run_once(NOW)
    rn.run_once(NOW + timedelta(hours=3))
    b.spread = 0.0001
    assert rn.run_once(NOW + timedelta(hours=3, minutes=1))["skipped"] == "already_processed"
    assert not b.opened


def test_late_start_does_not_chase_the_entry(tmp_path):
    b = FakeBroker({"EURUSD": bars()})
    b.bar_age_hours = lambda pair: 20.0
    runner(tmp_path, b).run_once(NOW)
    assert not b.opened and state(tmp_path)["last_bar"]


def test_stopped_out_pair_is_not_reentered_while_retrying(tmp_path):
    data = {"EURUSD": bars(), "GBPUSD": bars(seed=2)}
    b = FakeBroker(data)
    quote = b.quote
    wide = {"GBPUSD"}
    b.quote = lambda pair: (type(quote(pair))(1.0, 1.002, 0.0001) if pair in wide else quote(pair))
    rn = runner(tmp_path, b)
    rn.run_once(NOW)
    assert [o[0] for o in b.opened] == ["EURUSD"]
    b.pos.clear()                              # the broker-side stop fires
    wide.clear()
    rn.run_once(LATER)
    assert [o[0] for o in b.opened] == ["EURUSD", "GBPUSD"]


def test_position_held_at_bar_start_and_stopped_out_stays_out(tmp_path):
    b = FakeBroker({"EURUSD": bars(), "GBPUSD": bars(seed=2)})
    b.pos.append(Position(99, "EURUSD", 1, 0.1, 1.0, 0.9))
    quote = b.quote
    b.quote = lambda pair: (type(quote(pair))(1.0, 1.002, 0.0001) if pair == "GBPUSD" else quote(pair))
    rn = runner(tmp_path, b)
    rn.run_once(NOW)
    b.pos.clear()
    rn.run_once(LATER)
    assert not b.opened


def test_exit_waits_for_the_spread_but_not_forever(tmp_path):
    b = FakeBroker({"EURUSD": bars()}, spread=0.0020)
    b.pos.append(Position(99, "EURUSD", -1, 0.1, 1.2, 1.5))        # short against an uptrend
    rn = runner(tmp_path, b, exit_spread_wait_hours=3)
    rn.run_once(NOW)
    assert not b.closed and not b.opened
    rn.run_once(NOW + timedelta(hours=4))
    assert b.closed == ["EURUSD"]


def test_failed_close_is_retried_next_poll(tmp_path):
    b = FakeBroker({"EURUSD": bars()})
    b.pos.append(Position(99, "EURUSD", -1, 0.1, 1.2, 1.5))
    real_close = b.close
    b.close = lambda pos: False
    rn = runner(tmp_path, b)
    assert rn.run_once(NOW)["retry"]
    b.close = real_close
    rn.run_once(LATER)
    assert b.closed == ["EURUSD"]


def test_waits_for_a_late_bar_then_never_trades_it_on_old_data(tmp_path):
    b = FakeBroker({"EURUSD": bars(), "GBPUSD": bars(end="2026-03-02")})
    rn = runner(tmp_path, b, pair_lag_wait_minutes=60)
    assert rn.run_once(NOW)["skipped"] == "waiting_for_pairs" and not b.opened
    rn.run_once(NOW + timedelta(hours=2))
    assert [o[0] for o in b.opened] == ["EURUSD"]


def test_new_bar_is_noticed_even_if_the_first_pair_is_late(tmp_path):
    b = FakeBroker({"EURUSD": bars(n=299, end="2026-03-02"), "GBPUSD": bars(n=299, end="2026-03-02")})
    rn = runner(tmp_path, b)
    rn.run_once(NOW - timedelta(days=1))
    b.data["GBPUSD"] = bars()
    assert rn.run_once(NOW)["skipped"] == "waiting_for_pairs"


@pytest.mark.parametrize("content", ['{"breaker_locked": "7 losses", "peak_eq', "[]", ""])
def test_unreadable_state_stops_trading_instead_of_unlocking(tmp_path, content):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/fx_trend_state.json").write_text(content)
    b = FakeBroker({"EURUSD": bars()})
    with pytest.raises(RuntimeError, match="unreadable"):
        runner(tmp_path, b).run_once(NOW)
    assert not b.opened


def test_kill_switch_still_works_with_a_corrupt_state_file(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/fx_trend_state.json").write_text("{broken")
    (tmp_path / "data/fx_trend.KILL").write_text("x")
    b = FakeBroker({"EURUSD": bars()})
    b.pos.append(Position(99, "EURUSD", 1, 0.1, 1.2, 1.1))
    runner(tmp_path, b).run_once(NOW)
    assert b.closed == ["EURUSD"]


class OfflineMT5:
    DEAL_ENTRY_IN = 0

    def positions_get(self, *a): return None
    def history_deals_get(self, *a): return None
    def last_error(self): return (-10004, "no connection")


def test_disconnect_is_never_read_as_no_positions_or_no_trades(monkeypatch):
    monkeypatch.setattr(broker_mod, "get_mt5", OfflineMT5)
    broker = MT5Broker(magic=1)
    with pytest.raises(BrokerUnavailable):
        broker.positions()
    with pytest.raises(BrokerUnavailable):
        broker.closed_trades(NOW)


def test_reused_pid_after_reboot_is_not_the_bot(tmp_path):
    pid_file = tmp_path / "bot.pid"
    pid_file.write_text(str(os.getpid()))
    assert bot_alive(os.getpid(), pid_file)
    if os.name == "nt":      # file written before this process existed = the pid was recycled
        os.utime(pid_file, (1_000_000, 1_000_000))
        assert not bot_alive(os.getpid(), pid_file)


def test_watchdog_restarts_only_a_bot_that_should_be_running(tmp_path):
    started = []
    popen = lambda cmd, **kw: started.append(cmd)
    assert "not meant" in check(tmp_path, popen)
    sup = BotSupervisor(tmp_path)
    sup.autorun_file.parent.mkdir(parents=True)
    sup.autorun_file.write_text(json.dumps({"args": []}))
    check(tmp_path, popen)
    assert len(started) == 1 and "--send-orders" not in started[0]        # keeps the same mode
    sup.pid_file.write_text(str(os.getpid()))
    assert check(tmp_path, popen) == "running" and len(started) == 1
    sup.pid_file.unlink()
    sup.stop()                                                           # deliberate stop
    check(tmp_path, popen)
    assert len(started) == 1


class SharedTerminal:
    """A terminal already logged in to `account` (0 = none)."""
    def __init__(self, account, server="Demo"):
        self.account, self.server, self.logins = account, server, []

    def initialize(self, *a, **kw): return True
    def shutdown(self): pass
    def last_error(self): return (0, "")
    def terminal_info(self): return SimpleNamespace(connected=True)

    def account_info(self):
        return SimpleNamespace(login=self.account, server=self.server) if self.account else None

    def login(self, login, **kw):
        self.logins.append(login)
        self.account = login
        return True


@pytest.mark.parametrize("account,server", [(222, "Demo"), (111, "Other-Server")])
def test_never_switches_a_terminal_away_from_another_account(monkeypatch, caplog, account, server):
    mt5 = SharedTerminal(account, server)
    monkeypatch.setattr(broker_mod, "get_mt5", lambda: mt5)
    broker = MT5Broker(magic=1, login=111, password="x", server="Demo")
    assert not broker.connect(attempts=3, wait_s=0)
    assert not broker.ensure_connected() and not broker.ensure_connected()
    assert mt5.logins == [] and broker.account_conflict
    assert sum("Not switching" in r.getMessage() for r in caplog.records) == 1       # not every poll
    mt5.account, mt5.server = 111, "Demo"                                  # switched back by hand
    assert broker.ensure_connected() and not broker.account_conflict


@pytest.mark.parametrize("account,logins", [(0, [111]), (111, [])])
def test_logs_in_only_when_the_terminal_has_no_account(monkeypatch, account, logins):
    mt5 = SharedTerminal(account)
    monkeypatch.setattr(broker_mod, "get_mt5", lambda: mt5)
    assert MT5Broker(magic=1, login=111, password="x", server="Demo").connect(attempts=1)
    assert mt5.logins == logins
