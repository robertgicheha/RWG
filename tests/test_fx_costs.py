from datetime import datetime, timezone

import pytest

from core import fx_cost_report
from core.fx_trend_journal import Journal
from strategy.fx_costs import MIN_FILLS, build_report, measured_model, to_markdown
from strategy.fx_trend_backtest import BtConfig
from tests.test_fx_trend_runner import NOW, FakeBroker, bars, runner

T0 = int(datetime(2026, 3, 2, 12, tzinfo=timezone.utc).timestamp())
DAY = 86400


def fill(order=1, side=1, price=1.10010, entry=True, stop=False, pid=1, time=T0,
         commission=-0.50, swap=0.0, comment=""):
    return {"order": order, "position_id": pid, "pair": "EURUSD", "side": side, "is_entry": entry,
            "is_stop": stop, "volume": 0.1, "price": price, "pip": 0.0001, "notional": 11_000.0,
            "commission": commission, "swap": swap, "fee": 0.0, "time": time, "comment": comment}


def quote(order=1, bid=1.10000, ask=1.10010):
    return {"order": order, "bid": bid, "ask": ask, "day_open": 1.09990}


@pytest.mark.parametrize("side, price", [(1, 1.10010), (-1, 1.10000)])
def test_price_cost_is_positive_when_paying_the_spread(side, price):
    r = build_report([fill(side=side, price=price)], [quote()], [])
    assert r["fills"][0]["price_cost_pips"] == pytest.approx(0.5)
    assert r["fills"][0]["spread_pips"] == pytest.approx(1.0)
    assert r["fills"][0]["since_day_open_pips"] == pytest.approx(side * 1.0)


def test_unrecorded_order_is_not_given_a_made_up_price_cost():
    r = build_report([fill()], [], [])
    assert r["fills"][0]["price_cost_pips"] is None
    assert r["components"][0]["status"] == "no data"


@pytest.mark.parametrize("side, price", [(-1, 1.08980), (1, 1.09020)])
def test_stop_fill_worse_than_level_is_a_cost(side, price):
    f = fill(side=side, price=price, entry=False, stop=True, comment="[sl 1.09000]")
    assert build_report([f], [], [])["fills"][0]["past_stop_pips"] == pytest.approx(2.0)


def test_commission_is_reported_as_higher_than_the_zero_assumed():
    r = build_report([fill(order=i, pid=i) for i in range(6)], [], [])
    c = r["components"][2]
    assert c["status"] == "higher than assumed" and c["actual_money"] == 3.0 and c["assumed_money"] == 0


def test_swap_uses_calendar_nights_for_closed_and_open_positions():
    closed = [fill(order=1, time=T0), fill(order=2, side=-1, entry=False, time=T0 + 2 * DAY, swap=-0.66)]
    still_open = fill(order=3, pid=2)
    r = build_report(closed + [still_open], [], [{"position_id": 2, "swap": -0.33, "notional": 11_000.0,
                                                  "time": T0}], server_now=T0 + DAY)
    c = r["components"][3]
    assert c["n"] == 3 and c["actual"] == pytest.approx(0.99 / 33_000 * 1e4, abs=1e-3)
    assert c["status"] == "too little data"


def test_measured_costs_only_replace_assumptions_with_enough_data():
    thin = measured_model(build_report([fill()], [quote()], []))
    assert thin[0] == BtConfig() and not thin[1]
    n = MIN_FILLS
    ids = range(1, n + 1)
    r = build_report([fill(order=i, pid=i) for i in ids], [quote(i) for i in ids], [])
    model, used = measured_model(r)
    commission_pips = 0.5 / 11_000 / (0.0001 / 1.10010)
    # measured price cost (0.5 pip) minus the table's half spread (0.4)
    assert model.slippage_pips == pytest.approx(0.1, abs=2e-3)
    assert model.commission_pips == pytest.approx(commission_pips, abs=2e-3)
    assert len(used) == 2


def test_empty_account_renders():
    assert "Not enough data" in to_markdown(build_report([], [], []))


def test_runner_writes_the_report_and_records_quotes(tmp_path):
    b = FakeBroker({"EURUSD": bars()})
    b.on_execution = None
    b.cost_data = lambda since: {"fills": [fill()], "open_positions": [], "server_now": T0}
    rn = runner(tmp_path, b)
    b.on_execution({**quote(), "pair": "EURUSD", "side": 1, "kind": "open"})
    rn.tick(NOW)
    assert (tmp_path / fx_cost_report.MD_FILE).exists()
    assert rn.journal.executions()[0]["order"] == 1
    saved = Journal(rn.journal.path).executions()
    assert build_report([fill()], saved, [])["components"][0]["n"] == 1


def test_a_failing_report_does_not_stop_the_cycle(tmp_path):
    b = FakeBroker({"EURUSD": bars()})

    def broken(since):
        raise RuntimeError("history unavailable")

    b.cost_data = broken
    assert "equity" in runner(tmp_path, b).tick(NOW)


def test_backtest_charges_commission_on_both_sides():
    from strategy.fx_trend import TrendParams
    from strategy.fx_trend_backtest import run_backtest
    frames = {"EURUSD": bars()}
    free = run_backtest(frames, TrendParams(), BtConfig())["trades"]
    paid = run_backtest(frames, TrendParams(), BtConfig(commission_pips=1.0))["trades"]
    assert free and len(free) == len(paid)
    a, b = free[0], paid[0]                       # same first trade, same size
    expected = b.notional * 0.0001 * (1 / b.entry + 1 / b.exit)
    assert a.pnl - b.pnl == pytest.approx(expected)


def test_report_compares_commission_with_the_configured_assumption():
    pips = 0.5 / 11_000 / (0.0001 / 1.10010)
    r = build_report([fill(order=i, pid=i) for i in range(1, 7)], [], [], BtConfig(commission_pips=pips))
    assert r["components"][2]["status"] == "in line"
