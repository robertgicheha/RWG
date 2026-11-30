import pytest

import core.fx_alerts as alerts
from scripts.fx_alerts_setup import chats

TOKEN = "123456:SECRET-token"


class Reply:
    def __init__(self, body=None, status=200):
        self.body, self.status_code, self.ok = body or {"ok": True, "result": {}}, status, status < 400

    def json(self):
        return self.body


@pytest.fixture
def posts(monkeypatch):
    sent = []
    monkeypatch.setattr(alerts.requests, "post", lambda url, data, timeout: (sent.append(data["text"]), Reply())[1])
    return sent


def test_repeats_are_throttled_but_trades_and_new_problems_are_not(posts):
    t = [0.0]
    notify = alerts.make_notifier(TOKEN, "1", clock=lambda: t[0])
    notify("OPEN EURUSD LONG 0.02 lots @~1.09628")
    notify("OPEN EURUSD LONG 0.02 lots @~1.09640")        # same retry, new price
    notify("OPEN GBPUSD LONG 0.02 lots @~1.30969")
    notify("TRADE CLOSED EURUSD SELL net +9.12")
    notify("TRADE CLOSED EURUSD SELL net +4.00")
    assert len(posts) == 4
    t[0] = 3601
    notify("OPEN EURUSD LONG 0.02 lots @~1.09650")
    assert len(posts) == 5


def test_not_configured_sends_nothing(posts):
    alerts.make_notifier("", "")("hello")
    assert not posts


def test_refusal_is_logged_and_the_next_try_is_not_suppressed(monkeypatch, caplog):
    calls = []

    def refuse(url, data, timeout):
        calls.append(1)
        return Reply({"ok": False, "error_code": 401, "description": "Unauthorized"}, 401)

    monkeypatch.setattr(alerts.requests, "post", refuse)
    notify = alerts.make_notifier(TOKEN, "1")
    notify("halt")
    notify("halt")
    assert len(calls) == 2 and "Unauthorized" in caplog.text and TOKEN not in caplog.text


def test_network_error_never_raises_or_leaks_secrets(monkeypatch, caplog):
    def boom(url, *a, **k):
        raise ConnectionError(f"failed to reach {url}")

    monkeypatch.setattr(alerts.requests, "post", boom)
    monkeypatch.setattr(alerts.requests, "get", boom)
    alerts.make_notifier(TOKEN, "1")("halt")
    beat = alerts.make_heartbeat("https://monitor.example/SECRET-ping")
    beat(None)
    beat(None)
    assert "SECRET" not in caplog.text
    assert sum("heartbeat ping failed" in m for m in caplog.messages) == 1


def test_heartbeat_goes_silent_when_unhealthy(monkeypatch):
    pings = []
    monkeypatch.setattr(alerts.requests, "get", lambda url, timeout: (pings.append(url), Reply())[1])
    beat = alerts.make_heartbeat("https://monitor.example/x")
    for state in (None, "already_processed", "waiting"):
        beat(state)
    for state in alerts.UNHEALTHY:
        beat(state)
    assert len(pings) == 3
    alerts.make_heartbeat("")(None)
    assert len(pings) == 3


def test_chat_ids_are_read_from_updates():
    updates = [{"message": {"chat": {"id": 42, "first_name": "Sam"}}}, {"edited_message": {}}]
    assert chats(updates) == {42: "Sam"}
