from scripts.fx_deploy_check import check_env, check_pair, check_pings

GOOD = {"MT5_LOGIN": "111", "MT5_PASSWORD": "pw-secret", "MT5_SERVER": "Demo",
        "MT5_TERMINAL_PATH": r"C:\MT5-A\terminal64.exe", "TELEGRAM_BOT_TOKEN": "tok-a",
        "TELEGRAM_CHAT_ID": "1", "HEALTHCHECK_URL": "https://ping/a"}
OTHER = dict(GOOD, MT5_LOGIN="222", MT5_TERMINAL_PATH=r"C:\MT5-B\terminal64.exe", TELEGRAM_BOT_TOKEN="tok-b",
             ENGINE_HEALTHCHECK_URL="https://ping/b", GOLD_HEALTHCHECK_URL="https://ping/c")


def fails(results):
    return [text for level, text in results if level == "FAIL"]


def test_separate_setup_passes():
    assert check_env("a", GOOD, exists=lambda p: True) + check_pair(GOOD, OTHER) + check_pings(GOOD, OTHER) == []


def test_catches_a_shared_account_and_terminal_however_the_path_is_written():
    other = dict(OTHER, MT5_LOGIN="111", MT5_TERMINAL_PATH='"c:/mt5-a/TERMINAL64.EXE"')
    assert len(fails(check_pair(GOOD, other))) == 2


def test_catches_linux_setting_live_money_and_a_reused_monitor_link():
    bad = dict(GOOD, MT5_RPC_HOST="127.0.0.1", MT5_TERMINAL_PATH="")
    assert len(fails(check_env("a", bad))) == 2
    assert fails(check_pair(GOOD, dict(OTHER, LIVE_TRADING="TRUE")))
    assert fails(check_pings(GOOD, dict(OTHER, GOLD_HEALTHCHECK_URL="https://ping/a")))


def test_never_prints_secrets():
    shared = dict(GOOD, ENGINE_HEALTHCHECK_URL=GOOD["HEALTHCHECK_URL"])
    text = str(check_env("a", GOOD, exists=lambda p: False) + check_pair(GOOD, shared) + check_pings(GOOD, shared))
    assert not any(s in text for s in ("pw-secret", "tok-a", "111", "https://ping"))
