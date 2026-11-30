# FX Trend Bot

Daily FX bot for majors/crosses on MT5, with an admin dashboard.
No strategy is guaranteed to profit. Validate on a demo account first.

## Strategy and evidence (measured 2026-11-26)
Active style: `pullback` (config/fx_trend.yaml). Long when close > SMA200 and RSI(2) < 5, short
mirrored. Exit when close crosses back over SMA5, after 5 daily bars, or at the 2 x ATR stop.

Portfolio backtest, 8 configured pairs, about 18 years, 0.5% risk, modelled costs:

| | old `trend` rules | `pullback` + breakers |
|---|---|---|
| Total return | -36.1% | +7.3% |
| Per year (CAGR) | -2.2% | +0.35% |
| Max drawdown | -42.6% | -7.9% |
| Profit factor | 0.85 | 1.07 |
| Win rate | 31% | 61% |

**Do not read this as a reliable profit source.**
- With 1.0 pip slippage and double swap, the result is break-even (-0.3%).
- It was picked from 36 variants using both halves of the history, so those numbers flatter it.
- On four pairs not used in that selection (NZDUSD, EURGBP, AUDJPY, EURCHF) per-trade profit
  factor was 1.10 at stop 2 (t = 0.8: not distinguishable from zero), 0.98 at double costs.
- Doubling risk to 1% barely raised the return and about doubled the drawdown.

## Automatic retraining (`autotrain:` in the config)
Every 30 days the running bot downloads daily history and:
1. Picks one challenger from 28 candidates (pullback, band reversion, Donchian breakout, trend;
   some pullbacks with a volatility filter) using a 6-year train window.
2. Tests the challenger and the current settings on the following 2 years, at normal and higher costs.
3. Walk-forwards the whole picking method. If it lost money out-of-sample, nothing is promoted.

| Decision | Effect |
|---|---|
| `promote` | New settings apply once the bot holds no positions (entries wait until then) |
| `keep` | No change |
| `no_edge` | Current settings fail and nothing replaces them: new entries pause, exits keep running |

On a real-money account with orders on, promotion is only a proposal unless `auto_apply_live: true`.
Results: `data/fx_trend_model.json`, the dashboard events list and `fx_trend.log`.
It also retrains at the next start after the cost assumptions or gates change.
A failed run changes nothing and is retried after 24 hours. To retrain now, delete the model file
and restart (this also forgets any adopted settings). Editing `strategy:` also discards them.

**First measured run (2026-11-27, `data/fx_daily`): `keep`.**
- Current settings, 2024-11-25 to 2026-11-25: +4.3%, max drawdown -2.1%, PF 1.58, 86 trades.
  This period is not truly unseen for them: they were chosen using all history.
- Walk-forward of the picking method: **-23.0%**, PF 0.69, 3 of 13 years profitable.
  Choosing recent winners has not worked, so promotion is currently blocked. It stays blocked
  while this number is not positive. Passing the gates would still not promise profit.

## Order timing at the daily rollover
The bot acts when a new daily bar opens, which is when spreads are widest. M1 history on
FusionMarkets-Demo (22 days to 2026-11-30), first hour vs later, median pips: EURJPY 11-14 vs
under 0.5; GBPJPY 4-5 vs under 0.6. USDCAD and USDCHF reach 6-13 at the 90th percentile.

| Situation | What happens |
|---|---|
| Spread above `max_spread_pips`, or no quote, on an entry | Retried every poll until `entry_window_hours` (12) after the daily open |
| Same, on a signal exit | Waits up to `exit_spread_wait_hours` (3), then closes anyway. New entries wait for exits |
| Bot starts more than `entry_window_hours` after the daily open | No entries for that bar. Exits still run |
| Some pairs have no new daily bar yet | Waits `pair_lag_wait_minutes` (120). A pair still late gets no entry |
| Order rejected | Retried on the next poll; entries stop at the entry window |

The backtest fills at the daily open, so live fills are later than modelled. The Costs report
shows the price movement since the open.

## Staying up
- MT5 offline: nothing is sent, the bot reconnects by itself, and stops stay at the broker.
- A failed MT5 request is an error, never "no positions" or "no trades".
- An unreadable state file stops trading (the kill switch still works), because the file holds
  the breaker lock. Repair or restore it; deleting it clears the lock and starting capital.
- Restart after a crash or reboot (optional, Windows):
  `powershell -ExecutionPolicy Bypass -File scripts\install_fx_watchdog.ps1` (`-Remove` to undo).
  It only restarts a bot that was not stopped on purpose, with the same flags. It needs you logged
  on. Start the bot once after installing this version so it records those flags.
- The PC must stay awake: disable sleep and hibernate (on battery too), or use an always-on VPS.
- The loss limits use whole-account equity. Give this bot its own account.
- With a second bot on the same machine, each also needs its own MT5 installation (its own folder
  and `MT5_TERMINAL_PATH`). This bot logs in only a terminal that has no account. It never switches
  one that is on a different account: it sends nothing and reports why. When moving to a new
  account, log its terminal in by hand.
- Before starting on a new machine: `python scripts/fx_deploy_check.py`, adding
  `--other <folder of the second bot>` if there is one. It reads the `.env` files only.

## Alerts
Both are optional and set in `.env`. Restart the bot after changing them.

**Telegram** (trades, halts, errors the running bot can see)
1. In Telegram, message `@BotFather`, send `/newbot`, and put the token in `TELEGRAM_BOT_TOKEN`.
2. Open your new bot and send it any message (a bot cannot message you first).
3. `python scripts/fx_alerts_setup.py --find-chat-id`, then put the id in `TELEGRAM_CHAT_ID`.

**Outside heartbeat** (VPS down, bot dead or hung, MT5 offline)
1. Create a check at a monitor such as healthchecks.io: period 5 minutes, grace 10 minutes.
2. In the monitor, connect a notification channel (email or its Telegram integration).
3. Put the check's ping URL in `HEALTHCHECK_URL`.

The bot pings once per poll, except after a failed cycle, with MT5 offline, or when MT5 blocks
orders (that last one is only checked while a new daily bar is waiting to be processed). The ping
carries no account data. Stopping the bot on purpose also stops the pings, so pause the check
first. A ping does not mean the bot is profitable or that every order succeeded.

**Test:** `python scripts/fx_alerts_setup.py --test`

Telegram messages that differ only in numbers are sent at most once an hour (closed trades are
always sent), so retries do not flood your phone. The full record is in the log and dashboard.

## Circuit breakers (`risk:` in the config)
- Every order carries a stop-loss. Gaps and slippage can make a loss larger than planned.
- 4 losses in a row: 5-day pause, then half risk until a win.
- 7 losses in a row, or 8% below peak equity: entries LOCK until
  `python scripts/run_fx_trend_bot.py --reset-breaker`. Exits and stops keep working.
- Streak guard: an entry is refused if losing it plus all open positions would exceed 7.
  So 8 in a row cannot happen without a reset. A reset starts a new count, so a loss right
  after one can be the 8th in a row in the account history.
- Breakers count closed trades, so they never trigger in dry-run (nothing closes there).
- The daily, weekly and drawdown limits use whole-account equity, including other bots' trades.
- Stale prices (older than 5 days), unreadable equity or missing data for a held pair: no action.

## Files
| File | Role |
|---|---|
| `strategy/fx_trend.py` | Pure strategy functions (signals, stops, sizing) |
| `strategy/fx_trend_backtest.py` | Portfolio backtest with costs, risk gates, Monte Carlo |
| `strategy/fx_autotrain.py` | Retraining and champion/challenger gates (pure) |
| `core/fx_trend_autotrain.py` | Schedules retraining in the live bot and applies the decision |
| `core/fx_trend_runner.py` | Live decision cycle (idempotent, once per closed daily bar) |
| `core/fx_trend_broker.py` | MT5 adapter (own magic number only) |
| `core/fx_trend_journal.py` | SQLite journal: cycles, signals, events, trades |
| `core/fx_trend_analytics.py` | Performance + predictive analytics |
| `core/fx_trend_supervisor.py` | Start / stop / restart / flatten the bot process |
| `scripts/fx_watchdog.py` + `install_fx_watchdog.ps1` | Restart the bot after a crash or reboot |
| `core/fx_alerts.py` + `scripts/fx_alerts_setup.py` | Telegram alerts, outside heartbeat, setup test |
| `dashboard/fx_admin.py` + `templates/fx_admin.html` | Admin dashboard |
| `config/fx_trend.yaml` | All settings |

## Workflow
1. `python scripts/run_fx_trend_backtest.py --csv-dir <dir> --holdout-start 2022-01-01` (or `--mt5`).
   Writes `data/fx_trend_backtest.json` (shown on the dashboard).
2. Set `FX_ADMIN_TOKEN` in `.env`, then `python -m dashboard.fx_admin` -> http://127.0.0.1:8090
   (binds to localhost; use an SSH tunnel or a TLS reverse proxy for remote access).
3. Start the bot from the dashboard's Control tab (dry-run), or:
   `python scripts/run_fx_trend_bot.py` (dry-run) / `--send-orders` (demo accounts only).
4. After 2-3 months of demo results that match the backtest, consider live:
   `--send-orders --allow-live --i-understand-the-risk` (CLI only; the dashboard cannot do this).

## Real costs vs the backtest (dashboard: Costs tab)
The running bot rewrites `data/fx_trend_costs.md` and `.json` every hour. By hand (read-only):
`python scripts/fx_cost_report.py`, add `--backtest` to rerun the backtest with measured costs
(the hourly refresh drops that section again).

| Cost | Source | Backtest assumes | Judged after |
|---|---|---|---|
| Spread + slippage | fill vs the quote recorded when the order was sent | table spread / 2 + 0.3 pip | 30 fills |
| Stop-loss fills | fill vs the stop level in the deal comment | table spread / 2 + 0.3 pip | 10 fills |
| Commission and fees | MT5 deal history | `costs.commission_pips` (0.29 per fill) | 5 fills |
| Overnight swap | MT5 deal history and open positions | 0.3 bps per night | 100 position-nights |

Orders sent before quote recording existed have no spread/slippage figure. The retrainer still
uses the assumed costs; the report does not change them.

## Control files (in `data/`)
`fx_trend.STOP` graceful exit, positions stay open. `fx_trend.KILL` flatten this bot's positions, then exit
(stays until cleared). Logs: `data/logs/fx_trend.log`, `fx_trend_errors.log`, `fx_trend_console.log`.

## Tests
`pytest`

## Validating the strategy honestly
1. Export real history from the broker you will trade:
   `python scripts/export_mt5_history.py --out data/fx_daily --bars 5000`
2. Backtest with a holdout and walk-forward:
   `python scripts/run_fx_trend_backtest.py --csv-dir data/fx_daily --holdout-start 2022-01-01 --walk-forward`
   - **Holdout:** look at it once; re-tuning afterwards makes it in-sample.
   - **Walk-forward:** re-optimises on 4 years, tests on the next unseen year, rolling. Read the
     out-of-sample numbers, the *efficiency* (OOS/in-sample Sharpe; below ~0.5 = curve-fitting) and
     *parameter stability* (a winner that changes every fold means no real edge).
   - It compares the baseline grid against one with the whipsaw filters on the same folds.
The backtest script reads the strategy and risk settings from `config/fx_trend.yaml`.

3. Only if the filters win out-of-sample, enable them in `config/fx_trend.yaml`
   (`min_entry_strength_atr`, `cooldown_days`). They are OFF by default.

## One source of truth for risk rules
`strategy/fx_risk.py` holds the entry gates (max positions, per-currency exposure cap, daily/weekly
loss halts, cooldown). The backtest and the live runner both call it, so they cannot drift apart.
