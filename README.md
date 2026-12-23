# IBKR Wheel Bot

An automated options **wheel strategy** bot for Interactive Brokers. It sells
cash-secured puts on individual stocks, takes assignment when it happens, and
sells covered calls on the shares. It runs in Docker during US market hours and
is designed for a **cash account**.

> **Risk warning.** This is an educational project configured for paper trading.
> Options can lose a lot of money, and software that trades has bugs. It is not
> financial advice. Nothing here has been shown to be profitable.

## Features

- Cash-secured puts and covered calls chosen by delta and days to expiry
- Daily S&P 500 screener with price, volume, spread and sector limits
- A hard capital budget, with a cap per position
- Profit taking, and rolling near expiry only for a net credit
- Earnings blackout and ex-dividend protection
- Reconciliation of the database against IBKR, with IBKR as the source of truth
- Telegram alerts and commands, plus end-of-day reports
- Daily Postgres backups with tiered retention
- A backtester and a bounded parameter optimizer

Two same-day-expiry (0DTE) engines are also included. They are **off by
default** because they showed a negative edge in paper trading. They are kept
for reference.

## Quick start

You need Docker with Compose and an IBKR **paper** account. Telegram is optional.

```bash
git clone https://github.com/Wsennin/ibkr-wheel-bot.git
cd ibkr-wheel-bot
cp .env.example .env              # then fill in your values
cp jts.ini.example jts.ini        # the Gateway container needs this file
docker compose up --build
```

`docker-compose.yml` sets `TRADING_MODE=paper`. Read the code and run it on
paper for a good while before you consider changing that.

### Screener

The bot trades the tickers in that day's screener output. If there is none, it
uses `WATCHLIST`. Run the screener before the market opens, for example from
cron:

```bash
docker compose exec python-bot python -m strategy.ticker_screener
```

## Configuration

Settings come from `.env`; `config.py` lists them all.

| Variable | Default | Meaning |
|---|---|---|
| `WHEEL_MAX_CAPITAL` | 50000 | Most the wheel may commit, in dollars |
| `WHEEL_MAX_POSITION_PCT` | 0.25 | Largest share of that for one position |
| `SANDBOX_MODE` | true | Start sell orders at the bid, for paper fills |
| `ZERO_DTE_ENABLED` | false | Run the 0DTE engines |
| `LOCAL_TIMEZONE` | America/New_York | Timezone for logs and messages |

**Parameters in `self_improving/params_schema.json` override `.env` at
startup**, including `WHEEL_MAX_POSITION_PCT`. Change tunable strategy values
there. `WHEEL_MAX_CAPITAL` is deliberately left out of that file so the
optimizer can never raise it.

## Telegram commands

`/positions`, `/status`, `/pnl`, `/performance`, `/budget`, `/help`. The bot
only answers the configured chat ID.

## Layout

```
main.py             startup, engine loops, shutdown
config.py           settings
strategy/           wheel and 0DTE engines, scanners, orders, rolls, reconciliation
ibkr/               IB Gateway connection and error handling
reporting/          P&L, performance, exposure, end-of-day report
self_improving/     bounded parameter store and optimizer
backtest/           simulators and data collection
db/                 schema and connection pool
backup/             scheduled pg_dump with retention
tests/              unit, integration and end-to-end tests
```

See [STRATEGY.md](STRATEGY.md) for the trading rules.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/ -v
```

IBKR and Postgres are mocked. Some backtest tests download market data.

## License

[MIT](LICENSE). See [SECURITY.md](SECURITY.md) for reporting vulnerabilities.
