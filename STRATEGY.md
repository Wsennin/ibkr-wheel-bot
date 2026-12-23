# Strategy reference

Values below are the shipped defaults. Tunable ones live in
`self_improving/params_schema.json`, which overrides `config.py` at startup.

## Wheel

The engine runs every 5 minutes while the market is open:

1. Check open positions for expiry, assignment and mismatches with IBKR.
2. Take profits and roll positions close to expiry.
3. Record a portfolio snapshot.
4. Sell covered calls on assigned shares.
5. Sell cash-secured puts on eligible tickers.

### Entries

| Rule | Cash-secured put | Covered call |
|---|---|---|
| Days to expiry | 25–45 | 25–45 |
| Target delta | 0.27 | 0.20 |
| Strike range | 93–100% of the share price | Above both share price and cost basis, up to 107% of the share price |

Puts must also pass a maximum bid-ask spread (10% of mid), a minimum open
interest (100) and a delta tolerance around the target. Candidates are ranked by
annualized premium on collateral, best first. Tickers with earnings in the next
21 days are skipped.

### Capital budget

Open put collateral plus assigned stock at gross cost may not exceed
`WHEEL_MAX_CAPITAL`. One put may use at most 25% of it. Settled cash is a
separate limit, and a trade must satisfy both.

### Exits

| Condition | Action |
|---|---|
| Premium has decayed by 40% | Buy to close |
| Fewer than 7 days to expiry | Roll, if it earns a net credit |
| In-the-money call before ex-dividend | Buy to close |

### Breakeven after assignment

```
net cost basis = strike − (premiums − roll debits − commissions) / shares
```

### ETFs

SPY, QQQ and IWM are always excluded from the wheel, whether or not the 0DTE
engines are on.

## 0DTE engines (off by default)

These sell same-day puts on SPY, QQQ and IWM, and covered calls on any shares
assigned. They showed a negative edge in paper trading.

```
WAITING → ENTRY → MONITORING → DONE_FOR_DAY
   ├→ RESTRICTED  (overnight gap too large)
   └→ SKIPPED     (no usable option chain)
```

All positions are force-closed at 15:45 ET, using a market order if limit orders
do not fill. A watchdog restarts an engine that stops making progress, up to
three times per trading day.

## P&L attribution

Profit and loss stays with the engine that took the original risk, even when
shares pass from one engine to another. Assigned 0DTE puts are repriced against
the real closing price, because a put assigned in the money otherwise looks like
a full-premium win.

## Known limits

- Several parameters are defined but not enforced by the engines, including the
  daily and weekly loss limits, maximum drawdown and margin caps. Do not rely on
  them.
- The bot cannot sell stock. Closing a share position is a manual action.
- The backtester prices options with Black-Scholes using VIX-based volatility.
  It does not model spreads or fills, so use it to compare settings, not to
  forecast returns.
