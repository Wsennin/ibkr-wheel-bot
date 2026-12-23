# Test Suite for IBKR Wheel Trading Bot

## Overview

This test suite provides comprehensive testing for the IBKR Wheel Trading Bot project, focusing on critical components.

## Test Structure

```
tests/
├── conftest.py                    # Pytest configuration and fixtures
├── unit/
│   ├── test_pnl.py               # P&L calculation tests
│   ├── test_scanner.py           # Scanner logic tests
│   └── test_utils.py             # Shared utility tests
├── integration/
│   ├── test_zero_dte.py          # 0DTE state machine tests
│   └── test_wheel.py             # Wheel engine tests
└── e2e/
    └── test_full_cycle.py        # End-to-end integration tests
```

## Test Coverage

### 1. P&L Calculations (`tests/unit/test_pnl.py`)
- **Simple expired campaign**: CSP expires worthless
- **Assigned campaign with capital gain**: CC exercised at higher strike
- **Campaign with close cost**: Profit-take BTC costs
- **Campaign with roll debits**: Defensive roll costs
- **Negative P&L scenario**: Capital loss exceeds premium
- **Active premium calculation**: Unrealized premium from active campaigns

### 2. Scanner Logic (`tests/unit/test_scanner.py`)
- **`_standard_strikes()`**: Strike filtering for $5/$2.50 increments
- **`_filter_expirations()`**: DTE range filtering (25-45 days)
- **Edge cases**: Empty lists, invalid dates, YYYYMMDD format

### 3. Shared Utilities (`tests/unit/test_utils.py`)
- **`wait_for_fill()`**: Order fill detection (status + quantity check)
- **`wait_for_greeks()`**: Timeout behavior for Greeks population
- **`create_ssl_session()`**: SSL context creation with certifi fallback
- **`build_chain_map()`**: Option chain building from IBKR

### 4. 0DTE State Machine (`tests/integration/test_zero_dte.py`)
- **State transitions**: WAITING → ENTRY → MONITORING → DONE_FOR_DAY
- **Multi-strike tracking**: Bug #38 fix (list of positions per ticker)
- **Hard exit logic**: Bug #37 fix (position cleanup on failure)
- **Reconciliation**: Bug #7, #13, #40 fixes (restart recovery)
- **P&L calculation**: Bug #25 fix (operator precedence)
- **Commission tracking**: Bug #28 fix (deduct from P&L)

### 5. Wheel Engine (`tests/integration/test_wheel.py`)
- **Circuit breaker**: 5 consecutive failures → degraded mode
- **Cash reserve calculation**: Bug #29 fix (no shrinking per iteration)

### 6. End-to-End Tests (`tests/e2e/test_full_cycle.py`)
- **Full daily cycle**: Mocked IBKR/DB for complete workflow
- **Reporting integration**: P&L queries with mocked database
- **Commission tracking**: Full commission capture flow

## Known Bugs Tested

| Bug # | Description | Test Coverage |
|-------|-------------|---------------|
| #25 | 0DTE P&L operator precedence | `test_pnl_calculation_correct_order` |
| #27 | Profit-take BTC campaign completion | `test_campaign_with_close_cost` |
| #28 | Commission tracking | `test_pnl_with_commission`, `test_commission_in_pnl` |
| #38 | Multi-strike position tracking | `test_append_new_strike`, `test_increment_same_strike` |
| #39 | DB schema unique constraint | Reconciliation tests |

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test category
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/e2e/ -v

# Run with coverage
pytest tests/ --cov=strategy --cov=reporting
```

## Mocking Strategy

- **IBKR Client**: Mocked via `mock_ibkr` fixture
- **Database**: Mocked via `mock_db` fixture with `patch("reporting.pnl.db")`
- **yfinance**: Mocked for earnings and gap checks
- **Settings**: Mocked per-test for configuration variations

## Key Patterns

1. **Async Test Support**: All async tests use `pytest-asyncio` with `@pytest.mark.asyncio`
2. **Singleton Patching**: Module-level singletons patched at import location
3. **Fixture Reuse**: Common test data in `conftest.py` fixtures
4. **Bug-Specific Tests**: Named tests reference bug numbers for traceability


