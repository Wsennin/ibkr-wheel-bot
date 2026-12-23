"""
Market hours utility.

Determines if US equity options markets are currently open.
Regular trading hours: 9:30 AM - 4:00 PM Eastern, Mon-Fri.
"""

import logging
from datetime import datetime, time, date
from zoneinfo import ZoneInfo

logger = logging.getLogger("wheel.market_hours")

EASTERN = ZoneInfo("America/New_York")

MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

# US market holidays for 2025-2026 (update annually)
US_HOLIDAYS = {
    # 2025
    date(2025, 1, 1),    # New Year's Day
    date(2025, 1, 20),   # MLK Day
    date(2025, 2, 17),   # Presidents' Day
    date(2025, 4, 18),   # Good Friday
    date(2025, 5, 26),   # Memorial Day
    date(2025, 6, 19),   # Juneteenth
    date(2025, 7, 4),    # Independence Day
    date(2025, 9, 1),    # Labor Day
    date(2025, 11, 27),  # Thanksgiving
    date(2025, 12, 25),  # Christmas
    # 2026
    date(2026, 1, 1),    # New Year's Day
    date(2026, 1, 19),   # MLK Day
    date(2026, 2, 16),   # Presidents' Day
    date(2026, 4, 3),    # Good Friday
    date(2026, 5, 25),   # Memorial Day
    date(2026, 6, 19),   # Juneteenth
    date(2026, 7, 3),    # Independence Day (observed)
    date(2026, 9, 7),    # Labor Day
    date(2026, 11, 26),  # Thanksgiving
    date(2026, 12, 25),  # Christmas
}


def is_market_open(now: datetime | None = None) -> bool:
    """Check if the US equity options market is currently open."""
    if now is None:
        now = datetime.now(EASTERN)

    # Weekend check
    if now.weekday() >= 5:
        return False

    # Holiday check
    if now.date() in US_HOLIDAYS:
        return False

    # Hours check
    current_time = now.time()
    return MARKET_OPEN <= current_time <= MARKET_CLOSE


def is_weekend_or_holiday(now: datetime | None = None) -> bool:
    """Check if today is a weekend or US holiday (regardless of time)."""
    if now is None:
        now = datetime.now(EASTERN)
    return now.weekday() >= 5 or now.date() in US_HOLIDAYS


def time_until_market_open(now: datetime | None = None) -> int:
    """
    Returns seconds until market opens.
    Returns 0 if market is currently open.

    Accepts an optional 'now' parameter to avoid repeated datetime.now() calls
    when multiple time-sensitive checks are performed in sequence.
    """
    if now is None:
        now = datetime.now(EASTERN)

    if is_market_open(now):
        return 0

    today = now.date()

    # Find the next trading day
    next_open = datetime.combine(today, MARKET_OPEN, tzinfo=EASTERN)

    if now.time() > MARKET_CLOSE or today.weekday() >= 5 or today in US_HOLIDAYS:
        # Move to next weekday
        days_ahead = 1
        candidate = today
        while True:
            candidate = date.fromordinal(today.toordinal() + days_ahead)
            if candidate.weekday() < 5 and candidate not in US_HOLIDAYS:
                break
            days_ahead += 1
        next_open = datetime.combine(candidate, MARKET_OPEN, tzinfo=EASTERN)

    elif now.time() < MARKET_OPEN:
        next_open = datetime.combine(today, MARKET_OPEN, tzinfo=EASTERN)

    diff = (next_open - now).total_seconds()
    return max(0, int(diff))


def next_trading_day(from_date: date | None = None) -> date:
    """
    Return the next trading day after from_date (defaults to today).
    Skips weekends and US holidays.
    """
    if from_date is None:
        from_date = datetime.now(EASTERN).date()
    candidate = from_date
    while True:
        candidate = date.fromordinal(candidate.toordinal() + 1)
        if candidate.weekday() < 5 and candidate not in US_HOLIDAYS:
            return candidate
