"""
Centralized logging configuration via dictConfig.

File-based rotating logs (10 MB / 5 backups each) plus stdout.
Components use hierarchical logger names for automatic routing.
Timestamps use the LOCAL_TIMEZONE setting (default America/New_York).

Loggers:
  system                — startup, shutdown, health checks, unhandled errors
  wheel.*               — wheel strategy, scanner, monitor, roll, earnings
  zero_dte.*            — 0DTE strategy, scanner
  portfolio_snapshot    — daily IBKR portfolio dump before trading starts
  trade                 — structured JSON trade events (orders.fill, position.expire, etc.)
  reporting             — EOD reports, P&L, local reports
  telegram              — notifications, command handler
"""

import logging
import os
from datetime import datetime
from logging.config import dictConfig
from zoneinfo import ZoneInfo

from config import settings

LOCAL_TZ = ZoneInfo(settings.local_timezone)

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)


class LocalFormatter(logging.Formatter):
    """Formatter that renders %(asctime)s in the configured local timezone."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        dt = datetime.fromtimestamp(record.created, tz=LOCAL_TZ)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.isoformat()


PLAIN_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
JSON_FMT  = '{"ts":"%(asctime)s","level":"%(levelname)s","component":"%(name)s","message":%(message)s}'
DATE_FMT  = "%Y-%m-%d %H:%M:%S"

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "plain": {
            "()": "logging_config.LocalFormatter",
            "format": PLAIN_FMT,
            "datefmt": DATE_FMT,
        },
        "json": {
            "()": "logging_config.LocalFormatter",
            "format": JSON_FMT,
            "datefmt": DATE_FMT,
        },
    },
    "handlers": {
        "stdout": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "plain",
        },
        "file_system": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "plain",
            "filename": os.path.join(LOG_DIR, "system.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
        },
        "file_wheel": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "plain",
            "filename": os.path.join(LOG_DIR, "wheel.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
        },
        "file_zero_dte": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "plain",
            "filename": os.path.join(LOG_DIR, "zero_dte.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
        },
        "file_zero_dte_cc": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "plain",
            "filename": os.path.join(LOG_DIR, "zero_dte_cc.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
        },
        "file_trade": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "json",
            "filename": os.path.join(LOG_DIR, "trades.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
        },
        "file_reporting": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "plain",
            "filename": os.path.join(LOG_DIR, "reporting.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 3,
        },
        "file_telegram": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "plain",
            "filename": os.path.join(LOG_DIR, "telegram.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 3,
        },
        "file_portfolio_snapshot": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "json",
            "filename": os.path.join(LOG_DIR, "portfolio_snapshot.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
        },
    },
    "loggers": {
        "system": {
            "handlers": ["stdout", "file_system"],
            "level": "INFO",
            "propagate": False,
        },
        "wheel": {
            "handlers": ["stdout", "file_wheel"],
            "level": "INFO",
            "propagate": False,
        },
        "zero_dte": {
            "handlers": ["stdout", "file_zero_dte"],
            "level": "INFO",
            "propagate": False,
        },
        "zero_dte.cc": {
            "handlers": ["stdout", "file_zero_dte_cc"],
            "level": "INFO",
            "propagate": False,
        },
        "trade": {
            "handlers": ["file_trade"],
            "level": "INFO",
            "propagate": False,
        },
        "portfolio_snapshot": {
            "handlers": ["stdout", "file_portfolio_snapshot"],
            "level": "INFO",
            "propagate": False,
        },
        "reporting": {
            "handlers": ["stdout", "file_reporting"],
            "level": "INFO",
            "propagate": False,
        },
        "telegram": {
            "handlers": ["stdout", "file_telegram"],
            "level": "INFO",
            "propagate": False,
        },
    },
}


def configure_logging() -> None:
    """Apply the centralized logging configuration."""
    dictConfig(LOGGING_CONFIG)
