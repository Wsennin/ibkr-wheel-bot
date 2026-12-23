"""
Telegram notification module.

Sends real-time alerts to a private Telegram chat for trade executions,
rejections, state changes, and critical errors. Silent no-op if
TELEGRAM_BOT_TOKEN is not configured.
"""

import asyncio
import html as html_mod
import logging
from enum import Enum

import aiohttp

from config import settings
from strategy.utils import create_ssl_session

logger = logging.getLogger("telegram")


class AlertLevel(str, Enum):
    INFO = "INFO"
    TRADE = "TRADE"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


_EMOJI_MAP = {
    AlertLevel.INFO: "\u2139\ufe0f",       # ℹ️
    AlertLevel.TRADE: "\u2705",             # ✅
    AlertLevel.WARNING: "\u26a0\ufe0f",     # ⚠️
    AlertLevel.CRITICAL: "\U0001f534",      # 🔴
}

_TELEGRAM_API_URL = "https://api.telegram.org/bot{token}/sendMessage"


class TelegramNotifier:
    """Async Telegram bot notifier. Fire-and-forget style."""

    def __init__(self) -> None:
        self._session: aiohttp.ClientSession | None = None
        self._enabled = bool(settings.telegram_bot_token and settings.telegram_chat_id)
        if not self._enabled:
            logger.info("Telegram notifications DISABLED (no token/chat_id configured).")
        else:
            logger.info("Telegram notifications ENABLED.")

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = await create_ssl_session()
        return self._session

    async def notify(self, message: str, level: AlertLevel = AlertLevel.INFO) -> None:
        """
        Send a notification to Telegram.
        Failures are logged but never crash the bot.
        """
        if not self._enabled:
            return

        emoji = _EMOJI_MAP.get(level, "")
        text = f"{emoji} {html_mod.escape(message)}"

        try:
            session = await self._get_session()
            url = _TELEGRAM_API_URL.format(token=settings.telegram_bot_token)
            payload = {
                "chat_id": settings.telegram_chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.warning("Telegram send failed (HTTP %d): %s", resp.status, body[:200])
                else:
                    logger.info("Telegram sent: %s", text[:80])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Telegram notify error: %s", exc)

    async def close(self) -> None:
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()


# Singleton instance
notifier = TelegramNotifier()


async def notify(message: str, level: AlertLevel | str = AlertLevel.INFO) -> None:
    """Convenience function for sending notifications."""
    if isinstance(level, str):
        level = AlertLevel(level)
    await notifier.notify(message, level)
