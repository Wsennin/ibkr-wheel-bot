#!/usr/bin/env python3
"""
Send critical alert to Telegram.
Reads message from /tmp/alert_msg.txt and sends via Telegram API.
Run inside the wheel_engine container: docker exec wheel_engine python3 /app/scripts/send_critical_alert.py
"""
import os
import json
import aiohttp
import asyncio
import sys


async def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")

    if not token or not chat_id:
        print("ERROR: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set")
        sys.exit(1)

    with open("/tmp/alert_msg.txt") as f:
        msg = f.read()

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": msg,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            body = await resp.text()
            if resp.status == 200:
                print(f"Alert sent successfully: {json.loads(body).get('result', {}).get('message_id', '?')}")
            else:
                print(f"Failed (HTTP {resp.status}): {body[:200]}")
                sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
