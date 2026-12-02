"""Bounded Telegram paper pilot. No training, briefings or exchange accounts."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes

from src.bot.paper import (
    paper_callback,
    paper_exit_job,
    paper_scan_command,
    paper_scan_job,
    paper_status_command,
    parse_symbols,
)
from src.paper import PaperBook

MAX_SECONDS = 86_400
PILOT_USERNAME = "hustlertrade_bot"


@dataclass(frozen=True)
class Pilot:
    token: str = field(repr=False)
    owner: int
    expires_at: int
    database: Path
    symbols: tuple[str, ...]

    @classmethod
    def from_env(cls, now: int) -> Pilot:
        token = os.environ.get("PILOT_TELEGRAM_TOKEN", "")
        owner = int(os.environ.get("PILOT_TELEGRAM_OWNER", "0"))
        expires_at = int(os.environ.get("PILOT_EXPIRES_UTC", "0"))
        if not token or owner <= 0 or not 0 < expires_at - now <= MAX_SECONDS:
            raise ValueError("missing pilot secret, private owner or valid expiry")
        db = Path(os.environ.get("PILOT_DB", "/tmp/alpharadar-paper.db"))
        symbols = parse_symbols(os.environ.get("PILOT_SYMBOLS", "TAO,PENDLE,SOL,AAVE"))
        return cls(token, owner, expires_at, db, symbols)


def build(config: Pilot) -> Application:
    async def start(app: Application) -> None:
        if app.bot.username.casefold() != PILOT_USERNAME:
            raise ValueError("unexpected Telegram bot identity")
        chat = await app.bot.get_chat(config.owner)
        if chat.type != "private" or chat.id != config.owner:
            raise ValueError("unexpected Telegram destination")
        queue = app.job_queue
        if queue is None:
            raise RuntimeError("Telegram job queue unavailable")
        config.database.parent.mkdir(parents=True, exist_ok=True)
        ledger = PaperBook(str(config.database))
        await asyncio.to_thread(ledger.initialize)
        app.bot_data.update(
            paper_book=ledger, paper_owner_id=config.owner, paper_symbols=config.symbols
        )
        remaining = config.expires_at - time.time()
        if remaining <= 0:
            raise ValueError("pilot expired before polling started")
        queue.run_once(stop_pilot, remaining, name="paper_pilot_expiry")
        queue.run_repeating(paper_scan_job, interval=300, first=30, name="paper_scan")
        queue.run_repeating(paper_exit_job, interval=60, first=60, name="paper_exit")
        await app.bot.send_message(
            chat_id=config.owner, text="Alpha Radar Bath pilot started. Paper only."
        )

    app = Application.builder().token(config.token).post_init(start).build()
    app.add_handler(CommandHandler("paper_scan", paper_scan_command))
    app.add_handler(CommandHandler("paper_status", paper_status_command))
    app.add_handler(CallbackQueryHandler(paper_callback, pattern=r"^paper:"))
    return app


async def stop_pilot(context: ContextTypes.DEFAULT_TYPE) -> None:
    context.application.stop_running()


def main() -> None:
    # HTTP request/exception logs may contain the bot credential in the URL.
    logging.disable(logging.CRITICAL)
    try:
        app = build(Pilot.from_env(int(time.time())))
        app.run_polling(allowed_updates=["message", "callback_query"], bootstrap_retries=0)
    except Exception as exc:
        raise SystemExit(f"paper pilot stopped: {type(exc).__name__}") from None


if __name__ == "__main__":
    main()