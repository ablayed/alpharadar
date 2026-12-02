"""Opt-in Telegram paper-trading workflow. Uses public market data only."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import time
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from typing import Any

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

from src.paper import SYMBOL, PaperBook, Proposal, Quote, money

API = "https://data-api.binance.vision/api/v3"
LOGGER = logging.getLogger(__name__)
CALLBACK = re.compile(r"paper:(yes|no):([0-9a-f]{32})\Z")


def _now() -> int:
    return int(time.time())


def _book(context: ContextTypes.DEFAULT_TYPE) -> PaperBook | None:
    result = context.bot_data.get("paper_book")
    return result if isinstance(result, PaperBook) else None


def _owner(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    chat, user = update.effective_chat, update.effective_user
    owner = context.bot_data.get("paper_owner_id")
    return bool(chat and user and chat.type == "private" and chat.id == user.id == owner)


async def _quote(client: httpx.AsyncClient, symbol: str) -> Quote:
    response = await client.get(f"{API}/ticker/bookTicker", params={"symbol": f"{symbol}USDT"})
    response.raise_for_status()
    row = response.json()
    if row["symbol"] != f"{symbol}USDT":
        raise ValueError("unexpected quote pair")
    return Quote(symbol, _now(), money(row["bidPrice"]), money(row["askPrice"]))


def momentum_proposal(symbol: str, rows: list[list[Any]], now: int) -> Proposal | None:
    """Fixed, experimental 4h breakout baseline; only fully closed bars are used."""
    closed = [row for row in rows if int(row[6]) < now * 1000]
    if len(closed) < 21:
        return None
    recent = closed[-21:]
    endings = [int(row[6]) for row in recent]
    if any(b - a != 4 * 3600 * 1000 for a, b in pairwise(endings)):
        return None
    latest = recent[-1]
    if now - int(latest[6]) // 1000 > 15 * 60:
        return None
    close = money(latest[4])
    breakout = max(money(bar[2]) for bar in recent[:-1])
    if close <= breakout:
        return None
    return Proposal(
        symbol=symbol,
        created=now,
        expires=now + 15 * 60,
        entry_low=max(breakout, close * Decimal(".995")),
        entry_high=close * Decimal("1.005"),
        stop=close * Decimal(".98"),
        target=close * Decimal("1.04"),
        source=f"Binance spot 4h breakout v1; bar close {int(latest[6])}",
    )


async def _scan(context: ContextTypes.DEFAULT_TYPE, *, status: bool) -> None:
    book = _book(context)
    owner = context.bot_data.get("paper_owner_id")
    if not book or not owner:
        return
    sent = errors = 0
    async with httpx.AsyncClient(timeout=5) as client:
        for symbol in context.bot_data.get("paper_symbols", ()):
            try:
                response = await client.get(
                    f"{API}/klines",
                    params={
                        "symbol": f"{symbol}USDT",
                        "interval": "4h",
                        "limit": 23,
                    },
                )
                response.raise_for_status()
                proposal = momentum_proposal(symbol, response.json(), _now())
                if proposal is None:
                    continue
                ident, notify = await asyncio.to_thread(book.propose, proposal)
                if not notify:
                    continue
                limit = book.limits
                expiry = datetime.fromtimestamp(proposal.expires, tz=UTC).strftime("%H:%M UTC")
                message = (
                    f"<b>PAPER ONLY · {symbol}/USDT</b>\n"
                    f"Strategy: {html.escape(proposal.source)}\n"
                    f"Entry: {proposal.entry_low:.8g} to {proposal.entry_high:.8g} USDT\n"
                    f"Stop: {proposal.stop:.8g} · Target: {proposal.target:.8g}\n"
                    f"Paper notional: {limit.order_size} USDT. "
                    f"Model: {limit.fee_bps} bps fee + {limit.slip_bps} bps slippage per side, "
                    f"plus spread. Gaps can exceed the stop.\n"
                    f"Expires {expiry}. Approval only simulates an entry at a fresh quote."
                )
                try:
                    await context.bot.send_message(
                        chat_id=owner,
                        text=message,
                        parse_mode="HTML",
                        reply_markup=InlineKeyboardMarkup(
                            [
                                [
                                    InlineKeyboardButton(
                                        "Approve paper trade", callback_data=f"paper:yes:{ident}"
                                    ),
                                    InlineKeyboardButton("Pass", callback_data=f"paper:no:{ident}"),
                                ]
                            ]
                        ),
                    )
                except Exception:
                    await asyncio.to_thread(
                        book.record, ident, _now(), "alert_failed", "Telegram send failed"
                    )
                    raise
                await asyncio.to_thread(book.record, ident, _now(), "alert_sent", "Telegram")
                sent += 1
            except Exception:
                LOGGER.exception("Paper scan failed for %s", symbol)
                errors += 1
    if status:
        await context.bot.send_message(
            chat_id=owner,
            text=f"Paper scan complete: {sent} new candidate(s), {errors} error(s).",
        )


async def paper_scan_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    await _scan(context, status=False)


async def paper_scan_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if _owner(update, context):
        await _scan(context, status=True)


async def paper_status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    book = _book(context)
    if not _owner(update, context) or not book or not update.effective_message:
        return
    await asyncio.to_thread(book.open_symbols, _now())
    payload = await asyncio.to_thread(book.summary)
    counts = payload["counts"]
    status = (
        ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        if isinstance(counts, dict)
        else ""
    )
    await update.effective_message.reply_text(
        f"Paper only\n{status or 'No proposals'}\n"
        f"Realized P&L: {payload['realized_pnl_usdt']} USDT\n"
        f"Closed-trade drawdown: {payload['closed_trade_drawdown_usdt']} USDT",
        parse_mode=None,
    )


async def paper_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    book = _book(context)
    if not query:
        return
    match = CALLBACK.fullmatch(query.data) if isinstance(query.data, str) else None
    if not match or not book or not _owner(update, context):
        await query.answer("Paper approvals are not available here.")
        return
    await query.answer()
    action, ident = match.groups()
    now = _now()
    proposal = await asyncio.to_thread(book.get, ident)
    quote = None
    if action == "yes" and proposal and now < proposal.expires:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                quote = await _quote(client, proposal.symbol)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, InvalidOperation):
            LOGGER.warning("Paper quote unavailable for %s", proposal.symbol)
    result = await asyncio.to_thread(book.decide, ident, action == "yes", now, _now(), quote)
    fill = f" at {result.fill_price:.8g} USDT" if result.fill_price is not None else ""
    # A second click on a processed callback cannot override the original receipt.
    if result.reason == "already processed" or result.status == "unknown":
        return
    await query.edit_message_text(
        f"Paper {result.status}{fill}: {result.reason}. No real order was placed.",
        parse_mode=None,
    )


async def paper_exit_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    book = _book(context)
    owner = context.bot_data.get("paper_owner_id")
    if not book or not owner:
        return
    symbols = await asyncio.to_thread(book.open_symbols, _now())
    if not symbols:
        return
    async with httpx.AsyncClient(timeout=5) as client:
        for symbol in symbols:
            try:
                quote = await _quote(client, symbol)
                closed = await asyncio.to_thread(book.mark, quote, _now())
                for _, reason, price, pnl in closed:
                    await context.bot.send_message(
                        chat_id=owner,
                        parse_mode=None,
                        text=f"Paper exit {symbol}/USDT: {reason}, fill {price:.8g}, net P&L {pnl:+.2f} USDT.",
                    )
            except Exception:
                LOGGER.exception("Paper exit check failed for %s", symbol)


def parse_symbols(raw: str) -> tuple[str, ...]:
    symbols = tuple(dict.fromkeys(s.strip().upper() for s in raw.split(",") if s.strip()))
    if not 1 <= len(symbols) <= 10 or any(not SYMBOL.fullmatch(s) for s in symbols):
        raise ValueError("Paper watchlist must contain 1 to 10 USDT base symbols")
    return symbols
