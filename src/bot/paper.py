"""Opt-in Telegram paper-trading workflow. Uses public market data only."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from typing import Any, Literal

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import TelegramError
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


BAR_SECONDS = 4 * 3600
SCAN_WINDOW_SECONDS = 15 * 60
ScanState = Literal["fresh", "outside_window", "stale", "incomplete", "feed_failure"]


@dataclass(frozen=True)
class FeedCheck:
    state: ScanState
    detail: str
    latest_closed: int | None = None


@dataclass(frozen=True)
class ScanSummary:
    completed: int
    lines: tuple[str, ...]
    alerts: int

    def render(self, *, historical: bool = False) -> str:
        timestamp = datetime.fromtimestamp(self.completed, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        heading = (
            "Last completed paper scan (since startup)" if historical else "Paper scan complete"
        )
        return "\n".join(
            (f"{heading}: {timestamp}", *self.lines, f"New paper alerts: {self.alerts}")
        )


def _check_feed(rows: list[list[Any]], now: int) -> tuple[FeedCheck, list[list[Any]]]:
    if not isinstance(rows, list):
        raise TypeError("candle payload is not a list")
    timestamps = []
    for row in rows:
        if not isinstance(row, list) or len(row) < 7:
            raise ValueError("invalid candle row")
        end = int(row[6])
        if end < 0 or (end + 1) % (BAR_SECONDS * 1000):
            raise ValueError("unexpected candle close timestamp")
        timestamps.append(end)
    if any(b <= a for a, b in pairwise(timestamps)):
        raise ValueError("candles are not in strict chronological order")
    closed = [row for row in rows if int(row[6]) < now * 1000]
    if not closed:
        return FeedCheck("incomplete", "data unavailable: no closed candles"), []
    last = int(closed[-1][6])
    # Binance timestamps the candle close one millisecond before its UTC boundary.
    close_time = (last + 1) // 1000
    expected_end = (now // BAR_SECONDS) * BAR_SECONDS * 1000 - 1
    if last < expected_end:
        return FeedCheck("stale", "stale data: latest expected 4h candle missing", close_time), []
    recent = closed[-21:]
    endings = [int(row[6]) for row in recent]
    if len(recent) < 21 or any(b - a != BAR_SECONDS * 1000 for a, b in pairwise(endings)):
        return FeedCheck(
            "incomplete", "data unavailable: insufficient or gapped history", close_time
        ), []
    # Validate decision inputs without introducing new strategy filters.
    money(recent[-1][4])
    for row in recent[:-1]:
        money(row[2])
    # Preserve the v1 strategy's existing scan window, including its integer rounding.
    if now - last // 1000 > SCAN_WINDOW_SECONDS:
        return FeedCheck(
            "outside_window", "latest candle present; outside the 15-minute scan window", close_time
        ), []
    return FeedCheck("fresh", "fresh data", close_time), recent


def momentum_proposal(symbol: str, rows: list[list[Any]], now: int) -> Proposal | None:
    """Fixed, experimental 4h breakout baseline; only fully closed bars are used."""
    feed, recent = _check_feed(rows, now)
    if feed.state != "fresh":
        return None
    return _breakout_proposal(symbol, recent, now)


def _breakout_proposal(symbol: str, recent: list[list[Any]], now: int) -> Proposal | None:
    latest = recent[-1]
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
    sent = 0
    lines: list[str] = []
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
                now = _now()
                feed, recent = _check_feed(response.json(), now)
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                TypeError,
                InvalidOperation,
                OverflowError,
            ) as exc:
                LOGGER.warning("Paper market feed failed for %s (%s)", symbol, type(exc).__name__)
                lines.append(f"{symbol}: feed failure ({type(exc).__name__})")
                continue

            close_label = (
                datetime.fromtimestamp(feed.latest_closed, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
                if feed.latest_closed is not None
                else ""
            )
            detail = f" (last close: {close_label})" if close_label else ""
            if feed.state != "fresh":
                lines.append(f"{symbol}: {feed.detail}{detail}")
                continue

            try:
                proposal = _breakout_proposal(symbol, recent, now)
                if proposal is None:
                    lines.append(f"{symbol}: fresh data, no setup{detail}")
                    continue
                ident, notify = await asyncio.to_thread(book.propose, proposal)
                if not notify:
                    lines.append(f"{symbol}: setup already handled or already open{detail}")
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
                lines.append(f"{symbol}: paper alert sent{detail}")
            except (OSError, ValueError, sqlite3.Error, TelegramError) as exc:
                LOGGER.error("Paper scan processing failed for %s (%s)", symbol, type(exc).__name__)
                lines.append(
                    f"{symbol}: scan processing or alert failed ({type(exc).__name__}){detail}"
                )
    summary = ScanSummary(_now(), tuple(lines), sent)
    context.bot_data["paper_last_scan"] = summary
    if status:
        await context.bot.send_message(chat_id=owner, text=summary.render(), parse_mode=None)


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
    summary = context.bot_data.get("paper_last_scan")
    feed = (
        summary.render(historical=True)
        if isinstance(summary, ScanSummary)
        else "No completed paper scan since startup. Run /paper_scan to check."
    )
    await update.effective_message.reply_text(
        f"Paper only\n{status or 'No proposals'}\n"
        f"Realized P&L: {payload['realized_pnl_usdt']} USDT\n"
        f"Closed-trade drawdown: {payload['closed_trade_drawdown_usdt']} USDT\n\n{feed}",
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
