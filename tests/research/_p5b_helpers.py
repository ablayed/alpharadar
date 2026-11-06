"""Synthetic fixtures for the P5B tests: small BTC/ETH hourly markets and fake decision contexts."""
from __future__ import annotations

from collections.abc import Callable
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np

from src.research.economics import market as MK
from src.research.economics.config import Config
from src.research.economics.ledger import Ledger
from src.research.economics.sim import Context, PositionView
from src.research.p5b import engine as E

HISTORY = 270


def day_of(y: int, m: int, d: int) -> int:
    return (date(y, m, d) - date(1970, 1, 1)).days


def flat(level: float) -> Callable[[Any], Any]:
    return lambda d: np.full(len(d), level, dtype=np.float64)


def wave(level: float, amp: float, period: float) -> Callable[[Any], Any]:
    return lambda d: level + amp * np.sin(np.asarray(d, dtype=np.float64) / period * 2 * np.pi)


def series(symbol: str, first_day: int, last_day: int, price: Callable[[Any], Any], qv: float = 1e6,
           low_qv_slots: tuple[int, int] | None = None, low_qv: float = 2000.0) -> MK.MarketSeries:
    hours = np.arange((first_day - HISTORY) * 24, (last_day + 2) * 24 + 1, dtype=np.int64)
    p = np.asarray(price(hours // 24), dtype=np.float64)
    volume = np.full(len(hours), qv)
    if low_qv_slots is not None:
        volume[(hours >= low_qv_slots[0]) & (hours < low_qv_slots[1])] = low_qv
    return MK.MarketSeries(symbol, hours, p.copy(), p.copy(), volume)


def world(first_day: int, last_day: int, btc_price: Callable[[Any], Any],
          eth_price: Callable[[Any], Any], btc_kwargs: dict[str, Any] | None = None,
          eth_kwargs: dict[str, Any] | None = None, capital: int = 2000) -> E.World:
    cfg = Config(first_day=first_day, last_day=last_day, capital=capital)
    data = {E.BTC: series(E.BTC, first_day, last_day, btc_price, **(btc_kwargs or {})),
            E.ETH: series(E.ETH, first_day, last_day, eth_price, **(eth_kwargs or {}))}
    return E.build_world(cfg, series=data)


def context(day: int, weights: dict[str, float], equity: float = 1000.0, monday: bool = True,
            pending_exit: bool = False, pending_entries: frozenset[str] = frozenset()) -> Context:
    positions = {sym: PositionView(w * equity / 100.0, 100.0, day - 14, pending_exit, 0)
                 for sym, w in weights.items() if w > 0}
    return Context(day, monday, False, equity, equity * (1 - sum(weights.values())),
                   equity * (1 - sum(weights.values())), positions, pending_entries, None, None, None,
                   None)


def ledger_with_round_trips(symbol: str, count: int, year: int, partial_exit: bool = False) -> Ledger:
    """A real ledger holding ``count`` completed round trips of ``symbol`` in ``year``."""
    ledger = Ledger(Decimal(2000), "TEST")
    slot = day_of(year, 1, 5) * 24 + 1
    order = 1
    for _ in range(count):
        for side in ("BUY", "SELL"):
            ledger.post(order_id=order, symbol=symbol, side=side, qty=Decimal(1), price=Decimal(10),
                        mid_price=Decimal(10), fee=Decimal(0), intended_slot=slot, actual_slot=slot)
            order += 1
            slot += 24
    if partial_exit:
        ledger.post(order_id=order, symbol=symbol, side="BUY", qty=Decimal(2), price=Decimal(10),
                    mid_price=Decimal(10), fee=Decimal(0), intended_slot=slot, actual_slot=slot)
        ledger.post(order_id=order + 1, symbol=symbol, side="SELL", qty=Decimal(1), price=Decimal(10),
                    mid_price=Decimal(10), fee=Decimal(0), intended_slot=slot + 24, actual_slot=slot + 24)
    return ledger
