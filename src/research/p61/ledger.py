"""Offline spot execution with idempotent fills and independent accounting replay."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Context, Decimal, localcontext
from typing import Iterable, Literal

from .pit import ONE, ZERO, number, utc

Side = Literal["buy", "sell"]

# Exact in a 64-digit context: input products have at most 24 fractional
# digits and every balance is below 10**30 (54 significant digits maximum).
INPUT_MAX = Decimal("1e12")
BALANCE_MAX = Decimal("1e30")
ACCOUNTING = Context(prec=64)


def bounded(value: Decimal, *, scale: int = 8, limit: Decimal = INPUT_MAX) -> None:
    number(value)
    exponent = value.as_tuple().exponent
    if not isinstance(exponent, int) or not -scale <= exponent <= 30 or value.copy_abs() >= limit:
        raise ValueError("Decimal amount outside exact accounting bounds")


@dataclass(frozen=True, slots=True)
class Quote:
    at: datetime
    bid: Decimal
    ask: Decimal
    bid_volume: Decimal
    ask_volume: Decimal

    def __post_init__(self) -> None:
        utc(self.at)
        for value in (self.bid, self.ask, self.bid_volume, self.ask_volume):
            bounded(value)
        if not ZERO < self.bid <= self.ask or min(self.bid_volume, self.ask_volume) < ZERO:
            raise ValueError("invalid quote prices or liquidity")


@dataclass(frozen=True, slots=True)
class Order:
    event_id: str
    at: datetime
    side: Side
    quantity: Decimal

    def __post_init__(self) -> None:
        utc(self.at)
        bounded(self.quantity)
        if self.quantity <= ZERO:
            raise ValueError("quantity must be positive")
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("missing stable event ID")
        if self.side not in ("buy", "sell"):
            raise ValueError("invalid side")


@dataclass(frozen=True, slots=True)
class Policy:
    delay: timedelta
    gap_limit: timedelta
    fee_rate: Decimal

    def __post_init__(self) -> None:
        bounded(self.fee_rate)
        if (
            not isinstance(self.delay, timedelta)
            or not isinstance(self.gap_limit, timedelta)
            or self.delay < timedelta(0)
            or self.gap_limit <= timedelta(0)
            or not ZERO <= self.fee_rate < ONE
        ):
            raise ValueError("invalid delay, gap limit or fee")


@dataclass(frozen=True, slots=True)
class Balance:
    cash: Decimal
    units: Decimal = ZERO

    def __post_init__(self) -> None:
        bounded(self.cash, scale=24, limit=BALANCE_MAX)
        bounded(self.units, scale=24, limit=BALANCE_MAX)
        if min(self.cash, self.units) < ZERO:
            raise ValueError("negative balance")


@dataclass(frozen=True, slots=True)
class Fill:
    order: Order
    at: datetime
    price: Decimal
    fee: Decimal

    def __post_init__(self) -> None:
        utc(self.at)
        bounded(self.price)
        bounded(self.fee, scale=24, limit=BALANCE_MAX)
        if self.at < self.order.at or self.price <= ZERO or self.fee < ZERO:
            raise ValueError("invalid fill time or fee")


@dataclass(frozen=True, slots=True)
class Event:
    order: Order
    fill: Fill | None
    reason: str
    resolved_at: datetime

    def __post_init__(self) -> None:
        utc(self.resolved_at)


def replay(opening: Balance, events: Iterable[Event], policy: Policy) -> Balance:
    """Reconcile from event facts, without calling Simulator or its balance path."""
    seen: dict[str, Event] = {}
    cash, units = opening.cash, opening.units
    cursor: datetime | None = None
    with localcontext(ACCOUNTING):
        for event in events:
            old = seen.get(event.order.event_id)
            if old is not None:
                if old != event:
                    raise ValueError("divergent replay event")
                continue
            if cursor is not None and event.order.at < cursor:
                raise ValueError("decision predates prior event resolution")
            eligible = event.order.at + policy.delay
            deadline = eligible + policy.gap_limit
            if not eligible <= event.resolved_at <= deadline:
                raise ValueError("resolution outside execution window")
            seen[event.order.event_id] = event
            cursor = event.resolved_at
            if event.fill is None:
                if event.reason == "no-admissible-quote" and event.resolved_at != deadline:
                    raise ValueError("gap resolved before deadline")
                if event.reason not in {"insufficient-funds", "no-admissible-quote"}:
                    raise ValueError("invalid unfilled evidence")
                continue
            fill = event.fill
            if fill.order != event.order or event.reason != "filled" or fill.at != cursor:
                raise ValueError("inconsistent fill evidence")
            signed = event.order.quantity if event.order.side == "buy" else -event.order.quantity
            principal = event.order.quantity * fill.price
            if fill.fee != principal * policy.fee_rate:
                raise ValueError("inconsistent fee")
            cash += -(signed * fill.price) - fill.fee
            units += signed
            Balance(cash, units)
    return Balance(cash, units)


class Simulator:
    """One pending order at a time; fill-or-kill within a contiguous quote window."""

    def __init__(self, opening: Balance, policy: Policy, quotes: Iterable[Quote]) -> None:
        self._balance = opening
        self._policy = policy
        tape: dict[datetime, Quote] = {}
        for quote in quotes:
            if tape.setdefault(quote.at, quote) != quote:
                raise ValueError("conflicting quote timestamp")
        self._quotes = tuple(tape[k] for k in sorted(tape))
        self._events: dict[str, Event] = {}
        self._remaining: dict[tuple[datetime, Side], Decimal] = {}
        self._cursor: datetime | None = None

    @property
    def balance(self) -> Balance:
        return self._balance

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events.values())

    def submit(self, order: Order) -> Event:
        prior = self._events.get(order.event_id)
        if prior is not None:
            if prior.order != order:
                raise ValueError("divergent event ID")
            return prior
        if self._cursor is not None and order.at < self._cursor:
            raise ValueError("new decision predates prior event resolution")
        execution_at = order.at + self._policy.delay
        deadline = execution_at + self._policy.gap_limit
        result = Event(order, None, "no-admissible-quote", deadline)
        with localcontext(ACCOUNTING):
            for quote in self._quotes:
                if quote.at < execution_at:
                    continue
                if quote.at > deadline:
                    break
                key = (quote.at, order.side)
                buy = order.side == "buy"
                price = quote.ask if buy else quote.bid
                size = quote.ask_volume if buy else quote.bid_volume
                remaining = self._remaining.get(key, size)
                if remaining < order.quantity:
                    continue
                principal = price * order.quantity
                fee = principal * self._policy.fee_rate
                cash = self._balance.cash - principal - fee if buy else (
                    self._balance.cash + principal - fee
                )
                units = self._balance.units + order.quantity if buy else (
                    self._balance.units - order.quantity
                )
                if min(cash, units) < ZERO:
                    result = Event(order, None, "insufficient-funds", quote.at)
                    break
                new_balance = Balance(cash, units)
                result = Event(order, Fill(order, quote.at, price, fee), "filled", quote.at)
                self._balance = new_balance
                self._remaining[key] = remaining - order.quantity
                break
        self._events[order.event_id] = result
        self._cursor = result.resolved_at
        return result
