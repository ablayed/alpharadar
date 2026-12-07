"""Offline, causal, parallel paper-policy comparison; no data adapters."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Context, Decimal, localcontext

from ..p61.ledger import Balance, replay
from ..p61.pit import Baselines, Observation, utc
from .market import Book, Candle, check_book, check_history, visible_history
from .operations import _costs, _liquidate
from .paper import (
    CLIP, DECAY, DEPTH_FRACTION, ENTRY, EXECUTION, EXIT, MAX_SPREAD, MIN_CANDLES,
    OPENING, SLIPPAGE, SYMBOL, Decision, _simulate,
)

D = Decimal
MOMENTUM_CANDLES = 6
ROUND_TRIP_HURDLE = 2 * (EXECUTION.fee_rate + SLIPPAGE) + MAX_SPREAD
MAX_MINUTE_VOL = D("0.002")
MARK_WINDOW_SECONDS = 8
COMMON_MARK_UNITS = 2 * CLIP


@dataclass(frozen=True)
class Frame:
    at: datetime
    candles: tuple[Candle, ...]
    execution_books: tuple[Book, ...]
    mark_at: datetime
    mark_book: Book | None


@dataclass
class _Portfolio:
    balance: Balance = OPENING
    fills: list = field(default_factory=list)
    basis: Decimal = D(0)
    realised: Decimal = D(0)
    equity: list = field(default_factory=list)
    terminal: Decimal | None = None
    counts: Counter = field(default_factory=Counter)
    trace: list = field(default_factory=list)


def _ewma_action(rows, at, balance):
    with localcontext(Context(prec=34)):
        inputs = tuple(
            Observation(b.event_at, max(a.available_at, b.available_at), 1, b.close / a.close - D(1))
            for a, b in zip(rows, rows[1:])
        )
        seed = max(inputs[0].available_at, inputs[1].available_at)
        forecast = Baselines(seed, 2, DECAY).forecast(inputs, at)
    if forecast is None:
        return None, "insufficient-forecast"
    if balance.units == 0 and forecast.ewma <= ENTRY:
        return CLIP, "forecast-under-entry-risk-budget"
    if balance.units == CLIP and forecast.ewma >= EXIT:
        return D(0), "forecast-over-exit-risk-budget"
    return None, "forecast-no-change"


def _momentum(rows, balance, volatility_filter):
    closes = [c.close for c in rows]
    returns = [(b / a).ln() for a, b in zip(closes, closes[1:])]
    mean = sum(returns) / len(returns)
    vol = (sum((value - mean) ** 2 for value in returns) / len(returns)).sqrt()
    if volatility_filter and vol > MAX_MINUTE_VOL:
        return None, "volatility-filter"
    momentum = closes[-1] / closes[0] - 1
    if balance.units == 0 and momentum > ROUND_TRIP_HURDLE:
        return CLIP, "momentum-clears-cost-hurdle"
    if balance.units and momentum < -ROUND_TRIP_HURDLE:
        return D(0), "negative-momentum-clears-cost-hurdle"
    return None, "momentum-no-change"


def _history(frame, required):
    reason = check_history(frame.candles, frame.at, required=required)
    rows = visible_history(frame.candles, frame.at)[-required:]
    if reason is None and any(c.symbol != SYMBOL for c in rows):
        reason = "market-wrong-symbol"
    return rows, reason


def _execution(frame, target, balance, books, name):
    difference = target - balance.units
    if not difference:
        return balance, None, None, "unchanged-position"
    at = frame.at
    eligible = at + EXECUTION.delay
    deadline = eligible + EXECUTION.gap_limit
    side = "buy" if difference > 0 else "sell"
    intent = Decision(
        f"{name}:{at.isoformat()}", at, side, "offline-variant", abs(difference),
        eligible, deadline,
    )
    issue = "no-admissible-quote"
    for book in books:
        if not (eligible <= book.event_at <= book.available_at <= deadline):
            continue
        if book.symbol != SYMBOL or check_book(book, book.available_at) is not None:
            continue
        event, reason = _simulate(intent, book, balance)
        if reason:
            issue = reason
        elif event is not None and event.fill is not None:
            return replay(balance, (event,), EXECUTION), event.fill, book, "filled"
        elif event is not None:
            issue = event.reason
            if issue == "insufficient-funds":
                break
    return balance, None, None, issue


def valuation_rejection(book, mark_at, deadline):
    """Gate the shared valuation before any portfolio-specific accounting."""
    if book is None:
        return "missing-valuation-book"
    if book.symbol != SYMBOL:
        return "invalid-valuation-quote-provenance"
    quality = check_book(book, mark_at)
    if quality is not None:
        return quality
    if book.event_at < deadline:
        return "pre-valuation-window-book"
    if mark_at > deadline + timedelta(seconds=MARK_WINDOW_SECONDS):
        return "valuation-window-expired"
    if book.bid_size * DEPTH_FRACTION < COMMON_MARK_UNITS:
        return "insufficient-common-valuation-depth"
    return None


def _mark(frame, balance, fill=None):
    book = frame.mark_book
    deadline = frame.at + EXECUTION.delay + EXECUTION.gap_limit
    if valuation_rejection(book, frame.mark_at, deadline) is not None:
        return None
    if (fill is not None and book.event_at < fill.at
            or book.bid_size * DEPTH_FRACTION < balance.units):
        return None
    return _liquidate(balance.cash, balance.units, book.bid)


def _record(portfolio, frame, target, reason, books, name):
    fill = None
    result = "abstain"
    if target is not None:
        portfolio.balance, fill, book, result = _execution(frame, target, portfolio.balance, books, name)
        if fill:
            side, qty = fill.order.side, fill.order.quantity
            portfolio.fills.append((side, qty, fill.price, fill.fee, book.bid, book.ask))
            notional = qty * fill.price
            if side == "buy":
                portfolio.basis += notional + fill.fee
            else:
                portfolio.realised += notional - fill.fee - portfolio.basis
                portfolio.basis = D(0)
    value = _mark(frame, portfolio.balance, fill)
    portfolio.terminal = value
    portfolio.counts[reason] += 1
    if target is not None:
        portfolio.counts["execution:" + result] += 1
    if value is not None:
        portfolio.equity.append(value)
    portfolio.trace.append({"mark_at": frame.mark_at, "reason": reason, "execution": result,
                            "equity": value, "units": portfolio.balance.units})
    return value


def _summary(portfolio, frames):
    peak = OPENING.cash
    worst = D(0)
    for equity in portfolio.equity:
        peak = max(peak, equity)
        worst = max(worst, 1 - equity / peak)
    value = portfolio.terminal
    total = None if value is None else value - OPENING.cash
    assert portfolio.balance.cash == OPENING.cash + portfolio.realised - portfolio.basis
    return {
        "equity": value, "net_pnl": total, "net_return": None if total is None else total / OPENING.cash,
        "net_realised_pnl": portfolio.realised,
        "net_unrealised_pnl": None if total is None else total - portfolio.realised,
        "exit_net_exposure": None if value is None else value - portfolio.balance.cash,
        "units": portfolio.balance.units,
        "drawdown_on_admitted_marks": worst if portfolio.equity else None,
        "valuation_coverage": {"admitted": len(portfolio.equity), "scheduled": frames},
        "decisions": dict(sorted(portfolio.counts.items())), "trace": portfolio.trace,
        **_costs(portfolio.fills),
    }


def compare(frames):
    """Run only against explicit observations. Frames cannot overlap or reuse quotes."""
    cash, buy, buy2, ewma, momentum, filtered, trend = (
        "cash", "btc-hold-0.001", "btc-hold-0.002", "p62-ewma",
        "cost-aware-momentum", "volatility-filtered-momentum", "original-btc-trend",
    )
    variants = {name: _Portfolio() for name in (cash, buy, buy2, ewma, momentum, filtered)}
    previous_at = None
    abstentions = Counter()
    pairs = []
    frame_count = 0
    with localcontext(Context(prec=64)):
        for frame in frames:
            utc(frame.at)
            utc(frame.mark_at)
            if previous_at is not None and frame.at <= previous_at:
                raise ValueError("overlapping or nonchronological comparison frames")
            if frame.mark_at < frame.at + EXECUTION.delay + EXECUTION.gap_limit:
                raise ValueError("mark precedes execution window end")
            previous_at = frame.mark_at
            frame_count += 1
            unique = {}
            for book in frame.execution_books:
                if book.available_at <= frame.at:
                    continue
                if unique.setdefault(book.available_at, book) != book:
                    raise ValueError("conflicting execution quote timestamps")
            books = tuple(unique[t] for t in sorted(unique))
            rows, issue = _history(frame, MIN_CANDLES)
            wide_rows, wide_issue = _history(frame, MOMENTUM_CANDLES)
            for name, portfolio in variants.items():
                target = None
                if name == cash:
                    reason = "passive-cash"
                elif name in {buy, buy2}:
                    target = (CLIP if name == buy else 2 * CLIP) if not portfolio.balance.units else None
                    reason = "passive-entry" if target is not None else "passive-hold"
                elif name == ewma:
                    if issue:
                        reason = issue
                        abstentions["data_quality_excluded"] += 1
                    else:
                        target, reason = _ewma_action(rows, frame.at, portfolio.balance)
                        if target is None:
                            abstentions["forecast"] += 1
                            # Frozen paired experiment: flip the incumbent state for one frame.
                            # Use a disposable copy; neither this fill nor its P&L impacts any policy.
                            shadow_target = D(0) if portfolio.balance.units else CLIP
                            shadow, filled, _, _ = _execution(
                                frame, shadow_target, portfolio.balance, books, "shadow",
                            )
                            observed = _mark(frame, portfolio.balance)
                            alternative = _mark(frame, shadow, filled) if filled else None
                            if observed is None or alternative is None:
                                abstentions["paired_unavailable"] += 1
                            else:
                                pairs.append({"decision_at": frame.at, "mark_at": frame.mark_at,
                                              "shadow_less_incumbent": alternative - observed})
                elif wide_issue:
                    reason = wide_issue
                else:
                    target, reason = _momentum(wide_rows, portfolio.balance, name == filtered)
                _record(portfolio, frame, target, reason, books, name)
        reports = {name: _summary(p, frame_count) for name, p in variants.items()}
        for key in (trend, "original-btc-50-200"):
            reports[key] = {
                "status": "unavailable",
                "reason": "original-weekly-daily-inputs-and-execution-not-modeled-in-minute-fixture",
            }
        cash_pnl = reports[cash]["net_pnl"]
        hold_pnl = reports[buy]["net_pnl"]
        for name in variants:
            report = reports[name]
            pnl = report["net_pnl"]
            report["net_pnl_less_cash"] = None if pnl is None or cash_pnl is None else pnl - cash_pnl
            report["net_pnl_less_one_clip_hold"] = None if (
                pnl is None or hold_pnl is None
            ) else pnl - hold_pnl
        paired_total = sum((item["shadow_less_incumbent"] for item in pairs), D(0))
        return {"mode": "offline-exploratory", "opening_cash": OPENING.cash,
                "momentum_round_trip_hurdle": ROUND_TRIP_HURDLE, "variants": reports,
                "shadow": {"method": "one-frame-frozen-state-flip-no-compounding",
                           "counts": dict(abstentions), "pairs": pairs,
                           "paired_count": len(pairs),
                           "mean_paired_delta": paired_total / len(pairs) if pairs else None}}


def synthetic_comparison():
    """Frozen fictional trend/volatile/down tape with one quality-gap decision."""
    origin = datetime(2040, 1, 1, tzinfo=UTC)
    prices = (
        60_000, 60_000, 60_000, 60_000, 60_000, 60_000, 60_080, 60_160,
        60_240, 60_325, 60_420, 59_800, 60_570, 59_350, 60_660, 59_000,
        58_950, 58_875, 58_750, 58_675, 58_580, 58_550, 58_500, 58_600,
    )
    candles = tuple(
        Candle(SYMBOL, origin + timedelta(minutes=i), origin + timedelta(minutes=i),
               origin + timedelta(minutes=i), D(price))
        for i, price in enumerate(prices)
    )
    frames = []
    for i in range(5, len(prices)):
        at = candles[i].event_at + timedelta(seconds=1)
        quote, mark = at + timedelta(seconds=3), at + timedelta(seconds=10)
        price = candles[i].close
        top = Book(SYMBOL, quote, quote, quote, price - 1, price + 1, D(1), D(1))
        close = Book(SYMBOL, mark, mark, mark, price - 2, price + 2, D(1), D(1))
        frames.append(Frame(at, candles[:i + 1] if i != 20 else (), (top,), mark, close))
    return compare(frames)
