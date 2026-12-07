"""Descriptive short-window spot radar. No forecasts, signals, or orders."""

from datetime import datetime
from decimal import Context, Decimal, localcontext

from .market import MarketError, check_book, check_history, visible_history

WATCH = ("BTCUSDT", "ETHUSDT", "TAOUSDT", "PENDLEUSDT", "AAVEUSDT")
WINDOW = 11  # Ten one-minute close-to-close returns.
HUNDRED = Decimal(100)
BPS = Decimal(10000)
VOLUME_MULTIPLE = Decimal(2)
METRIC_CONTEXT = Context(prec=40)


def _price_metrics(rows):
    closes = [c.close for c in rows]
    period = closes[-1] / closes[0] - 1
    log_returns = [(b / a).ln() for a, b in zip(closes, closes[1:])]
    mean = sum(log_returns) / len(log_returns)
    volatility = (sum((r - mean) ** 2 for r in log_returns) / len(log_returns)).sqrt()
    peak = closes[0]
    worst = Decimal(0)
    for close in closes:
        peak = max(peak, close)
        worst = min(worst, close / peak - 1)
    # Explicitly heuristic: no inference about the broader market regime.
    direction = "rising" if period > 0 else "falling" if period < 0 else "flat"
    return {
        "last_close": closes[-1],
        "return_pct": HUNDRED * period,
        "one_minute_log_return_volatility_pct": HUNDRED * volatility,
        "max_close_drawdown_pct": HUNDRED * worst,
        "window_direction": direction,
    }


def _volume_metrics(rows):
    if any(c.base_volume is None for c in rows[1:]):
        return {"volume_status": "unavailable", "volume_reason": "missing-volume"}
    values = [c.base_volume for c in rows[1:]]
    previous_mean = sum(values[:-1]) / (len(values) - 1)
    ratio = values[-1] / previous_mean if previous_mean else None
    return {
        "volume_status": "descriptive-only",
        "window_base_volume": sum(values),
        "last_minute_base_volume": values[-1],
        "last_to_prior_mean_volume": ratio,
        "activity": (
            "comparison-unavailable" if ratio is None else
            "elevated-volume" if ratio >= VOLUME_MULTIPLE else "below-volume-flag"
        ),
    }


def _liquidity(book, symbol, as_of):
    reason = check_book(book, as_of)
    if reason is None and book.symbol != symbol:
        reason = "market-mixed-symbols"
    if reason:
        return {"liquidity_status": "unavailable", "liquidity_reason": reason}
    midpoint = (book.bid + book.ask) / 2
    return {
        "liquidity_status": "descriptive-only",
        "book_event_at": book.event_at,
        "book_received_at": book.received_at,
        "book_available_at": book.available_at,
        "book_as_of": as_of,
        "spread_bps": BPS * (book.ask - book.bid) / midpoint,
        "bid_level_notional_usdt": book.bid * book.bid_size,
        "ask_level_notional_usdt": book.ask * book.ask_size,
    }


def radar_report(spot, clock):
    """Read independent snapshots; compare only identical UTC close windows."""
    samples = {}
    rows_by_symbol = {}
    for symbol in WATCH:
        try:
            candles = tuple(spot.candles(symbol))
        except MarketError as exc:
            samples[symbol] = {"status": "unavailable", "reason": exc.reason}
            continue

        # Evaluate at actual reception; never backdate a symbol to a prior request.
        decision_at: datetime = clock()
        reason = check_history(candles, decision_at, required=WINDOW)
        rows = visible_history(candles, decision_at)[-WINDOW:]
        if reason is None and any(row.symbol != symbol for row in rows):
            reason = "market-mixed-symbols"
        if reason:
            samples[symbol] = {"status": "unavailable", "reason": reason}
            continue

        with localcontext(METRIC_CONTEXT):
            item = {
                "status": "descriptive-only",
                "window_first_close": rows[0].event_at,
                "window_last_close": rows[-1].event_at,
                "last_close_received_at": rows[-1].received_at,
                "last_close_available_at": rows[-1].available_at,
                "candles_as_of": decision_at,
                **_price_metrics(rows),
                **_volume_metrics(rows),
            }
            try:
                book = spot.top(symbol)
                item.update(_liquidity(book, symbol, clock()))
            except MarketError as exc:
                item.update(liquidity_status="unavailable", liquidity_reason=exc.reason)
        rows_by_symbol[symbol] = rows
        samples[symbol] = item

    btc = rows_by_symbol.get("BTCUSDT")
    btc_window = None if btc is None else tuple(c.event_at for c in btc)
    for symbol, rows in rows_by_symbol.items():
        item = samples[symbol]
        if btc is None:
            item["relative_btc_reason"] = "btc-unavailable"
        elif tuple(c.event_at for c in rows) != btc_window:
            item["relative_btc_reason"] = "unaligned-btc-window"
        else:
            with localcontext(METRIC_CONTEXT):
                item["relative_btc_return_pct"] = HUNDRED * (
                    (rows[-1].close * btc[0].close) / (rows[0].close * btc[-1].close) - 1
                )

    return {
        "mode": "descriptive-only",
        "venue": "Bitget spot",
        "window_one_minute_returns": WINDOW - 1,
        "volume_flag_multiple": VOLUME_MULTIPLE,
        "symbols": samples,
    }
