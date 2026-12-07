"""Descriptive short-window spot radar. No forecasts, signals, or orders."""

from datetime import datetime
from decimal import Context, Decimal, localcontext

from .market import MarketError, check_book, check_history, visible_history

WATCH = ("BTCUSDT", "ETHUSDT", "TAOUSDT", "PENDLEUSDT", "AAVEUSDT")
HORIZONS = (5, 10, 30)
BASELINE_MINUTES = 10
WINDOW = BASELINE_MINUTES + 1  # 10 close-to-close returns need 11 closes.
CANDLE_LIMIT = max(HORIZONS) + 2  # Includes one potentially open bar.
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


def _window_metrics(rows, as_of):
    return {
        "status": "descriptive-only",
        "window_first_close": rows[0].event_at,
        "window_last_close": rows[-1].event_at,
        "last_close_received_at": rows[-1].received_at,
        "last_close_available_at": rows[-1].available_at,
        "candles_as_of": as_of,
        **_price_metrics(rows),
        **_volume_metrics(rows),
    }


def _regime(horizons):
    # Agreement of 5m and 30m directions is a snapshot descriptor, not a model.
    short, long = (horizons[str(m)].get("window_direction") for m in (5, 30))
    if short is None or long is None:
        return {"status": "unavailable", "reason": "incomplete-5m-or-30m"}
    return {
        "status": "descriptive-only",
        "rule": "agreement of 5m and 30m close direction",
        "label": f"aligned-{short}" if short == long else "mixed-directions",
    }


def _relative(metric, rows, btc):
    if btc is None:
        metric["relative_btc_reason"] = "btc-unavailable"
    elif tuple(c.event_at for c in rows) != tuple(c.event_at for c in btc):
        metric["relative_btc_reason"] = "unaligned-btc-window"
    else:
        with localcontext(METRIC_CONTEXT):
            metric["relative_btc_return_pct"] = HUNDRED * (
                (rows[-1].close * btc[0].close) / (rows[0].close * btc[-1].close) - 1
            )


def _relative_ranking(samples):
    # A descriptive sort only. No weighting, liquidity screen, or recommendations.
    values = []
    unranked = {}
    for symbol, item in samples.items():
        if symbol == "BTCUSDT":
            continue
        baseline = item["horizons"][str(BASELINE_MINUTES)]
        if "relative_btc_return_pct" not in baseline:
            unranked[symbol] = baseline.get("relative_btc_reason", baseline.get("reason"))
        else:
            values.append((symbol, baseline["relative_btc_return_pct"]))
    # Stable two-pass sort avoids applying ambient Decimal context via unary minus.
    values.sort(key=lambda x: x[0])
    values.sort(key=lambda x: x[1], reverse=True)
    return {
        "mode": "descriptive-only",
        "benchmark": "BTCUSDT",
        "metric": "relative_btc_return_pct",
        "horizon_minutes": BASELINE_MINUTES,
        "direction": "descending",
        "tie_break": "symbol-ascending",
        "ranked": [
            {"rank": i, "symbol": symbol, "relative_btc_return_pct": value}
            for i, (symbol, value) in enumerate(values, start=1)
        ],
        "unranked": unranked,
    }


def radar_report(spot, clock):
    """Read independent snapshots; compare only identical UTC close windows."""
    samples = {}
    rows_by_symbol = {}
    for symbol in WATCH:
        try:
            candles = tuple(spot.candles(symbol, limit=CANDLE_LIMIT))
        except MarketError as exc:
            samples[symbol] = {
                "status": "unavailable",
                "reason": exc.reason,
                "horizons": {str(m): {"status": "unavailable", "reason": exc.reason}
                             for m in HORIZONS},
                "regime": {"status": "unavailable", "reason": "incomplete-5m-or-30m"},
            }
            continue

        # Evaluate at actual observation time; never backdate to a prior request.
        decision_at: datetime = clock()
        visible = visible_history(candles, decision_at)
        horizons = {}
        selected = {}
        with localcontext(METRIC_CONTEXT):
            for minutes in HORIZONS:
                count = minutes + 1
                reason = check_history(visible, decision_at, required=count)
                rows = visible[-count:]
                if reason is None and any(row.symbol != symbol for row in rows):
                    reason = "market-mixed-symbols"
                if reason:
                    horizons[str(minutes)] = {"status": "unavailable", "reason": reason}
                else:
                    horizons[str(minutes)] = _window_metrics(rows, decision_at)
                    selected[minutes] = rows

            # Keep the original top-level 10m metrics for existing consumers.
            baseline = horizons[str(BASELINE_MINUTES)]
            item = {**baseline, "horizons": horizons, "regime": _regime(horizons)}
            if selected:
                # If only shorter coverage passes, retain the 10m reason inside the horizon.
                item["status"] = "descriptive-only"
                item.pop("reason", None)
                try:
                    book = spot.top(symbol)
                    item.update(_liquidity(book, symbol, clock()))
                except MarketError as exc:
                    item.update(liquidity_status="unavailable", liquidity_reason=exc.reason)
        rows_by_symbol[symbol] = selected
        samples[symbol] = item

    btc = rows_by_symbol.get("BTCUSDT", {})
    for symbol, selected in rows_by_symbol.items():
        item = samples[symbol]
        for minutes, rows in selected.items():
            metric = item["horizons"][str(minutes)]
            _relative(metric, rows, btc.get(minutes))
            if minutes == BASELINE_MINUTES:
                for key in ("relative_btc_return_pct", "relative_btc_reason"):
                    if key in metric:
                        item[key] = metric[key]

    return {
        "mode": "descriptive-only",
        "venue": "Bitget spot",
        "window_one_minute_returns": BASELINE_MINUTES,
        "horizons_minutes": HORIZONS,
        "volume_flag_multiple": VOLUME_MULTIPLE,
        "ranking": _relative_ranking(samples),
        "symbols": samples,
    }
