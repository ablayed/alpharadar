"""Offline descriptive radar from injected, time-stamped hourly observations."""
from datetime import UTC, datetime, timedelta
from decimal import Context, Decimal, localcontext
from itertools import combinations

from .market import Book, Candle, check_book
from .paper import DEPTH_FRACTION, EXECUTION, MAX_SPREAD, SLIPPAGE
from .radar import WATCH

HORIZONS = (4, 24)
WEEKLY_HOURS = 7 * 24
HOUR = timedelta(hours=1)
HUNDRED = Decimal(100)
ZERO = Decimal(0)


def _window(rows, symbol, close_at, as_of, hours):
    expected = tuple(close_at - k * HOUR for k in range(hours, -1, -1))
    slots = {}
    for row in rows:
        if not isinstance(row, Candle) or row.symbol != symbol:
            return (), "mixed-or-invalid-candle"
        if row.available_at > as_of or row.event_at > close_at:
            continue
        if expected[0] <= row.event_at <= close_at:
            if row.event_at.minute or row.event_at.second or row.event_at.microsecond:
                return (), "non-hourly-close"
            if row.event_at in slots:
                return (), "duplicate-hourly-close"
            slots[row.event_at] = row
    if close_at not in slots:
        return (), "latest-hour-unavailable"
    if len(slots) != len(expected):
        return (), "missing-hourly-close"
    return tuple(slots[t] for t in expected), None


def _stats(rows):
    closes = [r.close for r in rows]
    changes = tuple((b / a).ln() for a, b in zip(closes, closes[1:]))
    avg = sum(changes) / len(changes)
    vol = (sum((x - avg) ** 2 for x in changes) / len(changes)).sqrt()
    downside = (sum(min(x, ZERO) ** 2 for x in changes) / len(changes)).sqrt()
    peak, dd = closes[0], ZERO
    for price in closes:
        peak = max(peak, price)
        dd = min(dd, price / peak - 1)
    return changes, {
        "status": "descriptive-only", "first_close_at": rows[0].event_at,
        "last_close_at": rows[-1].event_at, "latest_available_at": rows[-1].available_at,
        "last_close": closes[-1], "return_pct": (closes[-1] / closes[0] - 1) * HUNDRED,
        "hourly_log_volatility_pct": vol * HUNDRED,
        "hourly_downside_deviation_pct": downside * HUNDRED,
        "max_drawdown_pct": dd * HUNDRED,
    }


def _volume(rows):
    values = [r.base_volume for r in rows[1:]]
    if any(v is None for v in values):
        return {"status": "unavailable", "reason": "missing-hourly-volume"}
    mean = sum(values[:-1]) / (len(values) - 1)
    multiple = values[-1] / mean if mean else None
    return {"status": "descriptive-only", "total_base_volume": sum(values),
            "latest_hour_base_volume": values[-1], "latest_to_prior_hour_mean": multiple,
            "unusual_volume": None if multiple is None else multiple >= 2}


def _direction(value):
    return "up" if value > ZERO else "down" if value < ZERO else "flat"


def _book_metrics(book, symbol, as_of, notional):
    if book is not None and (not isinstance(book, Book) or book.symbol != symbol):
        return {"status": "unavailable", "reason": "wrong-or-invalid-book"}
    issue = check_book(book, as_of)
    if issue:
        return {"status": "unavailable", "reason": issue}
    midpoint = (book.ask + book.bid) / 2
    # An instantaneous two-sided hurdle, not a prediction of later exit liquidity.
    entry = book.ask * (1 + SLIPPAGE) * (1 + EXECUTION.fee_rate)
    exit_price = book.bid * (1 - SLIPPAGE) * (1 - EXECUTION.fee_rate)
    qty = notional / entry
    depth_ok = min(book.ask_size, book.bid_size) * DEPTH_FRACTION >= qty
    relative_spread = (book.ask - book.bid) / midpoint
    return {
        "status": "descriptive-only", "event_at": book.event_at,
        "received_at": book.received_at, "available_at": book.available_at,
        "spread_bps": relative_spread * 10000,
        "spread_above_execution_policy_reference": relative_spread > MAX_SPREAD,
        "bid_depth_notional": book.bid * book.bid_size,
        "ask_depth_notional": book.ask * book.ask_size,
        "target_entry_notional": notional, "displayed_depth_pass": depth_ok,
        "round_trip_break_even_pct": (entry / exit_price - 1) * HUNDRED,
    }


def _corr(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    da, db = [x - ma for x in a], [x - mb for x in b]
    scale = (sum(x * x for x in da) * sum(y * y for y in db)).sqrt()
    if not scale:
        return None
    return max(Decimal(-1), min(Decimal(1), sum(x * y for x, y in zip(da, db)) / scale))


def _ranking(samples, horizon, field, exclude=()):
    ranked, missing = [], {}
    for symbol, entry in samples.items():
        if symbol in exclude:
            continue
        row = entry["horizons"][str(horizon)]
        if field in row:
            ranked.append((symbol, row[field]))
        else:
            missing[symbol] = row.get(field + "_reason", row.get("reason", "reference-unavailable"))
    ranked.sort(key=lambda x: x[0])
    ranked.sort(key=lambda x: x[1], reverse=True)
    return {"metric": field, "hours": horizon, "tie_break": "symbol-ascending",
            "rows": [{"symbol": s, "value": v} for s, v in ranked], "unranked": missing}


def _concentration(exposure):
    if exposure is None:
        return {"status": "unavailable", "reason": "no-portfolio-exposure-supplied"}
    if set(exposure).difference(WATCH) or any(
        not isinstance(x, Decimal) or not x.is_finite() or not ZERO <= x < Decimal("1e12")
        for x in exposure.values()
    ):
        raise ValueError("portfolio exposure must be finite nonnegative Decimal spot notionals")
    total = sum(exposure.values())
    if not total:
        return {"status": "unavailable", "reason": "no-positive-notional"}
    weights = {s: exposure.get(s, ZERO) / total for s in WATCH}
    hhi = sum(x * x for x in weights.values())
    return {"status": "descriptive-only", "weights": weights, "hhi": hhi,
            "largest_weight": max(weights.values()), "effective_assets": 1 / hhi}


def _peer_context(samples, hours_by_horizon):
    """Compare like-for-like windows without substituting a changing peer basket."""
    by_symbol = {symbol: {} for symbol in samples}
    ranks = {}
    field = "return_minus_peer_mean_pct_points"
    for hours in hours_by_horizon:
        label = str(hours)
        aligned = {symbol: item["horizons"][label].get("return_pct") for symbol, item in samples.items()}
        ranks[label] = {"rows": [], "unranked": {}}
        for symbol, value in aligned.items():
            item = samples[symbol]
            record = {"counterevidence": tuple(item["counterevidence"])}
            by_symbol[symbol][label] = record
            missing = tuple(peer for peer, ret in aligned.items() if peer != symbol and ret is None)
            if value is None or missing:
                reason = item["horizons"][label].get("reason", "incomplete-peer-basket")
                record.update(status="unavailable", reason=reason, missing_peers=missing)
                ranks[label]["unranked"][symbol] = reason
                continue
            peers = [ret for peer, ret in aligned.items() if peer != symbol]
            delta = value - sum(peers) / len(peers)
            observations = []
            if delta > ZERO:
                observations.append("above-peer-mean")
            if item["horizons"][label]["volume"].get("unusual_volume"):
                observations.append("unusual-reported-volume")
            if delta < ZERO:
                record["counterevidence"] += ("below-peer-mean",)
            record.update(status="descriptive-only", peer_count=len(peers),
                          observations=tuple(observations), **{field: delta})
            ranks[label]["rows"].append({"symbol": symbol, "value": delta})
        ranks[label]["rows"].sort(key=lambda row: (-row["value"], row["symbol"]))
    return {"status": "descriptive-only", "metric": field, "symbols": by_symbol,
            "peer_ranking": ranks, "limit": "fixed watchlist, not sector performance or an entry signal"}


def intelligence_report(
    candles_by_symbol, books_by_symbol, as_of, *,
    target_notional=Decimal("50"), exposure_by_symbol=None, include_weekly=False,
    include_context=False, include_technical=False,
):
    """Observe hourly closes; optional 7d needs 169 causal slots including both endpoints."""
    if not isinstance(as_of, datetime) or as_of.utcoffset() != timedelta(0):
        raise ValueError("as_of must be UTC")
    if not isinstance(target_notional, Decimal) or not target_notional.is_finite() or not (
        ZERO < target_notional < Decimal("1e12")
    ):
        raise ValueError("target_notional must be a positive finite Decimal")
    anchor = as_of.replace(minute=0, second=0, microsecond=0)
    horizons_hours = (*HORIZONS, WEEKLY_HOURS) if include_weekly else HORIZONS
    samples, returns = {}, {}
    technical = {}
    if include_technical:
        from .technical import technical_snapshot
    with localcontext(Context(prec=40)):
        for symbol in WATCH:
            rows = tuple(candles_by_symbol.get(symbol, ()))
            if include_technical:
                technical[symbol] = technical_snapshot(rows, symbol, as_of)
            book = _book_metrics(books_by_symbol.get(symbol), symbol, as_of, target_notional)
            horizons, risk = {}, []
            for hours in horizons_hours:
                window, reason = _window(rows, symbol, anchor, as_of, hours)
                if reason:
                    horizons[str(hours)] = {"status": "unavailable", "reason": reason}
                    risk.append(f"{hours}h:{reason}")
                    continue
                changes, values = _stats(window)
                values["volume"] = _volume(window)
                if hours == 24:
                    returns[symbol] = changes
                hurdle = book.get("round_trip_break_even_pct")
                if hours == WEEKLY_HOURS:
                    values["observed_return_less_hurdle_pct_points_reason"] = (
                        "not-applied-to-weekly-descriptive-window"
                    )
                elif hurdle is None or not book["displayed_depth_pass"]:
                    values["observed_return_less_hurdle_pct_points_reason"] = (
                        book.get("reason", "sampled-top-depth-below-target")
                    )
                elif book["spread_above_execution_policy_reference"]:
                    values["observed_return_less_hurdle_pct_points_reason"] = "sampled-spread-above-cap"
                else:
                    values["observed_return_less_hurdle_pct_points"] = values["return_pct"] - hurdle
                    if values["observed_return_less_hurdle_pct_points"] <= ZERO:
                        risk.append(f"{hours}h:observed-return-did-not-clear-current-cost-hurdle")
                horizons[str(hours)] = values
            if book["status"] == "unavailable":
                risk.append(book["reason"])
            else:
                if not book["displayed_depth_pass"]:
                    risk.append("sampled-top-depth-below-target")
                if book["spread_above_execution_policy_reference"]:
                    risk.append("sampled-spread-above-execution-policy-reference")
            short, long = (horizons[str(h)].get("return_pct") for h in HORIZONS)
            if short is not None and long is not None and _direction(short) != _direction(long):
                risk.append("4h-and-24h-directions-diverge")
            samples[symbol] = {"horizons": horizons, "book": book, "counterevidence": risk}

        for symbol, item in samples.items():
            for hours in horizons_hours:
                h = str(hours)
                asset, btc = item["horizons"][h], samples["BTCUSDT"]["horizons"][h]
                if "return_pct" in asset and "return_pct" in btc:
                    asset["relative_btc_return_pct"] = (
                        (1 + asset["return_pct"] / HUNDRED)
                        / (1 + btc["return_pct"] / HUNDRED) - 1
                    ) * HUNDRED
                    if symbol != "BTCUSDT" and asset["relative_btc_return_pct"] < ZERO:
                        item["counterevidence"].append(f"{hours}h:underperformed-btc")
                elif "return_pct" in asset:
                    asset["relative_btc_return_pct_reason"] = "btc-common-window-unavailable"
                    if hours == WEEKLY_HOURS:
                        asset["benchmark_window_reason"] = btc["reason"]
        correlations = []
        for left, right in combinations(WATCH, 2):
            value = _corr(returns[left], returns[right]) if left in returns and right in returns else None
            correlations.append({"left": left, "right": right, "correlation": value,
                                 "paired_hourly_returns": 24 if left in returns and right in returns else 0,
                                 "reason": ("constant-series" if left in returns and right in returns
                                            else "coverage-missing") if value is None else None})
        btc_ranges = samples["BTCUSDT"]["horizons"]
        short, long = (btc_ranges[str(h)].get("return_pct") for h in HORIZONS)
        if short is None or long is None:
            regime = {"status": "unavailable", "reason": "btc-common-window-unavailable"}
        else:
            regime = {"status": "descriptive-only", "rule": "BTC 4h and 24h signs",
                      "btc_label": f"{_direction(short)}-4h/{_direction(long)}-24h",
                      "positive_24h_symbols": sum(
                          item["horizons"]["24"].get("return_pct", ZERO) > ZERO
                          for item in samples.values()
                      ), "24h_covered_symbols": len(returns)}
        return {
            "mode": "descriptive-only", "as_of": as_of, "common_hourly_close": anchor,
            "horizons_hours": horizons_hours, "symbols": samples, "regime": regime,
            "ranking": {
                "relative_to_btc": {str(h): _ranking(samples, h, "relative_btc_return_pct",
                                                     exclude=("BTCUSDT",)) for h in horizons_hours},
                "cost_reference": _ranking(samples, 24, "observed_return_less_hurdle_pct_points"),
            },
            "correlations_24h": correlations, "concentration": _concentration(exposure_by_symbol),
            **({"opportunity_context": _peer_context(samples, horizons_hours)} if include_context else {}),
            **({"technical": technical} if include_technical else {}),
            "limits": ("historical observations, not a prediction",
                       "cost hurdle uses one top-of-book snapshot, not realized fills",
                       "no sector or investment inference from five symbols"),
        }


def synthetic_intelligence(*, include_weekly=False, include_technical=False):
    """One repeatable fixture with distinct returns, volumes and two-sided depth."""
    anchor = datetime(2040, 1, 2, tzinfo=UTC)
    as_of = anchor + timedelta(seconds=2)
    candles, books = {}, {}
    for j, symbol in enumerate(WATCH):
        rows = []
        start = -960 if include_technical else 24 - WEEKLY_HOURS if include_weekly else 0
        for i in range(start, 25):
            at = anchor - (24 - i) * HOUR
            close = Decimal(100 + max(i, -16) * (j - 1) + i % (2 + j))
            rows.append(Candle(symbol, at, at, at, close, close, close, close,
                               Decimal(3 if i == 24 else 1)))
        bid, ask = rows[-1].close, rows[-1].close + Decimal("0.1")
        candles[symbol] = rows
        books[symbol] = Book(symbol, as_of, as_of, as_of, bid, ask, Decimal(20), Decimal(20))
    return intelligence_report(candles, books, as_of, include_weekly=include_weekly,
                               include_technical=include_technical)
