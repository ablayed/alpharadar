"""Point-in-time signal witness for P4b; not a replacement execution benchmark."""

from datetime import timedelta
from decimal import Context, Decimal, localcontext

from ..p61.pit import utc

P4B_SOURCE = "658ee0f187b4e2cd16d590c6f04207c27ee63f44"
WARMUP_SOURCE_DAYS = 260
DAY = timedelta(days=1)
HOUR = timedelta(hours=1)


def legacy_flags(hourly, decision_at):
    """Preserve the UTC decision clock and exact preferred/fallback close slots."""
    utc(decision_at)
    if (decision_at.weekday(), decision_at.hour, decision_at.minute,
            decision_at.second, decision_at.microsecond) != (0, 0, 15, 0, 0):
        return {"status": "not-original-decision-clock"}
    as_of = decision_at.replace(minute=0)
    visible = {}
    for bar in hourly:
        if bar.symbol != "BTCUSDT" or bar.event_at.minute:
            raise ValueError("expected exact closed BTC hourly observations")
        if bar.event_at > as_of or bar.available_at > decision_at:
            continue
        if bar.event_at in visible:
            raise ValueError("duplicate BTC hourly observation")
        visible[bar.event_at] = bar.close
    refs = []
    for offset in reversed(range(200)):
        at = as_of - offset * DAY
        price = visible.get(at, visible.get(at - HOUR))
        if price is None:
            return {"status": "unavailable", "reason": "missing-full-200-day-reference-window"}
        refs.append(price)
    with localcontext(Context(prec=40)):
        sma200 = sum(refs, Decimal(0)) / 200
        sma50 = sum(refs[-50:], Decimal(0)) / 50
    return {"status": "signal-witness-only", "BTC-TREND": refs[-1] > sma200,
            "BTC-50/200": sma50 > sma200, "source_commit": P4B_SOURCE,
            "required_reference_days": 200, "source_warmup_days": WARMUP_SOURCE_DAYS}
