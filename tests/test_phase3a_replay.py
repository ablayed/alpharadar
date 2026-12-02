from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.research import phase3a_replay as p3
from scripts.research.phase2_backtest import HOUR, Hour, simulate, Context


def series(prices):
    return [Hour(i * HOUR, p, p, p, p, 1_000) for i, p in enumerate(prices)]


def test_approval_uses_future_open_and_cash_is_flat():
    market = {"TAO": series([100, 101, 111, 112])}
    panel = {"TAO": {HOUR: p3.Signal(True, True, 0.01)}}
    immediate = p3.replay(market, panel, "breakout", 0, 3 * HOUR, 0, 0)
    delayed = p3.replay(market, panel, "breakout", 0, 3 * HOUR, 15, 1)
    cash = p3.replay(market, panel, "cash", 0, 3 * HOUR, 35, 2)
    assert immediate.net_return == pytest.approx(111 / 101 - 1)
    assert delayed.net_return == pytest.approx(112 / 111 * 0.9985 / 1.0015 - 1)
    assert cash.net_return == cash.turnover == cash.trades == 0


def test_buffer_cancels_weak_signal_and_delayed_boundary_does_not_fill():
    market = {"TAO": series([100, 101, 111, 112])}
    panel = {"TAO": {HOUR: p3.Signal(True, True, 0.004), 2 * HOUR: p3.Signal(True, True, 0.01)}}
    got = p3.replay(market, panel, "buffered", 0, 3 * HOUR, 15, 1)
    assert (got.signals, got.blocked_by_band, got.unfilled_at_boundary, got.trades) == (2, 1, 1, 0)


def test_baseline_matches_phase2_at_zero_extra_delay():
    market = {"TAO": series([100, 101, 111, 112])}
    data = {"TAO": {HOUR: p3.Signal(True, True, 0.01)}}
    original = {"TAO": {HOUR: Context("TAO", True, True, 0, False)}}
    got = p3.replay(market, data, "breakout", 0, 3 * HOUR, 15, 0)
    want = simulate(market, original, "breakout", 0, 3 * HOUR, 15)
    assert (got.net_return, got.drawdown, got.turnover, got.trades) == pytest.approx(
        (want.net_return, want.max_drawdown, want.turnover, want.trades)
    )


def test_no_historical_window_fallback(monkeypatch, tmp_path: Path):
    class Clock:
        @staticmethod
        def now(tz):
            return datetime(2026, 12, 2, tzinfo=UTC)

    monkeypatch.setattr(p3, "datetime", Clock)
    output = p3.run(tmp_path / "missing", download=True)
    assert output["status"] == "WAITING_FOR_PROSPECTIVE_DATA"
    assert not (tmp_path / "missing").exists()


def test_margin_uses_only_closed_data_and_preceding_highs():
    market = [Hour(i * HOUR, 99.0, 100.0, 98.0, 99.0, 100_000.0) for i in range(180 * 4)]
    offset = len(market)
    market.extend(
        Hour(i * HOUR, 100.6, 100.6, 100.6, 100.6, 100_000.0) for i in range(offset, offset + 4)
    )
    ready = (offset + 5) * HOUR
    published = p3.signals("TAO", market)[ready]
    market.extend(
        Hour(i * HOUR, 999.0, 999.0, 999.0, 999.0, 100_000.0) for i in range(offset + 4, offset + 8)
    )
    assert p3.signals("TAO", market)[ready] == published
    assert published.eligible and published.breakout
    assert published.distance == pytest.approx(0.006)
