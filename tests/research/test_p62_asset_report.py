from datetime import timedelta

import pytest

from src.research.p62.asset_report import SyntheticCatalyst, asset_report, synthetic_asset_report
from src.research.p62.intelligence import synthetic_intelligence

SYMBOL = "BTCUSDT"
BASE = "1h"


@pytest.fixture
def snapshot():
    return synthetic_intelligence(include_technical=True)


def test_synthetic_report_has_evidence_families_and_unavailable_inputs():
    report = synthetic_asset_report()
    assert report["mode"] == "descriptive-only"
    assert report["market_context"]["instantaneous_cost_reference"]["round_trip_break_even_pct"] > 0
    assert report["technical"]["timeframes"][BASE]["coverage"]["closed_bars"] > 20
    assert report["technical"]["timeframes"]["5m"]["reason"] == "source-too-coarse"
    assert set(report["technical"]["timeframes"][BASE]["families"]) == {
        "trend_and_structure", "momentum", "volatility_and_compression", "participation",
    }
    for key in ("market_positioning", "forecast", "fundamental_valuation"):
        assert report[key]["status"] == "unavailable"
    assert "ranking" not in report
    assert {row["state"] for row in report["catalysts"]["events"]} == {"planned", "confirmed"}


def test_frame_conflict_and_strength_not_direction(snapshot):
    frames = snapshot["technical"][SYMBOL]["timeframes"]
    frames[BASE]["evidence"]["trend"] = "close-below-ema20"
    frames["4h"]["evidence"]["trend"] = "close-above-ema20"
    frames["1d"]["evidence"]["trend"] = "close-above-ema20"
    frames[BASE]["indicator_values"]["adx_14"] = 90
    technical = asset_report(snapshot, SYMBOL)["technical"]
    assert technical["direction_conflict"]
    assert technical["aligned_timeframes"]["up"] == ("4h", "1d")
    assert technical["timeframes"][BASE]["families"]["trend_and_structure"]["direction"] == "down"
    assert technical["timeframes"][BASE]["families"]["trend_and_structure"]["strength_adx_14"] == 90


def test_price_refs_and_patterns_have_own_causal_clocks(snapshot):
    frame = snapshot["technical"][SYMBOL]["timeframes"][BASE]
    close = frame["last_close_at"]
    known = close - timedelta(hours=9)
    available = known + timedelta(minutes=1)
    frame["structure"].update(support=50.0, resistance=60.0, chart_formation="fixture")
    frame["event_clocks"].update(
        swing_low_known_at_close_at=known, swing_low_known_at_available_at=available,
        swing_high_known_at_close_at=close,
        swing_high_known_at_available_at=snapshot["as_of"] + timedelta(minutes=1),
        chart_formation_known_at_close_at=known, chart_formation_known_at_available_at=available,
        chart_formation_confirmed_at_close_at=close + timedelta(hours=1),
        chart_formation_confirmed_at_available_at=close + timedelta(hours=1),
    )
    observed = asset_report(snapshot, SYMBOL)["technical"]["timeframes"][BASE]
    refs = {item["kind"]: item for item in observed["price_references"]}
    assert "resistance" not in refs
    assert refs["support"]["available_at"] == available
    assert refs["support"]["bars_age_seconds"] == 9 * 3600
    pattern = next(p for p in observed["pattern_occurrences"] if p["kind"] == "chart_formation")
    assert pattern["known_at_close"] == known
    assert "confirmation_at_close" not in pattern


def test_snapshot_frame_and_book_future_data_withheld(snapshot):
    future = snapshot["as_of"] + timedelta(seconds=1)
    snapshot["technical"][SYMBOL]["timeframes"][BASE]["last_available_at"] = future
    snapshot["symbols"][SYMBOL]["book"]["available_at"] = future
    snapshot["symbols"][SYMBOL]["horizons"]["4"]["observed_return_less_hurdle_pct_points"] = 1
    snapshot["symbols"][SYMBOL]["counterevidence"].append(
        "4h:observed-return-did-not-clear-current-cost-hurdle"
    )
    report = asset_report(snapshot, SYMBOL)
    assert report["technical"]["timeframes"][BASE]["status"] == "unavailable"
    assert report["market_context"]["instantaneous_cost_reference"] == {
        "status": "unavailable", "reason": "inconsistent-book-clock",
    }
    assert "observed_return_less_hurdle_pct_points" not in report["market_context"]["horizons"]["4"]
    assert "4h:observed-return-did-not-clear-current-cost-hurdle" not in (
        report["market_context"]["counterevidence"]
    )
    snapshot["common_hourly_close"] = future
    assert asset_report(snapshot, SYMBOL)["market_context"] == {
        "status": "unavailable", "reason": "inconsistent-market-window-clock",
    }


def test_catalyst_dedup_confirmation_visibility_and_elapsed_plan(snapshot):
    now = snapshot["as_of"]
    old = now - timedelta(hours=1)
    older = old - timedelta(hours=1)
    future = now + timedelta(hours=1)
    plan = SyntheticCatalyst(SYMBOL, "id", "planned", "test", older, older, older, "planned")
    confirm = SyntheticCatalyst(SYMBOL, "id", "confirmed", "test", older, old, future, "confirmed")
    visible = SyntheticCatalyst(SYMBOL, "id", "confirmed", "test", older, old, now, "confirmed")
    planned = asset_report(snapshot, SYMBOL, catalysts=(plan, plan, confirm))["catalysts"]["events"]
    assert len(planned) == 1
    assert planned[0]["schedule_elapsed_unconfirmed"]
    assert not planned[0]["occurrence_known"]
    events = asset_report(snapshot, SYMBOL, catalysts=(plan, confirm, visible))["catalysts"]["events"]
    assert len(events) == 1
    assert events[0]["occurrence_known"]
    assert events[0]["available_at"] == now


def test_catalyst_conflicting_identity_not_resolved_arbitrarily(snapshot):
    now = snapshot["as_of"]
    one = SyntheticCatalyst(SYMBOL, "id", "planned", "a", now, now, now, "risk")
    two = SyntheticCatalyst(SYMBOL, "id", "planned", "b", now, now, now, "risk")
    events = asset_report(snapshot, SYMBOL, catalysts=(one, two))["catalysts"]
    assert events["events"] == []
    assert events["ambiguous_event_ids"] == ["id"]


def test_invalid_confirmed_catalyst_chronology(snapshot):
    now = snapshot["as_of"]
    with pytest.raises(ValueError, match="chronology"):
        SyntheticCatalyst(
            SYMBOL, "id", "confirmed", "test", now + timedelta(seconds=1), now, now, "risk",
        )
