"""P5.0 lifecycle source, exact operations, and as-of timing invariants."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from src.research.economics.lifecycle import (
    apply_lifecycle_rows,
    asof_lifecycle_mark,
    can_credit,
)
from src.research.economics.ledger import Ledger
from src.research.economics.sim import scale_position_cost_for_ratio
from src.research.history.lifecycle import load_lifecycle, terminal_status
from src.research.history.lifecycle import load_lifecycle as canonical_load_lifecycle

ROOT = Path(__file__).resolve().parents[2]


def test_t108_all_research_lifecycle_reads_are_canonical() -> None:
    legacy = ("artifacts/p3a/lifecycle_events.csv", "artifacts/p3b2/corporate_actions.csv",
              "artifacts/p4b/corporate_actions_v2.csv")
    for area in (ROOT / "src/research/economics", ROOT / "src/research/targets"):
        for path in area.rglob("*.py"):
            content = path.read_text("utf-8")
            for table in legacy:
                assert table not in content, f"direct old lifecycle table reference in {path}: {table}"


def test_t109_exact_redenomination_and_swap_have_no_rounding() -> None:
    ledger = Ledger(Decimal("1000"), "test")
    for order_id, symbol, qty in ((1, "MCUSDT", Decimal("2.5")), (2, "TOMOUSDT", Decimal("3"))):
        ledger.post(order_id=order_id, symbol=symbol, side="BUY", qty=qty, price=Decimal("1"),
                    mid_price=Decimal("1"), fee=Decimal(0), intended_slot=0, actual_slot=0)
    rows = [
        {"event_id": "MC", "mapping_id": "MC", "type": "REDENOMINATION", "source_symbol": "MCUSDT",
         "successor_symbol": "BEAMXUSDT", "ratio": "100", "evidence_status": "FETCHED"},
        {"event_id": "TOMO", "mapping_id": "TOMO", "type": "TOKEN_SWAP", "source_symbol": "TOMOUSDT",
         "successor_symbol": "VICUSDT", "ratio": "0.433350", "evidence_status": "FETCHED"},
    ]
    assert apply_lifecycle_rows(ledger, rows, "MCUSDT")["BEAMXUSDT"] == Decimal("250.0")
    assert apply_lifecycle_rows(ledger, rows, "TOMOUSDT")["VICUSDT"] == Decimal("1.300050")
    assert ledger.held("MCUSDT") == 0 and ledger.held("TOMOUSDT") == 0
    assert ledger.reconcile()["reconciled"]
    basis = scale_position_cost_for_ratio({"qty": Decimal("2.5"), "bought_qty": Decimal("2.5"),
                                           "sold_qty": Decimal(0), "cost": Decimal("50.00")},
                                          Decimal("100"))
    assert basis["qty"] == Decimal("250.0") and basis["cost"] == Decimal("50.00")


def test_t109b_merger_keeps_source_entitlements_and_fork_credits_both() -> None:
    ledger = Ledger(Decimal("1000"), "test")
    for order_id, symbol, qty in ((1, "AGIXUSDT", Decimal("10")), (2, "OCEANUSDT", Decimal("20")),
                                  (3, "BCCUSDT", Decimal("5"))):
        ledger.post(order_id=order_id, symbol=symbol, side="BUY", qty=qty, price=Decimal("1"),
                    mid_price=Decimal("1"), fee=Decimal(0), intended_slot=0, actual_slot=0)
    rows = [
        {"event_id": "MERGER", "mapping_id": "AGIX", "type": "MERGER", "source_symbol": "AGIXUSDT",
         "successor_symbol": "FETUSDT", "ratio": "0.433350", "evidence_status": "FETCHED"},
        {"event_id": "MERGER", "mapping_id": "OCEAN", "type": "MERGER", "source_symbol": "OCEANUSDT",
         "successor_symbol": "FETUSDT", "ratio": "0.433226", "evidence_status": "FETCHED"},
        {"event_id": "FORK", "mapping_id": "BCC_A", "type": "FORK_DISTRIBUTION", "source_symbol": "BCCUSDT",
         "successor_symbol": "BCHABCUSDT", "ratio": "1", "evidence_status": "FETCHED"},
        {"event_id": "FORK", "mapping_id": "BCC_S", "type": "FORK_DISTRIBUTION", "source_symbol": "BCCUSDT",
         "successor_symbol": "BCHSVUSDT", "ratio": "1", "evidence_status": "FETCHED"},
    ]
    fet_a = apply_lifecycle_rows(ledger, rows, "AGIXUSDT")
    fet_o = apply_lifecycle_rows(ledger, rows, "OCEANUSDT")
    fork = apply_lifecycle_rows(ledger, rows, "BCCUSDT")
    assert fet_a["FETUSDT"] == Decimal("4.333500")
    assert fet_o["FETUSDT"] == Decimal("8.664520")
    assert ledger.held("FETUSDT") == Decimal("12.998020")
    assert fork == {"BCHABCUSDT": Decimal("5"), "BCHSVUSDT": Decimal("5")}
    assert ledger.reconcile()["reconciled"]


def test_t110_crediting_requires_approved_evidence_or_user_flag() -> None:
    rows = load_lifecycle("v3")
    assert canonical_load_lifecycle("v3") == rows
    reviewer = next(r for r in rows if r["mapping_id"] == "MC_TO_BEAMX_MCUSDT")
    rndr = next(r for r in rows if r["mapping_id"] == "RNDR_TO_RENDER")
    assert reviewer["provenance"] == "EXTERNALLY_VERIFIED_OFFICIAL_SOURCE"
    assert reviewer["evidence_status"] == "PENDING_USER_VERIFICATION"
    assert not can_credit(reviewer, set())
    assert can_credit(rndr, set())


def test_t111_interruption_is_stale_until_successor_candle_and_uses_source_mark() -> None:
    row = {"entitlement_time": "2024-01-01T00:00:00Z", "successor_first_candle": "2024-01-02T00:00:00Z",
           "ratio": "0.433350"}
    state = asof_lifecycle_mark(row, "2024-01-01T12:00:00Z", Decimal("10"))
    assert state == {"state": "STALE", "mark": Decimal("4.333500"), "can_trade": False}
    assert asof_lifecycle_mark(row, "2024-01-02T00:00:00Z", Decimal("10"))["state"] == "TRADEABLE"
    targets = ROOT / "src/research/targets"
    for path in targets.rglob("*.py"):
        source = path.read_text("utf-8")
        assert "lifecycle_v3.parquet" not in source
    panel = (targets / "panel.py").read_text("utf-8")
    feature_body = panel.split("def symbol_features", 1)[1].split("\ndef ", 1)[0]
    assert "lifecycle" not in feature_body.lower()


def test_t111b_archive_end_does_not_imply_delisting() -> None:
    assert terminal_status(archived_candle_exists=True, official_source_url=None) == "LAST_ARCHIVED_CANDLE"
    assert terminal_status(archived_candle_exists=True, official_source_url="https://example.invalid") == "CONFIRMED_DELISTING"
