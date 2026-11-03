from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from app.audit import forensic, verdict
from app.reporting import ev_metrics
from app.reporting.ev_metrics import AS_OF_STATEMENT, load_prediction_event_rows

MIGRATION_SQL_PATH = Path(__file__).resolve().parents[2] / "migrations" / "000_phase0_event_tables.sql"
AS_OF = "2026-05-15T00:00:00"


def _create_db(db_path: Path, rows: list[dict[str, Any]]) -> None:
    connection = sqlite3.connect(db_path)
    try:
        connection.executescript(MIGRATION_SQL_PATH.read_text(encoding="utf-8"))
        for index, row in enumerate(rows, start=1):
            connection.execute(
                "INSERT INTO prediction_events (ts, symbol, source, direction, raw_probability, "
                "confidence_bucket, horizon, entry_price, resolution_price, resolved, outcome_label, "
                "gross_return_pct, cost_bps, net_return_pct, migrated_from_v1_id) "
                "VALUES (?, 'BTCUSDT', 'briefing', 'BULLISH', 0.65, '0.65_0.70', '1d', 100.0, 101.0, 1, ?, ?, 10.0, ?, ?)",
                (row["ts"], row.get("outcome_label", 1), row.get("gross", 1.0), row.get("gross", 1.0) - 0.1, index),
            )
        connection.commit()
    finally:
        connection.close()


def _timestamps(rows: list[dict[str, Any]]) -> set[str]:
    return {str(r["ts"]) for r in rows}


def test_vg1_live_mode_keeps_the_production_filter_relative_to_the_real_clock(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    fresh = (now - timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S")
    stale = (now - timedelta(days=200)).strftime("%Y-%m-%d %H:%M:%S")
    db = tmp_path / "live.db"
    _create_db(db, [{"ts": fresh}, {"ts": stale}])
    rows = load_prediction_event_rows(str(db), window_days=90)
    assert _timestamps(rows) == {fresh}
    result = verdict.generate(db_path=str(db), out=str(tmp_path / "v.md"))
    assert "- filter_mode: LIVE_NOW" in result["content"] and "- as_of: null" in result["content"]


def test_vg2_both_bounds_are_applied(tmp_path: Path) -> None:
    db = tmp_path / "bounds.db"
    _create_db(db, [
        {"ts": "2026-02-01 00:00:00"},  # before the lower bound (as_of - 90 days = 2026-02-14)
        {"ts": "2026-02-14 00:00:00"},  # exactly on the lower bound: kept
        {"ts": "2026-05-01 00:00:00"},
        {"ts": "2026-05-15 00:00:00"},  # exactly on the upper bound: kept
        {"ts": "2026-05-15 00:00:01"},  # after the upper bound
        {"ts": "2026-07-30 00:00:00"},  # a later prediction must not leak into the audit
    ])
    rows = load_prediction_event_rows(str(db), window_days=90, as_of=AS_OF)
    assert _timestamps(rows) == {"2026-02-14 00:00:00", "2026-05-01 00:00:00", "2026-05-15 00:00:00"}
    assert _timestamps(load_prediction_event_rows(str(db), window_days=90, as_of="2026-05-15T00:00:00Z")) == _timestamps(rows)
    groups = ev_metrics.query_group_metrics(str(db), group_by="source", window_days=90, as_of=AS_OF)
    assert groups[0]["sample_size"] == 3


@pytest.mark.parametrize("bad", [
    "2026-05-15'; DROP TABLE prediction_events;--",
    "2026-05-15T00:00:00' OR '1'='1",
    "not-a-date",
    "",
    "   ",
    "2026-05-15T00:00:00+02:00",
])
def test_vg3_injection_and_invalid_timestamps_raise_before_any_query(tmp_path: Path, bad: str) -> None:
    db = tmp_path / "inj.db"
    _create_db(db, [{"ts": "2026-05-01 00:00:00"}])
    with pytest.raises(ValueError):
        load_prediction_event_rows(str(db), as_of=bad)
    with pytest.raises(ValueError):
        forensic.run_forensic_audit(str(db), as_of=bad)
    with pytest.raises(ValueError):
        verdict.generate(db_path=str(db), out=str(tmp_path / "v.md"), as_of=bad)
    assert len(load_prediction_event_rows(str(db), window_days=3650, as_of="2026-12-31T00:00:00")) == 1


def test_vg3_values_are_bound_parameters_not_interpolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db = tmp_path / "bind.db"
    _create_db(db, [{"ts": "2026-05-01 00:00:00"}])
    seen: list[tuple[str, list[Any]]] = []
    real_connect = sqlite3.connect

    class Spy:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self.inner = inner
            self.row_factory = None

        def execute(self, sql: str, params: Any = ()) -> Any:
            seen.append((sql, list(params)))
            self.inner.row_factory = self.row_factory
            return self.inner.execute(sql, params)

        def close(self) -> None:
            self.inner.close()

    monkeypatch.setattr(ev_metrics.sqlite3, "connect", lambda path: Spy(real_connect(path)))
    load_prediction_event_rows(str(db), window_days=90, as_of=AS_OF)
    sql, params = next(item for item in seen if "FROM prediction_events" in item[0])
    assert "2026" not in sql and sql.count("?") == 3
    assert params == ["2026-05-15 00:00:00", "-90 days", "2026-05-15 00:00:00"]


def test_vg4_as_of_reaches_every_event_call_and_unfiltered_tables_are_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db = tmp_path / "prop.db"
    _create_db(db, [{"ts": "2026-05-01 00:00:00"}])
    calls: list[tuple[str, str | None]] = []
    real_load, real_group = forensic.load_prediction_event_rows, forensic.query_group_metrics

    def load(path: str, **kw: Any) -> Any:
        calls.append(("load", kw.get("as_of")))
        return real_load(path, **kw)

    def group(path: str, **kw: Any) -> Any:
        calls.append(("group", kw.get("as_of")))
        return real_group(path, **kw)

    monkeypatch.setattr(forensic, "load_prediction_event_rows", load)
    monkeypatch.setattr(forensic, "query_group_metrics", group)
    findings = forensic.run_forensic_audit(str(db), as_of=AS_OF)
    assert calls and {name for name, _ in calls} == {"load", "group"}
    assert {value for _, value in calls} == {"2026-05-15 00:00:00"}
    assert findings["as_of"] == "2026-05-15 00:00:00" and findings["filter_mode"] == "EXPLICIT_AS_OF"
    assert findings["time_filter"]["prediction_events"] == "FILTERED"
    unfiltered = {k for k, v in findings["time_filter"].items() if v == "NOT_TIME_FILTERED"}
    assert {"forensic_ordering_rows", "forensic_price_source_rows", "forensic_duplicate_rows",
            "forensic_neutral_rows", "universe_snapshots"} <= unfiltered
    calls.clear()
    live = forensic.run_forensic_audit(str(db))
    assert {value for _, value in calls} == {None} and live["filter_mode"] == "LIVE_NOW"


def _assert_header(content: str, db: Path, *, mode: str, as_of: str) -> None:
    sha = hashlib.sha256(db.read_bytes()).hexdigest()
    for line in (f"- filter_mode: {mode}", f"- as_of: {as_of}", "- window_days: 90", f"- db_sha256: {sha}",
                 "- time_filter.forensic_ordering_rows: NOT_TIME_FILTERED"):
        assert line in content, line
    assert "- audit_run_utc: " in content
    assert AS_OF_STATEMENT in content


def test_vg5_both_reports_carry_the_full_header_and_the_reproducibility_statement(tmp_path: Path) -> None:
    few = tmp_path / "few.db"
    _create_db(few, [{"ts": "2026-05-01 00:00:00"}])
    small = verdict.generate(db_path=str(few), out=str(tmp_path / "a.md"), as_of=AS_OF)
    assert small["verdict"] == "INSUFFICIENT_DATA"
    _assert_header(small["content"], few, mode="EXPLICIT_AS_OF", as_of="2026-05-15 00:00:00")
    assert (tmp_path / "a.md").read_text(encoding="utf-8") == small["content"]

    many = tmp_path / "many.db"
    _create_db(many, [{"ts": "2026-05-01 00:00:00", "outcome_label": i % 2, "gross": 1.0 - (i % 3)} for i in range(120)])
    normal = verdict.generate(db_path=str(many), out=str(tmp_path / "b.md"), as_of=AS_OF)
    assert normal["verdict"] != "INSUFFICIENT_DATA" and normal["resolved_row_count"] == 120
    _assert_header(normal["content"], many, mode="EXPLICIT_AS_OF", as_of="2026-05-15 00:00:00")
    live = verdict.generate(db_path=str(many), out=str(tmp_path / "c.md"))
    _assert_header(live["content"], many, mode="LIVE_NOW", as_of="null")
