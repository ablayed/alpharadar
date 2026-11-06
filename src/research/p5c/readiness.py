"""Metadata-only data-readiness report (no protected value, footer or row group is read).

Allowed sources: the archive inventory (a recorded listing of source archives with size/ETag/checksum
flags), already-written manifests, and directory/file *names*. A filename never proves coverage, so
the canonical-dataset coverage of every protected range stays ``UNKNOWN_FROM_METADATA``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..p5b import protocol as P
from . import constants as K

AVAILABLE = "AVAILABLE_BY_METADATA"
MISSING = "MISSING_BY_METADATA"
UNKNOWN = "UNKNOWN_FROM_METADATA"
INVENTORY = Path("data/research/inventory/archive_inventory.parquet")
HOURLY_MANIFEST = Path("data/research/manifests/content/dataset_candles_1h_v4.json")
FEATURES_MANIFEST = Path("data/research/features/features_v1_manifest.json")
HOLDOUT_P4A = Path("artifacts/p4a/holdout_protocol_v1.json")
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def _months(first: str, last: str) -> list[str]:
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def _partition_names(symbol: str, months: list[str]) -> dict[str, bool]:
    """Directory-name existence only (no file is opened, no size or footer is read)."""
    root = Path("data/research/canonical/candles_1h_v4") / f"symbol={symbol}"
    out = {}
    for m in months:
        y, mo = m.split("-")
        out[m] = (root / f"year={y}" / f"month={mo}").is_dir()
    return out


def build_report() -> dict[str, Any]:
    inv = pq.read_table(INVENTORY).to_pandas()
    inv1h = inv[inv["interval"] == "1h"]
    need_months = _months("2026-03", "2026-09")
    tail_months = ["2026-10"]
    hourly_manifest = json.loads(HOURLY_MANIFEST.read_text("utf-8"))
    feature_manifest = json.loads(FEATURES_MANIFEST.read_text("utf-8"))
    items: dict[str, Any] = {}

    def archive_status(symbol: str, months: list[str]) -> dict[str, Any]:
        rows = inv1h[(inv1h["symbol"] == symbol) & (inv1h["month"].isin(months))]
        present = sorted(rows["month"].tolist())
        absent = [m for m in months if m not in present]
        no_checksum = sorted(rows.loc[~rows["has_checksum"], "month"].tolist())
        return {"months_required": months, "months_in_source_inventory": present,
                "months_absent_from_inventory": absent, "months_without_checksum_file": no_checksum,
                "size_bytes_by_month": {r["month"]: int(r["size_bytes"]) for _, r in rows.iterrows()},
                "etag_recorded_months": sorted(rows["month"].tolist())}

    for sym in SYMBOLS:
        arch = archive_status(sym, need_months)
        tail = archive_status(sym, tail_months)
        source = AVAILABLE if not arch["months_absent_from_inventory"] else MISSING
        items[f"{sym}_hourly_2026-03_to_2026-09"] = {
            "role": "H_B market + H_A features (bar open < 2026-10-01)",
            "source_archive_inventory": {"status": source, **arch,
                                         "expected_checksum_source": "<archive>.zip.CHECKSUM (has_checksum flag recorded)"},
            "canonical_candles_1h_v4_coverage": {
                "status": UNKNOWN, "reason": "no per-month time range or row count is recorded in the "
                "dataset manifest; reading the partition files is prohibited in P5C-1",
                "partition_directory_names_present": _partition_names(sym, need_months),
                "dataset_hash_recorded": hourly_manifest["dataset_hash"],
                "symbol_hash_recorded": hourly_manifest["symbol_hashes"].get(sym)},
            "status": UNKNOWN if source == AVAILABLE else MISSING}
        items[f"{sym}_hourly_outcome_tail_2026-10"] = {
            "role": "outcome-only tail (labels only; never read as bars by the engine)",
            "source_archive_inventory": {"status": AVAILABLE if not tail["months_absent_from_inventory"] else MISSING, **tail},
            "status": UNKNOWN,
            "note": "outcome availability is deliberately not inspected in P5C-1 (G1)"}
    items["pre_holdout_lookback_inputs"] = {
        "role": "250-day feature history and 260-day BTC moving-average/volatility history before 2026-03-01",
        "evidence": {"features_v1_manifest_last_day": feature_manifest["last_day"],
                     "features_v1_manifest_last_day_date": str(K.EPOCH.fromordinal(
                         K.EPOCH.toordinal() + int(feature_manifest["last_day"]))),
                     "holdout_start_day": K.PROTECTED_FIRST_DAY},
        "status": AVAILABLE if int(feature_manifest["last_day"]) == K.PROTECTED_FIRST_DAY - 1 else UNKNOWN}
    items["locked_labels_identity"] = {
        "role": "H_A population, outcomes and B3 inputs (horizon 14, decisions 2026-03-01..2026-09-30)",
        "expected_content_sha256_recorded": json.loads(HOLDOUT_P4A.read_text("utf-8"))["locked_file_content_sha256"],
        "file_listed": K.LABELS_LOCKED.exists(),
        "coverage_through_2026-09-30_and_tail": UNKNOWN,
        "status": UNKNOWN}
    items["universe_eligibility_2026-03_to_2026-09"] = {
        "role": "point-in-time top-100 membership (consumed through the locked labels population)",
        "status": UNKNOWN, "reason": "universe_membership files may contain protected-period values and "
                                     "are never opened in P5C-1"}
    items["successor_and_market_availability_inputs"] = {
        "role": "price-disputed days, partial observations, gap ledger (consumed through label quality flags)",
        "status": UNKNOWN, "reason": "no coverage manifest by month for the protected range"}
    items["frozen_dependency_files"] = {"status": AVAILABLE,
                                        "role": "models, policy, protocols, simulator sources (hash-verified in the manifest)"}
    statuses = sorted({v["status"] for v in items.values()})
    return {"version": f"p5c_data_readiness_{K.FREEZE_VERSION}", "metadata_only": True,
            "protected_values_read": 0, "items": items, "statuses_present": statuses,
            "ready_for_opening_claim": False,
            "ready_note": "READY_FOR_OPENING is never concluded from names or inventories; the P5C-2 "
                          "value gate runs after the durable claim and fails closed on any deficiency",
            "open_p5c2_design_issues": [
                {"issue": "pre-claim Parquet-footer inspection (row counts, timestamp min/max) of the 2026-03..2026-10 "
                          "partitions and the locked label file",
                 "status": "NOT_AUTHORISED_IN_P5C1; separate P5C-2 design issue",
                 "why": "a footer also carries statistics of other columns, including outcome columns, so it is not "
                        "a filename-only check; it would also change the guard's read order (claim before first "
                        "protected read) and needs an explicit versioned decision"}],
            "missing_archives": [{"symbol": s, "month": m} for s in SYMBOLS
                                 for m in archive_status(s, need_months)["months_absent_from_inventory"]]}


def write_report(path: Path = K.OUT / f"data_readiness_{K.FREEZE_VERSION}.json") -> str:
    body = P.canonical_bytes(build_report())
    path.write_bytes(body)
    return P.sha256_bytes(body)


if __name__ == "__main__":
    print(write_report())
