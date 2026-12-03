"""Frozen P5C calendar, role-aware read caps, seeds and paths (no data access here)."""
from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

EPOCH = date(1970, 1, 1)


def day_idx(d: date) -> int:
    return (d - EPOCH).days


def slot_of(d: date, hour: int = 0) -> int:
    return day_idx(d) * 24 + hour


def iso_ms(d: date) -> int:
    return day_idx(d) * 86_400_000


HOLDOUT_START = date(2026, 3, 1)
HOLDOUT_END = date(2026, 9, 30)               # last decision day (inclusive)
FIRST_MONDAY = date(2026, 3, 2)
LAST_MONDAY = date(2026, 9, 28)
FINAL_MARK_ASOF = "2026-10-01T00:15:00Z"      # D+1 as-of mark of the last decision day
REHEARSAL_START = date(2025, 6, 2)
REHEARSAL_END = date(2025, 12, 31)
PROTECTED_FIRST_DAY = day_idx(HOLDOUT_START)

# Role-aware hourly-bar OPEN-time caps (exclusive). G1 / G2.
CAP_HA_FEATURES = date(2026, 10, 1)           # features: as-of bars only, nothing after the window
CAP_HB_MARKET = date(2026, 10, 1)             # H_B: bars opening >= 2026-10-01 00:00Z are refused
CAP_HA_OUTCOME = date(2026, 10, 14)           # outcome-only tail, exclusive (last bar opens 10-13 23:00)

HA: dict[str, Any] = {"horizon": 14, "universe_n": 100, "coverage": 0.10, "alpha": 0.025,
      "candidate": "lgb_l15_m1000_l20_raw", "block_positions": 28, "replicates": 1000,
      "seed_base": 20260101, "episode_days": 14}
HB: dict[str, Any] = {"alpha": 0.025, "block_days": 14, "replicates": 1000, "seed": 20260303,
      "capital": 2000, "candidate": "TB1", "comparator": "BTC-TREND"}

ART5A_FINAL = Path("artifacts/p5a/final")
ART5B_FINAL = Path("artifacts/p5b/final")
OUT = Path("artifacts/p5c")
REGISTRY = Path("artifacts/p5/experiment_registry_v1.jsonl")
LABELS_DEV = Path("data/research/labels/labels_v1.parquet")
LABELS_LOCKED = Path("data/research/labels/labels_v1_holdout_locked.parquet")
FEATURES_DEV = Path("data/research/features/features_v1.parquet")
MODEL_H14 = ART5A_FINAL / "selected_lgb_l15_m1000_l20_raw_h14.txt"
META_H14 = ART5A_FINAL / "selected_lgb_l15_m1000_l20_raw_h14.json"
B3_H14 = ART5A_FINAL / "b3_inhouse_h14.json"
TB1_POLICY = ART5B_FINAL / "trading_policy_final.json"
FREEZE_VERSION = "v3"
PREVIOUS_FREEZE_VERSION = "v2"
MANIFEST_V1_PATH = OUT / "holdout_model_manifest_v1.json"     # superseded; kept unchanged
MANIFEST_V2_PATH = OUT / "holdout_model_manifest_v2.json"     # superseded by v3; kept unchanged
MANIFEST_V3_PATH = OUT / "holdout_model_manifest_v3.json"
MANIFEST_PATH = MANIFEST_V3_PATH   # authoritative; the guard resolves it from the registry
CORRECTION_PATH = OUT / "value_gate_correction_v1.json"
SPEC_PATH = OUT / "holdout_evaluation_spec_v1.json"
AMENDMENT_PATH = OUT / "prospective_clarifications_v1.json"
SPEC_AMENDMENT_PATH = OUT / "spec_amendment_v1.json"           # P5C-1c: G1/G2 integrity reads, ETH lookback, gates
HOLDOUT_OUT = OUT / "holdout"                                    # durable HOLDOUT-mode outputs
IDENTITY_RECORD = Path("artifacts/p4a/holdout_protocol_v1.json")  # P4a locked-file identity record
HOURLY_MANIFEST = Path("data/research/manifests/content/dataset_candles_1h_v4.json")
CONFIRMATION_PHRASE = "J'AUTORISE L'OUVERTURE UNIQUE DU HOLDOUT"
CLAIM_PATH = OUT / "holdout_opening_claim.json"
TIE_RULE = "stable_sort_by_input_row_order_with_rows_ordered_day_then_symbol_codepoint"


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
