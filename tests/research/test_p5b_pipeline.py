"""T138 determinism and structural checks of the full Track B pipeline on the frozen real inputs.

Only hashes and structural counts are asserted; no performance number is used by these tests.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.research.p5b import data as D
from src.research.p5b import protocol as P
from src.research.p5b import run as RN

pytestmark = pytest.mark.skipif(not D.FEATURES_PATH.exists(), reason="frozen research data not available")


def test_t138_two_identical_runs_have_identical_decisions_fills_equity_and_hashes(tmp_path: Path) -> None:
    first = RN.evaluate_family(tmp_path / "a", random_runs=3, register=False)
    second = RN.evaluate_family(tmp_path / "b", random_runs=3, register=False)
    assert first["output_sha256"] == second["output_sha256"]
    for name in ("weekly_decisions.parquet", "fills.parquet", "daily_equity.parquet",
                 "forecasts_full_calendar.parquet", "random_timing_summary.csv", "b13_statistics.csv"):
        assert first["output_sha256"][name] == second["output_sha256"][name], name
    assert first["selection"]["selected"] == second["selection"]["selected"]


def test_pipeline_structure_purge_tail_calendar_and_candidate_budget(tmp_path: Path) -> None:
    out = tmp_path / "run"
    summary = RN.evaluate_family(out, random_runs=0, register=False)
    decisions = pd.read_parquet(out / "weekly_decisions.parquet")
    forecasts = pd.read_parquet(out / "forecasts_full_calendar.parquet")
    daily = pd.read_parquet(out / "daily_equity.parquet")
    assert summary["decision_days"] == 1280 and len(forecasts) == 1280
    assert set(decisions["run"]) == set(P.CANDIDATES)
    for cid in P.CANDIDATES:
        rows = decisions[decisions["run"] == cid]
        assert len(rows) == 183 and rows["purge_tail"].sum() > 0     # purge-tail Mondays are simulated
        assert (rows["day"] + 3).mod(7).eq(0).all()                   # Monday decisions only
        assert (daily[daily["run"] == cid]["equity"] > 0).all()
        assert len(daily[daily["run"] == cid]) == 1281
        assert (rows[["target_btc", "target_eth", "target_cash"]].sum(axis=1).round(12) == 1.0).all()
    assert forecasts["purge_tail"].sum() == 14 * 29
    assert not forecasts["p_down_tb3"].isna().any() and not forecasts["rel_pred"].isna().any()
    assert (forecasts["day"].max() < D.HOLDOUT_START) and daily["day"].max() < D.HOLDOUT_START
    assert all(v["valid"] for v in summary["validity"].values())
