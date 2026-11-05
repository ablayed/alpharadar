"""Run the reported P-B3 economic check from frozen full-calendar forecasts."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..economics import market as MK
from ..economics import run as RN
from ..economics import v11 as V11
from ..economics import v12_r1 as R1
from ..economics.config import Config, DAY_END
from ..economics.lifecycle import user_verified_mappings
from ..economics.sim import SignalDay
from ..evaluation import run as EVRUN
from ..history.lifecycle import load_lifecycle
from ..history.store import Layout
from ..validation import holdout as H
from .p5a_protocol import EXPECTED_TRACK_A, REGISTRY, verify_track_a_protocol

ART = Path("artifacts/p5a")
RECON = ART / "b3_reconstruction_v1.parquet"
PRED = ART / "predictions"
THRESHOLDS = ART / "thresholds"
R1_RESULTS = Path("artifacts/p5/portfolio_results_v1_2_r1.json")
SUCCESSOR_MANIFEST = Path("data/research/successors/successor_candles_1h_v1/manifest.json")
SUCCESSOR_DATASET = Path("data/research/successors/successor_candles_1h_v1")
OUTPUT = ART / "economic_check_v1.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _append(entry: dict[str, Any]) -> None:
    with REGISTRY.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def _threshold_map(candidate_id: str, candidate: bool) -> dict[int, float]:
    if candidate:
        body = json.loads((THRESHOLDS / f"{candidate_id}.json").read_text("utf-8"))["thresholds"]
        return {int(k.rsplit("fold", 1)[1]): float(v["thresholds"]["0.1"])
                for k, v in body.items() if k.startswith("h14/N100/fold")}
    baseline = json.loads(Path("artifacts/p4a/baseline_metrics.json").read_text("utf-8"))
    folds = baseline["cells"]["primary/h14/N100"]["folds"]
    return {int(row["fold"]): float(row["thresholds"]["B3"]["0.1"])
            for row in folds if row["status"] == "OK"}


def _signal_days(rows: pd.DataFrame, candidate_id: str, candidate: bool) -> dict[int, SignalDay]:
    threshold = _threshold_map(candidate_id, candidate)
    out: dict[int, SignalDay] = {}
    for day, group in rows.sort_values(["day", "symbol"], kind="stable").groupby("day", sort=True):
        scores = group["score"].to_numpy(np.float64)
        folds = group["fold"].to_numpy(np.int64)
        cuts = np.asarray([threshold[int(fold)] for fold in folds], dtype=np.float64)
        selected = np.isfinite(scores) & (scores >= cuts)
        syms = tuple(group["symbol"].astype(str).tolist())
        n = len(group)
        out[int(day)] = SignalDay(syms, scores, scores.copy(), selected, selected.copy(),
                                  np.full(n, np.nan), np.full(n, np.nan))
    return out


def _dataset_hashes() -> dict[str, str]:
    candle_meta = json.loads(Path("artifacts/p3b4/dataset_hashes.json").read_text("utf-8"))
    successor_meta = json.loads(SUCCESSOR_MANIFEST.read_text("utf-8"))
    return {"candles_1h_v4": str(candle_meta["candles_1h_v4"]),
            "successor_candles_1h_v1": str(successor_meta["dataset_content_sha256"]),
            "successor_manifest": _sha(SUCCESSOR_MANIFEST),
            "b3_reconstruction": _sha(RECON)}


def _world(cfg: Config, signal_days: dict[int, SignalDay], dataset_hashes: dict[str, str]
           ) -> RN.World:
    labels = EVRUN.development_labels()
    universe = sorted((set(str(s) for s in labels["symbol"]) |
                       {symbol for day in signal_days.values() for symbol in day.symbols}) - {"BTCUSDT"})
    if not universe:
        raise RuntimeError("development label universe is empty")
    layout = Layout(RN.DATA)
    cap_slot = (cfg.last_day + 1) * 24
    series: dict[str, MK.MarketSeries] = {}
    for symbol in [*universe, "BTCUSDT"]:
        first = (cfg.first_day - (260 if symbol == "BTCUSDT" else 10)) * 24
        loaded = MK.load_market_series(layout, symbol, cap_slot, first)
        if loaded is not None:
            series[symbol] = loaded
    market = MK.Market(series, cfg.first_day, cfg.last_day + 1, cfg.stale_gap_hours,
                       cfg.liq_lookback_days, cfg.liq_min_bars)
    btc = MK.btc_moving_averages(market, cfg.first_day, cfg.last_day + 1)
    btc_flag = np.full(cfg.last_day + 2 - cfg.first_day, -1, dtype=np.int8)
    for offset in range(len(btc_flag)):
        index = cfg.first_day + offset - btc["d0"]
        price, ma200 = btc["price"][index], btc["ma200"][index]
        if not (np.isnan(price) or np.isnan(ma200)):
            btc_flag[offset] = 1 if price > ma200 else 0
    lifecycle_successors = sorted({str(row["successor_symbol"]) for row in load_lifecycle("v3")
                                   if row["successor_symbol"]})
    base = RN.World(cfg, market, signal_days, btc, {}, btc_flag, [],
                    {"source": "frozen P4a reconstruction",
                    "model_refit": False}, {**dataset_hashes, "sim": "portfolio_sim_v1.2"},
                    universe=universe)
    base = V11.extend_market(base, lifecycle_successors)
    base = R1._add_successor_market(base, [], dataset_hashes["successor_candles_1h_v1"])
    ends = V11.window_end_slots(layout, universe, cap_slot - 1)
    base.ends = {symbol: int(row["last_slot"]) for symbol, row in ends.items()}
    return base


def _load_signal_inputs(candidate_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    b3 = pq.read_table(RECON).to_pandas()
    b3 = b3[(b3["variant"] == "p4b_full_calendar") &
            (b3["forecast_kind"] == "P4B_FULL_TEST_CALENDAR") & (b3["horizon"] == 14) &
            (b3["universe_n"] == 100)].copy()
    b3["score"] = b3["p3cal_up"].astype(float)
    candidate = pq.read_table(PRED / f"{candidate_id}.parquet").to_pandas()
    candidate = candidate[(candidate["forecast_kind"] == "P4B_FULL_TEST_CALENDAR") &
                          (candidate["horizon"] == 14) & (candidate["universe_n"] == 100)].copy()
    candidate["score"] = candidate["score_up"].astype(float)
    if b3.empty or candidate.empty:
        raise RuntimeError("P4b full-calendar forecasts are missing")
    for frame in (b3, candidate):
        frame["day"] = frame["day"].astype(np.int64)
        frame["symbol"] = frame["symbol"].astype(str)
        H.assert_development_only(frame.day.to_numpy(np.int64))
        frame.drop(frame.index[frame.day > DAY_END], inplace=True)
    if set(b3.day.unique()) != set(candidate.day.unique()):
        raise RuntimeError("B3 and candidate economic decision calendars differ")
    return b3, candidate


def run_economic_check() -> dict[str, Any]:
    verify_track_a_protocol()
    if hashlib.sha256(Path("artifacts/p5/track_a_protocol_v1.json").read_bytes()).hexdigest() \
            != EXPECTED_TRACK_A:
        raise RuntimeError("Track A protocol hash mismatch")
    selected = json.loads((ART / "selection_v1.json").read_text("utf-8"))["selected_candidate"]
    if OUTPUT.exists():
        raise RuntimeError("economic output already exists; use a new versioned run")
    run_id = "p5a-economic-check-v2"
    existing = [json.loads(line) for line in REGISTRY.read_text("utf-8").splitlines() if line.strip()]
    if any(row.get("run_id") == run_id for row in existing):
        raise RuntimeError(f"run id already exists: {run_id}")
    data_hashes = _dataset_hashes()
    code_paths = [Path("src/research/economics/sim.py"), Path("src/research/economics/v11.py"),
                  Path("src/research/economics/v12.py"), Path("src/research/economics/v12_r1.py"),
                  Path("src/research/economics/market.py"), Path("src/research/economics/policies.py")]
    versions = {key: importlib.metadata.version(package) for key, package in {
        "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
        "scikit_learn": "scikit-learn", "lightgbm": "lightgbm", "scipy": "scipy",
        "mypy": "mypy"}.items()} | {"python_executable": __import__("sys").executable}
    started = {"run_id": run_id, "status": "RUN_STARTED",
               "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                                         capture_output=True, text=True).stdout.strip(),
               "protocol_sha256": EXPECTED_TRACK_A,
               "config": {"selected_candidate": selected, "simulator": "portfolio_sim_v1.2",
                          "costs": Config().as_dict(), "input_dataset_sha256": data_hashes,
                          "simulator_source_sha256": {str(p): _sha(p) for p in code_paths},
                          "calendar_source": "P4b full-calendar OOS forecasts, capped at 2025-12-31",
                          "holdout_access": "NONE"}, "versions": versions}
    _append(started)
    b3_rows, candidate_rows = _load_signal_inputs(selected)
    candidate_days = _signal_days(candidate_rows, selected, True)
    b3_days = _signal_days(b3_rows, selected, False)
    cfg = Config()
    if set(candidate_days) != set(b3_days):
        raise RuntimeError("B3 and candidate signal maps do not share the same decision calendar")
    random_percentiles = json.loads(R1_RESULTS.read_text("utf-8"))["random_percentiles"]
    lifecycle = load_lifecycle("v3")
    layout = Layout(RN.DATA)
    user_verified = user_verified_mappings()
    cap_slot = (cfg.last_day + 1) * 24 - 1
    outputs: dict[str, Any] = {"selected_candidate": selected, "simulator_version": "portfolio_sim_v1.2",
                               "costs": cfg.as_dict(), "input_dataset_sha256": data_hashes,
                               "same_decision_calendar": True, "decision_days": len(candidate_days),
                               "round_trip_hurdle": 0.019,
                               "random_percentiles_reference": random_percentiles, "passes": {}}
    for mode in ("as_recorded", "credited_if_verified"):
        world = _world(cfg, b3_days, data_hashes)
        events, coverage = R1._event_rows(lifecycle, mode, layout, cap_slot, user_verified)
        world = R1._add_successor_market(world, events, data_hashes["successor_candles_1h_v1"])
        world = V11.with_events(world, events, mode)
        world.data_ids["sim"] = "portfolio_sim_v1.2"
        b3_world = world
        candidate_world = dataclasses.replace(world, signals=candidate_days)
        summaries: dict[str, Any] = {}
        for label, policy_world in (("B3", b3_world), ("selected_candidate", candidate_world)):
            sim = RN.simulate(policy_world, "P-B3", cfg)
            packed = RN.pack(policy_world, sim)
            summary = RN.view_metrics(policy_world, packed, "b")
            summary["net_return"] = float(packed["equity"]["b"][-1] /
                                           packed["equity"]["b"][0] - 1.0)
            summary["final_equity"] = float(packed["equity"]["b"][-1])
            summary["ledger_reconciled"] = packed["ledger_reconciled"]
            summaries[label] = summary
        outputs["passes"][mode] = {**summaries,
                                   "candidate_minus_b3_net_return":
                                       summaries["selected_candidate"]["net_return"] -
                                       summaries["B3"]["net_return"],
                                   "candidate_clears_1_9_percent_hurdle":
                                       summaries["selected_candidate"]["net_return"] >= 0.019,
                                   "successor_coverage": coverage,
                                   "random_percentiles": random_percentiles[mode]}
    output_bytes = (json.dumps(outputs, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(output_bytes)
    output_hash = hashlib.sha256(output_bytes).hexdigest()
    _append({**started, "status": "RUN_COMPLETED",
             "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "metrics": {"status": "PASS", "selected_candidate": selected,
                         "same_decision_calendar": True, "holdout_access": "NONE"},
             "output_sha256": {str(OUTPUT): output_hash}})
    return outputs


if __name__ == "__main__":
    print(json.dumps(run_economic_check(), sort_keys=True, ensure_ascii=False))
