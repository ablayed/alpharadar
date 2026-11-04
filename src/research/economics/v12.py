"""Offline P5.0 P4b rerun using lifecycle_v3 (``portfolio_sim_v1.2``).

No evidence URL is fetched. Frozen v1.1 pass caches are reused for unaffected portfolios; only runs
holding affected source symbols at their archived end are recomputed for each event mode.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import pickle
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from ..history.lifecycle import load_lifecycle
from ..history.store import Layout, canonical_json, write_atomic
from . import events as E
from . import run as RN
from . import v11 as V11
from .lifecycle import user_verified_mappings
from .config import Config, DAY_END, DAY_START

ART = Path("artifacts/p5")
SIM_V12 = "portfolio_sim_v1.2"


def _slot(value: str) -> int:
    if not value or value == "UNKNOWN":
        return -1
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()) // 3600


def _sim_events(rows: list[dict[str, Any]], mode: str, layout: Any, cap_slot: int,
                verified_by_user: set[str]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        if not row["successor_symbol"] or not row["ratio"]:
            continue
        old = str(row["source_symbol"])
        new = str(row["successor_symbol"])
        source_last, successor_first = _slot(str(row["source_last_candle"])), _slot(str(row["successor_first_candle"]))
        try:
            ratio = str(row["ratio"])
            from decimal import Decimal
            if Decimal(ratio) <= 0:
                continue
        except Exception:
            continue
        in_window = DAY_START * 24 <= source_last <= cap_slot
        allowed = row["evidence_status"] in ("VERIFIED_BY_ANNOUNCEMENT", "FETCHED")
        if row["mapping_id"] in verified_by_user:
            allowed = True
        elif mode == "credited_if_verified" and row["provenance"] == "EXTERNALLY_VERIFIED_OFFICIAL_SOURCE":
            allowed = True
        coverage = E.successor_coverage(layout, new, successor_first, cap_slot) if successor_first >= 0 else {
            "status": "UNRESOLVED"}
        verified = bool(allowed and in_window and coverage["status"] == "COMPLETE"
                        and successor_first >= 0)
        if mode == "as_recorded" and row["mapping_id"] in verified_by_user:
            verified = bool(in_window and coverage["status"] == "COMPLETE" and successor_first >= 0)
        result.append({"event_id": row["event_id"], "mapping_id": row["mapping_id"],
                       "type": row["type"], "old_symbol": old, "successor": new,
                       "old_units": "1", "new_units": ratio, "ratio": ratio,
                       "old_last_slot": source_last, "successor_first_slot": successor_first,
                       "verified": verified, "evidence_status": row["evidence_status"],
                       "ratio_text": ratio, "mode": mode, "in_window": in_window,
                       "successor_valuation": coverage["status"]})
    return result


def _old_v11_baseline(w0: RN.World) -> dict[str, Any]:
    """Load the frozen v1.1 uncredited full pass from its deterministic cache, read-only."""
    # These six cache-key tuples are the frozen v1.1 event identity, recorded here so this runner
    # never opens an older lifecycle table directly.
    old_rows = [
        ("VEN_TO_VET_2018", "VENUSDT", "VETUSDT", False, 1.0, 100.0),
        ("NPXS_TO_PUNDIX_2021", "NPXSUSDT", "PUNDIXUSDT", False, 1000.0, 1.0),
        ("BCC_FORK_2018", "BCCUSDT", "BCHABCUSDT", False, 1.0, 0.0),
        ("EOS_TO_A_2025", "EOSUSDT", "AUSDT", False, 1.0, 1.0),
        ("MATIC_TO_POL_2024", "MATICUSDT", "POLUSDT", False, 1.0, 1.0),
        ("FTM_TO_S_2025", "FTMUSDT", "SUSDT", False, 1.0, 1.0),
    ]
    ident = hashlib.sha256(json.dumps(old_rows,
                                      sort_keys=True).encode()).hexdigest()[:16]
    ids = {**w0.data_ids, "sim": V11.V11, "events": ident, "mode": "uncredited"}
    w = dataclasses.replace(w0, data_ids=ids, counters=Counter())
    key = hashlib.sha256(json.dumps({"mode": "uncredited", "tag": "full", "ids": ids, "only": None},
                                    sort_keys=True).encode()).hexdigest()[:20]
    path = RN.CACHE / f"v11_pass_{key}.pkl"
    if path.exists():
        return cast(dict[str, Any], pickle.loads(path.read_bytes()))
    # If the exact cache is absent, calculate the frozen baseline once, still without writing a
    # cache outside the P5 output area.
    fallback = dataclasses.replace(w, corporate=[])
    return V11.strip(V11.run_pass(fallback, None, None))


def _compare_with_baseline(base: dict[str, Any], updated: dict[str, Any], source_symbols: set[str],
                           mode: str) -> list[dict[str, Any]]:
    raw = V11.diff_rows(base, updated, source_symbols)
    out = []
    for row in raw:
        out.append({"kind": row["kind"], "id": row["id"], "policy": row["policy"], "mode": mode,
                    "source_symbols_held_at_end": row["event_symbols_held_at_end"],
                    "v1_1_net_return": row["v1_net_return"], "v1_1_final_equity": row["v1_final_equity"],
                    "v1_2_net_return": row["v1_1_net_return"], "v1_2_final_equity": row["v1_1_final_equity"],
                    "delta_return_pp": row["delta_return_pp"], "event_applied": row["event_applied"]})
    return out


def refresh_seed_exposure_artifact(result_path: Path = ART / "portfolio_results_v1_2.json",
                                   diff_path: Path = ART / "v1_1_to_v1_2_diff.csv") -> None:
    """Record the requested MC and FET random-seed exposure lists from the frozen baseline and rerun."""
    result = json.loads(result_path.read_text("utf-8"))
    cache_path = RN.CACHE / "v11_pass_c3cf9f16b15d08de4daa.pkl"
    base = pickle.loads(cache_path.read_bytes())
    mc_rows = {label: sorted(seed for seed, item in base["random"][label].items()
                             if "MCUSDT" in item["open_at_end"])
               for label in ("RANDOM-SAMEDATE", "RANDOM-TIMING")}
    with diff_path.open(encoding="utf-8", newline="") as handle:
        diff = list(csv.DictReader(handle))
    sources = {"AGIXUSDT", "OCEANUSDT"}
    fet_seeds = sorted({row["id"] for row in diff if row["mode"] == "credited_if_verified"
                        and row["kind"] == "random_seed"
                        and sources & set(row["source_symbols_held_at_end"].split(";"))})
    conditional = result["event_modes"]["credited_if_verified"]
    mc: dict[str, Any] = next((row for row in conditional if row["mapping_id"] == "MC_TO_BEAMX_MCUSDT"), {})
    result["event_seed_exposures"] = {
        "MCUSDT_1_to_100": {"as_recorded_credited": False, "credited_if_verified_credited": False,
                             "coverage": mc.get("coverage", "UNKNOWN"),
                             "RANDOM-SAMEDATE": mc_rows["RANDOM-SAMEDATE"],
                             "RANDOM-TIMING": mc_rows["RANDOM-TIMING"]},
        "FET_0_43": {"source_mappings": ["AGIXUSDT -> FETUSDT (0.433350)",
                                          "OCEANUSDT -> FETUSDT (0.433226)"],
                     "credited_if_verified": True, "RANDOM-TIMING": fet_seeds,
                     "RANDOM-SAMEDATE": []},
    }
    write_atomic(result_path, canonical_json(result))


def run_v12() -> dict[str, Any]:
    cfg = Config()
    layout = Layout(RN.DATA)
    cap_slot = (DAY_END + 1) * 24 - 1
    world = RN.build_world(cfg)
    universe = sorted(set(world.market.series) - {"BTCUSDT"})
    world = dataclasses.replace(world, universe=universe)
    all_rows = load_lifecycle("v3")
    source_symbols = {str(row["source_symbol"]) for row in all_rows if row["successor_symbol"] and row["ratio"]}
    successors = sorted({str(row["successor_symbol"]) for row in all_rows if row["successor_symbol"]})
    world = V11.extend_market(world, successors)
    ends = V11.window_end_slots(layout, universe, cap_slot)
    world = dataclasses.replace(world, ends={s: b["last_slot"] for s, b in ends.items()})
    user_verified = user_verified_mappings()
    uncredited_events = _sim_events(all_rows, "as_recorded", layout, cap_slot, user_verified)
    conditional_events = _sim_events(all_rows, "credited_if_verified", layout, cap_slot, user_verified)
    v11_base = _old_v11_baseline(world)
    design = v11_base["design"]

    modes: dict[str, dict[str, Any]] = {}
    for mode, evs in (("as_recorded", uncredited_events), ("credited_if_verified", conditional_events)):
        active_sources = {str(e["old_symbol"]) for e in evs if e["verified"]}
        affected = V11.affected(v11_base, active_sources)
        wmode = V11.with_events(world, evs, mode)
        wmode.data_ids["sim"] = SIM_V12
        delta = V11.strip(V11.run_pass(wmode, design, affected)) if any(affected.values()) else {
            "primary": {}, "sens": {}, "random": {}, "design": design}
        modes[mode] = V11.merge(v11_base, delta)

    ref = V11.v1_reference()
    summaries = {mode: V11.mode_summary(world, result) for mode, result in modes.items()}
    diff_rows = _compare_with_baseline(v11_base, modes["credited_if_verified"],
                                       {e["old_symbol"] for e in conditional_events if e["verified"]},
                                       "credited_if_verified")
    diff_rows += _compare_with_baseline(v11_base, modes["as_recorded"],
                                        {e["old_symbol"] for e in uncredited_events if e["verified"]},
                                        "as_recorded")
    diff_rows.sort(key=lambda row: (row["mode"], row["kind"], row["id"]))
    mc_rows = {label: sorted(seed for seed, item in v11_base["random"][label].items()
                             if "MCUSDT" in item["open_at_end"])
               for label in ("RANDOM-SAMEDATE", "RANDOM-TIMING")}
    fet_sources = {"AGIXUSDT", "OCEANUSDT"}
    fet_seeds = sorted(row["id"] for row in diff_rows
                       if row["mode"] == "credited_if_verified" and row["kind"] == "random_seed"
                       and fet_sources & set(row["source_symbols_held_at_end"].split(";")))
    V11.write_csv_lf(ART / "v1_1_to_v1_2_diff.csv", diff_rows,
                     ["kind", "id", "policy", "mode", "source_symbols_held_at_end", "v1_1_net_return",
                      "v1_1_final_equity", "v1_2_net_return", "v1_2_final_equity", "delta_return_pp",
                      "event_applied"])
    V11.write_csv_lf(ART / "primary_table_v1_2.csv", V11.primary_rows(
        summaries["as_recorded"], summaries["credited_if_verified"], ref))
    registered = source_symbols
    candidate_rows = V11.ends_table(ends, V11.held_counts(modes["as_recorded"]), registered,
                                    V11.load_candidates())
    V11.write_csv_lf(ART / "window_series_ends_v1_2.csv", candidate_rows)
    old_class = {r["symbol"]: r["classification"] for r in csv.DictReader(
        Path("artifacts/p4b/window_series_ends.csv").open(encoding="utf-8", newline=""))}
    class_diff = {r["symbol"]: {"v1_1": old_class.get(r["symbol"], "NOT_PRESENT"),
                                "v1_2": r["classification"],
                                "changed": old_class.get(r["symbol"]) != r["classification"]}
                  for r in candidate_rows if old_class.get(r["symbol"]) != r["classification"]}
    result = {"version": SIM_V12, "baseline_artifact": "portfolio_sim_v1.1", "network_access": "none",
              "deterministic": True, "seeds": RN.SEEDS, "random_runs": RN.RANDOM_RUNS,
              "rows": len(all_rows), "mapping_count": len({r["mapping_id"] for r in all_rows}),
              "event_modes": {mode: [{"mapping_id": e["mapping_id"], "type": e["type"],
                                      "source": e["old_symbol"], "successor": e["successor"],
                                      "ratio": e["ratio"], "verified": e["verified"],
                                      "coverage": e["successor_valuation"]} for e in evs]
                              for mode, evs in (("as_recorded", uncredited_events),
                                                ("credited_if_verified", conditional_events))},
              "classification_changes": class_diff,
              "event_seed_exposures": {
                  "MCUSDT_1_to_100": {"as_recorded_credited": False,
                                       "credited_if_verified_credited": False,
                                       "coverage": next((e["successor_valuation"] for e in conditional_events
                                                         if e["mapping_id"] == "MC_TO_BEAMX_MCUSDT"), "UNKNOWN"),
                                       "RANDOM-SAMEDATE": mc_rows["RANDOM-SAMEDATE"],
                                       "RANDOM-TIMING": mc_rows["RANDOM-TIMING"]},
                  "FET_0_43": {"source_mappings": ["AGIXUSDT -> FETUSDT (0.433350)",
                                                    "OCEANUSDT -> FETUSDT (0.433226)"],
                              "credited_if_verified": True, "RANDOM-TIMING": fet_seeds,
                              "RANDOM-SAMEDATE": []}},
              "random_percentiles": {mode: s["random_percentiles"] for mode, s in summaries.items()},
              "primary_comparison": {mode: s["comparisons"] for mode, s in summaries.items()},
              "diff_rows": len(diff_rows), "credited_if_verified_rows": sum(bool(e["verified"]) for e in conditional_events),
              "model_training": "none"}
    write_atomic(ART / "portfolio_results_v1_2.json", canonical_json(result))
    return result


__all__ = ["run_v12", "refresh_seed_exposure_artifact"]
