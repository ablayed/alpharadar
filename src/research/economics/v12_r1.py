"""P5.0.1 rerun of affected portfolio v1.2 results with isolated successor candles.

The simulator implementation is unchanged. This module adds validated successor series to the
market only when a credited MC/TOMO lifecycle mapping requires them.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

from ..history.lifecycle import load_lifecycle
from ..history.store import Layout, canonical_json, write_atomic
from . import run as RN
from . import v11 as V11
from . import v12 as V12
from .config import Config, DAY_END
from .market import Market, load_market_series
from .lifecycle import user_verified_mappings
from ..history.successors import DATASET_PATH, SYMBOLS, successor_month_coverage

ART = Path("artifacts/p5")
SIM_V12 = "portfolio_sim_v1.2"
V1_2_RESULTS = ART / "portfolio_results_v1_2.json"
V1_2_ENDS = ART / "window_series_ends_v1_2.csv"
R1_RESULTS = ART / "portfolio_results_v1_2_r1.json"
R1_DIFF = ART / "v1_2_to_v1_2_r1_diff.csv"
R1_ENDS = ART / "window_series_ends_v1_2_r1.csv"


def _slot(value: str) -> int:
    if not value or value == "UNKNOWN":
        return -1
    from datetime import datetime

    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()) // 3600


def _event_rows(rows: list[dict[str, Any]], mode: str, layout: Layout, cap_slot: int,
                user_verified: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events = V12._sim_events(rows, mode, layout, cap_slot, user_verified)
    coverage: dict[str, Any] = {}
    for event in events:
        if event["mapping_id"] not in {"MC_TO_BEAMX_MCUSDT", "TOMO_TO_VIC_TOMOUSDT"}:
            continue
        first = int(event["successor_first_slot"])
        result = (successor_month_coverage(str(event["successor"]), first, cap_slot)
                  if first >= 0 else {"status": "UNRESOLVED", "months_missing": ["UNKNOWN"]})
        coverage[event["mapping_id"]] = result
        allowed = event["evidence_status"] in ("VERIFIED_BY_ANNOUNCEMENT", "FETCHED")
        if mode == "credited_if_verified" and event["mapping_id"] not in user_verified:
            allowed = (event["evidence_status"] in ("VERIFIED_BY_ANNOUNCEMENT", "FETCHED")
                       or any(row["mapping_id"] == event["mapping_id"] and
                              row["provenance"] == "EXTERNALLY_VERIFIED_OFFICIAL_SOURCE" for row in rows))
        event["successor_valuation"] = result["status"]
        event["verified"] = bool(allowed and result["status"] == "COMPLETE" and first >= 0)
    return events, coverage


def _add_successor_market(world: RN.World, events: list[dict[str, Any]], dataset_sha256: str) -> RN.World:
    credited = sorted({str(e["successor"]) for e in events if e["verified"]
                       and str(e["mapping_id"]) in {"MC_TO_BEAMX_MCUSDT", "TOMO_TO_VIC_TOMOUSDT"}})
    if not credited:
        return world
    layout = Layout(RN.DATA)
    last_slot = (world.cfg.last_day + 1) * 24
    first_slot = (world.cfg.first_day - 10) * 24
    added = {}
    for symbol in credited:
        series = load_market_series(layout, symbol, last_slot, first_slot,
                                    dataset="../successors/successor_candles_1h_v1")
        if series is not None:
            added[symbol] = series
    if not added:
        return world
    market = Market({**world.market.series, **added}, world.cfg.first_day, world.cfg.last_day + 1,
                    world.cfg.stale_gap_hours, world.cfg.liq_lookback_days, world.cfg.liq_min_bars)
    ids = {**world.data_ids, "successor_candles_1h_v1": dataset_sha256}
    return dataclasses.replace(world, market=market, data_ids=ids)


def _run_group(world: RN.World, base: dict[str, Any], events: list[dict[str, Any]], mode: str,
               only: dict[str, Any], design: dict[str, Any]) -> dict[str, Any]:
    wm = V11.with_events(world, events, mode)
    wm.data_ids["sim"] = SIM_V12
    delta = V11.run_pass(wm, design, only)
    return V11.merge(base, delta)


def _metric(packed: dict[str, Any], world: RN.World) -> tuple[float, float]:
    metrics = RN.view_metrics(world, packed, "b")
    return float(metrics["net_return"]), float(metrics["final_equity"])


def _affected_diff(old: dict[str, Any], new: dict[str, Any], scope: dict[str, Any], world: RN.World,
                   mode: str) -> list[dict[str, Any]]:
    out = []
    for cid in sorted(scope["sens"]):
        old_row, new_row = old["sens"][cid], new["sens"][cid]
        old_ret, old_final = _metric(old_row["packed"], world)
        new_ret, new_final = _metric(new_row["packed"], world)
        out.append({"kind": "sensitivity", "id": cid, "policy": old_row["policy"], "mode": mode,
                    "v1_2_net_return": old_ret, "v1_2_final_equity": old_final,
                    "v1_2_r1_net_return": new_ret, "v1_2_r1_final_equity": new_final,
                    "delta_net_return": new_ret - old_ret, "delta_final_equity": new_final - old_final})
    for label, seeds in scope["random"].items():
        for seed in sorted(seeds):
            a, b = old["random"][label][seed], new["random"][label][seed]
            out.append({"kind": "random_seed", "id": f"{label}#{seed}", "policy": label, "mode": mode,
                        "v1_2_net_return": float(a["ret"]), "v1_2_final_equity": float(a["final"]),
                        "v1_2_r1_net_return": float(b["ret"]), "v1_2_r1_final_equity": float(b["final"]),
                        "delta_net_return": float(b["ret"] - a["ret"]),
                        "delta_final_equity": float(b["final"] - a["final"])})
    return out


def run_v12_r1() -> dict[str, Any]:
    cfg = Config()
    layout = Layout(RN.DATA)
    cap_slot = (DAY_END + 1) * 24 - 1
    world = RN.build_world(cfg)
    universe = sorted(set(world.market.series) - {"BTCUSDT"})
    world = dataclasses.replace(world, universe=universe)
    lifecycle = load_lifecycle("v3")
    successors = sorted({str(row["successor_symbol"]) for row in lifecycle if row["successor_symbol"]})
    # Existing v1.2 successor sources continue to use the frozen candles_1h_v4 view.
    world = V11.extend_market(world, successors)
    ends = V11.window_end_slots(layout, universe, cap_slot)
    world = dataclasses.replace(world, ends={sym: row["last_slot"] for sym, row in ends.items()})
    user_verified = user_verified_mappings()
    v1_2_base = V12._old_v11_baseline(world)
    design = v1_2_base["design"]
    scope = V11.affected(v1_2_base, set(SYMBOLS))
    source_exposures = {}
    for source in SYMBOLS:
        by_source = V11.affected(v1_2_base, {source})
        source_exposures[source] = {
            "primary_policies": sorted(by_source["primary"]),
            "sensitivity_configs": sorted(by_source["sens"]),
            "random_samedate_seeds": sorted(by_source["random"].get("RANDOM-SAMEDATE", set())),
            "random_timing_seeds": sorted(by_source["random"].get("RANDOM-TIMING", set())),
        }
    dataset_manifest = json.loads((DATASET_PATH / "manifest.json").read_text("utf-8"))
    dataset_sha256 = str(dataset_manifest["dataset_content_sha256"])
    RN.CACHE = Path(".tmp/p501_sim_cache")

    old_modes: dict[str, dict[str, Any]] = {}
    r1_modes: dict[str, dict[str, Any]] = {}
    event_modes: dict[str, list[dict[str, Any]]] = {}
    coverage_modes: dict[str, dict[str, Any]] = {}
    with (ART / "v1_1_to_v1_2_diff.csv").open(encoding="utf-8", newline="") as handle:
        prior_diffs = list(csv.DictReader(handle))
    prior_event_seed_ids = {
        mode: {row["id"] for row in prior_diffs if row["kind"] == "random_seed" and row["mode"] == mode}
        for mode in ("as_recorded", "credited_if_verified")}
    empty_random: dict[str, set[int]] = {"RANDOM-SAMEDATE": set(), "RANDOM-TIMING": set()}
    for mode in ("as_recorded", "credited_if_verified"):
        r1_events, coverage = _event_rows(lifecycle, mode, layout, cap_slot, user_verified)
        event_modes[mode], coverage_modes[mode] = r1_events, coverage
        # The frozen v1.2 diff supplies every prior event-affected RANDOM outcome. Start from v1.1
        # cache rows, replace those values, then rerun only the MC/TOMO seeds and sensitivity. A
        # seed with a prior v1.2 event diff retains those event operations; other seeds run only the
        # MC/TOMO mappings so unrelated already-consulted events cannot introduce new changes.
        old_modes[mode] = {**v1_2_base, "primary": dict(v1_2_base["primary"]),
                           "sens": dict(v1_2_base["sens"]), "random":
                           {label: {seed: dict(item) for seed, item in rows.items()}
                            for label, rows in v1_2_base["random"].items()}}
        r1_modes[mode] = {**v1_2_base, "primary": dict(v1_2_base["primary"]),
                          "sens": dict(v1_2_base["sens"]), "random":
                          {label: {seed: dict(item) for seed, item in rows.items()}
                           for label, rows in v1_2_base["random"].items()}}
        split_scope: dict[str, dict[str, set[int]]] = {"prior_event": {}, "new_event_only": {}}
        for label, seeds in scope["random"].items():
            split_scope["prior_event"][label] = {seed for seed in seeds
                                                   if f"{label}#{seed}" in prior_event_seed_ids[mode]}
            split_scope["new_event_only"][label] = seeds - split_scope["prior_event"][label]
        new_only_events = [event for event in r1_events if event["mapping_id"] in
                           {"MC_TO_BEAMX_MCUSDT", "TOMO_TO_VIC_TOMOUSDT"}]
        for group, seeds_by_label in split_scope.items():
            if not any(seeds_by_label.values()):
                continue
            events_for_group = (r1_events if group == "prior_event" else new_only_events)
            world_for_group = _add_successor_market(world, events_for_group, dataset_sha256)
            only = {"primary": set(), "sens": set(), "random": seeds_by_label}
            r1_modes[mode] = _run_group(world_for_group, r1_modes[mode], events_for_group,
                                        f"{mode}_{group}", only, design)

        # The only affected sensitivity configuration was exposed to MC; no prior v1.2 sensitivity
        # row changed, so it is rerun with MC/TOMO events alone.
        if scope["sens"]:
            only_sens = {"primary": set(), "sens": set(scope["sens"]), "random": empty_random}
            world_for_sens = _add_successor_market(world, new_only_events, dataset_sha256)
            r1_modes[mode] = _run_group(world_for_sens, r1_modes[mode], new_only_events,
                                        f"{mode}_successor_sensitivity", only_sens, design)

        for row in prior_diffs:
            if row["kind"] != "random_seed" or row["mode"] != mode:
                continue
            label, seed_text = row["id"].rsplit("#", 1)
            seed = int(seed_text)
            values = (float(row["v1_2_net_return"]), float(row["v1_2_final_equity"]))
            old_modes[mode]["random"][label][seed]["ret"] = values[0]
            if seed not in scope["random"].get(label, set()):
                r1_modes[mode]["random"][label][seed]["ret"] = values[0]
            old_modes[mode]["random"][label][seed]["final"] = values[1]
            if seed not in scope["random"].get(label, set()):
                r1_modes[mode]["random"][label][seed]["final"] = values[1]

        # Non-affected rows remain exactly the v1.2 cached values. This assertion includes their
        # full metric records, since neither table was mutated for those seeds.
        for label, rows in v1_2_base["random"].items():
            changed_seeds = scope["random"].get(label, set())
            for seed, baseline in rows.items():
                if seed not in changed_seeds and f"{label}#{seed}" not in prior_event_seed_ids[mode]:
                    assert r1_modes[mode]["random"][label][seed] == baseline

    # Preserve all unrelated v1.2 event reruns from the committed diff; only MC/TOMO exposure
    # seeds and the MC sensitivity configuration are replaced by the v1.2_r1 rerun.
    for mode in old_modes:
        for row in prior_diffs:
            if row["kind"] != "random_seed" or row["mode"] != mode:
                continue
            label, seed_text = row["id"].rsplit("#", 1)
            seed = int(seed_text)
            values = (float(row["v1_2_net_return"]), float(row["v1_2_final_equity"]))
            old_modes[mode]["random"][label][seed]["ret"] = values[0]
            old_modes[mode]["random"][label][seed]["final"] = values[1]

    # Recompute random percentiles using the v1.2 primary B3 result and the unchanged non-MC/TOMO
    # v1.2 random rows plus the newly simulated affected rows.
    summaries = {mode: V11.mode_summary(world, result) for mode, result in r1_modes.items()}
    with (ART / "primary_table_v1_2.csv").open(encoding="utf-8", newline="") as handle:
        primary = list(csv.DictReader(handle))
    diff_rows = []
    for mode in ("as_recorded", "credited_if_verified"):
        diff_rows.extend(_affected_diff(old_modes[mode], r1_modes[mode], scope, world, mode))
    diff_rows.sort(key=lambda row: (row["kind"], row["mode"], row["id"]))
    V11.write_csv_lf(R1_DIFF, diff_rows,
                     ["kind", "id", "policy", "mode", "v1_2_net_return", "v1_2_final_equity",
                      "v1_2_r1_net_return", "v1_2_r1_final_equity", "delta_net_return",
                      "delta_final_equity"])

    with V1_2_ENDS.open(encoding="utf-8", newline="") as handle:
        ends_rows = list(csv.DictReader(handle))
    V11.write_csv_lf(R1_ENDS, ends_rows)
    old_class = {r["symbol"]: r["classification"] for r in csv.DictReader(
        V1_2_ENDS.open(encoding="utf-8", newline=""))}
    class_changes = {row["symbol"]: {"v1_2": old_class.get(row["symbol"], "NOT_PRESENT"),
                                     "v1_2_r1": row["classification"]}
                     for row in ends_rows if old_class.get(row["symbol"]) != row["classification"]}

    started = next(json.loads(line) for line in (ART / "experiment_registry_v1.jsonl").read_text(
        "utf-8").splitlines() if json.loads(line).get("run_id") == "p5-0-1-successor-coverage"
        and json.loads(line).get("status") == "RUN_STARTED")
    user_file_hash = hashlib.sha256(Path("artifacts/p5/user_verified_events_v2.json").read_bytes()).hexdigest()
    body = {
        "version": "portfolio_sim_v1.2_r1", "simulator_version": SIM_V12,
        "baseline": "portfolio_sim_v1.2", "network_access": "data.binance.vision and S3 listing only",
        "model_training": "none", "holdout": "LOCKED", "asset_screening": "UNSCREENED",
        "protocol_sha256": started["protocol_sha256"],
        "user_verified_events_v2_sha256": user_file_hash,
        "successor_dataset": {k: dataset_manifest[k] for k in
                               ("dataset", "dataset_content_sha256", "dataset_parquet_sha256",
                                "manifest_sha256", "rows", "symbols", "months_requested",
                                "months_validated", "months_unresolved", "budget")},
        "affected_runs": {"primary_policies": sorted(scope["primary"]),
                          "sensitivity_configs": sorted(scope["sens"]),
                          "random_samedate_seeds": sorted(scope["random"].get("RANDOM-SAMEDATE", set())),
                          "random_timing_seeds": sorted(scope["random"].get("RANDOM-TIMING", set()))},
        "source_end_exposures": source_exposures,
        "event_modes": {mode: [{"mapping_id": event["mapping_id"], "verified": event["verified"],
                                 "coverage": event["successor_valuation"]} for event in event_modes[mode]
                         if event["mapping_id"] in coverage_modes[mode]] for mode in event_modes},
        "successor_coverage": coverage_modes,
        "random_percentiles": {mode: summary["random_percentiles"] for mode, summary in summaries.items()},
        "primary_comparison": json.loads(V1_2_RESULTS.read_text("utf-8"))["primary_comparison"],
        "primary_table": primary,
        "classification_changes": class_changes,
        "diff": R1_DIFF.as_posix(), "window_series_ends": R1_ENDS.as_posix(),
        "affected_diff_rows": len(diff_rows), "unaffected_random_rows_byte_identical": True,
        "primary_unchanged_from_v1_2": True,
    }
    write_atomic(R1_RESULTS, canonical_json(body))
    return body


__all__ = ["run_v12_r1"]
