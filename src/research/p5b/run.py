"""H4-H7: fit folds, generate decisions, simulate the six candidates and benchmarks, evaluate, select."""
from __future__ import annotations

import hashlib
import json
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]

from ..economics import policies as PO
from ..economics.config import Config
from ..economics.sim import SimResult
from ..evaluation import run as EVRUN
from ..evaluation.p5_protocol import register_candidate, tb3_degeneracy
from ..features.features_v1 import FEATURE_HASH
from . import data as D
from . import engine as E
from . import models as MD
from . import protocol as P
from . import stats as S

ATTEMPT = "v1"
CAND_DESCRIPTION = {
    "TB1": "BTC trend (200d) with 60-day volatility target, otherwise cash",
    "TB2": "Logistic P(DOWN 28d) < tau -> BTC else cash",
    "TB3": "LightGBM P(DOWN 28d) < tau -> BTC else cash",
    "TB4": "TB2 with REL ETH substitution",
    "TB5": "TB3 with REL ETH substitution",
    "TB6": "TB1 weight with REL ETH substitution"}
BENCH = ("BTC-TREND", "BTC-50/200", "BH-BTC")
Frame = Any
F64 = npt.NDArray[np.float64]


def _sha_json(value: Any) -> str:
    return P.sha256_bytes(P.canonical_bytes(value))


def implementation_hashes() -> dict[str, str]:
    return {str(p).replace("\\", "/"): P.sha256_file(p) for p in sorted(Path("src/research/p5b").glob("*.py"))}


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = P.canonical_bytes(value)
    path.write_bytes(body)
    return P.sha256_bytes(body)


def write_csv(path: Path, frame: Frame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")
    return P.sha256_file(path)


def write_parquet(path: Path, frame: Frame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd", engine="pyarrow")
    return P.sha256_file(path)


# --------------------------------------------------------------------------- registration
def register_runs(attempt: str, hashes: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Register TB1-TB6 (budget guard) and write one RUN_STARTED each before any fit."""
    protocol = json.loads(P.TRACK_B.read_text("utf-8"))
    started: dict[str, dict[str, Any]] = {}
    versions = P.environment()
    sha = P.git_sha()
    impl = implementation_hashes()
    for cid in P.CANDIDATES:
        P.enforce_candidate_budget(cid)
        register_candidate("B", cid, config={"definition": protocol["candidates"][cid]})
        entry = {"run_id": f"{P.CANDIDATE_RUN_PREFIX}{cid}-{attempt}", "candidate_id": cid,
                 "status": "RUN_STARTED", "track": "B", "timestamp_utc": P.utc_now(), "git_sha": sha,
                 "protocol_sha256": P.EXPECTED_TRACK_B,
                 "config": {"description": CAND_DESCRIPTION[cid], "definition": protocol["candidates"][cid],
                            "simulator": "portfolio_sim_v1.2", "costs": Config().as_dict(),
                            "tau_quantile": MD.TAU_QUANTILE, "rel_switch_threshold": MD.REL_SWITCH_THRESHOLD,
                            "logistic": MD.LOGISTIC_CONFIG, "lightgbm": MD.LGB_PARAMS,
                            "rel_alpha": MD.REL_ALPHA, "band": E.BAND, "round_trip_cap": E.ROUND_TRIP_CAP,
                            "holdout_access": "NONE"},
                 "input_sha256": hashes, "implementation_sha256": impl, "versions": versions,
                 "seeds": dict(P.SEEDS)}
        P.append_registry(entry)
        started[cid] = entry
    return started


def complete_runs(started: dict[str, dict[str, Any]], status: str, metrics: dict[str, Any],
                  outputs: dict[str, str], per_candidate: dict[str, dict[str, Any]] | None = None) -> None:
    for cid, entry in started.items():
        extra = (per_candidate or {}).get(cid, {})
        P.append_registry({**entry, "status": "RUN_COMPLETED", "timestamp_utc": P.utc_now(),
                           "metrics": {"status": status, **metrics, **extra}, "output_sha256": outputs})


# --------------------------------------------------------------------------- core evaluation
def _decisions_frame(policy: E.TargetWeightPolicy, name: str, forecasts: Frame) -> Frame:
    frame = pd.DataFrame(policy.decisions)
    frame.insert(0, "run", name)
    frame["date"] = [S.day_to_date(int(d)).isoformat() for d in frame["day"]]
    meta = forecasts[["day", "fold", "purge_tail"]]
    return frame.merge(meta, on="day", how="left", validate="one_to_one")


def _run_candidate(world: E.World, cid: str, tables: E.SignalTables, forecasts: Frame
                   ) -> dict[str, Any]:
    policy = E.TargetWeightPolicy(cid, E.candidate_signal(cid, tables))
    result = E.run_policy(world, policy)
    out: dict[str, Any] = {"name": cid, "policy": policy, "result": result, "valid": True,
                           "invalid_reason": None, "kind": "candidate"}
    try:
        out["replay"] = E.replay_accounting(world, result, mondays_only=True)
        posthoc = E.round_trips_from_fills(result.ledger.fills)
        inloop = Counter({(s, y): n for s in E.ASSETS for y, n in policy.round_trips[s].items()})
        if +posthoc["round_trips"] != +inloop:
            raise E.IntegrityError("in-loop and fill-derived round trips disagree")
        if len(result.days) != 1281:
            raise E.IntegrityError("economic calendar is not the 1,280-day P5A calendar")
    except E.IntegrityError as exc:
        out["valid"], out["invalid_reason"] = False, str(exc)
    out["decisions"] = _decisions_frame(policy, cid, forecasts)
    return out


def _run_benchmark(world: E.World, name: str, cfg: Config, pe: dict[int, float] | None = None
                   ) -> dict[str, Any]:
    pol = PO.build_policy("EXPO-MATCH-CAUSAL" if name.startswith("EXPO") else name, cfg)
    result = E.run_policy(world, pol, planned_exposure_source=pe)
    return {"name": name, "result": result, "replay": E.replay_accounting(world, result),
            "valid": True, "kind": "benchmark", "policy": pol}


def _cash_benchmark(world: E.World) -> dict[str, Any]:
    n = world.cfg.last_day + 2 - world.cfg.first_day
    cap = float(world.cfg.capital)
    eq = np.full(n, cap)
    return {"name": "Cash", "kind": "benchmark", "valid": True, "result": None,
            "replay": {"cash": eq, "btc_value": np.zeros(n), "eth_value": np.zeros(n), "equity": eq,
                       "btc_share": np.zeros(n), "eth_share": np.zeros(n), "cash_share": np.ones(n)},
            "equity": eq}


def _equity(run: dict[str, Any]) -> F64:
    if "equity" in run:
        return np.asarray(run["equity"], dtype=np.float64)
    return np.asarray(run["result"].equity["b"], dtype=np.float64)


def _totals(run: dict[str, Any]) -> dict[str, float]:
    if run["result"] is None:
        return {"fees": 0.0, "slippage_cost": 0.0, "gross_traded": 0.0, "fills": 0.0}
    return dict(run["result"].totals)


def _trade_counts(run: dict[str, Any]) -> dict[str, Any]:
    result: SimResult | None = run["result"]
    if result is None:
        return {"entries": 0, "exits": 0, "round_trips": 0, "entries_btc": 0, "entries_eth": 0,
                "round_trips_btc": 0, "round_trips_eth": 0, "round_trips_by_asset_year": "{}",
                "blocked_orders": 0, "partial_fills": 0, "expired_entries": 0, "skipped_orders": 0,
                "deferred_by_gap": 0, "size_capped": 0, "pending_orders_at_end": 0}
    posthoc = E.round_trips_from_fills(result.ledger.fills)
    ev = Counter(e["type"] for e in result.events)
    trips = posthoc["round_trips"]
    entries = posthoc["entries"]
    by_asset_year = {f"{s[:3]}-{y}": int(n) for (s, y), n in sorted(trips.items())}
    blocked = len(run["policy"].blocked) if isinstance(run["policy"], E.TargetWeightPolicy) else 0
    return {"entries": int(sum(entries.values())), "exits": int(sum(trips.values())),
            "round_trips": int(sum(trips.values())),
            "entries_btc": int(sum(n for (s, _), n in entries.items() if s == E.BTC)),
            "entries_eth": int(sum(n for (s, _), n in entries.items() if s == E.ETH)),
            "round_trips_btc": int(sum(n for (s, _), n in trips.items() if s == E.BTC)),
            "round_trips_eth": int(sum(n for (s, _), n in trips.items() if s == E.ETH)),
            "round_trips_by_asset_year": json.dumps(by_asset_year, sort_keys=True),
            "blocked_orders": blocked, "partial_fills": int(ev["PARTIAL_FILL"]),
            "expired_entries": int(ev["ENTRY_EXPIRED"]), "skipped_orders": int(ev["SKIPPED"]),
            "deferred_by_gap": int(ev["DEFERRED_BY_GAP"]), "size_capped": int(ev["SIZE_CAPPED"]),
            "pending_orders_at_end": len(result.pending_at_end)}


def _metrics_row(run: dict[str, Any], days: npt.NDArray[np.int64]) -> dict[str, Any]:
    eq = _equity(run)
    perf = S.performance(eq, days, _totals(run))
    rep = run["replay"]
    risky = np.asarray(rep["btc_share"] + rep["eth_share"], dtype=np.float64)
    row: dict[str, Any] = {"run": run["name"], "valid": run["valid"], **perf,
                           "avg_btc_exposure": float(np.nanmean(rep["btc_share"])),
                           "avg_eth_exposure": float(np.nanmean(rep["eth_share"])),
                           "avg_risky_exposure": float(np.nanmean(risky)),
                           "avg_cash_share": float(np.nanmean(rep["cash_share"])),
                           **_trade_counts(run)}
    return row


def random_timing(world: E.World, candidate: dict[str, Any], reps: int) -> dict[str, Any]:
    """P4b-convention RANDOM-TIMING matched to the candidate's own Monday exposure targets."""
    timing = E.timing_pool_from_decisions(candidate["decisions"])
    net, mdd, expo, growth, trips = [], [], [], [], []
    ref_days = candidate["result"].days
    for seed in range(reps):
        rng = np.random.default_rng([P.SEEDS["random"], 2, seed])
        policy = E.TargetWeightPolicy(f"RANDOM-TIMING[{candidate['name']}]",
                                      E.random_timing_signal(timing, rng))
        result = E.run_policy(world, policy)
        if not result.ledger.reconcile()["reconciled"]:
            raise E.IntegrityError(f"RANDOM-TIMING seed {seed}: ledger not reconciled")
        eq = np.asarray(result.equity["b"], dtype=np.float64)
        net.append(eq[-1] / eq[0] - 1.0)
        mdd.append(S.max_drawdown_fraction(eq))
        expo.append(float(np.mean(result.exposure)))
        growth.append(float(np.mean(S.log_returns(eq))) * S.ANNUALISE)
        trips.append(sum(E.round_trips_from_fills(result.ledger.fills)["round_trips"].values()))
    del ref_days
    return {"rate": timing.rate, "pool_size": len(timing.pool), "net_return": np.array(net),
            "max_drawdown": np.array(mdd), "exposure": np.array(expo), "log_growth": np.array(growth),
            "round_trips": np.array(trips, dtype=np.float64)}


def degeneracy_status(cid: str, forecasts: Frame, fits: list[MD.FoldFit]) -> dict[str, Any]:
    """I4: existing tb3_degeneracy helper on pooled purged test P(DOWN) and all fold trees."""
    if cid in ("TB1", "TB6"):
        return {"degenerate": False, "applicable": False, "basis": "no fitted DOWN model"}
    column = "p_down_tb2" if cid in ("TB2", "TB4") else "p_down_tb3"
    stat = forecasts[~forecasts["purge_tail"]][column].to_numpy(np.float64)
    stat = stat[np.isfinite(stat)]
    leaves = [c for fit in fits for c in fit.leaf_counts] if column == "p_down_tb3" else []
    key = "tb2" if column == "p_down_tb2" else "tb3"
    fold_flags = []
    for fit in fits:
        sd = fit.detail[f"{key}_p_down_sd_test_stat"]
        trees = fit.leaf_counts if key == "tb3" else []
        fold_flags.append(bool(not np.isfinite(sd) or sd < 1e-4 or (trees and all(c < 2 for c in trees))))
    return {"degenerate": bool(tb3_degeneracy(stat, leaves)), "applicable": True,
            "pooled_test_rows": int(len(stat)), "pooled_test_sd": float(np.std(stat)) if len(stat) else None,
            "trees": len(leaves), "trees_below_2_leaves": int(sum(c < 2 for c in leaves)),
            "folds_flagged_degenerate": int(sum(fold_flags)), "fold_flags": fold_flags,
            "inherits_from": "TB2" if cid == "TB4" else "TB3" if cid == "TB5" else None}


def fold_model_manifest(fits: list[MD.FoldFit]) -> dict[str, Any]:
    folds = []
    for fit in fits:
        folds.append({"fold": fit.fold, "detail": fit.detail, "tau": fit.tau,
                      "model_sha256": {k: _sha_json(v) for k, v in fit.params.items()}, "params": fit.params})
    return {"version": "p5b_fold_models_v1", "feature_definition_sha256": FEATURE_HASH, "folds": folds}


def evaluate_family(out_dir: Path, random_runs: int = S.REPLICATES, register: bool = True,
                    attempt: str = ATTEMPT) -> dict[str, Any]:
    """Run H4-H7 and write every development artifact into ``out_dir``."""
    started_at = time.time()
    P.verify_protocols()
    env = P.verify_locked_environment()
    hashes = P.frozen_input_hashes()
    started: dict[str, dict[str, Any]] = {}
    family_entry: dict[str, Any] = {}
    if register:
        started = register_runs(attempt, hashes)
        family_entry = {"run_id": f"p5b-track-b-evaluation-{attempt}", "status": "RUN_STARTED", "track": "B",
                        "timestamp_utc": P.utc_now(), "git_sha": P.git_sha(),
                        "protocol_sha256": P.EXPECTED_TRACK_B,
                        "config": {"candidates": list(P.CANDIDATES), "random_runs": random_runs,
                                   "bootstrap": {"block": S.BLOCK_DAYS, "reps": S.REPLICATES, "seed": S.SEED},
                                   "holdout_access": "NONE"}, "versions": env,
                        "implementation_sha256": implementation_hashes()}
        P.append_registry(family_entry)
    try:
        summary, outputs = _evaluate(out_dir, random_runs)
    except BaseException as exc:
        if register:
            complete_runs(started, "FAILED", {"error": f"{type(exc).__name__}: {exc}",
                                              "traceback_tail": traceback.format_exc()[-1500:]}, {})
            P.append_registry({**family_entry, "status": "RUN_COMPLETED", "timestamp_utc": P.utc_now(),
                               "metrics": {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}})
        raise
    summary["runtime_seconds"] = time.time() - started_at
    if register:
        per = {c: {"b13": summary["b13"][c]["b13"], "total_net_return": summary["metrics"][c]["total_net_return"],
                   "max_drawdown": summary["metrics"][c]["max_drawdown"],
                   "eligible": summary["eligibility"][c]["eligible"]} for c in P.CANDIDATES}
        complete_runs(started, "PASS", {"selected": summary["selection"]["selected"],
                                        "selection_status": summary["selection"]["status"],
                                        "holdout_access": "NONE"}, outputs, per)
        P.append_registry({**family_entry, "status": "RUN_COMPLETED", "timestamp_utc": P.utc_now(),
                           "metrics": {"status": "PASS", "selection_status": summary["selection"]["status"],
                                       "selected": summary["selection"]["selected"],
                                       "holdout_access": "NONE"}, "output_sha256": outputs})
    summary["output_sha256"] = outputs
    return summary


def _evaluate(out_dir: Path, random_runs: int) -> tuple[dict[str, Any], dict[str, str]]:
    folds = EVRUN.load_folds()
    views = D.build_views()
    fits = MD.fit_all_folds(views, folds)
    forecasts = MD.assemble_forecasts(fits)
    cfg = Config()
    world = E.build_world(cfg)
    tables = E.SignalTables.from_forecasts(forecasts, world.btc_sigma_daily, int(world.btc["d0"]))
    days = np.arange(cfg.first_day, cfg.last_day + 2, dtype=np.int64)
    if len(forecasts) != cfg.last_day + 1 - cfg.first_day or int(forecasts["day"].iloc[0]) != cfg.first_day:
        raise RuntimeError("forecast calendar differs from the economic calendar")
    if any(fit.detail["rel_missing_in_calendar"] < 0 for fit in fits):
        raise RuntimeError("REL model not fitted")
    runs: dict[str, dict[str, Any]] = {}
    for cid in P.CANDIDATES:
        runs[cid] = _run_candidate(world, cid, tables, forecasts)
    for name in BENCH:
        runs[name] = _run_benchmark(world, name, cfg)
    runs["Cash"] = _cash_benchmark(world)
    for cid in P.CANDIDATES:
        runs[f"EXPO-MATCH-CAUSAL[{cid}]"] = _run_benchmark(
            world, f"EXPO-MATCH-CAUSAL[{cid}]", cfg, pe=runs[cid]["result"].planned_exposure)

    metrics = {name: _metrics_row(run, days) for name, run in runs.items()}
    ref_eq = _equity(runs["BTC-TREND"])
    weights = S.bootstrap_weights(len(days) - 1)
    b13 = {cid: S.paired_b13(_equity(runs[cid]), ref_eq, days, weights) for cid in P.CANDIDATES}
    ref_stats = {name: S.paired_b13(_equity(runs[name]), ref_eq, days, weights)
                 for name in ("BTC-50/200", "BH-BTC")}
    degen = {cid: degeneracy_status(cid, forecasts, fits) for cid in P.CANDIDATES}
    contenders = [S.Contender(cid, bool(runs[cid]["valid"]), bool(degen[cid]["degenerate"]),
                              metrics[cid]["max_drawdown"], b13[cid]["b13"], metrics[cid]["turnover_per_year"])
                  for cid in P.CANDIDATES]
    selection = S.select_candidate(contenders, metrics["BTC-TREND"]["max_drawdown"])
    elig = {row["candidate"]: row for row in selection["table"]}

    randoms = {cid: random_timing(world, runs[cid], random_runs) for cid in P.CANDIDATES} if random_runs else {}

    outputs: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    forecast_out = forecasts.copy()
    forecast_out["date"] = [S.day_to_date(int(d)).isoformat() for d in forecast_out["day"]]
    outputs["forecasts_full_calendar.parquet"] = write_parquet(out_dir / "forecasts_full_calendar.parquet", forecast_out)
    manifest = fold_model_manifest(fits)
    outputs["fold_models_v1.json"] = write_json(out_dir / "fold_models_v1.json", manifest)

    decisions = pd.concat([runs[c]["decisions"] for c in P.CANDIDATES], ignore_index=True)
    outputs["weekly_decisions.parquet"] = write_parquet(out_dir / "weekly_decisions.parquet", decisions)

    daily = []
    for name, run in runs.items():
        eq = _equity(run)
        rep = run["replay"]
        ret = np.r_[np.nan, np.diff(np.log(eq))]
        daily.append(pd.DataFrame({"run": name, "day": days, "date": [S.day_to_date(int(d)).isoformat() for d in days],
                                   "equity": eq, "daily_log_return": ret, "cash": rep["cash"],
                                   "btc_value": rep["btc_value"], "eth_value": rep["eth_value"],
                                   "btc_share": rep["btc_share"], "eth_share": rep["eth_share"],
                                   "cash_share": rep["cash_share"]}))
    outputs["daily_equity.parquet"] = write_parquet(out_dir / "daily_equity.parquet", pd.concat(daily, ignore_index=True))
    fills = pd.concat([E.fills_frame(n, r["result"]) for n, r in runs.items() if r["result"] is not None],
                      ignore_index=True)
    outputs["fills.parquet"] = write_parquet(out_dir / "fills.parquet", fills)

    cand_rows = []
    for cid in P.CANDIDATES:
        row = dict(metrics[cid])
        row.update({"candidate": cid, "b13": b13[cid]["b13"], "b13_ci95_low": b13[cid]["ci95_low"],
                    "b13_ci95_high": b13[cid]["ci95_high"], "b13_p_reference": b13[cid]["p_one_sided_reference"],
                    "degenerate": degen[cid]["degenerate"], "b14_eligible": elig[cid]["eligible"],
                    "ineligible_reasons": ";".join(elig[cid]["reasons"]),
                    "invalid_reason": runs[cid]["invalid_reason"] or ""})
        dec = runs[cid]["decisions"]
        row["mondays"] = int(len(dec))
        row["risky_mondays"] = int(((dec["target_btc"] > 0) | (dec["target_eth"] > 0)).sum())
        row["eth_mondays"] = int((dec["target_eth"] > 0).sum())
        row["no_score_mondays"] = int((dec.get("score_status", pd.Series(dtype=str)) == "NO_SCORE_CASH").sum())
        row["rel_missing_mondays"] = int(dec["rel_missing"].fillna(False).sum()) if "rel_missing" in dec else 0
        row["purge_tail_mondays"] = int(dec["purge_tail"].sum())
        cand_rows.append(row)
    cand_df = pd.DataFrame(cand_rows)
    cols = ["candidate", *[c for c in cand_df.columns if c not in ("candidate", "run")]]
    outputs["candidate_metrics.csv"] = write_csv(out_dir / "candidate_metrics.csv", cand_df[cols])
    bench_rows = [metrics[n] for n in runs if n not in P.CANDIDATES]
    bench_df = pd.DataFrame(bench_rows)
    for col, stat in (("b13_vs_btc_trend", "b13"), ("b13_ci95_low", "ci95_low"), ("b13_ci95_high", "ci95_high")):
        bench_df[col] = [ref_stats.get(r, {}).get(stat, np.nan) for r in bench_df["run"]]
    outputs["benchmark_metrics.csv"] = write_csv(out_dir / "benchmark_metrics.csv", bench_df)
    outputs["candidate_eligibility.csv"] = write_csv(out_dir / "candidate_eligibility.csv", pd.DataFrame([
        {"candidate": c, "valid": runs[c]["valid"], "degenerate": degen[c]["degenerate"],
         "max_drawdown": elig[c]["max_drawdown"], "drawdown_limit": elig[c]["drawdown_limit"],
         "b13": elig[c]["b13"], "turnover_per_year": elig[c]["turnover"], "eligible": elig[c]["eligible"],
         "reasons": ";".join(elig[c]["reasons"]), "selected": selection["selected"] == c}
        for c in P.CANDIDATES]))
    yearly_rows = []
    trend_year = {y["year"]: y for y in S.yearly(ref_eq, days)}
    for name, run in runs.items():
        for y in S.yearly(_equity(run), days):
            yearly_rows.append({"run": name, **y, "return_minus_btc_trend": y["return"] - trend_year[y["year"]]["return"],
                                "max_drawdown_minus_btc_trend": y["max_drawdown"] - trend_year[y["year"]]["max_drawdown"]})
    outputs["yearly_stability.csv"] = write_csv(out_dir / "yearly_stability.csv", pd.DataFrame(yearly_rows))
    fill_rows = []
    for name, run in runs.items():
        m = metrics[name]
        fill_rows.append({"run": name, **{k: m[k] for k in (
            "entries", "exits", "round_trips", "entries_btc", "entries_eth", "round_trips_btc",
            "round_trips_eth", "round_trips_by_asset_year", "blocked_orders", "partial_fills",
            "expired_entries", "skipped_orders", "deferred_by_gap", "size_capped", "pending_orders_at_end",
            "fills", "gross_traded", "fees_paid", "slippage_cost", "total_trading_cost",
            "turnover_gross_over_avg_equity", "turnover_per_year")}})
    outputs["turnover_and_fills.csv"] = write_csv(out_dir / "turnover_and_fills.csv", pd.DataFrame(fill_rows))
    b13_rows = [{"run": c, "role": "candidate", **{k: v for k, v in b13[c].items()}} for c in P.CANDIDATES]
    b13_rows += [{"run": n, "role": "benchmark_reference", **v} for n, v in ref_stats.items()]
    outputs["b13_statistics.csv"] = write_csv(out_dir / "b13_statistics.csv", pd.DataFrame(b13_rows))
    rt_rows = []
    for cid, rnd in randoms.items():
        cand = metrics[cid]
        growth = float(np.mean(S.log_returns(_equity(runs[cid])))) * S.ANNUALISE
        rt_rows.append({
            "candidate": cid, "random_runs": int(len(rnd["net_return"])), "seed_vector": "[20260402, 2, seed]",
            "monday_rate": rnd["rate"], "pool_size": rnd["pool_size"],
            "candidate_net_return": cand["total_net_return"],
            "candidate_percentile_net_return": S.percentile_within(cand["total_net_return"], rnd["net_return"]),
            "candidate_log_growth_annualised": growth,
            "candidate_percentile_log_growth": S.percentile_within(growth, rnd["log_growth"]),
            "candidate_max_drawdown": cand["max_drawdown"],
            "candidate_percentile_max_drawdown": S.percentile_within(cand["max_drawdown"], rnd["max_drawdown"]),
            "candidate_avg_risky_exposure": cand["avg_risky_exposure"],
            "candidate_round_trips": cand["round_trips"],
            **{f"random_net_return_{k}": v for k, v in S.describe(rnd["net_return"]).items()},
            **{f"random_max_drawdown_{k}": v for k, v in S.describe(rnd["max_drawdown"]).items()},
            **{f"random_exposure_{k}": v for k, v in S.describe(rnd["exposure"]).items()},
            "random_round_trips_mean": float(rnd["round_trips"].mean()),
            "random_note": "exposure-matched random timing; descriptive, not a registered significance test"})
    outputs["random_timing_summary.csv"] = write_csv(out_dir / "random_timing_summary.csv", pd.DataFrame(rt_rows))
    boot = {"version": "p5b_bootstrap_v1", "block_days": S.BLOCK_DAYS, "replicates": S.REPLICATES,
            "seed": S.SEED, "statistic": "mean paired daily net log-return difference x 365",
            "axis": "simulator daily equity-date axis, contiguous, never compacted",
            "first_equity_date": S.day_to_date(int(days[0])).isoformat(),
            "last_equity_date": S.day_to_date(int(days[-1])).isoformat(),
            "equity_marks": int(len(days)), "return_days": int(len(days) - 1),
            "weights_sha256": hashlib.sha256(np.ascontiguousarray(weights).tobytes()).hexdigest(),
            "weights_dtype": str(weights.dtype), "weights_shape": list(weights.shape),
            "random_timing": {"seed_vector": [P.SEEDS["random"], 2, "seed"], "runs": random_runs},
            "ci_method": "point +/- 1.959964 x bootstrap SE (evaluation_v1.1); percentile CI descriptive",
            "p_value": "scipy.stats.norm.sf(B13 / SE); reference information only"}
    outputs["bootstrap_manifest.json"] = write_json(out_dir / "bootstrap_manifest.json", boot)

    summary = {"metrics": metrics, "b13": b13, "reference_b13": ref_stats, "degeneracy": degen,
               "selection": selection, "eligibility": elig, "fits": [f.detail for f in fits],
               "randoms": {c: {"net_return": S.describe(r["net_return"]), "exposure": S.describe(r["exposure"]),
                               "max_drawdown": S.describe(r["max_drawdown"]), "rate": r["rate"],
                               "pool_size": r["pool_size"]} for c, r in randoms.items()},
               "validity": {c: {"valid": runs[c]["valid"], "reason": runs[c]["invalid_reason"]} for c in P.CANDIDATES},
               "decision_days": int(len(days) - 1)}
    return summary, outputs


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.research.p5b.run")
    parser.add_argument("--attempt", default=ATTEMPT)
    parser.add_argument("--random-runs", type=int, default=S.REPLICATES)
    parser.add_argument("--out", default=str(P.OUT))
    args = parser.parse_args(argv)
    summary = evaluate_family(Path(args.out), args.random_runs, True, args.attempt)
    print(json.dumps({"selection": summary["selection"]["status"], "selected": summary["selection"]["selected"],
                      "runtime_seconds": round(summary["runtime_seconds"], 1)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
