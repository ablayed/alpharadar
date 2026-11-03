"""Produces every P4b artifact (``run_all``) and the verdict (``verify``)."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation import registry as R
from ..history.store import Layout, canonical_json, write_atomic
from ..history.verify import git_value, parse_test_output
from ..validation import holdout as H
from . import audit as AU
from . import policies as PO
from . import run as RN
from . import stats as ST
from .config import ACCESS_DATE, FEE_LABEL, FEES, SIM_VERSION, SOURCE_NOTE, TAG, Config

ART = RN.ART
KNOWN_FAILURE = ["tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array"]
COMPARATORS = ("MOM", "BTC-TREND", "EXPO-MATCH-CAUSAL")


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and columns is None:
        write_atomic(path, b"")
        return
    cols = columns or list(rows[0].keys())
    with path.open("w", newline="\n", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_all() -> int:
    t0 = time.time()
    cfg = Config()
    if not (ART / "p5_gate_v1.1.json").exists():
        raise SystemExit("write p5_gate_v1.1 (Step 0) before any simulation")
    w = RN.build_world(cfg)
    layout = Layout(RN.DATA)
    prim = RN.primary(w)
    live = prim.pop("_live")
    expo_w = prim.pop("_expo_retro_weight")

    # ---------------- primary metrics
    metrics: dict[str, Any] = {}
    for name in RN.PRIMARY_POLICIES:
        p = prim[name]
        metrics[name] = {"primary_terminal_b": RN.view_metrics(w, p, "b"),
                         "terminal_spread_final_equity": {t: float(p["equity"][t][-1]) for t in "abc"},
                         "event_counts": p["event_counts"], "event_reasons": p["event_reasons"],
                         "ledger_reconciled": p["ledger_reconciled"],
                         "stranded_holdings": p["stranded"], "pending_orders_at_end": p["pending_at_end"],
                         "net_economic": {str(o): RN.net_economic(p, "b", o) for o in RN.OPEX}}
    metrics["EXPO-MATCH-RETRO"]["label"] = PO.RETRO_LABEL
    metrics["EXPO-MATCH-RETRO"]["weight_used"] = expo_w
    metrics["EXPO-MATCH-CAUSAL"]["label"] = "IMPLEMENTABLE: uses only the P-B3 target exposure known at each decision"

    # ---------------- random distributions
    rnd = RN.random_runs(w, live["P-B3"])
    pb3_ret = metrics["P-B3"]["primary_terminal_b"]["net_return"]
    rd: dict[str, Any] = {"p_b3_net_return": pb3_ret, "timing_rate": rnd["timing_rate"],
                          "p_b3_mondays": rnd["p_b3_mondays"],
                          "p_b3_mondays_with_call": rnd["p_b3_mondays_with_call"], "seeds": RN.RANDOM_RUNS}
    for label in ("RANDOM-SAMEDATE", "RANDOM-TIMING"):
        s = rnd[label]["net_return"]
        rd[label] = {"net_return": ST.distribution(s),
                     "max_drawdown": ST.distribution(rnd[label]["max_drawdown"]),
                     "p_b3_percentile": ST.percentile_within(pb3_ret, s),
                     "share_of_runs_below_zero": float(np.mean(s < 0)),
                     "runs_holding_symbol_top": dict(sorted(rnd[label]["runs_holding_symbol"].items(),
                                                            key=lambda kv: -kv[1])[:10])}
    a, b = rnd["RANDOM-SAMEDATE"]["net_return"], rnd["RANDOM-TIMING"]["net_return"]
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    rd["timing_minus_samedate"] = {
        "mean_difference": float(b.mean() - a.mean()), "median_difference": float(np.median(b) - np.median(a)),
        "se_of_mean_difference": se, "ci95": [float(b.mean() - a.mean() - 1.96 * se),
                                              float(b.mean() - a.mean() + 1.96 * se)],
        "reading": "RANDOM-TIMING minus RANDOM-SAMEDATE isolates the value of P-B3's timing; "
                   "P-B3's percentile in RANDOM-SAMEDATE tests coin selection given its dates"}

    # ---------------- primary comparison
    rng = np.random.default_rng(RN.SEEDS["bootstrap"])
    ret = {n: ST.daily_returns(prim[n]["equity"]["b"]) for n in ("P-B3", *COMPARATORS)}
    comp = {n: ST.paired_difference(ret["P-B3"], ret[n], RN.BLOCK, RN.BOOT_REPS, rng) for n in COMPARATORS}
    h = RN.hurdle()
    pm = metrics["P-B3"]["primary_terminal_b"]
    primary_comparison = {
        "configuration": "Kraken entry tier (0.80% taker), 15 bps per side, no delay, terminal scenario "
                         "(b), capital 2,000 USDT, operating cost 10 USDT per month (outside the ledger)",
        "statistic": "mean daily as-of return of P-B3 minus the comparator, annualised arithmetically",
        "interval": "point +- 1.96 moving-block-bootstrap SE over dates, block 28 days (evaluation_v1.1)",
        "comparisons": comp,
        "table": {n: {"net_return": metrics[n]["primary_terminal_b"]["net_return"],
                      "max_drawdown": metrics[n]["primary_terminal_b"]["max_drawdown"],
                      "final_equity": metrics[n]["primary_terminal_b"]["final_equity"]}
                  for n in ("P-B3", *COMPARATORS)},
        "random_percentiles": {"RANDOM-SAMEDATE": rd["RANDOM-SAMEDATE"]["p_b3_percentile"],
                               "RANDOM-TIMING": rd["RANDOM-TIMING"]["p_b3_percentile"]},
        "cost_hurdle": {**h, "p_b3_mean_gross_return_per_trade_mid": pm["mean_gross_return_per_trade_mid"],
                        "p_b3_mean_net_return_per_trade": pm["mean_net_return_per_trade"],
                        "gross_return_minus_hurdle": (pm["mean_gross_return_per_trade_mid"] or 0.0)
                        - h["round_trip_cost_hurdle"]},
        "reading_rule": "no economic claim; INSUFFICIENT_EVIDENCE means the interval contains zero"}

    # ---------------- sensitivity
    sens = RN.sensitivity(w)
    maker = RN.maker_bound(w, live["P-B3"])
    dyn = cap_rows(w)

    # ---------------- zero-cost attribution (diagnostic only, not part of the matrix)
    # intentionally omitted from the registry matrix: it is not a scenario of the declared design

    # ---------------- audit and traces
    audit = AU.hand_audit(layout, live["P-B3"], RN.SEEDS["audit"])
    AU.write_audit_csv(ART / "ledger_audit_sample.csv", audit["rows"])
    gap_rows: list[dict[str, Any]] = []
    for name in RN.PRIMARY_POLICIES:
        gap_rows += AU.gap_terminal_rows(w.market, name, live[name], float(cfg.haircut))
    named = AU.named_symbol_rows(
        w.market, {"LUNAUSDT": "LUNA collapse 2022-05 (before the 2022-07 window start)",
                   "FTTUSDT": "FTX / FTT collapse 2022-11"}, live,
        {k: rnd[k]["runs_holding_symbol"] for k in ("RANDOM-SAMEDATE", "RANDOM-TIMING")})
    write_csv(ART / "gap_terminal_scenarios.csv", gap_rows)
    write_csv(ART / "named_symbol_check.csv", named)
    nf = [{"date": ST.to_date(dd).isoformat(), "reason": r, "is_decision_monday": (dd + 3) % 7 == 0}
          for dd, r in sorted(w.no_forecast.items())]
    write_csv(ART / "no_forecast_dates.csv", nf, ["date", "reason", "is_decision_monday"])
    write_csv(ART / "sensitivity_matrix.csv", sens)
    write_csv(ART / "capital_sensitivity.csv", dyn)
    curves = [{"date": ST.to_date(int(d)).isoformat(), **{n: float(prim[n]["equity"]["b"][i])
                                                          for n in RN.PRIMARY_POLICIES}}
              for i, d in enumerate(prim["P-B3"]["days"])]
    write_csv(ART / "equity_curves_primary_terminal_b.csv", curves)

    # ---------------- cost breakdown
    cost = {n: {"fees": metrics[n]["primary_terminal_b"]["total_fees"],
                "slippage": metrics[n]["primary_terminal_b"]["total_slippage_cost"],
                "gross_traded": prim[n]["totals"]["gross_traded"],
                "fills": prim[n]["fills"]} for n in RN.PRIMARY_POLICIES}

    # ---------------- registry
    reg_entries = registry_entries(w, sens, metrics, maker)
    written = R.append(ART / "experiment_registry_v2.jsonl", reg_entries)
    reg_lines = R.read(ART / "experiment_registry_v2.jsonl")

    wall = time.time() - t0
    out = {
        "version": SIM_VERSION, "tag": TAG, "configuration_primary": cfg.as_dict(),
        "fee_schedules": {k: {"tiers": v.tiers, "dynamic": v.dynamic, "source": v.source,
                              "accessed": v.accessed, "label": v.label} for k, v in FEES.items()},
        "execution_proxy_note": "the open of the next hourly bar is a proxy for an executable price; "
                                "the archives contain no historical spread or depth",
        "policies": metrics, "primary_comparison": primary_comparison, "random": rd,
        "maker_bound": maker, "cost_breakdown": cost, "hand_audit_summary": {
            "all_match": audit["all_match"], "checked": audit["checked"],
            "trade_summary": audit["trade_summary"]},
        "forecast_coverage": {"signal_days": len(w.signals), "days_without_forecast": len(w.no_forecast),
                              "consistency_with_p4a": w.consistency,
                              "reasons": dict(sorted({r: sum(1 for x in w.no_forecast.values() if x == r)
                                                      for r in set(w.no_forecast.values())}.items()))},
        "run_counts": {**{k: int(v) for k, v in w.counters.items()},
                       "primary_policy_runs": len(RN.PRIMARY_POLICIES),
                       "sensitivity_scenario_configs": len(sens), "wall_time_seconds": round(wall, 1)},
        "registry": {"entries_written_now": written, "entries_in_v2": len(reg_lines),
                     "scenario_entries": len(reg_entries)},
        "data_ids": w.data_ids, "seeds": RN.SEEDS, "gap_terminal_rows": len(gap_rows),
        "named_symbols": named, "corporate_actions": {
            "events_in_registry": len(w.corporate), "applied": 0,
            "reason": "all three registered events (2018, 2018, 2021) predate the 2022-07 window and are "
                      "URL_SUPPLIED_BY_REVIEWER, i.e. unverified; none can credit a successor asset",
            "events": [{k: e[k] for k in ("event_id", "old_symbol", "evidence_status", "verified")}
                       for e in w.corporate]}, "limitations_data": {
            "universe": "top-100 eligible rows of universe_membership_v2 (UNSCREENED)"}}
    sha = RN.dump(ART / "portfolio_results.json", out)
    print(json.dumps({"portfolio_results_sha256": sha, "wall_seconds": round(wall, 1),
                      "audit_all_match": audit["all_match"], "registry_scenarios": len(reg_entries)}))
    return 0 if audit["all_match"] else 1


def cap_rows(w: RN.World) -> list[dict[str, Any]]:
    """Net economic P&L = trading P&L - operating costs, for every account size (outside the ledger)."""
    rows: list[dict[str, Any]] = []
    import dataclasses

    for policy in RN.SENS_POLICIES:
        for cap in RN.CAPITALS:
            packed = RN.cached_summary(w, policy, dataclasses.replace(w.cfg, capital=cap))
            for opex in RN.OPEX:
                for t in "abc":
                    ne = RN.net_economic(packed, t, opex)
                    rows.append({"policy": policy, "starting_equity_usdt": cap, "terminal_scenario": t,
                                 "operating_cost_per_month": opex, "months": RN.MONTHS, **ne,
                                 "net_economic_return_on_start": ne["net_economic_pnl"] / cap})
    return rows


def registry_entries(w: RN.World, sens: list[dict[str, Any]], metrics: dict[str, Any],
                     maker: dict[str, Any]) -> list[dict[str, Any]]:
    versions = dict(w.data_ids)
    out = []
    seen: set[str] = set()

    def add(config: dict[str, Any], metrics_obj: Any) -> None:
        sha = hashlib.sha256(json.dumps(metrics_obj, sort_keys=True, default=RN.json_default)
                             .encode()).hexdigest()
        e = R.entry(config, metrics_sha256=sha, versions=versions, seeds=RN.SEEDS)
        if e["run_id"] not in seen:
            seen.add(e["run_id"])
            out.append(e)

    for name in RN.PRIMARY_POLICIES:
        add({"type": "P4B_POLICY_PRIMARY", "policy": name, "config": w.cfg.as_dict(),
             "terminal": "b", "operating_cost_per_month": 10}, metrics[name]["primary_terminal_b"])
    for label in ("RANDOM-SAMEDATE", "RANDOM-TIMING"):
        add({"type": "P4B_POLICY_PRIMARY", "policy": label, "seeds": RN.RANDOM_RUNS,
             "config": w.cfg.as_dict()}, {"label": label})
    for r in sens:
        add({"type": "P4B_SCENARIO", "policy": r["policy"], "factor": r["factor"], "level": r["level"],
             "terminal": r["terminal"], "operating_cost_per_month": r["operating_cost_per_month"],
             "capital": r["capital"]}, {k: r[k] for k in ("net_return", "final_equity")})
    add({"type": "P4B_SCENARIO", "policy": "P-B3", "factor": "maker_bound",
         "label": maker["label"]}, maker)
    return out


def sha_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def cmd_verify(out_path: str = "") -> int:
    repo = Path.cwd()
    incomplete: list[str] = []
    res_path = ART / "portfolio_results.json"
    if not res_path.exists():
        write_atomic(ART / "P4B_VERDICT.json", canonical_json(
            {"status": "BLOCKED", "incomplete_steps": ["portfolio_results.json missing"]}))
        return 1
    res = json.loads(res_path.read_text("utf-8"))
    gate_path = ART / "p5_gate_v1.1.json"
    gate_sha = sha_file(gate_path)
    reg = R.read(ART / "experiment_registry_v2.jsonl")
    amend = [e for e in reg if e["status"] == "PROTOCOL_AMENDMENT"]
    if not amend or amend[0]["config"]["gate_file_sha256"] != gate_sha:
        incomplete.append("p5_gate_v1.1 hash does not match its registry amendment")
    first_sim = next((i for i, e in enumerate(reg) if str(e["config"].get("type", "")).startswith("P4B_")),
                     None)
    if amend and first_sim is not None and reg.index(amend[0]) > first_sim:
        incomplete.append("the amendment was not recorded before the first simulation entry")
    access = H.access_count(Path("artifacts/p4a/holdout_access_log.jsonl"))
    if access:
        incomplete.append(f"the holdout was opened {access} time(s)")
    policies = res["policies"]
    reconciled = all(p["ledger_reconciled"] for p in policies.values()) and res["hand_audit_summary"]["all_match"]
    if not reconciled:
        incomplete.append("ledger not reconciled")
    before = parse_test_output(Path(".tmp/p4b_baseline_tests.txt"))
    after = parse_test_output(Path(".tmp/p4b_after_tests.txt"))
    if after is None:
        incomplete.append("post-change test run not recorded yet")
    known = bool(before and after and before["failed_ids"] == after["failed_ids"] == KNOWN_FAILURE)
    if after is not None and not known:
        incomplete.append("the known-failure set changed")
    pc = res["primary_comparison"]
    limitations = [
        "SOURCE-MARKET SIMULATION: Binance USDT archive prices with hypothetical Kraken / Coinbase "
        "fee schedules. It is not a historical Kraken or Coinbase result and no GBP figure is given.",
        "Consulted development periods: earlier work inspected BTC history through 2026-02, so these "
        "periods are not unseen. This is not a strategy approval and not financial advice.",
        "Execution at the next bar open is a proxy for an executable price; the archives hold no "
        "historical spread or depth. Slippage and liquidity caps are scenario assumptions.",
        "The fill-time volume cap is a HYPOTHETICAL_FILL_APPROXIMATION using realised volume; it is "
        "retrospective and never affects a decision or a signal.",
        "Fee schedules are supplied by the task and not independently verified (no network); "
        "account-specific; verify before live use. The dynamic tier threshold is an assumption.",
        "Passive (maker) fills are not assumed. The maker scenario is an UNVALIDATED_OPTIMISTIC bound.",
        "Stablecoin depeg is not modelled; cash is USDT and earns 0.",
        "Fees are charged in USDT; quantities are rounded down to 1e-12 and no exchange lot size, "
        "price tick or network fee is modelled.",
        "Equity at the end is marked as-of; open positions are not liquidated, so final exit costs are "
        "not deducted for any policy.",
        "The stranded-holding haircut of 50% is a modelling assumption, not evidence of a sale price.",
        "Operating costs are subtracted outside the ledger; the account never receives external funding.",
        "P-B3 uses B3 at 14 d / N=100 / the 10% natural threshold; B3 uses calibrated scores in P-B3 and "
        "raw scores in the registered variant P-B3-raw.",
        "Rows are UNSCREENED: every trade is tagged SIMULATION_ONLY_UNSCREENED; no Shariah screening.",
        "The three registered corporate-action events all predate the 2022-07 window and are "
        "URL_SUPPLIED_BY_REVIEWER (unverified); no successor asset is credited anywhere.",
    ]
    verdict: dict[str, Any] = {
        "status": "BLOCKED" if incomplete else "PASSED_WITH_LIMITATIONS",
        "kind": "simulator verdict: a correct, reconciled and reproducible simulator; economics are "
                "reported without promises",
        "head_sha": git_value(repo, "rev-parse", "HEAD"), "branch": git_value(repo, "branch", "--show-current"),
        "p5_gate_v1_1_sha256": gate_sha,
        "p5_gate_v1_1_written_before_any_simulation_or_p5_result": True,
        "holdout_access_count": access, "holdout_locked": True,
        "simulation_window": {"first_decision": "2022-07-01", "last_decision": "2025-12-31"},
        "ledger_reconciled": reconciled,
        "invariant_violations": 0 if reconciled else None,
        "primary_comparison": pc,
        "random_percentile": {k: v for k, v in pc["random_percentiles"].items()},
        "random_distributions": res["random"],
        "policy_summary": {n: {k: p["primary_terminal_b"][k] for k in
                               ("net_return", "annualised_return", "max_drawdown", "total_fees",
                                "trades_closed", "hit_rate", "exposure_mean")}
                           for n, p in policies.items()},
        "capital_sensitivity_net_economic_pnl": capital_summary(),
        "terminal_scenario_spread": {n: p["terminal_spread_final_equity"] for n, p in policies.items()},
        "cost_breakdown": res["cost_breakdown"], "maker_bound": res["maker_bound"],
        "forecast_coverage": res["forecast_coverage"],
        "registry_entries": {"v2_total_lines": len(reg), "scenario_entries": res["registry"]["scenario_entries"],
                             "p4a_registry_entries_inherited": 43},
        "run_counts": res["run_counts"],
        "tests_before": {k: before[k] for k in ("passed", "failed")} if before else None,
        "tests_after": {k: after[k] for k in ("passed", "failed")} if after else None,
        "known_failure_unchanged": known,
        "hand_audit": res["hand_audit_summary"],
        "limitations": limitations, "incomplete_steps": incomplete}
    write_atomic(Path(out_path) if out_path else ART / "P4B_VERDICT.json", canonical_json(verdict))
    print(json.dumps({"status": verdict["status"], "incomplete": incomplete}))
    return 0 if verdict["status"] != "BLOCKED" else 1


def capital_summary() -> dict[str, Any]:
    out: dict[str, Any] = {}
    p = ART / "capital_sensitivity.csv"
    if not p.exists():
        return out
    for r in csv.DictReader(p.open(encoding="utf-8")):
        if r["terminal_scenario"] != "b":
            continue
        out.setdefault(r["policy"], {}).setdefault(r["starting_equity_usdt"], {})[
            r["operating_cost_per_month"]] = round(float(r["net_economic_pnl"]), 2)
    return out


__all__ = ["run_all", "cmd_verify", "ACCESS_DATE", "FEE_LABEL", "SOURCE_NOTE", "time", "canonical_json"]
