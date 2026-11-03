"""P4b.1 orchestration (``portfolio_sim_v1.1``): ``python -m src.research.economics.v11 all``.

Local except for the official-URL fetches (2 MB budget); v1 artifacts are never rewritten.
Passes:  uncredited (== v1 semantics)  |  credited_if_verified (conditional)  |  hypothetical
(1:1 swap bound for CANDIDATE_UNRESOLVED series, never credited).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..history.store import Layout, canonical_json, write_atomic
from . import events as E
from . import policies as PO
from . import reporting as RP
from . import run as RN
from . import stats as ST
from .config import DAY_END, DAY_START, TAG, Config, config_hash
from .market import Market
from .sim import Simulator

ART = RN.ART
V11 = "portfolio_sim_v1.1"
CACHE = RN.CACHE
CANDIDATES = Path("artifacts/p3b2/corporate_action_candidates.csv")
MODES = ("uncredited", "credited_if_verified")
FAMILIES = {"P-B3": "P-B3 family", "P-B3-raw": "P-B3 family", "MOM": "MOM",
            "BH-BTC": "benchmarks", "BH-BASKET": "benchmarks", "BTC-TREND": "benchmarks",
            "BTC-50/200": "benchmarks", "EXPO-MATCH-CAUSAL": "benchmarks",
            "EXPO-MATCH-RETRO": "benchmarks"}
CONTROL_SEEDS = 25


# ------------------------------------------------------------------------------------------ writers
def write_csv_lf(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    cols = columns or (list(rows[0].keys()) if rows else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dump_lf(path: Path, obj: Any) -> str:
    body = (json.dumps(obj, indent=2, sort_keys=True, default=RN.json_default) + "\n").encode("utf-8")
    write_atomic(path, body)
    return hashlib.sha256(body).hexdigest()


# ------------------------------------------------------------------------------------------ world
def load_candidates() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    with CANDIDATES.open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            out.setdefault(r["old_symbol"], []).append(
                {"symbol": r["new_symbol"], "gap_days": float(r["gap_days"]),
                 "new_first_candle_open": r["new_first_candle_open"]})
    return out


def extend_market(w: RN.World, symbols: list[str]) -> RN.World:
    """Add successor series to the market (valuation only; no policy selects from them)."""
    layout = Layout(RN.DATA)
    last_slot = (w.cfg.last_day + 1) * 24
    extra = {}
    for s in symbols:
        if s not in w.market.series:
            from .market import load_market_series

            ms = load_market_series(layout, s, last_slot, (w.cfg.first_day - 10) * 24)
            if ms is not None:
                extra[s] = ms
    if not extra:
        return w
    m = Market({**w.market.series, **extra}, w.cfg.first_day, w.cfg.last_day + 1, w.cfg.stale_gap_hours,
               w.cfg.liq_lookback_days, w.cfg.liq_min_bars)
    return dataclasses.replace(w, market=m)


def with_events(w: RN.World, events: list[dict[str, Any]], label: str) -> RN.World:
    ident = hashlib.sha256(json.dumps(
        [(e["event_id"], e["old_symbol"], e["successor"], e["verified"], e["old_units"], e["new_units"])
         for e in events], sort_keys=True).encode()).hexdigest()[:16]
    ids = {**w.data_ids, "sim": V11, "events": ident, "mode": label}
    return dataclasses.replace(w, corporate=events, data_ids=ids, counters=Counter())


def window_end_slots(layout: Layout, universe: list[str], cap_slot: int) -> dict[str, dict[str, Any]]:
    out = {}
    for s in universe:
        b = E.hourly_bounds(layout, s, cap_slot)
        if b and not b["continues"] and DAY_START * 24 <= b["last_slot"] <= cap_slot:
            out[s] = b
    return out


# ------------------------------------------------------------------------------------------ passes
def random_pass(w: RN.World, design: dict[str, Any], only: dict[str, set[int]] | None) -> dict[str, Any]:
    cfg = w.cfg
    out: dict[str, Any] = {}
    for tag, label in ((1, "RANDOM-SAMEDATE"), (2, "RANDOM-TIMING")):
        seeds = range(RN.RANDOM_RUNS) if only is None else sorted(only.get(label, set()))
        rows: dict[int, dict[str, Any]] = {}
        for seed in seeds:
            rng = np.random.default_rng([RN.SEEDS["random"], tag, seed])
            pol = (PO.RandomSameDate(label, design["counts"], cfg, rng) if tag == 1
                   else PO.RandomTiming(label, design["rate"], design["pool"], cfg, rng))
            r = Simulator(w.market, cfg, pol, w.signals, w.btc, w.corporate).run()
            w.counters["random_simulations"] += 1
            if not r.ledger.reconcile()["reconciled"]:
                raise RuntimeError(f"{label} seed {seed}: ledger not reconciled")
            eq = r.equity["b"]
            liq = RP.liquidation_adjusted(r, w.market)
            rows[seed] = {"ret": float(eq[-1] / eq[0] - 1.0), "final": float(eq[-1]),
                          "dd": ST.max_drawdown(eq)[0],
                          "final_a": float(r.equity["a"][-1]), "final_c": float(r.equity["c"][-1]),
                          "final_liq_b": float(liq["final_equity_liquidation_adjusted"]["b"]),
                          "open_at_end": RP.open_at_end(r.ledger.fills, w.ends),
                          "converted": [e["event_id"] for e in r.events
                                        if e["type"] == "CORPORATE_ACTION_APPLIED"]}
        out[label] = rows
    return out


def sens_items(w: RN.World) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    for policy in RN.SENS_POLICIES:
        for sc in RN.scenario_grid(w.cfg):
            cid = config_hash(sc["cfg"], policy)
            items.setdefault(cid, {"policy": policy, "cfg": sc["cfg"], "scenarios": []})
            items[cid]["scenarios"].append({k: sc[k] for k in ("factor", "level", "terminal", "opex")})
    return items


def run_pass(w: RN.World, design: dict[str, Any] | None, only: dict[str, Any] | None = None,
             ) -> dict[str, Any]:
    """One pass. ``only`` restricts the work to affected items: {"primary": set, "sens": set of cfg
    ids, "random": {label: set of seeds}}; None runs everything."""
    t0 = time.time()
    cfg = w.cfg
    res: dict[str, Any] = {"primary": {}, "sens": {}, "random": {}}
    live: dict[str, Any] = {}
    if only is None or only["primary"]:
        prim = RN.primary(w)
        live = prim.pop("_live")
        prim.pop("_expo_retro_weight")
        for name, p in prim.items():
            if only is None or name in only["primary"]:
                res["primary"][name] = p
        res["_p_b3_live"] = live["P-B3"]
    for cid, it in sens_items(w).items():
        if only is None or cid in only["sens"]:
            res["sens"][cid] = {**it, "packed": RN.cached_summary(w, it["policy"], it["cfg"])}
    if design is None:
        base = live["P-B3"]
        counts = {d: sum(1 for x in v if x["side"] == "BUY") for d, v in base.decisions.items()}
        mondays = [d for d in base.decisions if (d + 3) % 7 == 0]
        with_call = [d for d in mondays if counts.get(d, 0) > 0]
        design = {"counts": counts, "rate": len(with_call) / len(mondays),
                  "pool": [counts[d] for d in with_call], "mondays": len(mondays),
                  "mondays_with_call": len(with_call)}
    res["design"] = design
    res["random"] = random_pass(w, design, None if only is None else only["random"])
    res["wall"] = round(time.time() - t0, 1)
    res["counters"] = dict(w.counters)
    del cfg
    return res


def strip(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "_p_b3_live"}


def load_or_run(w: RN.World, mode: str, design: dict[str, Any] | None, only: dict[str, Any] | None,
                tag: str) -> dict[str, Any]:
    key = hashlib.sha256(json.dumps({"mode": mode, "tag": tag, "ids": w.data_ids,
                                     "only": None if only is None else
                                     {k: (sorted(v) if isinstance(v, set) else
                                          {a: sorted(b) for a, b in v.items()}) for k, v in only.items()}},
                                    sort_keys=True).encode()).hexdigest()[:20]
    path = CACHE / f"v11_pass_{key}.pkl"
    if path.exists():
        out: dict[str, Any] = pickle.loads(path.read_bytes())
        return out
    res = strip(run_pass(w, design, only))
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(res))
    return res


# ------------------------------------------------------------------------------------------ analysis
def held_counts(res: dict[str, Any]) -> dict[str, Counter[str]]:
    """symbol -> counts split by policy family over every run of a pass."""
    out: dict[str, Counter[str]] = {}

    def add(sym: str, fam: str) -> None:
        out.setdefault(sym, Counter())[fam] += 1

    for name, p in res["primary"].items():
        for sym in p["open_at_end"]:
            add(sym, f"primary_{FAMILIES[name]}")
    for it in res["sens"].values():
        for sym in it["packed"]["open_at_end"]:
            add(sym, "sensitivity_runs")
    for label, rows in res["random"].items():
        for r in rows.values():
            for sym in r["open_at_end"]:
                add(sym, label)
    return out


def classification(sym: str, registered: set[str], cands: dict[str, list[dict[str, Any]]]) -> str:
    if sym in registered:
        return "CORPORATE_ACTION_REGISTERED"
    return "CANDIDATE_UNRESOLVED" if cands.get(sym) else "NO_CANDIDATE"


FAM_COLS = ("primary_P-B3 family", "primary_MOM", "primary_benchmarks", "sensitivity_runs",
            "RANDOM-SAMEDATE", "RANDOM-TIMING")


def ends_table(ends: dict[str, dict[str, Any]], held: dict[str, Counter[str]], registered: set[str],
               cands: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for sym in sorted(ends):
        c = held.get(sym, Counter())
        b = ends[sym]
        rows.append({
            "symbol": sym, "last_candle": E.iso_ms(b["last_slot"] * 3_600_000),
            "candidate_successors": "; ".join(f"{x['symbol']}({x['gap_days']:+.2f}d)"
                                              for x in sorted(cands.get(sym, []),
                                                              key=lambda z: abs(z["gap_days"]))),
            **{f"held_at_end__{k}": c.get(k, 0) for k in FAM_COLS},
            "held_at_end__total": sum(c.values()),
            "classification": classification(sym, registered, cands)})
    return rows


def hypothetical_event(ends: dict[str, dict[str, Any]], old: str, new: str, layout: Layout,
                       cap_slot: int) -> dict[str, Any] | None:
    """IF_1TO1_SWAP_HYPOTHETICAL: a 1:1 swap of an unresolved series into one candidate successor whose
    hourly months are all stored. A bound only: never credited, never a result."""
    nb = E.hourly_bounds(layout, new, cap_slot)
    if nb is None:
        return None
    cov = E.successor_coverage(layout, new, nb["first_slot"], cap_slot)
    return {"event_id": f"HYPOTHETICAL_{old}_TO_{new}", "old_symbol": old, "successor": new,
            "old_units": 1.0, "new_units": 1.0, "ratio_text": "IF_1TO1_SWAP_HYPOTHETICAL",
            "old_last_slot": ends[old]["last_slot"], "successor_first_slot": nb["first_slot"],
            "verified": cov["status"] == "COMPLETE", "evidence_status": "HYPOTHETICAL_NOT_CREDITED",
            "successor_valuation": cov["status"], "mode": "hypothetical", "in_window": True}


def hypothetical_runs(w0: RN.World, ra: dict[str, Any], design: dict[str, Any],
                      ends: dict[str, dict[str, Any]], cands: dict[str, list[dict[str, Any]]],
                      unresolved: list[str], base_events: list[dict[str, Any]], layout: Layout,
                      cap_slot: int) -> dict[str, dict[str, Any]]:
    """For every unresolved series held at its end and every candidate successor with complete stored
    data: re-run only the runs that held the series, with that one hypothetical swap."""
    out: dict[str, dict[str, Any]] = {}
    for s in unresolved:
        aff = affected(ra, {s})
        for c in sorted(cands[s], key=lambda z: abs(z["gap_days"])):
            ev = hypothetical_event(ends, s, c["symbol"], layout, cap_slot)
            if ev is None or not ev["verified"]:
                out.setdefault(s, {})[c["symbol"]] = None
                continue
            wh = with_events(extend_market(w0, [c["symbol"]]), base_events + [ev], f"hyp_{s}_{c['symbol']}")
            out.setdefault(s, {})[c["symbol"]] = {
                "aff": aff, "res": load_or_run(wh, "hypothetical", design, aff, f"hyp_{s}_{c['symbol']}")}
    return out


def affected(res: dict[str, Any], syms: set[str]) -> dict[str, Any]:
    prim = {n for n, p in res["primary"].items() if syms & set(p["open_at_end"])}
    sens = {cid for cid, it in res["sens"].items() if syms & set(it["packed"]["open_at_end"])}
    rnd = {label: {s for s, r in rows.items() if syms & set(r["open_at_end"])}
           for label, rows in res["random"].items()}
    return {"primary": prim, "sens": sens, "random": rnd}


def n_affected(a: dict[str, Any]) -> dict[str, int]:
    return {"primary_policies": len(a["primary"]), "sensitivity_configs": len(a["sens"]),
            "random_samedate": len(a["random"].get("RANDOM-SAMEDATE", ())),
            "random_timing": len(a["random"].get("RANDOM-TIMING", ()))}


def merge(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    """base with the re-run items of ``upd`` substituted (everything else identical by construction)."""
    out = {"primary": {**base["primary"], **upd["primary"]}, "sens": {**base["sens"], **upd["sens"]},
           "design": base["design"], "random": {}}
    for label, rows in base["random"].items():
        out["random"][label] = {**rows, **upd["random"].get(label, {})}
    return out


def v1_reference() -> dict[str, Any]:
    res = json.loads((ART / "portfolio_results.json").read_text("utf-8"))
    sens: dict[tuple[str, str, str, str], dict[str, str]] = {}
    with (ART / "sensitivity_matrix.csv").open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            sens[(r["policy"], r["factor"], r["level"], r["terminal"])] = r
    return {"results": res, "sens": sens}


def rnd_arrays(res: dict[str, Any]) -> dict[str, dict[str, np.ndarray[Any, Any]]]:
    out = {}
    for label, rows in res["random"].items():
        ks = sorted(rows)
        out[label] = {"ret": np.array([rows[k]["ret"] for k in ks]), "final": np.array([rows[k]["final"] for k in ks])}
    return out


def mode_summary(w: RN.World, res: dict[str, Any], opex: float = 10.0) -> dict[str, Any]:
    prim = res["primary"]
    metrics = {n: RN.view_metrics(w, p, "b") for n, p in prim.items()}
    econ = {n: {t: RP.economic_columns(p, t, opex) for t in "abc"} for n, p in prim.items()}
    arr = rnd_arrays(res)
    pb3 = metrics["P-B3"]["net_return"]
    rng = np.random.default_rng(RN.SEEDS["bootstrap"])
    ret = {n: ST.daily_returns(prim[n]["equity"]["b"]) for n in ("P-B3", "MOM", "BTC-TREND", "EXPO-MATCH-CAUSAL")}
    comp = {n: ST.paired_difference(ret["P-B3"], ret[n], RN.BLOCK, RN.BOOT_REPS, rng)
            for n in ("MOM", "BTC-TREND", "EXPO-MATCH-CAUSAL")}
    pct = {k: ST.percentile_within(pb3, v["ret"]) for k, v in arr.items()}
    a, b = arr["RANDOM-SAMEDATE"]["ret"], arr["RANDOM-TIMING"]["ret"]
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    diff = float(b.mean() - a.mean())
    return {"metrics": metrics, "economic": econ, "comparisons": comp, "random_percentiles": pct,
            "random_mean": {k: float(v["ret"].mean()) for k, v in arr.items()},
            "timing_minus_samedate": {"mean_difference": diff, "ci95": [diff - 1.96 * se, diff + 1.96 * se]},
            "random_distribution": {k: ST.distribution(v["ret"]) for k, v in arr.items()},
            "stranded_primary": {n: p["stranded"] for n, p in prim.items() if p["stranded"]},
            "corporate_events_applied": {n: [e for e in p["event_counts"].items()
                                             if e[0].startswith("CORPORATE")] for n, p in prim.items()}}


def run_all() -> int:
    t0 = time.time()
    cfg = Config()
    if not (ART / "v1_frozen_hashes.json").exists():
        raise SystemExit("freeze the v1 artifact hashes before any v1.1 output")
    layout = Layout(RN.DATA)
    cap_slot = (DAY_END + 1) * 24 - 1
    base = RN.build_world(cfg)
    universe = sorted(set(base.market.series) - {"BTCUSDT"})
    base = dataclasses.replace(base, universe=universe)
    cands = load_candidates()

    # ---- events: fetch once (cached evidence file), user file, lifecycle table v2
    if E.EVIDENCE_JSON.exists():
        evidence = json.loads(E.EVIDENCE_JSON.read_text("utf-8"))
    else:
        evidence = E.fetch_all()
        dump_lf(E.EVIDENCE_JSON, evidence)
    user = E.ensure_user_file()
    table = E.build_table(layout, cap_slot, evidence, user)
    write_atomic(E.EVENTS_CSV, E.table_csv(table))
    ends = window_end_slots(layout, universe, cap_slot)
    registered_all = {r["old_symbol"] for r in table}
    succ_syms = sorted({r["successor_symbols"] for r in table if r["successor_symbols"].endswith("USDT")
                        and "+" not in r["successor_symbols"]})
    w0 = extend_market(base, succ_syms)
    w0 = dataclasses.replace(w0, ends={s: b["last_slot"] for s, b in ends.items()})
    ev_by_mode = {m: E.sim_events(table, layout, cap_slot, m) for m in (*MODES, "as_recorded")}

    # ---- pass A: uncredited (== v1 semantics), full
    wa = with_events(w0, ev_by_mode["uncredited"], "uncredited")
    ra = load_or_run(wa, "uncredited", None, None, "full")
    design = ra["design"]
    held = held_counts(ra)
    rows = ends_table(ends, held, registered_all, cands)
    write_csv_lf(ART / "window_series_ends.csv", rows)

    # ---- pass B: credited_if_verified (rerun everything: it also proves unaffected runs are identical)
    credit_syms = {e["old_symbol"] for e in ev_by_mode["credited_if_verified"] if e["verified"]}
    aff = affected(ra, credit_syms)
    wb = with_events(w0, ev_by_mode["credited_if_verified"], "credited_if_verified")
    rb = load_or_run(wb, "credited_if_verified", design, None, "full")

    # ---- pass H: hypothetical bound for CANDIDATE_UNRESOLVED series held at their end
    unresolved = sorted(s for s in ends if classification(s, registered_all, cands) == "CANDIDATE_UNRESOLVED"
                        and sum(held.get(s, Counter()).values()) > 0)
    hyp = hypothetical_runs(w0, ra, design, ends, cands, unresolved, ev_by_mode["uncredited"], layout,
                            cap_slot)

    # ---- diffs and summaries
    ref = v1_reference()
    s_unc = mode_summary(w0, ra)
    s_cr = mode_summary(w0, rb)
    checks = reproduce_v1(w0, ref, s_unc, ra)
    diffs = diff_rows(ra, rb, credit_syms)
    write_csv_lf(ART / "v1_to_v1_1_diff.csv", diffs, DIFF_COLS)
    write_csv_lf(ART / "primary_table_v1_1.csv", primary_rows(s_unc, s_cr, ref))
    write_csv_lf(ART / "candidate_unresolved_bounds.csv", bound_rows(unresolved, held, ra, hyp))
    write_csv_lf(ART / "liquidation_adjusted_v1_1.csv", liq_rows(ra, rb))
    class_changes = classification_changes(ref, s_unc, s_cr)
    out: dict[str, Any] = {
        "version": V11, "tag": TAG, "window": {"first": "2022-07-01", "last": "2025-12-31"},
        "fetch": {"budget_bytes": evidence["budget_bytes"], "bytes_fetched_body": evidence["bytes_fetched_body"],
                  "bytes_charged_incl_headers": evidence["bytes_charged_incl_headers"],
                  "records": [{k: v for k, v in r.items()} for r in evidence["records"]],
                  "result": "every official URL answered HTTP 202 (WAF challenge) with an empty body; "
                            "no event could be marked FETCHED"},
        "downloads": {"bytes_downloaded": 0, "cap_bytes": E.DOWNLOAD_CAP_BYTES,
                      "coverage": {e["successor"]: e["successor_valuation"]
                                   for e in ev_by_mode["credited_if_verified"]}},
        "events": [{k: v for k, v in e.items()} for e in ev_by_mode["credited_if_verified"]],
        "event_statuses": {r["event_id"]: r["evidence_status"] for r in table},
        "universe_symbols": len(universe), "series_ending_in_window": len(ends),
        "classification_counts": dict(Counter(r["classification"] for r in rows)),
        "series_held_at_end": {r["symbol"]: r["held_at_end__total"] for r in rows if r["held_at_end__total"]},
        "affected_runs_credited": n_affected(aff),
        "design": {k: v for k, v in design.items() if k != "counts" and k != "pool"},
        "v1_reproduction_checks": checks,
        "modes": {"uncredited": s_unc, "credited_if_verified": s_cr},
        "as_recorded_equals": ("uncredited" if all(e["verified"] == u["verified"] for e, u in
                                                    zip(ev_by_mode["as_recorded"], ev_by_mode["uncredited"],
                                                        strict=True)) else "see events"),
        "classification_changes": class_changes,
        "hypothetical": {"unresolved_series_held": unresolved,
                         "pairs_with_complete_data": sum(1 for d in hyp.values() for x in d.values() if x),
                         "pairs_without_complete_data": sum(1 for d in hyp.values() for x in d.values() if not x),
                         "never_credited": True},
        "run_counts": {"uncredited": ra["counters"], "credited_if_verified": rb["counters"],
                       "wall_seconds": round(time.time() - t0, 1)},
    }
    sha = dump_lf(ART / "portfolio_results_v1_1.json", out)
    print(json.dumps({"portfolio_results_v1_1_sha256": sha, "series_ending_in_window": len(ends),
                      "held_at_end_symbols": out["series_held_at_end"], "checks": checks,
                      "wall_seconds": out["run_counts"]["wall_seconds"]}))
    return 0 if checks["all_ok"] else 1


DIFF_COLS = ["kind", "id", "policy", "mode", "event_symbols_held_at_end", "v1_net_return", "v1_final_equity",
             "v1_1_net_return", "v1_1_final_equity", "delta_return_pp", "event_applied"]


def reproduce_v1(w: RN.World, ref: dict[str, Any], s_unc: dict[str, Any], ra: dict[str, Any]) -> dict[str, Any]:
    """The uncredited v1.1 pass must equal the frozen v1 numbers (nothing in v1 was credited)."""
    v1p = ref["results"]["policies"]
    prim_ok = all(abs(s_unc["metrics"][n]["net_return"] - v1p[n]["primary_terminal_b"]["net_return"]) < 1e-12
                  and abs(s_unc["metrics"][n]["final_equity"] - v1p[n]["primary_terminal_b"]["final_equity"]) < 1e-9
                  for n in v1p)
    v1r = ref["results"]["random"]
    rnd_ok = all(abs(s_unc["random_distribution"][k]["mean"] - v1r[k]["net_return"]["mean"]) < 1e-12
                 for k in ("RANDOM-SAMEDATE", "RANDOM-TIMING"))
    pct_ok = all(abs(s_unc["random_percentiles"][k] - v1r[k]["p_b3_percentile"]) < 1e-12
                 for k in ("RANDOM-SAMEDATE", "RANDOM-TIMING"))
    sens_bad = 0
    for it in ra["sens"].values():
        for sc in it["scenarios"]:
            row = ref["sens"].get((it["policy"], sc["factor"], str(sc["level"]), sc["terminal"]))
            if row is None:
                sens_bad += 1
                continue
            m = RN.view_metrics(w, it["packed"], sc["terminal"])
            if abs(m["net_return"] - float(row["net_return"])) > 1e-9:
                sens_bad += 1
    ok = prim_ok and rnd_ok and pct_ok and sens_bad == 0
    return {"primary_equal_v1": prim_ok, "random_distribution_equal_v1": rnd_ok,
            "percentiles_equal_v1": pct_ok, "sensitivity_rows_mismatching_v1": sens_bad, "all_ok": ok}


def _ret(p: dict[str, Any]) -> tuple[float, float]:
    eq = p["equity"]["b"]
    return float(eq[-1] / eq[0] - 1.0), float(eq[-1])


def diff_rows(ra: dict[str, Any], rb: dict[str, Any], credit_syms: set[str]) -> list[dict[str, Any]]:
    """Rows where a registered event's old symbol was open at its series end (or the result moved)."""
    out: list[dict[str, Any]] = []
    for n, pb in rb["primary"].items():
        r0, f0 = _ret(ra["primary"][n])
        r1, f1 = _ret(pb)
        held = sorted(credit_syms & set(ra["primary"][n]["open_at_end"]))
        conv = [e for e in pb["event_counts"] if e == "CORPORATE_ACTION_APPLIED"]
        if abs(r1 - r0) > 0 or held:
            out.append({"kind": "primary", "id": n, "policy": n, "mode": "credited_if_verified",
                        "event_symbols_held_at_end": ";".join(held), "v1_net_return": r0,
                        "v1_final_equity": f0, "v1_1_net_return": r1, "v1_1_final_equity": f1,
                        "delta_return_pp": 100 * (r1 - r0), "event_applied": bool(conv)})
    for cid, it in rb["sens"].items():
        r0, f0 = _ret(ra["sens"][cid]["packed"])
        r1, f1 = _ret(it["packed"])
        held = sorted(credit_syms & set(ra["sens"][cid]["packed"]["open_at_end"]))
        if abs(r1 - r0) > 0 or held:
            lab = ";".join(f"{s['factor']}={s['level']}/{s['terminal']}" for s in it["scenarios"][:3])
            out.append({"kind": "sensitivity", "id": cid, "policy": f"{it['policy']} [{lab}]",
                        "mode": "credited_if_verified", "event_symbols_held_at_end": ";".join(held),
                        "v1_net_return": r0, "v1_final_equity": f0, "v1_1_net_return": r1,
                        "v1_1_final_equity": f1, "delta_return_pp": 100 * (r1 - r0),
                        "event_applied": "CORPORATE_ACTION_APPLIED" in it["packed"]["event_counts"]})
    for label, rows in rb["random"].items():
        for seed, r in rows.items():
            r0 = ra["random"][label][seed]
            held_r = sorted(credit_syms & set(r0["open_at_end"]))
            if abs(r["ret"] - r0["ret"]) > 0 or held_r:
                out.append({"kind": "random_seed", "id": f"{label}#{seed}", "policy": label,
                            "mode": "credited_if_verified",
                            "event_symbols_held_at_end": ";".join(held_r),
                            "v1_net_return": r0["ret"], "v1_final_equity": r0["final"],
                            "v1_1_net_return": r["ret"], "v1_1_final_equity": r["final"],
                            "delta_return_pp": 100 * (r["ret"] - r0["ret"]),
                            "event_applied": bool(r["converted"])})
    # only the rows where an event symbol was held at its end or the result moved
    out.sort(key=lambda x: (x["kind"], x["id"]))
    return out


def primary_rows(s_unc: dict[str, Any], s_cr: dict[str, Any], ref: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for mode, s in (("uncredited", s_unc), ("credited_if_verified", s_cr)):
        for n, e in s["economic"].items():
            eb = e["b"]
            rows.append({"mode": mode, "policy": n, "terminal": "b (primary)",
                         "trading_return_inside_account": eb["trading_return"],
                         "operating_costs_paid_outside_account_usdt": eb["operating_costs_external_usdt"],
                         "economic_result_pct_of_starting_capital": eb["economic_result_pct_of_start"],
                         "final_equity_asof": eb["final_equity_asof"],
                         "final_equity_liquidation_adjusted": eb["final_equity_liquidation_adjusted"],
                         "final_equity_a": e["a"]["final_equity_asof"], "final_equity_c": e["c"]["final_equity_asof"]})
    del ref
    return rows


def liq_rows(ra: dict[str, Any], rb: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for mode, r in (("uncredited", ra), ("credited_if_verified", rb)):
        for n, p in r["primary"].items():
            lq = p["liquidation"]
            rows.append({"mode": mode, "policy": n,
                         "final_equity_asof_b": lq["final_equity_asof"]["b"],
                         "exit_charge_open_positions": lq["exit_charge"],
                         "final_equity_liquidation_adjusted_b": lq["final_equity_liquidation_adjusted"]["b"],
                         "open_positions": ";".join(sorted(lq["positions"])),
                         "stranded_no_exit_charge": ";".join(s for s, dd in lq["positions"].items()
                                                              if dd.get("reason"))})
    return rows


def _mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else float("nan")


def _holders(s: str, ra: dict[str, Any]) -> list[tuple[tuple[str, Any], dict[str, float]]]:
    """Every run of the uncredited pass that held series ``s`` at its end, with its (a)(b)(c) returns."""
    cap = 2000.0
    out: list[tuple[tuple[str, Any], dict[str, float]]] = []
    for label, rr in ra["random"].items():
        for seed, r in rr.items():
            if s in r["open_at_end"]:
                out.append(((label, seed), {"a": r["final_a"] / cap - 1, "b": r["ret"],
                                            "c": r["final_c"] / cap - 1}))
    for n, p in ra["primary"].items():
        if s in p["open_at_end"]:
            eq = p["equity"]
            out.append((("primary", n), {k: float(eq[k][-1] / eq[k][0] - 1) for k in "abc"}))
    for cid, it in ra["sens"].items():
        if s in it["packed"]["open_at_end"]:
            eq = it["packed"]["equity"]
            out.append((("sens", cid), {k: float(eq[k][-1] / eq[k][0] - 1) for k in "abc"}))
    return out


def _hyp_return(res: dict[str, Any], key: tuple[str, Any]) -> float:
    kind, ident = key
    if kind == "primary":
        p = res["primary"].get(ident)
        return _ret(p)[0] if p else float("nan")
    if kind == "sens":
        q = res["sens"].get(ident)
        return _ret(q["packed"])[0] if q else float("nan")
    r = res["random"].get(kind, {}).get(ident)
    return float(r["ret"]) if r else float("nan")


def bound_rows(unresolved: list[str], held: dict[str, Counter[str]], ra: dict[str, Any],
               hyp: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Per unresolved series held at its end: counts, the stranded scenarios (a)(b)(c) and the
    IF_1TO1_SWAP_HYPOTHETICAL range over all candidate successors with complete stored data. Means
    are over the runs that held the series; conditional on one swap (other stranded holdings keep
    scenario b). Never credited."""
    rows: list[dict[str, Any]] = []
    for s in unresolved:
        holders = _holders(s, ra)
        per_cand = {cand: _mean([_hyp_return(item["res"], key) for key, _ in holders])
                    for cand, item in hyp.get(s, {}).items() if item}
        lo = min(per_cand, key=lambda k: per_cand[k]) if per_cand else ""
        hi = max(per_cand, key=lambda k: per_cand[k]) if per_cand else ""
        rows.append({
            "symbol": s, "runs_holding_at_end": len(holders), "total_held_count": sum(held[s].values()),
            "mean_net_return_a_last_price": _mean([x["a"] for _, x in holders]),
            "mean_net_return_b_haircut_primary": _mean([x["b"] for _, x in holders]),
            "mean_net_return_c_zero": _mean([x["c"] for _, x in holders]),
            "candidates_with_complete_data": len(per_cand),
            "candidates_without_complete_data": sum(1 for v in hyp.get(s, {}).values() if not v),
            "if_1to1_swap_hypothetical_mean_net_return_min": per_cand[lo] if lo else "",
            "min_candidate": lo,
            "if_1to1_swap_hypothetical_mean_net_return_max": per_cand[hi] if hi else "",
            "max_candidate": hi, "status": "BOUND_ONLY_NEVER_CREDITED",
            "note": "the archive cannot tell a swap from a delisting; the 1:1 swap is a hypothesis"})
    return rows


def classification_changes(ref: dict[str, Any], s_unc: dict[str, Any], s_cr: dict[str, Any]) -> dict[str, Any]:
    v1c = ref["results"]["primary_comparison"]["comparisons"]
    out = {}
    for n in v1c:
        out[n] = {"v1": v1c[n]["classification"], "uncredited": s_unc["comparisons"][n]["classification"],
                  "credited_if_verified": s_cr["comparisons"][n]["classification"],
                  "changed": v1c[n]["classification"] != s_cr["comparisons"][n]["classification"]
                  or v1c[n]["classification"] != s_unc["comparisons"][n]["classification"]}
    return out


KNOWN_FAILURE = ["tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array"]


def cmd_verdict() -> int:
    """Add the ``p4b1`` section to P4B_VERDICT.json; every v1 key is left exactly as it was."""
    from ..history.verify import parse_test_output

    res = json.loads((ART / "portfolio_results_v1_1.json").read_text("utf-8"))
    verdict = json.loads((ART / "P4B_VERDICT.json").read_text("utf-8"))
    frozen = json.loads((ART / "v1_frozen_hashes.json").read_text("utf-8"))
    before = parse_test_output(Path(".tmp/p4b1_baseline_tests.txt"))
    after = parse_test_output(Path(".tmp/p4b1_after_tests.txt"))
    incomplete: list[str] = []
    if not res["v1_reproduction_checks"]["all_ok"]:
        incomplete.append("the uncredited v1.1 pass does not reproduce v1")
    if after is None:
        incomplete.append("post-change test run not recorded")
    known = bool(before and after and before["failed_ids"] == after["failed_ids"] == KNOWN_FAILURE)
    if after is not None and not known:
        incomplete.append("the known-failure set changed")
    user = json.loads(E.USER_FILE.read_text("utf-8"))
    pending = [e["event_id"] for e in user["events"] if e["verified"] is not True]
    unc, cred = res["modes"]["uncredited"], res["modes"]["credited_if_verified"]
    verdict.pop("p4b1", None)
    sha_now = hashlib.sha256(json.dumps(verdict, sort_keys=True).encode()).hexdigest()
    verdict["p4b1"] = {
        "status": "BLOCKED" if incomplete else "PASSED_WITH_LIMITATIONS",
        "version": V11, "incomplete_steps": incomplete,
        "pending_user_actions": [f"verify {x} and record it in artifacts/p4b/user_verified_events.json "
                                 "(verified: true, check_date, verified_ratio, verified_urls)" for x in pending],
        "credited_in_headline": res["as_recorded_equals"] != "uncredited",
        "headline_mode": ("uncredited (the recorded evidence status of all three events is "
                          "PENDING_USER_VERIFICATION); credited_if_verified is a labelled conditional"
                          if res["as_recorded_equals"] == "uncredited" else
                          "as_recorded: events with FETCHED / OFFICIAL_URL_USER_VERIFIED evidence are credited"),
        "v1_artifacts_unchanged": sha_now == frozen["verdict_v1_keys_sha256"],
        "v1_reproduced_by_uncredited_pass": res["v1_reproduction_checks"],
        "fetch": res["fetch"], "downloads": res["downloads"],
        "event_statuses": res["event_statuses"], "events": res["events"],
        "series_ending_in_window": res["series_ending_in_window"],
        "classification_counts": res["classification_counts"],
        "series_held_at_end": res["series_held_at_end"],
        "affected_runs_if_credited": res["affected_runs_credited"],
        "primary_comparison_classification_changes": res["classification_changes"],
        "random_percentiles": {"uncredited": unc["random_percentiles"],
                               "credited_if_verified": cred["random_percentiles"]},
        "primary_net": {n: {"trading_return_uncredited": unc["economic"][n]["b"]["trading_return"],
                            "trading_return_credited_if_verified": cred["economic"][n]["b"]["trading_return"],
                            "operating_costs_external_usdt": unc["economic"][n]["b"]["operating_costs_external_usdt"],
                            "economic_result_pct_of_start": unc["economic"][n]["b"]["economic_result_pct_of_start"],
                            "final_equity_asof": unc["economic"][n]["b"]["final_equity_asof"],
                            "final_equity_liquidation_adjusted":
                                unc["economic"][n]["b"]["final_equity_liquidation_adjusted"]}
                        for n in unc["economic"]},
        "hypothetical_bounds": res["hypothetical"],
        "lf_writers": "every artifact writer opens files with newline=LF; test T106 checks bytes and scans the source",
        "tests_before": {k: before[k] for k in ("passed", "failed")} if before else None,
        "tests_after": {k: after[k] for k in ("passed", "failed")} if after else None,
        "known_failure_unchanged": known,
        "limitations": [
            "A 1:1 swap is a hypothesis for every CANDIDATE_UNRESOLVED series: the archive cannot tell a swap "
            "from a delisting, and the hypothetical range is wide because unit-for-unit swaps between unrelated "
            "assets change value arbitrarily. Those series are never credited.",
            "Official pages were not retrievable (HTTP 202 WAF challenge, 0 body bytes); the three events are "
            "credited only after the user records the verification.",
            "Liquidation-adjusted equity charges a notional exit at the final mark; liquidity caps and gaps on "
            "the exit day are not modelled, and the charge uses the taker rate at the end-date trailing volume.",
            "The hypothetical and credited runs change valuation only after a series end; decisions and RANDOM "
            "designs (counts, rate, pool) are those of the v1 P-B3 path."]}
    write_atomic(ART / "P4B_VERDICT.json", canonical_json(verdict))
    print(json.dumps({"status": verdict["p4b1"]["status"], "incomplete": incomplete}))
    return 0 if not incomplete else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.research.economics.v11")
    ap.add_argument("command", choices=["all", "verdict"])
    args = ap.parse_args(argv)
    return run_all() if args.command == "all" else cmd_verdict()


if __name__ == "__main__":
    raise SystemExit(main())
