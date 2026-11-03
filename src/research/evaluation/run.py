"""P4a orchestration: ``python -m src.research.evaluation.run <command>``.

Commands: labels | folds | evaluate | audit | verify. Fully offline. The protected holdout is
never opened here: only ``labels_v1.parquet`` (development decisions) is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ..history.store import Layout, canonical_json, write_atomic
from ..targets import labels as L
from ..validation import folds as F
from ..validation import holdout as H
from . import baselines as B
from . import metrics as M
from . import power as P
from . import registry as R

Array = np.ndarray[Any, Any]
ARTIFACTS = Path("artifacts/p4a")
LABELS_DIR = Path("data/research/labels")
UNIVERSE = Path("data/research/universe/universe_membership_v2.parquet")
ANCHOR = date(2018, 10, 1)  # first quarter start after BTC's 200-day lookback is available
LAST_DATA_DAY = date(2026, 10, 31)
SEEDS = {"bootstrap": 20260101, "power": 20260202, "audit": 20260303}
BOOT_REPS = 1000
POWER_BOOT_REPS = 400
HORIZONS = L.HORIZONS
NS = (50, 100)
SELECTORS = ("B2", "B3")


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------

NEEDED = ("day", "symbol", "r", "r28", "r90", "z28", "btc_above_ma200", "btc_vol30", "quality",
          "qv30", "sigma_past", "in_top_50")


def development_labels() -> dict[str, Array]:
    d = L.load_labels(LABELS_DIR / "labels_v1.parquet")
    H.assert_development_only(d["day"])
    return d


def rows_for(d: dict[str, Array], h: int, n: int, cls: str) -> dict[str, Array]:
    m = (d["horizon"] == h) & (d["reason"] == 0) & (d["censor"] == 0) & ~np.isnan(d["r"]) \
        & (d[cls] >= 0)
    if n == 50:
        m &= d["in_top_50"]
    out = {k: d[k][m] for k in NEEDED}
    out["y"] = d[cls][m].astype(np.int64)
    order = np.lexsort((out["symbol"], out["day"]))
    return {k: v[order] for k, v in out.items()}


def x_matrix(rows: dict[str, Array], mask: Array) -> Array:
    return np.column_stack([rows[f][mask] for f in B.FEATURES])


# ---------------------------------------------------------------------------------------------
# one (variant, horizon, universe) cell: fit per fold, pool test predictions
# ---------------------------------------------------------------------------------------------

def fit_and_predict(rows: dict[str, Array], folds: list[F.Fold],
                    train_on_all: bool = False,
                    predict_rows: dict[str, Array] | None = None) -> dict[str, Any]:
    """Refit per fold on train only. ``train_on_all`` is the declared sensitivity run that also
    uses evaluation_quality != OK rows in train, selection and calibration (test is unchanged).

    ``predict_rows`` (P4b) additionally scores *those* rows with each fold's frozen model, for
    every decision day of the fold's test window, purge excluded (the last 29 days are dropped only
    when scoring labels; a forecast at t needs training data from before t only). The result gains
    ``forecast`` (idx into predict_rows, fold, raw and calibrated scores, raw thresholds)."""
    day = rows["day"]
    ok = np.ones(len(day), dtype=bool) if train_on_all else rows["quality"] == 0
    pooled: dict[str, list[Array]] = {k: [] for k in
                                      ("idx", "fold", "fold_start", "p0", "p1", "p2", "p3raw", "p3cal",
                                       "cell")}
    fold_info: list[dict[str, Any]] = []
    thresholds: list[dict[str, dict[float, float]]] = []
    fc: dict[str, list[Array]] = {k: [] for k in ("idx", "fold", "p3raw", "p3cal")}
    fc_thr: dict[int, dict[str, dict[float, float]]] = {}
    for fold in folds:
        part = {p.name: F.purge(day, p) for p in fold.partitions}
        train, sel, cal = part["train"] & ok, part["selection"] & ok, part["calibration"] & ok
        test = part["test"]
        if min(train.sum(), sel.sum(), cal.sum(), test.sum()) < 50:
            fold_info.append({"fold": fold.index, "status": "INSUFFICIENT_ROWS",
                              "rows": [int(train.sum()), int(sel.sum()), int(cal.sum()), int(test.sum())]})
            continue
        y = rows["y"]
        b1 = B.frequencies(y[train])
        train_dates = np.unique(day[train])
        vol_by_date = {int(dd): float(v) for dd, v in zip(day[train], rows["btc_vol30"][train], strict=True)}
        b2 = B.fit_b2(rows["btc_above_ma200"][train], rows["btc_vol30"][train], y[train], train_dates,
                      np.array([vol_by_date[int(dd)] for dd in train_dates]))
        b3, info = B.fit_b3(x_matrix(rows, train), y[train], x_matrix(rows, sel), y[sel],
                            x_matrix(rows, cal), y[cal])
        xt = x_matrix(rows, test)
        n_t = int(test.sum())
        p2 = b2.predict(rows["btc_above_ma200"][test], rows["btc_vol30"][test])
        p3c = b3.predict_calibrated(xt)
        cal_scores = {"B2": b2.predict(rows["btc_above_ma200"][cal], rows["btc_vol30"][cal])[:, B.UP],
                      "B3": b3.predict_calibrated(x_matrix(rows, cal))[:, B.UP]}
        thresholds.append({s: B.coverage_thresholds(cal_scores[s]) for s in SELECTORS})
        if predict_rows is not None:
            tp = fold.part("test")
            pmask = (predict_rows["day"] >= tp.start) & (predict_rows["day"] < tp.end)
            xp = x_matrix(predict_rows, pmask)
            fc["idx"].append(np.nonzero(pmask)[0])
            fc["fold"].append(np.full(int(pmask.sum()), fold.index))
            fc["p3raw"].append(b3.predict_raw(xp)[:, B.UP])
            fc["p3cal"].append(b3.predict_calibrated(xp)[:, B.UP])
            fc_thr[fold.index] = {
                "B3": thresholds[-1]["B3"],
                "B3raw": B.coverage_thresholds(b3.predict_raw(x_matrix(rows, cal))[:, B.UP])}
        idx = np.nonzero(test)[0]
        pooled["idx"].append(idx)
        pooled["fold"].append(np.full(n_t, fold.index))
        pooled["fold_start"].append(np.full(n_t, fold.part("test").start))
        pooled["p0"].append(B.b0_predict(n_t))
        pooled["p1"].append(np.tile(b1, (n_t, 1)))
        pooled["p2"].append(p2)
        pooled["p3raw"].append(b3.predict_raw(xt))
        pooled["p3cal"].append(p3c)
        pooled["cell"].append(b2.cell(rows["btc_above_ma200"][test], rows["btc_vol30"][test]))
        fold_info.append({
            "fold": fold.index, "status": "OK", "rows": [int(train.sum()), int(sel.sum()), int(cal.sum()), n_t],
            "chosen_c": info["chosen_c"], "temperature": info["temperature"],
            "c_selection_log_loss": info["c_selection_log_loss"], "b2_cuts": list(b2.cuts),
            "thresholds": {s: {str(k): v for k, v in thresholds[-1][s].items()} for s in SELECTORS}})
    forecast = None
    if predict_rows is not None and fc["idx"]:
        forecast = {k: np.concatenate(v) for k, v in fc.items()}
        forecast["thresholds"] = fc_thr  # type: ignore[assignment]
    if not pooled["idx"]:
        return {"fold_info": fold_info, "pooled": None, "forecast": forecast}
    cat = {k: np.concatenate(v) for k, v in pooled.items()}
    ordering = np.argsort(day[cat["idx"]], kind="stable")
    cat = {k: v[ordering] for k, v in cat.items()}
    fold_thr = {i["fold"]: t for i, t in zip([i for i in fold_info if i["status"] == "OK"], thresholds,
                                              strict=True)}
    return {"fold_info": fold_info, "pooled": cat, "fold_thresholds": fold_thr, "forecast": forecast}


# ---------------------------------------------------------------------------------------------
# metrics for one pooled cell
# ---------------------------------------------------------------------------------------------

def per_row_loss(p: Array, y: Array) -> Array:
    return np.asarray(-np.log(np.clip(p[np.arange(len(y)), y], B.EPS, 1.0)))


def per_row_brier(p: Array, y: Array) -> Array:
    return np.asarray(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1))


def evaluate_cell(
    rows: dict[str, Array], fit: dict[str, Any], h: int, n: int, rng: np.random.Generator,
    with_power: bool,
) -> dict[str, Any]:
    cat = fit["pooled"]
    out: dict[str, Any] = {"horizon": h, "N": n, "folds": fit["fold_info"]}
    if cat is None:
        out["status"] = "NO_FOLDS"
        return out
    idx = cat["idx"]
    day = rows["day"][idx]
    y = rows["y"][idx]
    r = rows["r"][idx]
    ok = rows["quality"][idx] == 0
    is_up = y == B.UP
    preds = {"B0": cat["p0"], "B1": cat["p1"], "B2": cat["p2"], "B3_raw": cat["p3raw"],
             "B3_cal": cat["p3cal"]}
    grid = np.unique(day)
    T = len(grid)
    date_pos = np.searchsorted(grid, day)
    weights = {L_: M.block_weights(T, L_, BOOT_REPS, rng) for L_ in (M.BLOCK_DAYS, *M.BLOCK_SENSITIVITY)}
    w = weights[M.BLOCK_DAYS]
    episode = M.episode_mask(day, cat["fold_start"], h)
    out["rows"] = {"test_rows_scored_ok": int(ok.sum()), "test_rows_all": int(len(ok)),
                   "episodes_ok": int((episode & ok).sum()), "test_dates": int(T)}

    # probability quality (episodes primary; overlapping daily alongside)
    def prob_block(mask: Array) -> dict[str, Any]:
        block: dict[str, Any] = {}
        for name, p in preds.items():
            ll = per_row_loss(p[mask], y[mask])
            br = per_row_brier(p[mask], y[mask])
            ece, table = M.reliability(p[mask][:, B.UP], is_up[mask])
            dp = date_pos[mask]
            zeros = np.zeros_like(ll)
            sub_w = _sub_weights(w, mask, date_pos, T)
            block[name] = {
                "log_loss": M.bootstrap_loss_difference(ll, zeros, dp, T, sub_w),
                "brier": M.bootstrap_loss_difference(br, zeros, dp, T, sub_w),
                "ece_p_up": ece, "reliability_p_up": table, "rows": int(mask.sum())}
        losses = {k: per_row_loss(v[mask], y[mask]) for k, v in preds.items()}
        block["log_loss_differences"] = {
            f"{a}_minus_{b}": M.bootstrap_loss_difference(losses[a], losses[b], date_pos[mask], T, w)
            for a, b in (("B3_cal", "B1"), ("B3_cal", "B2"), ("B2", "B1"), ("B3_cal", "B3_raw"))}
        return block

    out["probability_quality"] = {"episodes_non_overlapping": prob_block(episode & ok),
                                  "daily_overlapping": prob_block(ok)}

    # selective UP calls
    selection: dict[str, Any] = {}
    selectors_masks = selector_masks(cat, fit)
    for (s, cov), sel in selectors_masks.items():
        cell: dict[str, Any] = {"target_coverage": cov}
        denom_ep = (episode & ok)
        cell["realised_coverage_episodes"] = float((sel & denom_ep).sum() / max(denom_ep.sum(), 1))
        cell["realised_coverage_daily_overlapping"] = float((sel & ok).sum() / max(ok.sum(), 1))
        stats = M.date_stats(date_pos, T, sel, denom_ep, is_up, r > 0, cat["p2"][:, B.UP])
        cell["episodes_non_overlapping"] = M.bootstrap_lift(stats, w)
        sens: dict[str, Any] = {}
        for blen in M.BLOCK_SENSITIVITY:
            alt = M.bootstrap_lift(stats, weights[blen])
            sens[str(blen)] = {"lift_date_ci95": alt["lift_date"]["ci95"],
                               "lift_b2_pred_ci95": alt["lift_b2_pred"]["ci95"],
                               "precision_ci95": alt["precision"]["ci95"]}
        cell["block_length_sensitivity"] = sens
        stats_d = M.date_stats(date_pos, T, sel, ok, is_up, r > 0, cat["p2"][:, B.UP])
        cell["daily_overlapping"] = M.bootstrap_lift(stats_d, w)
        offsets = []
        for o in range(h):
            em = M.episode_mask(day, cat["fold_start"], h, o) & ok
            st = M.date_stats(date_pos, T, sel, em, is_up, r > 0, cat["p2"][:, B.UP])
            tot = {k: v.sum() for k, v in st.items()}
            if tot["n_sel"] > 0:
                lf = M.lift_from_sums(tot)
                offsets.append((float(lf["precision"]), float(lf["lift_date"])))
        if offsets:
            arr = np.array(offsets)
            cell["offset_sensitivity"] = {"offsets": h, "precision_mean": float(arr[:, 0].mean()),
                                          "precision_min": float(arr[:, 0].min()),
                                          "precision_max": float(arr[:, 0].max()),
                                          "lift_date_mean": float(arr[:, 1].mean()),
                                          "lift_date_min": float(arr[:, 1].min()),
                                          "lift_date_max": float(arr[:, 1].max())}
        # sensitivity: include rows whose evaluation_quality is not OK
        denom_all = episode
        stats_s = M.date_stats(date_pos, T, sel, denom_all, is_up, r > 0, cat["p2"][:, B.UP])
        cell["sensitivity_including_disputed"] = M.bootstrap_lift(stats_s, w)
        selection.setdefault(s, {})[str(cov)] = cell
    out["selective_up"] = selection

    # B0 / B1 degenerate selectors reported as such
    out["degenerate_selectors"] = {
        "B0": "always UP: coverage 100%, precision equals the unconditional UP rate",
        "B1": "constant P(UP): a threshold selects every row or none"}
    out["unconditional_up_rate_episodes"] = float(is_up[episode & ok].mean()) if (episode & ok).any() else None

    # descriptive slices for B3 at 10% coverage (ex-post slices are never fed back)
    sel10 = selectors_masks[("B3", 0.10)]
    slices: dict[str, Any] = {}
    year = np.array([int(str(np.datetime64(int(d), "D"))[:4]) for d in day])
    qv_terc = _date_terciles(rows["qv30"][idx], date_pos)
    groups = {"regime_cell": cat["cell"], "year": year, "liquidity_tercile": qv_terc}
    for gname, gvals in groups.items():
        entries = {}
        for v in np.unique(gvals):
            m = (gvals == v) & episode & ok
            if m.sum() < 30:
                continue
            st = M.date_stats(date_pos, T, sel10, m, is_up, r > 0, cat["p2"][:, B.UP])
            if st["n_sel"].sum() == 0:
                continue
            entries[str(int(v))] = M.bootstrap_lift(st, w)
        slices[gname] = entries
    out["slices_B3_cov10_descriptive"] = slices

    if with_power:
        out["power"] = power_cells(rows, cat, h, selectors_masks, date_pos, T, day, y, ok, episode, rng)
    return out


def selector_masks(cat: dict[str, Array], fit: dict[str, Any]) -> dict[tuple[str, float], Array]:
    """Selected-UP masks of B2 and B3 (calibrated) from the per-fold frozen thresholds."""
    thr_by_fold = fit["fold_thresholds"]
    scores = {"B2": cat["p2"][:, B.UP], "B3": cat["p3cal"][:, B.UP]}
    out: dict[tuple[str, float], Array] = {}
    for s in SELECTORS:
        for cov in B.COVERAGES:
            thr = np.array([thr_by_fold[int(f)][s][cov] for f in cat["fold"]])
            out[(s, cov)] = scores[s] >= thr
    return out


def _sub_weights(w: Array, mask: Array, date_pos: Array, T: int) -> Array:
    return w


def _date_terciles(values: Array, date_pos: Array) -> Array:
    out = np.zeros(len(values), dtype=np.int64)
    bounds = np.concatenate([[0], np.nonzero(np.diff(date_pos))[0] + 1, [len(values)]])
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        v = values[a:b]
        order = np.argsort(np.argsort(v, kind="stable"), kind="stable")
        out[a:b] = np.minimum((order * 3) // max(b - a, 1), 2)
    return out


def power_cells(
    rows: dict[str, Array], cat: dict[str, Array], h: int, masks: dict[tuple[str, float], Array],
    date_pos: Array, T: int, day: Array, y: Array, ok: Array, episode: Array, rng: np.random.Generator,
) -> dict[str, Any]:
    keep = episode & ok
    dp = date_pos[keep]
    is_up = (y == B.UP)[keep]
    b2_up = cat["p2"][:, B.UP][keep]
    w = M.block_weights(T, M.BLOCK_DAYS, POWER_BOOT_REPS, rng)
    out: dict[str, Any] = {}
    for cov in B.COVERAGES:
        sel = masks[("B3", cov)][keep]
        n_sel = np.bincount(dp, weights=sel.astype(float), minlength=T)
        out[str(cov)] = P.cell_power(dp, T, is_up, b2_up, n_sel, w, rng)
    return out


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------

def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_labels(_: argparse.Namespace) -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    spec_sha = L.write_label_spec(ARTIFACTS / "label_spec_v1.json")
    summary = L.build_labels(Layout(Path("data/research")), UNIVERSE, LABELS_DIR)
    write_atomic(ARTIFACTS / "labels_summary.json", canonical_json(summary))
    print(json.dumps({"label_spec_sha256": spec_sha, "labels_v1_sha256": summary["labels_v1_sha256"],
                      "rows": summary["labels_v1_rows"]}))
    return 0


def cmd_folds(_: argparse.Namespace) -> int:
    folds, excluded = F.make_folds(ANCHOR, LAST_DATA_DAY)
    mani = F.manifest(folds, excluded, ANCHOR)
    write_atomic(ARTIFACTS / "folds_v1.json", canonical_json(mani))
    summary = json.loads((ARTIFACTS / "labels_summary.json").read_text("utf-8"))
    proto_sha = H.write_protocol(ARTIFACTS / "holdout_protocol_v1.json",
                                 summary["holdout_file_sha256"], mani["folds_sha256"])
    print(json.dumps({"folds": len(folds), "excluded_for_holdout": len(excluded),
                      "folds_sha256": mani["folds_sha256"], "holdout_protocol_sha256": proto_sha}))
    return 0


def load_folds() -> list[F.Fold]:
    mani = json.loads((ARTIFACTS / "folds_v1.json").read_text("utf-8"))
    folds = []
    for f in mani["folds"]:
        parts = tuple(F.Partition(p["name"], F.day_index(date.fromisoformat(p["start"])),
                                  F.day_index(date.fromisoformat(p["end_exclusive"])))
                      for p in f["partitions"])
        folds.append(F.Fold(f["fold"], parts))
    return folds


def cmd_evaluate(args: argparse.Namespace) -> int:
    proto_path = ARTIFACTS / "holdout_protocol_v1.json"
    spec_path = ARTIFACTS / "label_spec_v1.json"
    if not proto_path.exists() or not spec_path.exists():
        raise SystemExit("write label_spec_v1 and holdout_protocol_v1 before any evaluation")
    proto_sha = sha_file(proto_path)
    d = development_labels()
    folds = load_folds()
    results: dict[str, Any] = {}
    cfgs: list[tuple[str, int, int, str, bool]] = []
    for variant, cls in (("primary", "class_primary"), ("secondary", "class_secondary")):
        for h in HORIZONS:
            for n in NS:
                if variant == "secondary" and n != 100:
                    continue
                cfgs.append((variant, h, n, cls, variant == "primary"))
    for variant, h, n, cls, with_power in cfgs:
        rng = np.random.default_rng(SEEDS["bootstrap"] + 1000 * h + n + (0 if variant == "primary" else 7))
        rows = rows_for(d, h, n, cls)
        fit = fit_and_predict(rows, folds)
        results[f"{variant}/h{h}/N{n}"] = evaluate_cell(rows, fit, h, n, rng, with_power and not args.no_power)
        print("done", variant, h, n, flush=True)
    metrics = {"evaluation": "evaluation_v1", "holdout_protocol_sha256": proto_sha,
               "label_spec_sha256": L.spec_hash(), "baseline_ruler_note":
               "baseline results are a ruler, not a strategy; no economic claim", "cells": results}
    body = canonical_json(metrics)
    write_atomic(ARTIFACTS / "baseline_metrics.json", body)
    power = {k: v.get("power") for k, v in results.items() if v.get("power")}
    write_atomic(ARTIFACTS / "power_mde.json", canonical_json({"power": "power_v1", "cells": power}))
    metrics_sha = hashlib.sha256(body).hexdigest()
    entries = []
    labels_summary = json.loads((ARTIFACTS / "labels_summary.json").read_text("utf-8"))
    folds_sha = json.loads((ARTIFACTS / "folds_v1.json").read_text("utf-8"))["folds_sha256"]
    versions = {"candles_1h_v4": json.loads(Path("artifacts/p3b4/dataset_hashes.json").read_text("utf-8"))["candles_1h_v4"],
                "labels_v1": labels_summary["labels_v1_sha256"], "label_spec_v1": L.spec_hash(),
                "folds_v1": folds_sha, "holdout_protocol_v1": proto_sha,
                "universe_membership_v2_sha256": sha_file(UNIVERSE)}
    for key in sorted(results):
        variant, hh, nn = key.split("/")
        for baseline in ("B0", "B1", "B2", "B3"):
            cfg = {"baseline": baseline, "variant": variant, "horizon_days": int(hh[1:]),
                   "N": int(nn[1:]),
                   "configuration": {"B3": {"C_grid": list(B.C_GRID), "features": list(B.FEATURES),
                                            "temperature": True}}.get(baseline, {}),
                   "coverages": list(B.COVERAGES)}
            entries.append(R.entry(cfg, metrics_sha256=metrics_sha, versions=versions, seeds=SEEDS))
        if "power" in results[key]:
            entries.append(R.entry({"power_v1": True, "variant": variant, "horizon_days": int(hh[1:]),
                                    "N": int(nn[1:]), "replicates": P.REPLICATES,
                                    "selector": "B3_cal"},
                                   metrics_sha256=metrics_sha, versions=versions, seeds=SEEDS))
    written = R.append(ARTIFACTS / "experiment_registry.jsonl", entries) if args.register else 0
    print(json.dumps({"metrics_sha256": metrics_sha, "registry_entries_written": written}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.research.evaluation.run")
    parser.add_argument("command", choices=["labels", "folds", "evaluate", "audit", "verify", "p4a1"])
    parser.add_argument("--no-power", action="store_true")
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.command == "labels":
        return cmd_labels(args)
    if args.command == "folds":
        return cmd_folds(args)
    if args.command == "evaluate":
        return cmd_evaluate(args)
    if args.command == "p4a1":
        from .diagnostics import cmd_p4a1

        return int(cmd_p4a1(args))
    if args.command == "audit":
        from .audit import cmd_audit

        return cmd_audit(args)
    from .verify_p4a import cmd_verify

    return cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
