"""H_A: Track A frozen LightGBM (h14) versus in-house B3 on the primary cell, shared by both modes.

``evaluate_cell`` reproduces ``p5a_evaluate._cell_frame`` (non-logistic path) for a frame with
explicit thresholds and episode anchors and calls the frozen ``paired_controlled`` /
``natural_comparison`` / ``component_p`` implementations. Nothing is fitted, calibrated or tuned.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from scipy.special import softmax  # type: ignore[import-untyped]

from ..evaluation import baselines as B
from ..evaluation import p5a_bootstrap as PB
from ..evaluation import p5a_evaluate as PE
from ..evaluation import run as RUN
from ..features import features_v1 as FV
from . import constants as K
from .access import DataAccess, Mode
from .features import build_features

Array = np.ndarray[Any, Any]
LABEL_COLUMNS = ["day", "symbol", "horizon", "reason", "censor", "r", "class_primary", "quality",
                 "r28", "r90", "z28", "btc_above_ma200", "btc_vol30", "qv30", "sigma_past", "in_top_50"]
Z95 = 1.959964
WORDING_NON_REJECTION = ("Insufficient evidence that the selected Track A model exceeds B3 in the "
                         "primary cell (p_joint >= 0.025). This is not evidence of equivalence.")
WORDING_REJECTION = ("The joint test rejects 'no better than B3' for the selected Track A model in the "
                     "primary cell at one-sided alpha 0.025 (p_joint < 0.025).")


def _f(x: Any) -> Any:
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


class FrozenModels:
    """The frozen h14 LightGBM model, its metadata/thresholds and the in-house B3 h14 model."""

    def __init__(self, root: Path = Path(".")) -> None:
        self.booster = lgb.Booster(model_file=str(root / K.MODEL_H14))
        self.meta = json.loads((root / K.META_H14).read_text("utf-8"))
        b3 = json.loads((root / K.B3_H14).read_text("utf-8"))
        self.b3_meta = b3
        self.b3 = B.B3Model(np.asarray(b3["mean"]), np.asarray(b3["std"]), np.asarray(b3["weights"]),
                            float(b3["selected_C"]), float(b3["temperature"]))
        names = list(self.booster.feature_name())
        if names != list(FV.NAMES):
            raise RuntimeError("model feature order differs from features_v1.NAMES")
        if self.booster.num_trees() != 3 * int(self.meta["best_iteration"]):
            raise RuntimeError("unexpected tree count for the frozen model")
        if list(b3["features"]) != list(B.FEATURES):
            raise RuntimeError("B3 feature order differs from the frozen definition")
        self.temperature = float(self.meta["temperature"])
        self.thr_x = float(self.meta["coverage_thresholds"][str(K.HA["coverage"])])
        self.thr_b3 = float(b3["coverage_thresholds"][str(K.HA["coverage"])])

    def score_lgb(self, x: Array) -> Array:
        logits = np.asarray(self.booster.predict(x, raw_score=True,
                                                 num_iteration=int(self.meta["best_iteration"])), dtype=np.float64)
        return np.asarray(softmax(logits / self.temperature, axis=1)[:, B.UP], dtype=np.float64)

    def score_b3(self, x: Array) -> Array:
        return np.asarray(self.b3.predict_calibrated(x)[:, B.UP], dtype=np.float64)


def endpoint_bar_open_slot(day: int, horizon: int = K.HA["horizon"]) -> int:
    """Open slot of the last canonical bar known at t+h (labels_v1: 24*(d+h)-1)."""
    return (day + horizon) * 24 - 1


class DataDeficiency(RuntimeError):
    """Required outcome coverage is missing; the opening fails closed (no result, no shortening)."""


IMMATURE = 3   # index in history.valuation.CENSOR_CODES_V2


def value_gate(labels: dict[str, Array], first_day: int, last_day: int) -> dict[str, Any]:
    """Post-claim coverage gate on the horizon-14 label rows (fail closed on any deficiency).

    Fatal: a missing BTCUSDT decision-date record, or an eligible IMMATURE row (global outcome data
    ends before an authorised endpoint). NOT fatal: censor codes 1, 2 and 4 on any symbol including
    BTCUSDT; label_spec_v1 excludes those rows (``rows_for``) and the gate only reports their count."""
    day, symbol = labels["day"], labels["symbol"].astype(str)
    expected = set(range(first_day, last_day + 1))
    btc = symbol == "BTCUSDT"
    missing_days = sorted(expected - set(int(d) for d in day[btc]))
    eligible = labels["reason"] == 0
    immature = int(np.sum(eligible & (labels["censor"] == IMMATURE)))
    btc_censored = int(np.sum(btc & (labels["censor"] != 0)))      # informational only (excluded, not fatal)
    last_endpoint = endpoint_bar_open_slot(last_day)
    deficiencies = []
    if missing_days:
        deficiencies.append(f"BTCUSDT label rows missing for {len(missing_days)} decision days")
    if immature:
        deficiencies.append(f"{immature} eligible rows are IMMATURE")
    return {"ok": not deficiencies, "deficiencies": deficiencies, "decision_days_expected": len(expected),
            "missing_btc_days": missing_days[:10], "immature_eligible_rows": immature,
            "btc_rows_present_but_censored_informational": btc_censored,
            "last_decision_endpoint_bar_open_slot": last_endpoint,
            "tail_cap_slot": K.slot_of(K.CAP_HA_OUTCOME)}


# ----------------------------------------------------------------------------------- population
def build_frame(access: DataAccess, models: FrozenModels, first_day: int, last_day: int
                ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Point-in-time population, frozen features, scores. Rows sorted by (day, symbol)."""
    cols = list(LABEL_COLUMNS) + (["end_hour"] if access.mode is Mode.HOLDOUT else [])
    labels = access.read_labels(cols, K.HA["horizon"], first_day, last_day)
    if access.mode is Mode.HOLDOUT:
        gate = value_gate(labels, first_day, last_day)
        if not gate["ok"]:
            raise DataDeficiency(json.dumps(gate, sort_keys=True))
    cap_day = (K.day_idx(K.CAP_HA_FEATURES) if access.mode is Mode.HOLDOUT
               else K.day_idx(K.REHEARSAL_END) + 1)
    feats = build_features(access, "HA_FEATURES", labels["day"], labels["symbol"], labels["reason"] == 0,
                           cap_day)
    rows = RUN.rows_for(labels, K.HA["horizon"], K.HA["universe_n"], "class_primary")
    fdf = pd.DataFrame({"day": labels["day"].astype(np.int64), "symbol": labels["symbol"].astype(str),
                        **{n: feats[n] for n in FV.NAMES}})
    base = pd.DataFrame({"day": rows["day"].astype(np.int64), "symbol": rows["symbol"].astype(str),
                         "y": rows["y"], "quality": rows["quality"].astype(np.int8)})
    joined = base.merge(fdf, on=["day", "symbol"], how="left", validate="one_to_one")
    x = joined.loc[:, list(FV.NAMES)].to_numpy(np.float64)
    if np.isinf(x).any():
        raise RuntimeError("feature matrix contains infinity")
    frame = pd.DataFrame({"day": joined.day.to_numpy(np.int64), "symbol": joined.symbol.astype(str).to_numpy(),
                          "y": joined.y.to_numpy(np.int64), "quality": joined.quality.to_numpy(np.int8),
                          "score_x": models.score_lgb(x),
                          "score_b3": models.score_b3(np.column_stack([rows[n] for n in B.FEATURES]))})
    frame = frame.sort_values(["day", "symbol"], kind="stable").reset_index(drop=True)
    info = {"label_rows_h14": int(len(labels["day"])), "scoreable_rows": int(len(frame)),
            "feature_nan_share": float(np.isnan(x).mean())}
    return frame, info


# ---------------------------------------------------------------------------------- evaluation
def _boundary_ties(day: Array, score: Array, k_by_day: dict[int, int]) -> dict[str, Any]:
    dates = straddle = tied_rows = affected = selected = 0
    for d, k in k_by_day.items():
        if k <= 0:
            continue
        s = score[day == d]
        order = np.sort(s)[::-1]
        kk = min(k, len(order))
        kth = order[kk - 1]
        n_eq = int(np.sum(s == kth))
        n_sel_eq = kk - int(np.sum(s > kth))
        dates += 1
        selected += kk
        if n_eq > n_sel_eq:
            straddle += 1
            tied_rows += n_eq
            affected += n_sel_eq
    return {"dates_with_k_positive": dates, "dates_with_boundary_tie": straddle,
            "rows_tied_at_boundary": tied_rows, "selected_rows_total": selected,
            "selected_rows_affected_by_boundary_ties": affected,
            "pct_selected_affected": (100.0 * affected / selected) if selected else 0.0}


def tie_diagnostics(all_frame: pd.DataFrame, merged: pd.DataFrame, paired: pd.DataFrame,
                    thr_x: float, thr_b3: float, k_by_day: dict[int, int]) -> dict[str, Any]:
    per_date = all_frame.groupby("day").score_x.nunique()
    per_date_b3 = all_frame.groupby("day").score_b3.nunique()
    rows_per_date = all_frame.groupby("day").size()
    pday = paired.day.to_numpy(np.int64)
    return {
        "distinct_candidate_scores_per_date": {
            "min": int(per_date.min()), "median": float(per_date.median()), "max": int(per_date.max()),
            "rows_per_date_median": float(rows_per_date.median()), "scored_dates": int(len(per_date))},
        "distinct_b3_scores_per_date": {"min": int(per_date_b3.min()), "median": float(per_date_b3.median()),
                                        "max": int(per_date_b3.max())},
        "controlled_boundary_ties_candidate": _boundary_ties(pday, paired.score_x.to_numpy(np.float64), k_by_day),
        "controlled_boundary_ties_b3": _boundary_ties(pday, paired.score_b3.to_numpy(np.float64), k_by_day),
        "rows_exactly_at_natural_threshold_candidate": int(np.sum(merged.score_x.to_numpy() == thr_x)),
        "rows_exactly_at_natural_threshold_b3": int(np.sum(merged.score_b3.to_numpy() == thr_b3)),
        "realised_natural_coverage_candidate": float(merged.x_selected.mean()) if len(merged) else None,
        "realised_natural_coverage_b3": float(merged.b3_selected.mean()) if len(merged) else None,
        "tie_rule": K.TIE_RULE}


def evaluate_cell(frame: pd.DataFrame, thr_x: Array | float, thr_b3: Array | float,
                  anchor: Array | int, *, coverage: float = K.HA["coverage"],
                  horizon: int = K.HA["horizon"], universe_n: int = K.HA["universe_n"]
                  ) -> dict[str, Any]:
    """The shared C2/C4/D4 calculation (identical in REHEARSAL and HOLDOUT)."""
    frame = frame.sort_values(["day", "symbol"], kind="stable").reset_index(drop=True)
    n = len(frame)
    frame = frame.assign(thr_x=np.broadcast_to(np.asarray(thr_x, dtype=np.float64), n),
                         thr_b3=np.broadcast_to(np.asarray(thr_b3, dtype=np.float64), n),
                         anchor=np.broadcast_to(np.asarray(anchor, dtype=np.int64), n))
    all_dates = PB.scored_date_grid(frame.day.to_numpy(np.int64))          # D4: full scored daily panel
    merged = frame[frame.quality == 0].copy()
    merged = merged[((merged.day - merged.anchor) % K.HA["episode_days"]) == 0].copy()
    merged["is_up"] = merged.y == 2
    sx = merged.score_x.to_numpy(np.float64)
    merged["b3_selected"] = merged.score_b3.to_numpy(np.float64) >= merged.thr_b3.to_numpy(np.float64)
    merged["x_selected"] = np.isfinite(sx) & (sx >= merged.thr_x.to_numpy(np.float64))
    paired = merged[np.isfinite(merged.score_x)].copy()
    weights = PE._weights(len(all_dates), horizon, universe_n)
    controlled = PE.paired_controlled(paired, coverage, weights, candidate_specific=False, date_grid=all_dates)
    natural = PE.natural_comparison(merged, weights, all_dates)
    p_joint = max(float(controlled["p"]), float(natural["p"]))
    k_by_day = {int(d): int(v) for d, v in paired.groupby("day").b3_selected.sum().items()}
    ties = tie_diagnostics(frame, merged, paired, float(np.asarray(thr_x).ravel()[0]),
                           float(np.asarray(thr_b3).ravel()[0]), k_by_day)

    def comp(c: dict[str, Any]) -> dict[str, Any]:
        out = {k: _f(v) for k, v in c.items()}
        out["ci95"] = [_f(c["lift"] - Z95 * c["bootstrap_se"]), _f(c["lift"] + Z95 * c["bootstrap_se"])]
        return out

    reject = bool(p_joint < K.HA["alpha"])
    return {
        "hypothesis": "H_A", "candidate": K.HA["candidate"], "comparator": "in-house B3 (h14)",
        "cell": {"horizon": horizon, "N": universe_n, "coverage": coverage},
        "alpha_one_sided": K.HA["alpha"], "p_joint_rule": "max(p_controlled, p_natural)",
        "controlled": comp(controlled), "natural": comp(natural), "p_joint": _f(p_joint),
        "decision": "REJECT_NULL" if reject else "DO_NOT_REJECT",
        "wording": WORDING_REJECTION if reject else WORDING_NON_REJECTION,
        "counts": {"scored_rows": int(n), "scored_dates": int(len(all_dates)),
                   "quality_ok_rows": int((frame.quality == 0).sum()), "episode_rows": int(len(merged)),
                   "episode_dates": int(merged.day.nunique()), "paired_rows": int(len(paired)),
                   "scoreable_population_share": float(len(paired) / max(len(merged), 1)),
                   "candidate_selected_natural": int(merged.x_selected.sum()),
                   "b3_selected_natural": int(merged.b3_selected.sum())},
        "bootstrap": {"evaluation": "evaluation_v1.1", "grid": "np.unique(day) of the full scored daily "
                      "panel before the episode mask", "grid_length": int(len(all_dates)),
                      "block_positions": PB.BLOCK_DAYS, "replicates": PB.REPLICATES,
                      "seed": PB.SEED + 1000 * horizon + universe_n, "seed_base": PB.SEED},
        "thresholds": {"candidate": float(np.asarray(thr_x).ravel()[0]), "b3": float(np.asarray(thr_b3).ravel()[0])},
        "tie_diagnostics": ties}
