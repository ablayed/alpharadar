"""Frozen, retrospective costed-payoff and downside forecast diagnostic."""
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from math import ceil, fsum, isfinite, sqrt
from statistics import fmean, median, pstdev
from typing import Callable, Iterable

from .probability_screen import (
    AVAILABILITY_LAG, DAY, HOUR, MIN_TRAIN, NOTIONAL, Candidate, Index,
    _candidate_execution, _is_utc_midnight, _prices, _returns, _rows,
)
from .strategy_screen import COSTS, FOLDS, SYMBOLS, TRAIN_START, ReplayBar

Q = 0.20
MIN_MEAN = 0.0
MIN_Q = -2.0
RIDGE = 0.25
UPDATES = 300
FOLD_END = datetime(2026, 1, 1, tzinfo=UTC)
TRAIL_DAYS = 60
MIN_SYMBOL_HISTORY = 15
FEATURES = ("return_4h", "return_24h", "hourly_volatility_24h")
MODELS = ("empirical", "trailing_symbol_empirical", "ridge_mean_linear_q20", "lightgbm_shallow")
Pair = tuple[float, float]
X = tuple[float, ...]
Train = list[tuple[X, float]]
Predict = Callable[[list[X]], list[Pair]]


def _empirical_quantile(values: list[float], q: float) -> float:
    return sorted(values)[max(0, ceil(q * len(values)) - 1)]


def _fit_linear(train: Train) -> tuple[Predict, dict[str, object]]:
    columns = list(zip(*(x for x, _ in train)))
    means = tuple(fmean(c) for c in columns)
    scales = tuple(pstdev(c) or 1.0 for c in columns)
    target = [y for _, y in train]
    y_scale = pstdev(target) or 1.0
    y_mean = fmean(target)

    def normalize(x):
        return (1.0, *((v - m) / s for v, m, s in zip(x, means, scales)))

    rows = [(normalize(x), (y - y_mean) / y_scale) for x, y in train]
    w_mean = [0.0] * (len(means) + 1)
    w_down = [(_empirical_quantile(target, Q) - y_mean) / y_scale, *([0.0] * len(means))]
    for i in range(UPDATES):
        grad_m, grad_q = [0.0] * len(w_mean), [0.0] * len(w_down)
        for row, y in rows:
            residual = fsum(w * x for w, x in zip(w_mean, row)) - y
            delta = fsum(w * x for w, x in zip(w_down, row)) - y
            pinball_grad = (1 - Q) if delta > 0 else -Q if delta < 0 else 0.0
            for j, x in enumerate(row):
                grad_m[j] += residual * x
                grad_q[j] += pinball_grad * x
        for j in range(len(w_mean)):
            w_mean[j] -= .10 * (grad_m[j] / len(rows) + (RIDGE * w_mean[j] if j else 0.0))
            w_down[j] -= .20 / sqrt(i + 1) * (
                grad_q[j] / len(rows) + (RIDGE * w_down[j] if j else 0.0)
            )

    def predict(rows_x):
        return [
            (y_mean + y_scale * fsum(w * v for w, v in zip(w_mean, normalize(x))),
             y_mean + y_scale * fsum(w * v for w, v in zip(w_down, normalize(x))))
            for x in rows_x
        ]

    return predict, {"train_feature_means": means, "train_feature_scales": scales,
                     "train_y_mean": y_mean, "train_y_scale": y_scale,
                     "normalized_mean_weights": w_mean, "normalized_quantile_weights": w_down}


def _fit_booster(train: Train) -> tuple[Predict | None, dict[str, object]]:
    try:
        from lightgbm import LGBMRegressor
    except (ImportError, OSError) as exc:
        return None, {"reason": "lightgbm_unavailable", "error_type": type(exc).__name__}
    params = {
        "max_depth": 2, "num_leaves": 4, "n_estimators": 32, "learning_rate": .05,
        "min_child_samples": 32, "reg_lambda": 1.0, "random_state": 147,
        "deterministic": True, "force_col_wise": True, "n_jobs": 1, "verbosity": -1,
    }
    x, y = zip(*train)
    mean = LGBMRegressor(objective="regression", **params).fit(list(x), list(y))
    down = LGBMRegressor(objective="quantile", alpha=Q, **params).fit(list(x), list(y))

    def predict(rows):
        # The same numeric matrix interface is used for both fit and prediction.
        return [(float(a), float(b)) for a, b in
                zip(mean.booster_.predict(rows), down.booster_.predict(rows))]

    return predict, {"version": version("lightgbm"), "trees": params["n_estimators"],
                     "max_depth": params["max_depth"], "seed": params["random_state"]}


@dataclass
class _Score:
    symbol: str
    decision_day: str
    mean: float
    downside: float
    observed_net: float | None


def _expected_parts(mean, centered_residuals):
    values = [mean + r for r in centered_residuals]
    return (fmean(max(v, 0) for v in values), fmean(max(-v, 0) for v in values),
            fmean(v > 0 for v in values))


def _pinball(residual):
    return Q * max(0, residual) + (1 - Q) * max(0, -residual)


class _Report:
    def __init__(self) -> None:
        self.scores: list[_Score] = []
        self.expectations: list[tuple[float, float, float]] = []
        self.counts: Counter[str] = Counter()
        self.completed: dict[str, list[tuple[float, float, float]]] = {c: [] for c in COSTS}
        self.ranked: Counter[str] = Counter()
        self.reference_counts: Counter[str] = Counter()
        self.paired_net: dict[str, list[Pair]] = {c: [] for c in COSTS}

    def apply(self, index: Index, scored: list[tuple[Candidate, Pair]], *, forced=False) -> None:
        accepted = [(row, mean, downside) for row, (mean, downside) in scored
                    if forced or (mean > MIN_MEAN and downside >= MIN_Q)]
        if not accepted:
            self.counts["risk_gate_abstentions"] += 1
            return
        row, _, _ = min(accepted, key=lambda item: (-item[1], item[0].symbol))
        self.ranked[row.symbol] += 1
        status, prices = _candidate_execution(index, row)
        self.counts[status] += 1
        if prices is not None:
            for scenario in COSTS:
                gross, net, friction = _returns(prices, row.symbol, scenario)
                self.completed[scenario].append((net, friction, 2 * NOTIONAL + gross))
                if abs((gross - friction) - net) > 1e-9:
                    raise ValueError("cost reconciliation failed")
        # BTC-only fixed clip is declared before the run. Its candidate and
        # clocks are from the same decision cohort, never from later outcomes.
        ref = next((candidate for candidate, _ in scored if candidate.symbol == "BTCUSDT"), None)
        if ref is None:
            self.reference_counts["reference_features_unavailable"] += 1
            return
        ref_status, ref_prices = _candidate_execution(index, ref)
        self.reference_counts[ref_status] += 1
        if prices is not None and ref_prices is not None:
            for scenario in COSTS:
                chosen_net = _returns(prices, row.symbol, scenario)[1]
                reference_net = _returns(ref_prices, ref.symbol, scenario)[1]
                self.paired_net[scenario].append((chosen_net, reference_net))

    def report(self, *, diagnostic=False) -> dict[str, object]:
        observed = [r for r in self.scores if r.observed_net is not None]
        errors = [r.observed_net - r.mean for r in observed]
        residuals = [r.observed_net - r.downside for r in observed]
        unresolved = sum(n for reason, n in self.counts.items() if reason.startswith("exit_"))
        by_cost = {}
        for c, vals in self.completed.items():
            path_equity = peak = 1000.0
            drawdown = 0.0
            for net, _, _ in vals:
                path_equity += net
                peak = max(peak, path_equity)
                drawdown = max(drawdown, (peak - path_equity) / peak)
            by_cost[c] = {
                "completed_net": fsum(v for v, _, _ in vals),
                "completed_friction": fsum(cost for _, cost, _ in vals),
                "completed_gross": fsum(v + cost for v, cost, _ in vals),
                "completed_turnover_quote": fsum(turnover for _, _, turnover in vals),
                "net_if_all_exits_resolved": fsum(v for v, _, _ in vals) if not unresolved else None,
                "worst_completed_net": min((v for v, _, _ in vals), default=None),
                "marked_portfolio_drawdown": None,
                "exit_only_cash_curve_drawdown_diagnostic": drawdown if vals and not unresolved else None,
            }
        return {
            "diagnostic_forced_pick_not_trading_policy": diagnostic,
            "selected_symbol_counts": dict(sorted(self.ranked.items())),
            "forecasts": len(self.scores), "scored": len(observed),
            "average_forecast_mean": fmean(r.mean for r in self.scores) if self.scores else None,
            "observed_strict_profit_frequency": (
                fmean(r.observed_net > 0 for r in observed) if observed else None
            ),
            "unavailable_labels": len(self.scores) - len(observed),
            "mean_rmse": sqrt(fmean(e * e for e in errors)) if errors else None,
            "mean_mae": fmean(abs(e) for e in errors) if errors else None,
            "downside_q20_pinball": fmean(_pinball(r) for r in residuals) if residuals else None,
            "downside_q20_observed_strict_below": fmean(r < 0 for r in residuals) if residuals else None,
            "risk_gate_abstentions": self.counts["risk_gate_abstentions"],
            "completed_trips": self.counts["completed"], "unresolved_exits": unresolved,
            "execution_counts": dict(sorted(self.counts.items())),
            "completed_fixed_notional_hours_not_portfolio_exposure": NOTIONAL * 24 * self.counts["completed"],
            "unresolved_entry_notional": NOTIONAL * unresolved,
            "avg_forecast_expected_gain_residual_shift": (
                fmean(g for g, _, _ in self.expectations) if self.expectations else None
            ),
            "avg_forecast_expected_loss_residual_shift": (
                fmean(loss for _, loss, _ in self.expectations) if self.expectations else None
            ),
            "avg_forecast_profit_frequency_residual_shift": (
                fmean(p for _, _, p in self.expectations) if self.expectations else None
            ),
            "scenarios": by_cost,
            "same_action_day_same_notional_btc_reference": {
                "reference_rule": "BTCUSDT_if_admitted_in_pre_outcome_candidate_cohort",
                "comparison_status": "both_completed_only",
                "scheduled_reference_days": sum(self.reference_counts.values()),
                "reference_execution_counts": dict(sorted(self.reference_counts.items())),
                "base_pair_completed_dates": len(self.paired_net["base"]),
                "scenarios": {c: {"selected_net": fsum(x for x, _ in pairs),
                                  "reference_net": fsum(y for _, y in pairs),
                                  "difference": fsum(x - y for x, y in pairs)} if pairs else None
                              for c, pairs in self.paired_net.items()},
            },
        }


def _paired_loss(model_report, baseline_report):
    baseline = {(r.decision_day, r.symbol): r for r in baseline_report.scores if r.observed_net is not None}
    matched, count = {}, 0
    for actual in model_report.scores:
        other = baseline.get((actual.decision_day, actual.symbol))
        if other is None or actual.observed_net is None:
            continue
        if other.observed_net != actual.observed_net:
            raise ValueError("paired target mismatch")
        y = actual.observed_net
        matched.setdefault(actual.decision_day, []).append((
            abs(y - actual.mean) - abs(y - other.mean),
            _pinball(y - actual.downside) - _pinball(y - other.downside),
        ))
        count += 1
    day_mae = [fmean(a for a, _ in pairs) for pairs in matched.values()]
    day_pinball = [fmean(q for _, q in pairs) for pairs in matched.values()]
    return {
        "reference": "empirical", "negative_delta_is_lower_model_loss": True,
        "paired_dates": len(matched), "paired_asset_days": count,
        "mean_date_mean_mae_delta": fmean(day_mae) if matched else None,
        "median_date_mean_mae_delta": median(day_mae) if matched else None,
        "mean_date_mean_pinball_delta": fmean(day_pinball) if matched else None,
        "median_date_mean_pinball_delta": median(day_pinball) if matched else None,
    }


def _fold(index: Index, start: datetime, end: datetime, include_booster: bool) -> dict[str, object]:
    train: Train = []
    trailing_candidates: dict[str, list[float]] = {s: [] for s in SYMBOLS}
    day = TRAIN_START
    last_label = None
    training_purged = training_missing = evaluation_purged = 0
    while day < start:
        for row in _rows(index, day):
            if row.label_available_at >= start:
                training_purged += 1
                continue
            prices = _prices(index, row)
            if prices is None:
                training_missing += 1
                continue
            net = _returns(prices, row.symbol, "base")[1]
            train.append((row.x, net))
            if day >= start - TRAIL_DAYS * DAY:
                trailing_candidates[row.symbol].append(net)
            last_label = max(last_label or row.label_available_at, row.label_available_at)
        day += DAY
    meta = {"training_rows": len(train), "training_purged": training_purged,
            "training_missing": training_missing, "last_label_at": last_label.isoformat() if last_label else None}
    if len(train) < MIN_TRAIN:
        return {"status": "insufficient_training", **meta, "models": {}}
    outcomes = [net for values in trailing_candidates.values() for net in values]
    if len(outcomes) < MIN_TRAIN:
        return {"status": "insufficient_trailing_empirical_training", **meta, "models": {}}

    def moments(values):
        return fmean(values), _empirical_quantile(values, Q)

    neutral = moments(outcomes)
    conditional = {s: moments(v) if len(v) >= MIN_SYMBOL_HISTORY else neutral
                   for s, v in trailing_candidates.items()}

    def empirical(rows):
        return [neutral] * len(rows)

    def empirical_conditional(rows):
        return [conditional[row.symbol] for row in rows]

    linear, linear_meta = _fit_linear(train)
    booster, booster_meta = _fit_booster(train) if include_booster else (None, {"reason": "disabled"})
    models = {
        "empirical": (empirical, {"mean": neutral[0], "downside_q20": neutral[1],
                                  "trailing_rows": len(outcomes)}),
        "trailing_symbol_empirical": (
            empirical_conditional, {"moments_by_symbol": conditional,
                                    "trailing_rows_by_symbol": {s: len(v) for s, v in trailing_candidates.items()},
                                    "pooled_fallback_symbols": [s for s, v in trailing_candidates.items()
                                                                if len(v) < MIN_SYMBOL_HISTORY]},
        ),
        "ridge_mean_linear_q20": (linear, linear_meta),
        "lightgbm_shallow": (booster, booster_meta),
    }
    reports = {k: _Report() for k, (model, _) in models.items() if model is not None}
    forced = {k: _Report() for k in reports}
    # A descriptive train-only scenario shift. Fit residuals are centered so
    # gain minus loss recovers the forecast mean; no calibration is implied.
    residuals_by_model = {}
    for name in reports:
        if name in ("empirical", "trailing_symbol_empirical"):
            continue
        model = models[name][0]
        fitted = model([x for x, _ in train])
        residuals = [y - pred[0] for (_, y), pred in zip(train, fitted)]
        center = fmean(residuals)
        residuals_by_model[name] = [residual - center for residual in residuals]
    day = start
    decision_days = missing_features = scheduled_days = zero_candidate_days = 0
    while day < end:
        rows = _rows(index, day)
        admitted = [row for row in rows if row.label_available_at < end]
        evaluation_purged += len(rows) - len(admitted)
        if day + DAY + HOUR + AVAILABILITY_LAG < end:
            scheduled_days += 1
            missing_features += len(SYMBOLS) - len(rows)
            if not admitted:
                zero_candidate_days += 1
        if admitted:
            decision_days += 1
            x = [row.x for row in admitted]
            # Form all forecasts and choose each action before evaluating outcomes.
            for name, report in reports.items():
                model = models[name][0]
                pairs = model(admitted if name == "trailing_symbol_empirical" else x)
                if len(pairs) != len(x) or any(not isfinite(v) for pair in pairs for v in pair):
                    raise ValueError("invalid model forecast")
                report.apply(index, list(zip(admitted, pairs)))
                forced[name].apply(index, list(zip(admitted, pairs)), forced=True)
                for row, (mean, down) in zip(admitted, pairs):
                    prices = _prices(index, row)
                    observed = _returns(prices, row.symbol, "base")[1] if prices else None
                    report.scores.append(_Score(row.symbol, day.isoformat(), mean, down, observed))
                    if name == "empirical":
                        residual_model = [value - mean for value in outcomes]
                    elif name == "trailing_symbol_empirical":
                        chosen = trailing_candidates[row.symbol]
                        if len(chosen) < MIN_SYMBOL_HISTORY:
                            chosen = outcomes
                        residual_model = [value - mean for value in chosen]
                    else:
                        residual_model = residuals_by_model[name]
                    report.expectations.append(_expected_parts(mean, residual_model))
        day += DAY
    return {
        "status": "evaluated", **meta, "eval_boundary_purges": evaluation_purged,
        "decision_days_with_candidates": decision_days, "scheduled_evaluable_decision_days": scheduled_days,
        "zero_candidate_days": zero_candidate_days, "missing_features_on_evaluable_days": missing_features,
        "cash_net": 0.0,
        "models": {name: {"model_details": details, **reports[name].report(),
                          "paired_date_cluster_losses": _paired_loss(reports[name], reports["empirical"]),
                          "ranking_diagnostic": forced[name].report(diagnostic=True)} if name in reports
                   else {"status": "not_run", "model_details": details}
                   for name, (_, details) in models.items()},
    }


def run_payoff_screen(bars: Iterable[ReplayBar], *, folds=FOLDS, include_booster=True) -> dict[str, object]:
    """Frozen same-year exploratory screen only; no trading or persistence."""
    index: Index = {symbol: {} for symbol in SYMBOLS}
    for bar in bars:
        if bar.opened_at in index[bar.symbol]:
            raise ValueError("duplicate hourly input")
        index[bar.symbol][bar.opened_at] = bar
    output = {}
    last_end = TRAIN_START
    for name, start, end in folds:
        _is_utc_midnight(start)
        _is_utc_midnight(end)
        if name in output or not TRAIN_START < start < end <= FOLD_END or start < last_end:
            raise ValueError("invalid or overlapping chronological fold")
        output[name] = {"start": start.isoformat(), "end_exclusive": end.isoformat(),
                        **_fold(index, start, end, include_booster)}
        last_end = end
    return {
        "experiment": "retrospective_conditional_net_payoff_2025", "confirmatory": False,
        "conditional_outcome": "gross_minus_base_round_trip_friction_for_100_usdt",
        "action_rule": "one_fixed_notional_trip_per_day_ranked_by_mean_then_symbol",
        "notional_usdt_per_trade": NOTIONAL, "mean_threshold_strict": MIN_MEAN,
        "downside_quantile": Q, "downside_floor_inclusive": MIN_Q, "features": FEATURES,
        "linear_l2": RIDGE, "linear_gradient_updates": UPDATES,
        "models_frozen": MODELS, "minimum_training_rows": MIN_TRAIN, "folds": output,
        "empirical_trailing_calendar_days": TRAIL_DAYS,
        "empirical_minimum_trailing_rows_for_symbol_condition": MIN_SYMBOL_HISTORY,
        "expectation_method": {
            "empirical_heads": "trailing_observed_outcomes_train_only",
            "learned_heads": "centered_in_sample_training_residual_shift_not_calibrated",
        },
        "limitation": "standalone candidate round trips; not account equity, return, or portfolio drawdown",
    }
