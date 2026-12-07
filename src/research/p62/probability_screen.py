"""Retrospective daily cost-clearing probability screen; caller supplies the bars."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import exp, fsum, log, log1p
from statistics import fmean, pstdev
from typing import Iterable

from .exploratory_replay import HOUR, _utc
from .strategy_screen import (
    AVAILABILITY_LAG,
    COSTS,
    FOLDS,
    SYMBOLS,
    TRAIN_START,
    VOLUME_CAP,
    Features,
    ReplayBar,
    _features,
)

DAY = timedelta(days=1)
THRESHOLD = 0.60
NOTIONAL = 100.0
L2 = 0.1
ITERATIONS = 200
LEARNING_RATE = 0.2
MIN_TRAIN = 60
MODELS = ("empirical_frequency", "ridge_logistic")
FEATURES = ("return_4h", "return_24h", "hourly_volatility_24h")
Vector = tuple[float, ...]
Index = dict[str, dict[datetime, ReplayBar]]


@dataclass(frozen=True)
class Candidate:
    day: datetime
    symbol: str
    features: Features

    @property
    def x(self) -> Vector:
        f = self.features
        return f.r4, f.r24, f.sigma24

    @property
    def entered_at(self) -> datetime:
        return self.day + HOUR

    @property
    def exited_at(self) -> datetime:
        return self.entered_at + DAY

    @property
    def label_available_at(self) -> datetime:
        return self.exited_at + AVAILABILITY_LAG


@dataclass(frozen=True)
class ObservedPrices:
    entry_open: float
    exit_open: float


def _intermediate_complete(series: dict[datetime, ReplayBar], row: Candidate) -> bool:
    return all(row.entered_at + i * HOUR in series for i in range(1, 24))


def _prices(index: Index, row: Candidate) -> ObservedPrices | None:
    series = index[row.symbol]
    entry, end = series.get(row.entered_at), series.get(row.exited_at)
    if entry is None or end is None or not _intermediate_complete(series, row):
        return None
    return ObservedPrices(entry.open_price, end.open_price)


def _returns(prices: ObservedPrices, symbol: str, scenario: str) -> tuple[float, float, float]:
    major, alt = COSTS[scenario]
    rate = (major if symbol in SYMBOLS[:2] else alt) / 10_000
    gross = NOTIONAL * (prices.exit_open / prices.entry_open - 1)
    friction = (2 * NOTIONAL + gross) * rate
    return gross, gross - friction, friction


def _probability(value: float) -> float:
    value = min(35.0, max(-35.0, value))
    return 1 / (1 + exp(-value))


@dataclass(frozen=True)
class Logistic:
    means: Vector
    scales: Vector
    coefficients: Vector
    intercept: float

    def probability(self, x: Vector) -> float:
        score = self.intercept + sum(
            coef * (value - mean) / scale for coef, value, mean, scale
            in zip(self.coefficients, x, self.means, self.scales)
        )
        return _probability(score)


def _fit(train: list[tuple[Vector, int]], prior: float) -> Logistic:
    columns = list(zip(*(x for x, _ in train)))
    means = tuple(fmean(col) for col in columns)
    scales = tuple(pstdev(col) or 1.0 for col in columns)
    xs = [tuple((v - m) / s for v, m, s in zip(x, means, scales)) for x, _ in train]
    labels = [y for _, y in train]
    coefficients = [0.0] * len(means)
    intercept = log(prior / (1 - prior))
    for _ in range(ITERATIONS):
        bias = 0.0
        gradients = [0.0] * len(means)
        for row, y in zip(xs, labels):
            p = _probability(intercept + sum(w * v for w, v in zip(coefficients, row)))
            residual = p - y
            bias += residual
            for j, value in enumerate(row):
                gradients[j] += residual * value
        intercept -= LEARNING_RATE * bias / len(xs)
        coefficients = [
            w - LEARNING_RATE * (g / len(xs) + L2 * w)
            for w, g in zip(coefficients, gradients)
        ]
    return Logistic(means, scales, tuple(coefficients), intercept)


def _rows(index: Index, day: datetime) -> list[Candidate]:
    return [
        Candidate(day, s, feature) for s in SYMBOLS
        if (feature := _features(index[s], day + AVAILABILITY_LAG)) is not None
    ]


def _is_utc_midnight(value: datetime) -> None:
    _utc(value)
    if value != value.replace(hour=0, minute=0, second=0, microsecond=0):
        raise ValueError("daily folds must align to UTC midnight")


def _candidate_execution(
    index: Index, candidate: Candidate,
) -> tuple[str, ObservedPrices | None]:
    series = index[candidate.symbol]
    entry = series.get(candidate.entered_at)
    if entry is None:
        return "entry_open_unavailable", None
    prior_volume = candidate.features.previous_quote_volume
    if prior_volume is None or prior_volume * VOLUME_CAP < NOTIONAL:
        return "entry_liquidity_insufficient_or_unavailable", None
    exit_open = series.get(candidate.exited_at)
    if exit_open is None:
        return "exit_open_unavailable", None
    if not _intermediate_complete(series, candidate):
        return "exit_unresolved_intermediate_gap", None
    # Bar ending at 00:00 is available at 00:15, before the 01:00 scheduled exit.
    # Do not take liquidity from the 00:00-open candle, which matures at 01:15.
    prior_exit = series.get(candidate.exited_at - 2 * HOUR)
    exit_volume = prior_exit.quote_volume if prior_exit else None
    if exit_volume is None or exit_volume * VOLUME_CAP < (
        NOTIONAL * exit_open.open_price / entry.open_price
    ):
        return "exit_liquidity_insufficient_or_unavailable", None
    return "completed", ObservedPrices(entry.open_price, exit_open.open_price)


def _score(p: float, outcome: int | None) -> tuple[float | None, float | None]:
    if outcome is None:
        return None, None
    return (p - outcome) ** 2, -log(p) if outcome else -log1p(-p)


class _Report:
    def __init__(self) -> None:
        self.forecasts: list[dict[str, object]] = []
        self.actions: list[dict[str, object]] = []
        self.diagnostics: Counter[str] = Counter()

    def score(self, row: Candidate, probability: float, outcome: int | None) -> None:
        brier, logloss = _score(probability, outcome)
        self.forecasts.append({
            "symbol": row.symbol, "decision_at": (row.day + AVAILABILITY_LAG).isoformat(),
            "probability": probability, "outcome": outcome, "brier": brier, "log_loss": logloss,
        })

    def apply(self, index: Index, scores: list[tuple[Candidate, float]]) -> None:
        eligible = [(row, p) for row, p in scores if p >= THRESHOLD]
        if not eligible:
            self.diagnostics["threshold_abstentions"] += 1
            return
        row, p = min(eligible, key=lambda item: (-item[1], item[0].symbol))
        status, prices = _candidate_execution(index, row)
        self.diagnostics[status] += 1
        self.actions.append({
            "symbol": row.symbol, "decision_at": (row.day + AVAILABILITY_LAG).isoformat(),
            "probability": p, "status": status,
            "scenarios": dict(
                (scenario, dict(zip(("gross_pnl", "net_pnl", "friction"),
                                    _returns(prices, row.symbol, scenario))))
                for scenario in COSTS
            ) if prices else {},
        })

    def report(self) -> dict[str, object]:
        forecasts = [row for row in self.forecasts if row["outcome"] is not None]
        scenarios = {}
        unresolved = sum(v for k, v in self.diagnostics.items() if k.startswith("exit_"))
        for scenario in COSTS:
            completed = [a["scenarios"][scenario] for a in self.actions if a["status"] == "completed"]
            scenarios[scenario] = {
                "completed_gross_pnl": fsum(a["gross_pnl"] for a in completed),
                "completed_net_pnl": fsum(a["net_pnl"] for a in completed),
                "completed_friction": fsum(a["friction"] for a in completed),
                "total_net_pnl_if_no_unresolved_exit": (
                    fsum(a["net_pnl"] for a in completed) if not unresolved else None
                ),
            }
        return {
            "forecast_count": len(self.forecasts),
            "scored_count": len(forecasts),
            "label_unavailable_count": len(self.forecasts) - len(forecasts),
            "mean_brier": fmean(row["brier"] for row in forecasts) if forecasts else None,
            "mean_log_loss": fmean(row["log_loss"] for row in forecasts) if forecasts else None,
            "forecasts": self.forecasts,
            "actions": self.actions,
            "action_count": len(self.actions),
            "filled_entry_count": self.diagnostics["completed"] + unresolved,
            "completed_round_trips": self.diagnostics["completed"],
            "unresolved_exits": unresolved,
            "opening_notional_across_entries_not_equity": (
                NOTIONAL * (self.diagnostics["completed"] + unresolved)
            ),
            "completed_notional_hours_not_portfolio_exposure": (
                NOTIONAL * 24 * self.diagnostics["completed"]
            ),
            "diagnostics": dict(sorted(self.diagnostics.items())),
            "scenarios": scenarios,
        }


def _fold(index: Index, start: datetime, end: datetime) -> dict[str, object]:
    train = []
    train_symbol_counts: Counter[str] = Counter()
    last_label: datetime | None = None
    missing_train_labels = train_boundary_purges = 0
    day = TRAIN_START
    while day < start:
        for row in _rows(index, day):
            if row.label_available_at >= start:
                train_boundary_purges += 1
                continue
            prices = _prices(index, row)
            if prices is None:
                missing_train_labels += 1
                continue
            train_symbol_counts[row.symbol] += 1
            train.append((row.x, int(_returns(prices, row.symbol, "base")[1] > 0)))
            last_label = max(last_label or row.label_available_at, row.label_available_at)
        day += DAY
    stats = {
        "train_rows": len(train),
        "train_positives": sum(y for _, y in train),
        "train_symbols": dict(sorted(train_symbol_counts.items())),
        "train_boundary_purges": train_boundary_purges,
        "missing_train_labels": missing_train_labels,
        "last_train_label_available_at": last_label.isoformat() if last_label else None,
    }
    if len(train) < MIN_TRAIN:
        return {"status": "insufficient_train_rows", **stats, "models": {}}
    prior = (sum(y for _, y in train) + 1) / (len(train) + 2)
    model = _fit(train, prior)
    reports = {k: _Report() for k in MODELS}
    eval_boundary_purges = 0
    day = start
    while day < end:
        rows = _rows(index, day)
        # A planned terminal label touching the end is out of scope for scores/actions.
        if day + DAY + HOUR + AVAILABILITY_LAG >= end:
            eval_boundary_purges += len(rows)
            break
        for name, report in reports.items():
            report.diagnostics["missing_feature_rows"] += len(SYMBOLS) - len(rows)
            if not rows:
                report.diagnostics["no_feature_days"] += 1
                continue
            scores = [
                (r, model.probability(r.x) if name == "ridge_logistic" else prior) for r in rows
            ]
            # Frozen selection does not inspect whether the future exit could be priced.
            report.apply(index, scores)
            for row, p in scores:
                prices = _prices(index, row)
                outcome = int(_returns(prices, row.symbol, "base")[1] > 0) if prices else None
                report.score(row, p, outcome)
        day += DAY
    return {
        "status": "evaluated", **stats, "eval_boundary_purges": eval_boundary_purges,
        "empirical_prior": prior,
        "logistic_train_only_means": model.means, "logistic_train_only_scales": model.scales,
        "logistic_coefficients": model.coefficients, "logistic_intercept": model.intercept,
        "models": {k: v.report() for k, v in reports.items()},
    }


def run_probability_screen(
    bars: Iterable[ReplayBar],
    *,
    folds: Iterable[tuple[str, datetime, datetime]] = FOLDS,
) -> dict[str, object]:
    """Frozen exploratory comparison only; no data readers, account or orders."""
    index: Index = {s: {} for s in SYMBOLS}
    for bar in bars:
        if bar.opened_at in index[bar.symbol]:
            raise ValueError(f"duplicate hourly bar: {bar.symbol} {bar.opened_at.isoformat()}")
        index[bar.symbol][bar.opened_at] = bar
    result = {}
    for name, start, end in folds:
        _is_utc_midnight(start)
        _is_utc_midnight(end)
        if name in result or not TRAIN_START < start < end:
            raise ValueError("invalid daily chronological fold")
        result[name] = {"start": start.isoformat(), "end_exclusive": end.isoformat(),
                        **_fold(index, start, end)}
    return {
        "experiment": "retrospective_fixed_daily_probability_screen_2025",
        "confirmatory": False,
        "round_trip_label_cost_scenario": "base",
        "feature_names": FEATURES,
        "action_threshold": THRESHOLD,
        "fixed_notional_usdt": NOTIONAL,
        "minimum_training_rows": MIN_TRAIN,
        "ridge_l2": L2,
        "gradient_updates": ITERATIONS,
        "gradient_step": LEARNING_RATE,
        "cost_bps_one_way_btc_eth_and_alts": COSTS,
        "folds": result,
    }
