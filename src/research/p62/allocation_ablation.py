"""Frozen daily allocation ablation; no data or network access in this module."""

from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable

from .exploratory_replay import HOUR, _utc
from .strategy_screen import (
    AVAILABILITY_LAG, COSTS, FOLDS, MAX_EXPOSURE, STARTING_CAPITAL, SYMBOLS, TRAIN_START,
    VOLUME_CAP, ReplayBar, _Portfolio, _features, _policy_targets, _weights,
)

DAY = timedelta(days=1)
CAP = MAX_EXPOSURE / len(SYMBOLS)
TARGET_STEP = 0.5
PENALTY_MULTIPLE = 4
VARIANTS = {
    "instant": (False, False, False),
    "partial": (True, False, False),
    "persistence": (False, True, False),
    "penalty": (False, False, True),
    "combined": (True, True, True),
}


def _rates(scenario):
    liquid, other = COSTS[scenario]
    return {s: (liquid if s in SYMBOLS[:2] else other) / 10_000 for s in SYMBOLS}


@dataclass
class _Persistent:
    previous: frozenset[str] | None = None
    confirmed: frozenset[str] = frozenset()

    def observe(self, signal):
        if signal is None:
            self.previous = None
            return self.confirmed
        if self.previous is not None:
            matching = (self.previous & signal) | (self.confirmed & (self.previous ^ signal))
            self.confirmed = frozenset(matching)
        self.previous = signal
        return self.confirmed


def _target(portfolio, features, signal, base_rates, *, partial, penalized):
    equity = portfolio.cash + sum(
        qty * features[s].previous_close for s, qty in sorted(portfolio.units.items())
    )
    out = {}
    for s in SYMBOLS:
        actual = portfolio.units.get(s, 0.0) * features[s].previous_close / equity
        target = CAP if s in signal else 0.0
        delta = target - actual
        if penalized:
            cap = PENALTY_MULTIPLE * base_rates[s]
            delta = max(0.0, delta - cap) if delta >= 0 else min(0.0, delta + cap)
        proposed = actual + delta * (TARGET_STEP if partial else 1)
        # Smoothing and penalties never authorize an above-cap intended weight.
        out[s] = min(CAP, max(0.0, proposed))
    return out


def _fold(index, start, end, rates):
    controls = {name: f"{name}_exposure_matched_equal" for name in VARIANTS}
    portfolios = {
        name: _Portfolio(rates) for name in ("cash", "static_equal", *VARIANTS, *controls.values())
    }
    for portfolio in portfolios.values():
        portfolio.peak = STARTING_CAPITAL
    policy = _Persistent()
    base_rates = _rates("base")
    terminal = end - 2 * HOUR
    decision = start + AVAILABILITY_LAG
    static_attempted = False
    while (execution := decision.replace(minute=0) + HOUR) < terminal:
        features = {s: f for s in SYMBOLS if (f := _features(index[s], decision)) is not None}
        opens = {s: b for s in SYMBOLS if (b := index[s].get(execution)) is not None}
        for name, p in portfolios.items():
            p.events["decision_ticks"] += 1
            if len(features) < len(SYMBOLS) and name != "cash":
                p.events["feature_abstentions"] += 1
        if len(features) != len(SYMBOLS):
            policy.observe(None)
        else:
            signal = frozenset(_policy_targets(features, base_rates)["momentum_24h"])
            persistent = policy.observe(signal)
            if not static_attempted:
                portfolios["static_equal"].rebalance(_weights(SYMBOLS), features, opens)
                static_attempted = True
            for name, (partial, confirm, penalty) in VARIANTS.items():
                portfolio = portfolios[name]
                weights = _target(portfolio, features, persistent if confirm else signal, base_rates,
                                  partial=partial, penalized=penalty)
                if not any(weights.values()):
                    portfolio.events["planned_cash_ticks"] += 1
                portfolio.rebalance(weights, features, opens)
                matched = dict.fromkeys(SYMBOLS, sum(weights.values()) / len(SYMBOLS))
                portfolios[controls[name]].rebalance(matched, features, opens)
        for p in portfolios.values():
            p.mark(opens)
        decision += DAY
    final = {s: b for s in SYMBOLS if (b := index[s].get(terminal)) is not None}
    for p in portfolios.values():
        p.mark(final)
    reports = {name: p.report() for name, p in portfolios.items()}
    for name, control in controls.items():
        own = reports[name]["net_pnl"]
        for field, other in (("vs_instant", "instant"), ("vs_exposure_matched", control),
                             ("vs_static_equal", "static_equal"), ("vs_cash", "cash")):
            comparison = reports[other]["net_pnl"]
            reports[name][f"net_pnl_{field}"] = (
                own - comparison if own is not None and comparison is not None else None
            )
    return reports


def run_allocation_ablation(
    bars: Iterable[ReplayBar], *, folds: Iterable[tuple] = FOLDS,
) -> dict:
    index = {s: {} for s in SYMBOLS}
    for bar in bars:
        if bar.opened_at in index[bar.symbol]:
            raise ValueError("duplicate allocation fixture bar")
        index[bar.symbol][bar.opened_at] = bar
    result = {}
    for label, start, end in folds:
        _utc(start)
        _utc(end)
        if (label in result or start < TRAIN_START or end - start < 2 * DAY
                or any(t != t.replace(hour=0, minute=0, second=0, microsecond=0)
                       for t in (start, end))):
            raise ValueError("invalid allocation fold")
        result[label] = {
            "start": start.isoformat(), "end_exclusive": end.isoformat(),
            "scenarios": {name: _fold(index, start, end, _rates(name)) for name in COSTS},
        }
    return {
        "experiment": "2025_retrospective_daily_allocation_ablation", "confirmatory": False,
        "decision_cadence_hours": 24, "partial_target_fraction": TARGET_STEP,
        "persistence_consecutive_daily_observations": 2,
        "weight_change_penalty_times_prior_base_cost": PENALTY_MULTIPLE,
        "max_planned_exposure": MAX_EXPOSURE, "max_planned_asset_exposure": CAP,
        "cost_layers": COSTS, "prior_volume_cap": VOLUME_CAP, "same_base_signal": "momentum_24h",
        "variants": list(VARIANTS), "folds": result,
    }
