"""Frozen five-asset 2025 exploratory screen. In-memory input only, no data access."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from statistics import pstdev
from typing import Iterable, Mapping

from .exploratory_replay import HOUR, _utc

SYMBOLS = ("BTCUSDT", "ETHUSDT", "TAOUSDT", "PENDLEUSDT", "AAVEUSDT")
COSTS = {"low": (20, 30), "base": (35, 60), "stress": (60, 110)}
FOLDS = (
    ("Q2", datetime(2025, 4, 1, tzinfo=UTC), datetime(2025, 7, 1, tzinfo=UTC)),
    ("Q3", datetime(2025, 7, 1, tzinfo=UTC), datetime(2025, 10, 1, tzinfo=UTC)),
    ("Q4", datetime(2025, 10, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)),
)
TRAIN_START = datetime(2025, 1, 1, tzinfo=UTC)
STARTING_CAPITAL = 1_000.0
MAX_EXPOSURE = 0.8
VOLUME_CAP = 0.001
AVAILABILITY_LAG = timedelta(minutes=15)
POLICIES = ("momentum_4h", "momentum_24h", "relative_strength", "mean_reversion",
            "momentum_24h_regime")


@dataclass(frozen=True)
class ReplayBar:
    symbol: str
    opened_at: datetime
    open_price: float
    close_price: float
    quote_volume: float | None

    def __post_init__(self) -> None:
        _utc(self.opened_at)
        if self.symbol not in SYMBOLS or self.opened_at != self.opened_at.replace(
            minute=0, second=0, microsecond=0
        ):
            raise ValueError("unsupported symbol or unaligned hour")
        if any(not isfinite(v) or v <= 0 for v in (self.open_price, self.close_price)):
            raise ValueError("invalid price")
        if self.quote_volume is not None and (
            not isfinite(self.quote_volume) or self.quote_volume < 0
        ):
            raise ValueError("invalid quote volume")


@dataclass(frozen=True)
class Features:
    previous_close: float
    previous_quote_volume: float | None
    r4: float
    r24: float
    sigma24: float


def _features(series: Mapping[datetime, ReplayBar], decision: datetime) -> Features | None:
    # Date candles conservatively: open + one hour + registered 15 minute lag.
    latest_close = (decision - AVAILABILITY_LAG).replace(minute=0, second=0, microsecond=0)
    bars = [series.get(latest_close - i * HOUR) for i in range(25, 0, -1)]
    if any(b is None for b in bars):
        return None
    closed = [b for b in bars if b is not None]
    prices = [b.close_price for b in closed]
    hourly = [b / a - 1 for a, b in zip(prices, prices[1:])]
    return Features(prices[-1], closed[-1].quote_volume, prices[-1] / prices[-5] - 1,
                    prices[-1] / prices[0] - 1, pstdev(hourly))


def _weights(selected: Iterable[str]) -> dict[str, float]:
    # Each asset gets at most 16% of equity: comparable cap across policies.
    return {s: MAX_EXPOSURE / len(SYMBOLS) for s in selected}


def _policy_targets(
    features: Mapping[str, Features], rates: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    positive_4h = [s for s in SYMBOLS if features[s].r4 > 2 * rates[s]]
    positive_24h = [s for s in SYMBOLS if features[s].r24 > 2 * rates[s]]
    strongest = sorted(positive_24h, key=lambda s: (-features[s].r24, s))[:2]
    selective_reversal = [
        s for s in SYMBOLS if features[s].r4 < -2 * rates[s] and features[s].r24 >= 0
    ]
    btc = features[SYMBOLS[0]]
    regime_ok = btc.r24 > 0 and btc.sigma24 <= 0.02
    return {
        "momentum_4h": _weights(positive_4h),
        "momentum_24h": _weights(positive_24h),
        "relative_strength": _weights(strongest),
        "mean_reversion": _weights(selective_reversal),
        "momentum_24h_regime": _weights(positive_24h if regime_ok else ()),
    }


class _Portfolio:
    def __init__(self, rates: Mapping[str, float]) -> None:
        self.rates = rates
        self.cash = STARTING_CAPITAL
        self.units: dict[str, float] = {}
        self.events: Counter[str] = Counter()
        self.cost = self.turnover = self.peak = self.max_drawdown = 0.0
        self.exposures: list[float] = []
        self.target_weights: list[float] = []
        self.last: tuple[float, float] | None = None

    def rebalance(
        self,
        weights: Mapping[str, float],
        feature: Mapping[str, Features],
        quotes: Mapping[str, ReplayBar],
    ) -> None:
        self.target_weights.append(sum(weights.values()))
        if not all(s in feature for s in self.units):
            self.events["held_asset_prior_price_unavailable"] += 1
            return
        equity = self.cash + sum(qty * feature[s].previous_close for s, qty in self.units.items())
        deltas = {
            s: equity * weights.get(s, 0.0) / feature[s].previous_close - self.units.get(s, 0.0)
            for s in set(weights) | set(self.units)
        }
        # Fixed planned quantities come only from decision-time prices. Sells before buys.
        for s, delta in sorted(deltas.items(), key=lambda item: (item[1] > 0, item[0])):
            if abs(delta) <= 1e-12:
                continue
            row = quotes.get(s)
            volume = feature[s].previous_quote_volume
            if row is None:
                self.events["execution_open_unavailable"] += 1
                continue
            if volume is None or volume <= 0:
                self.events["prior_liquidity_unavailable"] += 1
                continue
            price = row.open_price
            limit = volume * VOLUME_CAP / price
            if abs(delta) > limit:
                self.events["size_limited_by_prior_volume"] += 1
            if delta < 0:
                filled = -min(-delta, limit)
            else:
                affordable = self.cash / (price * (1 + self.rates[s]))
                if affordable < min(delta, limit):
                    self.events["cash_limited"] += 1
                filled = min(delta, limit, affordable)
            if abs(filled) <= 1e-12:
                self.events["no_fill"] += 1
                continue
            notional = abs(filled) * price
            self.turnover += notional
            self.cost += notional * self.rates[s]
            self.cash -= filled * price + notional * self.rates[s]
            self.cash = max(self.cash, 0.0)  # multiplication roundoff only
            units = self.units.get(s, 0.0) + filled
            if units <= 1e-12:
                self.units.pop(s, None)
            else:
                self.units[s] = units
            self.events["fills"] += 1

    def mark(self, quotes: Mapping[str, ReplayBar]) -> None:
        self.events["mark_attempts"] += 1
        self.last = None
        if not all(s in quotes for s in self.units):
            self.events["mark_unavailable"] += 1
            return
        gross_inventory = sum(self.units[s] * quotes[s].open_price for s in self.units)
        exit_cost = sum(
            self.units[s] * quotes[s].open_price * self.rates[s] for s in self.units
        )
        net = self.cash + gross_inventory - exit_cost
        self.peak = max(self.peak, net)
        self.max_drawdown = max(self.max_drawdown, (self.peak - net) / self.peak)
        self.exposures.append(gross_inventory / (self.cash + gross_inventory))
        self.last = (net, exit_cost)

    def report(self) -> dict[str, object]:
        marks = len(self.exposures)
        return {
            "net_pnl": self.last[0] - STARTING_CAPITAL if self.last is not None else None,
            "same_fills_gross_pnl": (
                self.last[0] - STARTING_CAPITAL + self.cost + self.last[1]
                if self.last is not None else None
            ),
            "paid_friction": self.cost,
            "modeled_terminal_exit_friction": self.last[1] if self.last is not None else None,
            "turnover_quote": self.turnover,
            "mean_marked_exposure": sum(self.exposures) / marks if marks else None,
            "max_marked_exposure": max(self.exposures) if marks else None,
            "marks_above_exposure_target_cap": sum(v > MAX_EXPOSURE for v in self.exposures),
            "mean_planned_exposure": (
                sum(self.target_weights) / len(self.target_weights) if self.target_weights else 0.0
            ),
            "max_marked_drawdown": self.max_drawdown if marks else None,
            "cash": self.cash,
            "open_units": dict(sorted(self.units.items())),
            "events": dict(sorted(self.events.items())),
            "valid_marks": marks,
        }


def _simulate(
    index: Mapping[str, Mapping[datetime, ReplayBar]],
    start: datetime,
    end: datetime,
    rates: Mapping[str, float],
) -> dict[str, object]:
    portfolios = {p: _Portfolio(rates) for p in (
        "cash", "static_five_equal", *POLICIES,
        *(f"{p}_planned_exposure_dynamic_equal_weight" for p in POLICIES),
    )}
    decision = start + AVAILABILITY_LAG
    static_initiated = False
    terminal = end - 2 * HOUR  # same final reference across folds; final close not required
    while True:
        execution = decision.replace(minute=0, second=0, microsecond=0) + HOUR
        if execution >= terminal:
            break
        features = {s: f for s in SYMBOLS if (f := _features(index[s], decision)) is not None}
        opens = {s: b for s in SYMBOLS if (b := index[s].get(execution)) is not None}
        for p in portfolios.values():
            p.events["decision_ticks"] += 1
        if len(features) != len(SYMBOLS):
            for name, p in portfolios.items():
                if name != "cash":
                    p.events["feature_abstentions"] += 1
                    for s in SYMBOLS:
                        if s not in features:
                            p.events[f"missing_feature_{s}"] += 1
        else:
            if not static_initiated:
                portfolios["static_five_equal"].rebalance(_weights(SYMBOLS), features, opens)
                # A frozen first opportunity: never recover missing fills by hindsight.
                static_initiated = True
            # A common base cost hurdle freezes signals across execution stress scenarios.
            base = COSTS["base"]
            hurdles = {s: (base[0] if s in SYMBOLS[:2] else base[1]) / 10_000 for s in SYMBOLS}
            targets = _policy_targets(features, hurdles)
            for name, weights in targets.items():
                if not weights:
                    portfolios[name].events["signal_cash_ticks"] += 1
                portfolios[name].rebalance(weights, features, opens)
                matched = {s: sum(weights.values()) / len(SYMBOLS) for s in SYMBOLS} if weights else {}
                portfolios[f"{name}_planned_exposure_dynamic_equal_weight"].rebalance(matched, features, opens)
        for p in portfolios.values():
            p.mark(opens)
        decision += 4 * HOUR
    final = {s: b for s in SYMBOLS if (b := index[s].get(terminal)) is not None}
    for p in portfolios.values():
        p.mark(final)
    reports = {p: portfolio.report() for p, portfolio in portfolios.items()}
    for p in POLICIES:
        report = reports[p]
        matched = portfolios[f"{p}_planned_exposure_dynamic_equal_weight"].last
        static = portfolios["static_five_equal"].last
        equity = portfolios[p].last
        report["net_pnl_vs_matched"] = equity[0] - matched[0] if equity and matched else None
        report["net_pnl_vs_static"] = equity[0] - static[0] if equity and static else None
    return reports


def run_screen(
    bars: Iterable[ReplayBar],
    *,
    folds: Iterable[tuple[str, datetime, datetime]] = FOLDS,
) -> dict[str, object]:
    """Return fold/scenario/portfolio diagnostics. The frozen rules have no training."""
    index: dict[str, dict[datetime, ReplayBar]] = {s: {} for s in SYMBOLS}
    for bar in bars:
        if bar.opened_at in index[bar.symbol]:
            raise ValueError(f"duplicate hourly bar: {bar.symbol} {bar.opened_at.isoformat()}")
        index[bar.symbol][bar.opened_at] = bar
    result = {}
    for label, start, end in folds:
        _utc(start)
        _utc(end)
        if label in result or start < TRAIN_START or end - start < 4 * HOUR or any(
            t != t.replace(minute=0, second=0, microsecond=0) for t in (start, end)
        ):
            raise ValueError("invalid fold")
        result[label] = {
            "start": start.isoformat(),
            "end_exclusive": end.isoformat(),
            "terminal_open": (end - 2 * HOUR).isoformat(),
            "expanding_development_start": TRAIN_START.isoformat(),
            "fit_performed": False,
            "scenarios": {
                scenario: _simulate(index, start, end, {
                    s: (cost[0] if s in SYMBOLS[:2] else cost[1]) / 10_000 for s in SYMBOLS
                })
                for scenario, cost in COSTS.items()
            },
        }
    return {
        "experimental_only": True,
        "cost_bps_one_way_btc_eth_and_alts": COSTS,
        "prior_hour_quote_volume_cap_fraction": VOLUME_CAP,
        "candle_close_availability_lag_minutes": 15,
        "references_unavailable": ["native_BTC-TREND", "native_BTC-50/200"],
        "folds": result,
    }
