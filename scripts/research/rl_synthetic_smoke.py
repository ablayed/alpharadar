"""Synthetic offline RL plumbing test. No market-data readers or execution clients."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

FEE_BPS = 15
STRESS_BPS = 35
ENTRY_CAP = 0.25
MIN_SUPPORT = 8
GAMMA = 0.90
SWEEPS = 30
ENTRY_HAIRCUT = 0.00025
TREND_BAND = 0.002


@dataclass(frozen=True)
class Bar:
    open: float
    close: float


@dataclass(frozen=True)
class State:
    trend: int
    exposed: bool


@dataclass
class Book:
    reserve: float = 1.0
    quantity: float = 0.0
    notional: float = 0.0
    entries: int = 0

    @property
    def exposed(self) -> bool:
        return self.quantity > 0

    def mark(self, price: float, fee: float) -> float:
        return self.reserve + self.quantity * price * (1 - fee)

    def fill(self, keep_risk: bool, price: float, fee: float) -> None:
        if keep_risk and not self.exposed:
            # 25% of initial equity including cost, with no re-leveraging after gains.
            debit = min(self.reserve, ENTRY_CAP)
            if debit <= 0:
                return
            self.quantity = debit / (price * (1 + fee))
            self.reserve -= debit
            self.notional += self.quantity * price
            self.entries += 1
        elif not keep_risk and self.exposed:
            notional = self.quantity * price
            self.reserve += notional * (1 - fee)
            self.notional += notional
            self.quantity = 0.0


def observe(previous_close: float, current_close: float, exposed: bool) -> State:
    change = current_close / previous_close - 1
    return State((change > TREND_BAND) - (change < -TREND_BAND), exposed)


@dataclass(frozen=True)
class Transition:
    state: State
    action: bool
    reward: float
    following: State | None
    decision_bar: int
    mark_bar: int


def _step(
    book: Book, bars: Sequence[Bar], t: int, action: bool, fee: float, *, terminal: bool
) -> float:
    # The decision sees only close[t]. Existing inventory crosses the overnight gap.
    # The new action first fills at open[t+1], before mark/forced exit at close[t+1].
    before = book.mark(bars[t].close, fee)
    book.fill(action, bars[t + 1].open, fee)
    mark = bars[t + 1].close
    if terminal:
        book.fill(False, mark, fee)
    return book.mark(mark, fee) - before


def _collect(bars: Sequence[Bar], train_end: int, seed: int, fee: float) -> tuple[Transition, ...]:
    behavior = random.Random(seed)
    book = Book()
    transitions = []
    for t in range(1, train_end - 1):
        state = observe(bars[t - 1].close, bars[t].close, book.exposed)
        action = bool(behavior.getrandbits(1))
        terminal = t + 1 == train_end - 1
        reward = _step(book, bars, t, action, fee, terminal=terminal)
        following = None if terminal else observe(bars[t].close, bars[t + 1].close, book.exposed)
        transitions.append(Transition(state, action, reward, following, t, t + 1))
    return tuple(transitions)


Key = tuple[State, bool]


@dataclass(frozen=True)
class Fitted:
    q: dict[Key, float]
    counts: dict[Key, int]

    def decide(self, state: State) -> bool:
        # Cash is the default if an entry/retention action lacks support.
        cash = self.q.get((state, False), 0.0)
        return (state, True) in self.q and self.q[(state, True)] > cash


def fit(transitions: Sequence[Transition]) -> Fitted:
    grouped: dict[Key, list[Transition]] = defaultdict(list)
    for row in transitions:
        grouped[(row.state, row.action)].append(row)
    counts = {key: len(rows) for key, rows in grouped.items()}
    supported = {key: rows for key, rows in grouped.items() if counts[key] >= MIN_SUPPORT}
    q = dict.fromkeys(supported, 0.0)

    def continuation(value: dict[Key, float], following: State | None) -> float:
        if following is None:
            return 0.0
        # Absent cash values fall back to zero; never bootstrap an unsupported risk action.
        cash = value.get((following, False), 0.0)
        return max(cash, value.get((following, True), cash))

    for _ in range(SWEEPS):
        q = {
            key: math.fsum(row.reward + GAMMA * continuation(q, row.following) for row in rows)
            / len(rows)
            - (ENTRY_HAIRCUT if key[1] and not key[0].exposed else 0.0)
            for key, rows in supported.items()
        }
    return Fitted(q, counts)


@dataclass(frozen=True)
class Metrics:
    net_return: float
    max_drawdown: float
    turnover: float
    entries: int


def evaluate(
    bars: Sequence[Bar], start: int, policy: Callable[[State], bool], fee: float
) -> Metrics:
    book = Book()
    peak = 1.0
    drawdown = 0.0
    for t in range(start, len(bars) - 1):
        state = observe(bars[t - 1].close, bars[t].close, book.exposed)
        _step(book, bars, t, policy(state), fee, terminal=t + 1 == len(bars) - 1)
        value = book.mark(bars[t + 1].close, fee)
        peak = max(peak, value)
        drawdown = max(drawdown, 1 - value / peak)
    return Metrics(book.reserve - 1, drawdown, book.notional, book.entries)


def fixture(seed: int = 2024) -> tuple[Bar, ...]:
    noise = random.Random(seed)
    close = 100.0
    result = []
    for t in range(600):
        phase = (t // 31) % 3
        opened = close * (1 + noise.uniform(-0.006, 0.006))
        close = opened * (1 + (-0.004, 0.0, 0.004)[phase] + noise.uniform(-0.008, 0.008))
        result.append(Bar(opened, close))
    return tuple(result)


def run() -> dict[str, object]:
    bars = fixture()
    split = 400
    train = _collect(bars[:split], split, 17, FEE_BPS / 10_000)
    model = fit(train)
    policies: dict[str, Callable[[State], bool]] = {
        "cash": lambda _: False,
        "deterministic_trend": lambda state: state.trend > 0,
        "support_gated_tabular_q": model.decide,
    }
    return {
        "status": "SYNTHETIC_SMOKE_ONLY_NO_PROMOTION",
        "cost_bps_per_side": [FEE_BPS, STRESS_BPS],
        "holdout_start_bar": split,
        "training_last_mark_bar": max(row.mark_bar for row in train),
        "exposure_cap_initial_book": ENTRY_CAP,
        "support_floor": MIN_SUPPORT,
        "supported_state_actions": len(model.q),
        "results": {
            str(cost): {
                name: asdict(evaluate(bars, split, policy, cost / 10_000))
                for name, policy in policies.items()
            }
            for cost in (FEE_BPS, STRESS_BPS)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
