"""Synthetic-only smoke for a prospectively fixed rotation benchmark."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

from scripts.research.phase2_backtest import HOUR, SYMBOLS, Context, Hour, epoch, features
from scripts.research.shadow_comparison import COSTS, DELAYS, rotation_target

DAY = 24 * HOUR
CAP = 0.25
FIRST = "2027-04-01"
END = "2027-07-01"
WARMUP = "2027-03-01"
READY_AFTER = "2027-08-01"
BOOKS = ("cash", "cap_passive", "schedule_basket", "rotation")


@dataclass(frozen=True)
class Score:
    net_return: float
    max_drawdown: float
    turnover: float
    completed_positions: int
    mean_marked_exposure: float
    peak_coin_weight: float
    invested_share: dict[str, float]


def score(
    prices: dict[str, dict[int, float]],
    decisions: dict[int, str | None],
    name: str,
    start: int,
    end: int,
    cost_bps: int,
    delay_hours: int,
) -> Score:
    symbols = sorted(prices)
    if len(symbols) < 2 or name not in BOOKS or end <= start or start % DAY or end % DAY:
        raise ValueError("invalid book, universe, or UTC window")
    if cost_bps not in COSTS or delay_hours not in DELAYS:
        raise ValueError("invalid preregistered cost or delay")
    # Input contains only published decisions. Execution observes no signal made after due.
    accepted: dict[int, str | None] = {}
    for t in range(start + HOUR, end, DAY):
        if t not in decisions:
            raise ValueError("missing scheduled decision")
        winner = decisions[t]
        if winner is not None and winner not in prices:
            raise ValueError("unknown rotation winner")
        if (due := t + delay_hours * HOUR) < end:
            accepted[due] = winner

    cash = peak = 1.0
    fee = cost_bps / 10_000
    dd = turnover = invested_fraction = peak_coin_weight = 0.0
    exposure = dict.fromkeys(symbols, 0.0)
    holdings: dict[str, float] = {}
    completed = 0
    entry_due = start + (1 + delay_hours) * HOUR
    for t in range(start, end + HOUR, HOUR):
        opening = {s: prices[s][t] for s in symbols}
        if not all(math.isfinite(p) and p > 0 for p in opening.values()):
            raise ValueError("invalid hourly open")
        desired = set(holdings)
        if t == end:
            desired.clear()
        elif name == "cap_passive" and t == entry_due:
            desired = set(symbols)
        elif t in accepted:
            winner = accepted[t]
            if name == "rotation":
                desired = {winner} if winner else set()
            if name == "schedule_basket":
                desired = set(symbols) if winner else set()
        for s in sorted(holdings.keys() - desired):
            gross = holdings.pop(s) * opening[s]
            cash += gross * (1 - fee)
            turnover += gross
            completed += 1
        new = sorted(desired - holdings.keys())
        if new:
            # In these four books, all new holdings form one unit of exposure.
            if holdings:
                raise AssertionError("partial basket entries violate original-cap accounting")
            stake = min(CAP, cash) / len(new)
            for s in new:
                qty = stake / (opening[s] * (1 + fee))
                holdings[s] = qty
                cash -= stake
                turnover += qty * opening[s]
        marked = {s: q * opening[s] * (1 - fee) for s, q in holdings.items()}
        equity = cash + math.fsum(marked.values())
        peak = max(peak, equity)
        dd = max(dd, 1 - equity / peak)
        if t < end:
            invested_fraction += math.fsum(marked.values()) / equity
            for s, value in marked.items():
                exposure[s] += value
                peak_coin_weight = max(peak_coin_weight, value / equity)

    invested = math.fsum(exposure.values())
    return Score(
        cash - 1,
        dd,
        turnover,
        completed,
        invested_fraction / ((end - start) // HOUR),
        peak_coin_weight,
        {s: v / invested if invested else 0.0 for s, v in exposure.items()},
    )


def compare(
    market: dict[str, list[Hour]],
    start: int,
    end: int,
) -> dict[str, object]:
    if set(market) != set(SYMBOLS) or start % DAY or end % DAY or end <= start:
        raise ValueError("expected fixed universe and positive UTC-midnight window")
    panel: dict[str, dict[int, Context]] = {}
    prices = {}
    for s, rows in market.items():
        prices[s] = {b.ts: b.open for b in rows}
        if (
            len(rows) != len(prices[s])
            or any(
                not all(math.isfinite(v) and v > 0 for v in (b.open, b.high, b.low, b.close))
                or not math.isfinite(b.quote_volume)
                or b.quote_volume < 0
                or b.high < max(b.open, b.close)
                or b.low > min(b.open, b.close)
                for b in rows
            )
            or any(t not in prices[s] for t in range(start, end + HOUR, HOUR))
        ):
            raise ValueError("invalid or incomplete hourly data")
        panel[s] = features(s, rows)

    def cohort(universe: list[str], costs: tuple[tuple[int, int], ...]) -> dict[str, Score]:
        decisions: dict[int, str | None] = {}
        for t in range(start + HOUR, end, DAY):
            day_values = [panel[s][t] for s in universe if t in panel[s]]
            if len(day_values) != len(universe):
                raise ValueError("incomplete context; never treat missing inputs as a cash signal")
            decisions[t] = rotation_target(day_values)
        selected = {s: prices[s] for s in universe}
        return {
            f"{name}/{cost}bps/+{delay}h": score(selected, decisions, name, start, end, cost, delay)
            for name in BOOKS
            for cost, delay in costs
        }

    full = cohort(sorted(market), tuple((c, d) for c in COSTS for d in DELAYS))
    primary, stress = (15, 1), (35, 2)
    drops = {s: cohort(sorted(market.keys() - {s}), (primary, stress)) for s in market}
    return {
        "full": {key: asdict(value) for key, value in full.items()},
        "drop_one": {
            omit: {key: asdict(value) for key, value in results.items()}
            for omit, results in drops.items()
        },
        "paper_review_checks": decision_checks(full, drops),
    }


def decision_checks(full: dict[str, Score], drops: dict[str, dict[str, Score]]) -> dict[str, bool]:
    scenarios = ("15bps/+1h", "35bps/+2h")

    def excess(book: dict[str, Score], scenario: str) -> float:
        return book[f"rotation/{scenario}"].net_return - max(
            book[f"{control}/{scenario}"].net_return for control in BOOKS if control != "rotation"
        )

    return {
        "beats_cash_and_both_controls": all(excess(full, k) > 0 for k in scenarios),
        "each_drop_beats_cash_and_both_controls": all(
            excess(results, k) > 0 for results in drops.values() for k in scenarios
        ),
        "at_least_20_primary_closed_positions": (
            full[f"rotation/{scenarios[0]}"].completed_positions >= 20
        ),
        "no_coin_over_half_invested_value_hours": all(
            max(full[f"rotation/{k}"].invested_share.values(), default=0) <= 0.50 for k in scenarios
        ),
        "primary_and_stress_drawdown_at_most_15_percent": all(
            full[f"rotation/{k}"].max_drawdown <= 0.15 for k in scenarios
        ),
    }


def synthetic_market() -> tuple[dict[str, list[Hour]], int, int]:
    universe = {}
    for s, growth in zip(SYMBOLS, (1.0005, 1.0001, 1.0002, 1.0003), strict=True):
        universe[s] = [
            Hour(i * HOUR, p, p * growth, p, p * growth, 100_000.0)
            for i in range(24 * 35 + 1)
            if (p := 100 * growth**i)
        ]
    return universe, 31 * DAY, 35 * DAY


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.parse_args()
    print(
        json.dumps(
            {
                "status": "SYNTHETIC_ONLY_NO_PROMOTION",
                "protocol": {
                    "warmup": WARMUP,
                    "start": FIRST,
                    "end": END,
                    "ready_not_before": READY_AFTER,
                    "start_epoch": epoch(FIRST),
                    "end_epoch": epoch(END),
                    "cap": CAP,
                },
                **compare(*synthetic_market()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
