"""Offline comparison; CLI only runs deterministic synthetic smoke fixtures."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

from scripts.research.phase2_backtest import BAR, HOUR, Context, Hour, candidates, features

RULES = ("cash", "breakout", "momentum", "reversion", "rotation")
DEVELOPMENT_RULES = (*RULES, "passive")
COSTS = (15, 35)
DELAYS = (0, 1, 2)


@dataclass(frozen=True)
class Score:
    net_return: float
    max_drawdown: float
    turnover: float
    completed_trades: int
    exposure_share_by_coin: dict[str, float]
    peak_single_coin_equity_weight: float


def rotation_target(contexts: list[Context]) -> str | None:
    """Single winner by 28-bar momentum; require two eligible coins and positive excess return."""
    eligible = sorted(
        (c for c in contexts if c.eligible),
        key=lambda c: (-c.momentum, c.symbol),
    )
    if len(eligible) < 2:
        return None
    winner = eligible[0]
    # The leading coin must beat the eligible cohort mean, including itself.
    mean = math.fsum(c.momentum for c in eligible) / len(eligible)
    return winner.symbol if winner.momentum > max(0.0, mean) else None


Panel = dict[str, dict[int, Context]]
Openings = dict[str, dict[int, float]]


def _run(
    lookup: Openings,
    panel: Panel,
    strategy: str,
    start: int,
    end: int,
    cost_bps: int,
    extra_delay_hours: int,
    allocation_cap: float | None = None,
) -> Score:
    names = sorted(lookup)
    rotation = strategy == "rotation"
    passive = strategy == "passive"
    pooled = rotation or passive
    cash = {"pool": 1.0} if pooled else dict.fromkeys(names, 1 / len(names))
    if allocation_cap and not pooled:
        cash = dict.fromkeys(names, allocation_cap)
        cash["reserve"] = 1.0 - len(names) * allocation_cap
    positions: dict[str, tuple[float, float, int]] = {}
    pending: dict[int, set[str]] = {}
    fee = cost_bps / 10000
    peak = 1.0
    drawdown = turnover = max_weight = 0.0
    trades = 0
    exposure = dict.fromkeys(names, 0.0)

    def close(s: str, price: float, closed: set[str]) -> None:
        nonlocal trades, turnover
        qty, _, _ = positions.pop(s)
        notional = qty * price
        cash["pool" if pooled else s] += notional * (1 - fee)
        turnover += notional
        trades += 1
        closed.add(s)

    for t in range(start, end + 1, HOUR):
        prices = {s: lookup[s][t] for s in names}
        closed: set[str] = set()

        for s, (_, entry, opened) in list(positions.items()):
            if t == end or (
                not pooled
                and (
                    t - opened >= 24 * HOUR
                    or prices[s] <= 0.98 * entry
                    or prices[s] >= 1.04 * entry
                )
            ):
                close(s, prices[s], closed)

        if t < end:
            # Phase 2 feature keys are already one hour after closed bar.
            obs = [panel[s][t] for s in names if t in panel[s]]
            due = t + extra_delay_hours * HOUR
            if passive and t == start:
                pending[t] = set(names)
            elif not passive and obs and due < end:
                if rotation:
                    # The timestamp of a midnight close is 01:00 in the feature panel.
                    if t % (24 * HOUR) == HOUR and len(obs) == len(names):
                        winner = rotation_target(obs)
                        pending[due] = {winner} if winner else set()
                else:
                    pending[due] = candidates(obs, strategy)
            if t in pending:
                desired = pending.pop(t)
                if rotation:
                    for s in positions.keys() - desired:
                        close(s, prices[s], closed)
                for s in sorted(desired - positions.keys() - closed):
                    sleeve = "pool" if pooled else s
                    stake = min(cash[sleeve], allocation_cap) if allocation_cap else cash[sleeve]
                    if stake <= 0:
                        continue
                    price = prices[s]
                    qty = stake / (price * (1 + fee))
                    positions[s] = (qty, price, t)
                    turnover += qty * price
                    cash[sleeve] -= stake
        marked = {s: qty * prices[s] * (1 - fee) for s, (qty, _, _) in positions.items()}
        equity = sum(cash.values()) + sum(marked.values())
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
        for s, value in marked.items():
            exposure[s] += value
            max_weight = max(max_weight, value / equity)

    invested = sum(exposure.values())
    return Score(
        sum(cash.values()) - 1,
        drawdown,
        turnover,
        trades,
        {s: exposure[s] / invested if invested else 0.0 for s in names},
        max_weight,
    )


def compare(
    market: dict[str, list[Hour]], start: int, end: int, *, development: bool = False
) -> dict[str, Score]:
    """Compare caller-supplied candles without archive, network, or trading I/O."""
    if len(market) < 2 or start % HOUR or end % HOUR or end <= start:
        raise ValueError("at least two symbols and positive hourly window required")
    lookup: Openings = {}
    for symbol, bars in market.items():
        lookup[symbol] = {b.ts: b.open for b in bars}
        if (
            not bars
            or len(lookup[symbol]) != len(bars)
            or any(
                not all(math.isfinite(p) and p > 0 for p in (b.open, b.high, b.low, b.close))
                or b.high < max(b.open, b.low, b.close)
                or b.low > min(b.open, b.close)
                or not math.isfinite(b.quote_volume)
                or b.quote_volume < 0
                for b in bars
            )
            or any(t not in lookup[symbol] for t in range(start, end + 1, HOUR))
        ):
            raise ValueError(f"{symbol}: invalid or incomplete hourly inputs")
    panel = {s: features(s, bars) for s, bars in market.items()}
    return {
        f"{name}/{cost}bps/+{delay}h": _run(
            lookup,
            panel,
            name,
            start,
            end,
            cost,
            delay,
            allocation_cap=0.25 if development else None,
        )
        for name in (DEVELOPMENT_RULES if development else RULES)
        for cost in COSTS
        for delay in DELAYS
    }


def synthetic_market() -> tuple[dict[str, list[Hour]], int, int]:
    """Fixture only; rising coin is deliberately artificial."""
    market: dict[str, list[Hour]] = {}
    for symbol, hourly_growth in (("FIXA", 1.0005), ("FIXB", 1.0001)):
        candles = []
        for i in range(800):
            price = 100 * hourly_growth**i
            candles.append(
                Hour(i * HOUR, price, price * 1.0006, price, price * hourly_growth, 100_000)
            )
        market[symbol] = candles
    return market, 185 * BAR, 799 * HOUR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.parse_args()
    payload = {
        "status": "SYNTHETIC_ONLY_NO_PERFORMANCE_CLAIM",
        "base_delay_hours": 1,
        "results": {key: asdict(value) for key, value in compare(*synthetic_market()).items()},
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
