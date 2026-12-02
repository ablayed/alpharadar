"""Phase 3A price-only paper replay; never accesses an existing holdout."""

from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.research.phase2_backtest import (
    BAR,
    HOUR,
    SYMBOLS,
    Hour,
    archive_month,
    epoch,
    features,
    next_month,
)

FIRST = "2027-01-01"
LAST = "2027-04-01"
WARMUP = "2026-12"
RULES = ("cash", "passive", "breakout", "buffered")
COST_BPS = (15, 35)
EXTRA_DELAY_HOURS = (0, 1, 2)
BAND = 0.005  # Primary two-side 30 bps allowance plus 20 bps; held fixed under stress.


@dataclass(frozen=True)
class Signal:
    eligible: bool
    breakout: bool
    distance: float


@dataclass
class Stats:
    net_return: float = 0.0
    drawdown: float = 0.0
    turnover: float = 0.0
    trades: int = 0
    signals: int = 0
    blocked_by_band: int = 0
    skipped_busy: int = 0
    unfilled_at_boundary: int = 0


def signals(symbol: str, hours: list[Hour]) -> dict[int, Signal]:
    reference = features(symbol, hours)
    highs: list[float] = []
    result: dict[int, Signal] = {}
    for i in range(0, len(hours) - 3, 4):
        block = hours[i : i + 4]
        ready = block[0].ts + BAR + HOUR
        if ready in reference:
            obs = reference[ready]
            margin = block[-1].close / max(highs[-20:]) - 1
            result[ready] = Signal(obs.eligible, obs.breakout, margin)
        highs.append(max(h.high for h in block))
    return result


def replay(
    market: dict[str, list[Hour]],
    panel: dict[str, dict[int, Signal]],
    rule: str,
    start: int,
    end: int,
    cost_bps: int,
    delay_hours: int,
) -> Stats:
    """Hourly open proxy; additional delay follows Phase 2's existing one-hour lag."""
    symbols = sorted(market)
    if (
        not symbols
        or end <= start
        or start % HOUR
        or end % HOUR
        or rule not in RULES
        or not 0 <= cost_bps < 10_000
        or delay_hours < 0
    ):
        raise ValueError("invalid replay configuration")
    lookup = {s: {bar.ts: bar.open for bar in market[s]} for s in symbols}
    if any(len(lookup[s]) != len(market[s]) for s in symbols):
        raise ValueError("duplicate market hour")
    cash = dict.fromkeys(symbols, 1 / len(symbols))
    pending: dict[str, int] = {}
    positions: dict[str, tuple[float, float, int]] = {}
    out = Stats()
    peak, cost = 1.0, cost_bps / 10_000
    for t in range(start, end + 1, HOUR):
        opening = {s: lookup[s][t] for s in symbols}
        closed = set()
        for s, (qty, entry, opened) in list(positions.items()):
            price = opening[s]
            if t == end or (
                rule != "passive"
                and (t - opened >= 24 * HOUR or price <= 0.98 * entry or price >= 1.04 * entry)
            ):
                cash[s] = qty * price * (1 - cost)
                del positions[s]
                closed.add(s)
                out.trades += 1
                out.turnover += qty * price
        if t < end:
            for s in symbols:
                obs = panel.get(s, {}).get(t)
                trigger = (rule == "passive" and t == start) or (
                    rule in ("breakout", "buffered")
                    and obs is not None
                    and obs.eligible
                    and obs.breakout
                )
                if not trigger:
                    continue
                out.signals += 1
                if rule == "buffered" and obs is not None and obs.distance < BAND:
                    out.blocked_by_band += 1
                elif s in positions or s in pending or s in closed:
                    out.skipped_busy += 1
                else:
                    # Passive exposure is a structural comparator, not an approval alert.
                    due = t + (0 if rule == "passive" else delay_hours * HOUR)
                    if due >= end:
                        out.unfilled_at_boundary += 1
                    else:
                        pending[s] = due
            for s, due in list(pending.items()):
                if due == t:
                    price = opening[s]
                    qty = cash[s] / (price * (1 + cost))
                    positions[s] = (qty, price, t)
                    out.turnover += qty * price
                    cash[s] = 0.0
                    del pending[s]
        equity = sum(cash.values()) + sum(
            qty * opening[s] * (1 - cost) for s, (qty, _, _) in positions.items()
        )
        peak = max(peak, equity)
        out.drawdown = max(out.drawdown, 1 - equity / peak)
    out.net_return = sum(cash.values()) - 1
    return out


def run(cache: Path, download: bool) -> dict[str, Any]:
    # April archive supplies the boundary open. Do not fetch data before this calendar.
    if datetime.now(UTC).timestamp() < epoch("2027-05-01"):
        return {"status": "WAITING_FOR_PROSPECTIVE_DATA", "first": FIRST, "last": LAST}
    cache.mkdir(parents=True, exist_ok=True)
    market: dict[str, list[Hour]] = {s: [] for s in SYMBOLS}
    checksums: dict[str, str] = {}
    month = WARMUP
    while month <= LAST[:7]:
        for s in SYMBOLS:
            rows, digest = archive_month(cache, s, month, download)
            market[s].extend(bar for bar in rows if bar.ts <= epoch(LAST))
            checksums[f"{s}:{month}"] = digest
        month = next_month(month)
    panel = {s: signals(s, rows) for s, rows in market.items()}
    return {
        "status": "EXPLORATORY_SCREEN_COMPLETE_NO_PROMOTION",
        "sha256": checksums,
        "primary": {
            "rule": "buffered",
            "vs": ["breakout", "cash"],
            "cost_bps": 15,
            "extra_delay_hours": 1,
            "band": BAND,
        },
        "results": {
            f"{rule}/{cost}bps/{delay}h": asdict(
                replay(market, panel, rule, epoch(FIRST), epoch(LAST), cost, delay)
            )
            for rule in RULES
            for cost in COST_BPS
            for delay in EXTRA_DELAY_HOURS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    try:
        result = run(args.cache, args.download)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        result = {"status": "INCOMPLETE_DATA_OR_REPLAY", "error": str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(result["status"])
    return 0 if result["status"] == "EXPLORATORY_SCREEN_COMPLETE_NO_PROMOTION" else 2


if __name__ == "__main__":
    raise SystemExit(main())
