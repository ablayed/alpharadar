"""Known-data Phase 3A engineering rehearsal; not confirmatory evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scripts.research.phase2_backtest import HOUR, SYMBOLS, Hour, archive_month, epoch
from scripts.research.phase3a_replay import (
    COST_BPS,
    EXTRA_DELAY_HOURS,
    RULES,
    Signal,
    replay,
    signals,
)

REFERENCE = Path(__file__).resolve().parents[2] / "artifacts/phase2/frozen-comparison.json"
MONTHS = (
    "2024-06",
    "2024-07",
    "2024-08",
    "2024-09",
    "2024-10",
    "2024-11",
    "2024-12",
    "2025-01",
)
START = "2024-07-01"
END = "2025-01-01"


def cadence_panel(panel: dict[str, dict[int, Signal]], phase: int) -> dict[str, dict[int, Signal]]:
    if phase not in (0, 4):
        raise ValueError("expected cadence UTC close offset 0 or 4")
    return {
        symbol: {
            ready: obs
            for ready, obs in series.items()
            if (ready - HOUR) % (8 * HOUR) == phase * HOUR
        }
        for symbol, series in panel.items()
    }


def cadence_comparison(
    market: dict[str, list[Hour]], panel: dict[str, dict[int, Signal]], start: int, end: int
) -> dict[str, Any]:
    panels = {"4h": panel, "8h_off0": cadence_panel(panel, 0), "8h_off4": cadence_panel(panel, 4)}
    return {
        "status": "DEVELOPMENT_CADENCE_NO_PROMOTION",
        "window": [START, END],
        "definition": "UTC candle closes: offset 0 at 00/08/16, offset 4 at 04/12/20; report both",
        "results": {
            f"{name}/{cost}bps/{delay}h": asdict(
                replay(market, signal_panel, rule, start, end, cost, delay)
            )
            for name, rule, signal_panel in [
                ("cash", "cash", panel),
                *((name, "breakout", value) for name, value in panels.items()),
            ]
            for cost in COST_BPS
            for delay in EXTRA_DELAY_HOURS
        },
    }


def rehearse(cache: Path, download: bool = False, cadence: bool = False) -> dict[str, Any]:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["provenance"]["sha256"]
    if download:
        cache.mkdir(parents=True, exist_ok=True)
    start, end = epoch(START), epoch(END)
    market: dict[str, list[Hour]] = {symbol: [] for symbol in SYMBOLS}
    hashes = {}
    for symbol in SYMBOLS:
        for month in MONTHS:
            bars, digest = archive_month(cache, symbol, month, download=download)
            if reference[f"{symbol}:{month}"] != digest:
                raise ValueError(f"Phase 2 published hash mismatch: {symbol}:{month}")
            market[symbol].extend(bar for bar in bars if bar.ts <= end)
            hashes[f"{symbol}:{month}"] = digest
    panel = {symbol: signals(symbol, bars) for symbol, bars in market.items()}
    if cadence:
        return {"sha256": hashes, **cadence_comparison(market, panel, start, end)}
    return {
        "status": "DEVELOPMENT_REHEARSAL_NO_PROMOTION",
        "window": [START, END],
        "sha256": hashes,
        "results": {
            f"{rule}/{cost}bps/{delay}h": asdict(
                replay(market, panel, rule, start, end, cost, delay)
            )
            for rule in RULES
            for cost in COST_BPS
            for delay in EXTRA_DELAY_HOURS
        },
        "primary_by_asset": {
            s: {
                rule: asdict(replay({s: market[s]}, {s: panel[s]}, rule, start, end, 15, 1))
                for rule in RULES
            }
            for s in SYMBOLS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cadence", action="store_true")
    args = parser.parse_args()
    try:
        result = rehearse(args.cache, args.download, args.cadence)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        result = {"status": "DEVELOPMENT_DATA_INCOMPLETE", "error": str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(result["status"])
    return (
        0
        if result["status"]
        in {"DEVELOPMENT_REHEARSAL_NO_PROMOTION", "DEVELOPMENT_CADENCE_NO_PROMOTION"}
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
