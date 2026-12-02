"""Read-only verified known-data comparison; no downloader or date overrides."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scripts.research.phase2_backtest import HOUR, SYMBOLS, Hour, epoch, read_archive
from scripts.research.phase3a_development import END, MONTHS, REFERENCE, START
from scripts.research.shadow_comparison import compare

PRIMARY = "15bps/+1h"
STRESS = "35bps/+2h"


def verified_market(cache: Path) -> tuple[dict[str, list[Hour]], dict[str, str]]:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["provenance"]["sha256"]
    end = epoch(END)
    market: dict[str, list[Hour]] = {s: [] for s in SYMBOLS}
    hashes = {}
    for symbol in SYMBOLS:
        for month in MONTHS:
            name = f"{symbol}USDT-1h-{month}.zip"
            key = f"{symbol}:{month}"
            payload = (cache / name).read_bytes()
            official = (cache / f"{name}.CHECKSUM").read_text(encoding="utf-8")
            digest = hashlib.sha256(payload).hexdigest()
            if digest != reference.get(key):
                raise ValueError(f"registered hash mismatch: {key}")
            bars = read_archive(payload, official, symbol, month)
            market[symbol].extend(bar for bar in bars if bar.ts <= end)
            hashes[key] = digest
    warmup = epoch("2024-06-01")
    for symbol, bars in market.items():
        if (
            bars[0].ts != warmup
            or bars[-1].ts != end
            or any(b.ts != warmup + i * HOUR for i, b in enumerate(bars))
        ):
            raise ValueError(f"{symbol}: incomplete warmup, decision, or terminal calendar")
    return market, hashes


def run(cache: Path) -> dict[str, Any]:
    market, hashes = verified_market(cache)
    start, end = epoch(START), epoch(END)
    return {
        "status": "KNOWN_DEVELOPMENT_ONLY_NO_PROMOTION",
        "window_utc": [START, END],
        "base_delay_hours": 1,
        "initial_equity_cap_per_entry": 0.25,
        "primary": PRIMARY,
        "stress": STRESS,
        "sha256": hashes,
        "verified_hours_per_coin_including_warmup_and_terminal": {
            s: len(bars) for s, bars in market.items()
        },
        "results": {k: asdict(v) for k, v in compare(market, start, end, development=True).items()},
        "drop_one_sensitivity": {
            omitted: {
                k: asdict(v)
                for k, v in compare(
                    {s: bars for s, bars in market.items() if s != omitted},
                    start,
                    end,
                    development=True,
                ).items()
                if k.endswith((PRIMARY, STRESS))
            }
            for omitted in sorted(market)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = run(args.cache)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Development inputs not qualified: {exc}\n")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
