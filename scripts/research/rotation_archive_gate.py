"""Offline, date-gated adapter for the fixed rotation archive protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import sys
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from scripts.research.phase2_backtest import HOUR, SYMBOLS, Hour, epoch, read_archive
from scripts.research.rotation_passive_match import END, FIRST, READY_AFTER, WARMUP, compare

MONTHS = ("2027-03", "2027-04", "2027-05", "2027-06", "2027-07")
READY = datetime.fromisoformat(READY_AFTER).replace(tzinfo=UTC)


@dataclass(frozen=True)
class Archive:
    symbol: str
    month: str

    @property
    def filename(self) -> str:
        return f"{self.symbol}USDT-1h-{self.month}.zip"

    @property
    def sidecar(self) -> str:
        return self.filename + ".CHECKSUM"


MANIFEST = tuple(Archive(s, m) for s in SYMBOLS for m in MONTHS)


def _bounded_read(path: Path, limit: int) -> bytes:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"not a regular file: {path.name}")
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError(f"unexpected file size: {path.name}")
    return data


def _read_one(cache: Path, item: Archive) -> tuple[list[Hour], str]:
    sidecar = _bounded_read(cache / item.sidecar, 2_000)
    # The official sha256sum sidecar includes the exact archive basename.
    pattern = rb"([0-9a-fA-F]{64}) [ *]" + re.escape(item.filename.encode("ascii")) + rb"\r?\n?"
    match = re.fullmatch(pattern, sidecar)
    if not match:
        raise ValueError(f"invalid official sidecar or mismatched basename: {item.sidecar}")
    raw = _bounded_read(cache / item.filename, 1_000_000)
    bars = read_archive(raw, sidecar.decode("ascii"), item.symbol, item.month)
    return bars, hashlib.sha256(raw).hexdigest()


def _load(cache: Path) -> tuple[dict[str, list[Hour]], dict[str, str]]:
    first, last = epoch(WARMUP), epoch(END)
    rows: dict[str, list[Hour]] = {s: [] for s in SYMBOLS}
    digests = {}
    for item in MANIFEST:
        bars, digest = _read_one(cache, item)
        rows[item.symbol].extend(bar for bar in bars if first <= bar.ts <= last)
        digests[item.filename] = digest
    expected = range(first, last + HOUR, HOUR)
    for s, bars in rows.items():
        if len(bars) != len(expected) or any(
            bar.ts != t for bar, t in zip(bars, expected, strict=True)
        ):
            raise ValueError(f"incomplete continuous warmup, decision window or terminal mark: {s}")
    return rows, digests


def _run(cache: Path, output: Path, *, now: datetime) -> int:
    # No cache/output access, including metadata checks, before the UTC date gate.
    if now.tzinfo is None:
        raise ValueError("a timezone-aware clock is required")
    if now < READY:
        print(f"ROTATION_NOT_READY: earliest {READY_AFTER} 00:00 UTC", file=sys.stderr)
        return 2
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"will not overwrite existing output: {output.name}")
        market, hashes = _load(cache)
        payload = {
            "status": "ROTATION_REVIEW_REPORT_NO_PROMOTION",
            "protocol": {
                "warmup": WARMUP,
                "decision_start": FIRST,
                "terminal_open": END,
                "ready_not_before": READY_AFTER,
            },
            "archive_sha256": hashes,
            "archive_manifest": [
                {
                    "symbol": item.symbol,
                    "month": item.month,
                    "archive": item.filename,
                    "official_sidecar": item.sidecar,
                }
                for item in MANIFEST
            ],
            **compare(market, epoch(FIRST), epoch(END)),
        }
        # Serialize before exclusive create; even a race cannot replace an existing path.
        encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with output.open("x", encoding="utf-8", newline="\n") as report:
            report.write(encoded)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"ROTATION_INPUT_OR_OUTPUT_REFUSED: {exc}", file=sys.stderr)
        return 2
    print("ROTATION_REVIEW_REPORT_NO_PROMOTION")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return _run(args.cache, args.output, now=datetime.now(UTC))


if __name__ == "__main__":
    raise SystemExit(main())
