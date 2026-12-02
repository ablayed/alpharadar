"""Reproducible historical paper research; no order endpoints or credentials."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HOUR = 3600
BAR = 4 * HOUR
SYMBOLS = ("TAO", "PENDLE", "SOL", "AAVE")
STRATEGIES = ("breakout", "momentum", "reversion", "cash")
COSTS = (15, 35)
ARCHIVE = "https://data.binance.vision/data/spot/monthly/klines"
START = "2024-06"
END = "2026-07"
PERIODS = {
    "development": ("2024-07-01", "2025-01-01"),
    "validation": ("2025-01-01", "2026-01-01"),
    "holdout": ("2026-01-01", "2026-07-01"),
}


@dataclass(frozen=True)
class Hour:
    ts: int
    open: float
    high: float
    low: float
    close: float
    quote_volume: float


@dataclass(frozen=True)
class Context:
    symbol: str
    eligible: bool
    breakout: bool
    momentum: float
    reversion: bool


@dataclass(frozen=True)
class Result:
    net_return: float
    max_drawdown: float
    trades: int
    mean_trade_return: float | None
    turnover: float


def epoch(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


def next_month(month: str) -> str:
    year, number = map(int, month.split("-"))
    return f"{year + (number == 12):04}-{number % 12 + 1:02}"


def periods() -> list[str]:
    month, result = START, []
    while month < END:
        result.append(month)
        month = next_month(month)
    return result


def utc_epoch(raw: int) -> int:
    if 1_500_000_000_000 <= raw <= 2_100_000_000_000 and raw % 1000 == 0:
        return raw // 1000
    if 1_500_000_000_000_000 <= raw <= 2_100_000_000_000_000 and raw % 1_000_000 == 0:
        return raw // 1_000_000
    raise ValueError(f"invalid open timestamp: {raw}")


def read_archive(payload: bytes, checksum: str, symbol: str, month: str) -> list[Hour]:
    digest = checksum.split()[0] if checksum.split() else ""
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("missing SHA-256 digest")
    if hashlib.sha256(payload).hexdigest() != digest.lower():
        raise ValueError("archive checksum mismatch")
    expected_name = f"{symbol}USDT-1h-{month}.csv"
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if (
            len(members) != 1
            or members[0].filename != expected_name
            or members[0].file_size > 2_000_000
        ):
            raise ValueError("unexpected archive member")
        rows = csv.reader(io.StringIO(archive.read(members[0]).decode("utf-8")))
        start, end = epoch(month + "-01"), epoch(next_month(month) + "-01")
        out: list[Hour] = []
        for row in rows:
            if len(row) != 12:
                raise ValueError("unexpected kline schema")
            ts = utc_epoch(int(row[0]))
            raw_close = int(row[6])
            close_unit = 1_000_000 if int(row[0]) >= 10**15 else 1000
            if ts != start + len(out) * HOUR or raw_close != (ts + HOUR) * close_unit - 1:
                raise ValueError("missing, duplicate, or mistimed hour")
            o, h, low, c, v = map(float, [*row[1:5], row[7]])
            if not all(map(math.isfinite, (o, h, low, c, v))) or not (
                0 < low <= min(o, c) <= max(o, c) <= h and v >= 0
            ):
                raise ValueError("invalid OHLC or volume")
            out.append(Hour(ts, o, h, low, c, v))
        if len(out) != (end - start) // HOUR:
            raise ValueError("incomplete UTC month")
        return out


def _fetch(url: str, size: int) -> bytes:
    run = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "6",
            "--max-time",
            "12",
            "--max-filesize",
            str(size),
            url,
        ],
        capture_output=True,
        check=False,
        timeout=15,
    )
    if run.returncode or len(run.stdout) > size:
        raise ValueError(run.stderr.decode(errors="replace").strip() or "archive request failed")
    return run.stdout


def archive_month(cache: Path, symbol: str, month: str, download: bool) -> tuple[list[Hour], str]:
    pair = symbol + "USDT"
    name = f"{pair}-1h-{month}.zip"
    path = cache / name
    digest_path = cache / (name + ".CHECKSUM")
    if path.exists() and digest_path.exists():
        raw, digest = path.read_bytes(), digest_path.read_text()
    elif download:
        base = f"{ARCHIVE}/{pair}/1h/{name}"
        digest = _fetch(base + ".CHECKSUM", 2_000).decode()
        raw = _fetch(base, 1_000_000)
    else:
        raise ValueError("verified archive and checksum not present in cache")
    result = read_archive(raw, digest, symbol, month)
    if not path.exists() or not digest_path.exists():
        path.write_bytes(raw)
        digest_path.write_text(digest)
    return result, hashlib.sha256(raw).hexdigest()


def dataset(cache: Path, download: bool) -> tuple[dict[str, list[Hour]], dict[str, Any]]:
    cache.mkdir(parents=True, exist_ok=True)
    if download:
        # Stop promptly if the provider is unavailable; do not fire off 100 failed requests.
        archive_month(cache, SYMBOLS[0], START, True)
    payload: dict[str, list[Hour]] = {s: [] for s in SYMBOLS}
    hashes, failures = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {
            (s, m): pool.submit(archive_month, cache, s, m, download)
            for s in SYMBOLS
            for m in periods()
        }
        for (s, m), task in tasks.items():
            try:
                bars, digest = task.result()
                payload[s].extend(bars)
                hashes[f"{s}:{m}"] = digest
            except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
                failures[f"{s}:{m}"] = str(error)
    return payload, {
        "sha256": hashes,
        "failures": failures,
        "hour_count": {s: len(b) for s, b in payload.items()},
    }


def features(symbol: str, hours: list[Hour]) -> dict[int, Context]:
    candles: list[Hour] = []
    result: dict[int, Context] = {}
    for i in range(0, len(hours) - 3, 4):
        block = hours[i : i + 4]
        first = block[0]
        if first.ts % BAR or any(b.ts != first.ts + k * HOUR for k, b in enumerate(block)):
            raise ValueError(f"{symbol}: four-hour group not contiguous and UTC-aligned")
        candle = Hour(
            first.ts,
            first.open,
            max(b.high for b in block),
            min(b.low for b in block),
            block[-1].close,
            sum(b.quote_volume for b in block),
        )
        if len(candles) >= 180:
            past20 = candles[-20:]
            past50 = candles[-50:]
            mean = statistics.mean(b.close for b in past20)
            std = statistics.pstdev(b.close for b in past20)
            eligible = sum(b.quote_volume for b in candles[-180:]) / 30 >= 1_000_000
            result[candle.ts + BAR + HOUR] = Context(
                symbol,
                eligible,
                candle.close > max(b.high for b in past20),
                candle.close / candles[-28].close - 1,
                candle.close < mean - 2 * std
                and candle.close > statistics.mean(b.close for b in past50),
            )
        candles.append(candle)
    return result


def candidates(contexts: list[Context], strategy: str) -> set[str]:
    active = [x for x in contexts if x.eligible]
    if strategy == "breakout":
        return {x.symbol for x in active if x.breakout}
    if strategy == "reversion":
        return {x.symbol for x in active if x.reversion}
    if strategy == "momentum":
        ranked = sorted(active, key=lambda x: (-x.momentum, x.symbol))[:2]
        return {x.symbol for x in ranked if x.momentum > 0}
    if strategy == "cash":
        return set()
    raise ValueError(f"unknown strategy: {strategy}")


def simulate(
    market: dict[str, list[Hour]],
    contexts: dict[str, dict[int, Context]],
    strategy: str,
    start: int,
    end: int,
    cost_bps: int,
) -> Result:
    symbols = sorted(market)
    if not symbols or end <= start or cost_bps < 0:
        raise ValueError("invalid simulation parameters")
    lookups = {s: {bar.ts: bar for bar in market[s]} for s in symbols}
    cash = dict.fromkeys(symbols, 1.0 / len(symbols))
    positions: dict[str, tuple[float, float, float, int]] = {}
    returns: list[float] = []
    cost, peak, dd, turnover = cost_bps / 10_000, 1.0, 0.0, 0.0
    for t in range(start, end + 1, HOUR):
        # The boundary open is the liquidation sample; no fresh entry at the boundary.
        opening = {s: lookups[s][t].open for s in symbols}
        closed = set()
        for s, (qty, reference, stake, entered) in list(positions.items()):
            price = opening[s]
            if (
                t == end
                or t - entered >= 24 * HOUR
                or price <= 0.98 * reference
                or price >= 1.04 * reference
            ):
                cash[s] = qty * price * (1 - cost)
                returns.append(cash[s] / stake - 1)
                turnover += qty * price
                positions.pop(s)
                closed.add(s)
        if t < end:
            obs = [contexts[s][t] for s in symbols if t in contexts[s]]
            for s in sorted(candidates(obs, strategy) - positions.keys() - closed):
                stake = cash[s]
                price = opening[s]
                positions[s] = (stake / (price * (1 + cost)), price, stake, t)
                turnover += positions[s][0] * price
                cash[s] = 0
        equity = sum(cash.values()) + sum(
            qty * opening[s] * (1 - cost) for s, (qty, _, _, _) in positions.items()
        )
        peak = max(peak, equity)
        dd = max(dd, 1 - equity / peak)
    return Result(
        sum(cash.values()) - 1,
        dd,
        len(returns),
        statistics.mean(returns) if returns else None,
        turnover,
    )


def comparison(market: dict[str, list[Hour]]) -> dict[str, Any]:
    context = {s: features(s, rows) for s, rows in market.items()}
    # End of June uses the last hourly open because July is not in the frozen archives.
    analysis = {}
    for window, (first, last) in PERIODS.items():
        end = epoch(last) - (HOUR if window == "holdout" else 0)
        analysis[window] = {
            strategy: {
                str(cost): asdict(simulate(market, context, strategy, epoch(first), end, cost))
                for cost in COSTS
            }
            for strategy in STRATEGIES
        }
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    try:
        market, provenance = dataset(args.cache, args.download)
        if provenance["failures"]:
            output = {"status": "INCOMPLETE_DATA", "provenance": provenance}
        else:
            output = {"status": "COMPLETE", "provenance": provenance, "results": comparison(market)}
    except (ValueError, OSError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        output = {"status": "DATA_SOURCE_UNAVAILABLE", "error": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(f"{output['status']}: {args.output}")
    return 0 if output["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
