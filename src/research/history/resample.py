"""Deterministic complete-group resampling of canonical 1h candles to 4h / 1d.

A bucket is emitted only when every constituent 1h bar exists. Nothing is invented,
interpolated or forward-filled; incomplete groups are recorded in the gap ledger.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .archive import GapEntry
from .timestamps import INTERVAL_MS, ArchiveError

HOUR_MS = INTERVAL_MS["1h"]


def resample_1h(
    rows: list[dict[str, Any]], target: str
) -> tuple[list[dict[str, Any]], list[GapEntry]]:
    if target not in ("4h", "1d"):
        raise ArchiveError(f"unsupported resample target: {target}")
    step = INTERVAL_MS[target]
    expected = step // HOUR_MS
    by_symbol: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        by_symbol.setdefault(row["exchange_symbol"], {})[row["open_time_utc"]] = row
    out: list[dict[str, Any]] = []
    ledger: list[GapEntry] = []
    for symbol in sorted(by_symbol):
        bars = by_symbol[symbol]
        buckets: dict[int, list[int]] = {}
        for open_time in bars:
            buckets.setdefault(open_time - open_time % step, []).append(open_time)
        for start in sorted(buckets):
            members = sorted(buckets[start])
            wanted = [start + k * HOUR_MS for k in range(expected)]
            if members != wanted:
                ledger.append(GapEntry(
                    "INCOMPLETE_GROUP", symbol, target, start, expected - len(members),
                    f"{len(members)} of {expected} 1h bars present; bucket not emitted",
                    "",
                ))
                continue
            group = [bars[t] for t in wanted]
            sources = sorted({g["source_file"] for g in group})
            shas = sorted({g["source_sha256"] for g in group})
            units = sorted({g["source_ts_unit"] for g in group})
            out.append({
                "exchange_symbol": symbol,
                "base_asset": group[0]["base_asset"],
                "quote_asset": group[0]["quote_asset"],
                "open_time_utc": start,
                "close_time_utc": start + step - 1,
                "duration_ms": step,
                "open": group[0]["open"],
                "high": max(g["high"] for g in group),
                "low": min(g["low"] for g in group),
                "close": group[-1]["close"],
                "volume": sum(g["volume"] for g in group),
                "quote_volume": sum(g["quote_volume"] for g in group),
                "trade_count": sum(g["trade_count"] for g in group),
                "taker_buy_base": sum(g["taker_buy_base"] for g in group),
                "taker_buy_quote": sum(g["taker_buy_quote"] for g in group),
                "source_file": ";".join(sources),
                "source_sha256": hashlib.sha256(";".join(shas).encode("utf-8")).hexdigest(),
                "source_ts_unit": "+".join(units),
                "parser_version": group[0]["parser_version"],
                "quality_flags": "RESAMPLED_FROM_1H",
                "terminal_event_status": "",
            })
    return out, ledger


def crosscheck(
    resampled: list[dict[str, Any]], official: list[dict[str, Any]], *, rel_tol: float = 1e-9
) -> dict[str, Any]:
    """Compare resampled 1d bars with official 1d bars. Reports differences; never fixes."""
    official_by_key = {(r["exchange_symbol"], r["open_time_utc"]): r for r in official}
    compared = 0
    differences: list[dict[str, Any]] = []
    missing_official: list[dict[str, Any]] = []
    for row in resampled:
        key = (row["exchange_symbol"], row["open_time_utc"])
        ref = official_by_key.get(key)
        if ref is None:
            missing_official.append({"symbol": key[0], "open_time_utc": key[1]})
            continue
        compared += 1
        for field in ("open", "high", "low", "close", "trade_count"):
            if row[field] != ref[field]:
                differences.append({"symbol": key[0], "open_time_utc": key[1], "field": field,
                                    "resampled": row[field], "official": ref[field]})
        for field in ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote"):
            a, b = row[field], ref[field]
            rel = abs(a - b) / max(abs(a), abs(b), 1e-300) if a != b else 0.0
            if rel > rel_tol:
                differences.append({"symbol": key[0], "open_time_utc": key[1], "field": field,
                                    "resampled": a, "official": b, "relative_error": rel})
    max_rel = 0.0
    for row in resampled:
        ref = official_by_key.get((row["exchange_symbol"], row["open_time_utc"]))
        if ref is None:
            continue
        for field in ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote"):
            a, b = row[field], ref[field]
            if a != b:
                max_rel = max(max_rel, abs(a - b) / max(abs(a), abs(b), 1e-300))
    return {
        "bars_compared": compared,
        "difference_count": len(differences),
        "differences": differences,
        "max_volume_relative_error": max_rel,
        "relative_tolerance": rel_tol,
        "resampled_without_official": missing_official,
        "status": "MATCH" if compared and not differences and not missing_official else "MISMATCH",
    }
