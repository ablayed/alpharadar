"""Binance Spot archive access: URLs, budgeted transport, checksum, safe ZIP, strict CSV parse.

Validation logic is ported from the frozen P2 probe; the P2 module remains the reference
(see tests/research/test_p3a_archive.py::test_p2_equivalence).
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any, Protocol

import httpx

from .timestamps import (
    INTERVAL_MS,
    ArchiveError,
    normalize_close_timestamp,
    normalize_timestamp,
)

ARCHIVE_ROOT = "https://data.binance.vision/data/spot/monthly/klines"
LISTING_ENDPOINT = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
KLINES_PREFIX = "data/spot/monthly/klines/"
KLINE_COLUMNS = 12
PARSER_VERSION = "p3a1-2"
SCHEMA_VERSION = "candles-v2"
TERMINAL_CANDLE_POLICY = "terminal_candle_policy_v1"
HOUR_MS = INTERVAL_MS["1h"]
# Every request is charged this many bytes on top of its body (request/response headers).
REQUEST_OVERHEAD_BYTES = 512
MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
USER_AGENT = "AlphaRadar-research/1.0 (historical Binance archive research; polite, <=5 req/s)"
MAX_REQUESTS_PER_SECOND = 5.0
MAX_BACKOFF_SECONDS = 60.0

CANONICAL_COLUMNS = (
    "exchange_symbol", "base_asset", "quote_asset", "open_time_utc", "close_time_utc",
    "duration_ms", "open", "high", "low", "close", "volume", "quote_volume", "trade_count",
    "taker_buy_base", "taker_buy_quote", "source_file", "source_sha256", "source_ts_unit",
    "parser_version", "quality_flags", "terminal_event_status",
)
_KNOWN_QUOTES = (
    "FDUSD", "USDT", "USDC", "BUSD", "TUSD", "USDP", "BTC", "ETH", "BNB", "EUR", "GBP", "AUD",
    "TRY", "BRL", "ARS", "UAH", "ZAR", "RUB", "PLN", "RON", "JPY", "CZK", "MXN", "COP", "IDR",
    "NGN", "DAI", "XRP", "DOGE", "TRX", "DOT", "VAI",
)


class BudgetExceeded(ArchiveError):
    """The shared byte budget would be (or was) exceeded."""


class BodyCapExceeded(ArchiveError):
    """A single response exceeded its per-request cap (the global budget is intact)."""


class TransferError(ArchiveError):
    """A transport failure that survived all retries."""


@dataclass(frozen=True)
class ArchiveFile:
    symbol: str
    interval: str
    period: str

    @property
    def filename(self) -> str:
        return f"{self.symbol}-{self.interval}-{self.period}.zip"

    @property
    def url(self) -> str:
        return f"{ARCHIVE_ROOT}/{self.symbol}/{self.interval}/{self.filename}"

    @property
    def checksum_url(self) -> str:
        return self.url + ".CHECKSUM"


@dataclass(frozen=True)
class GapEntry:
    """One ledger line. Deterministic: no retrieval times."""

    kind: str
    symbol: str
    interval: str
    open_time_utc: int
    count: int
    detail: str
    source_file: str

    def sort_key(self) -> tuple[str, str, int, str, str]:
        return (self.symbol, self.interval, self.open_time_utc, self.kind, self.source_file)


@dataclass(frozen=True)
class RawKline:
    open_ms: int
    close_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    trades: int
    taker_base: float
    taker_quote: float
    unit: str
    partial: bool = False


def split_symbol(symbol: str) -> tuple[str, str]:
    for quote in sorted(_KNOWN_QUOTES, key=len, reverse=True):
        if symbol.endswith(quote) and len(symbol) > len(quote):
            return symbol[: -len(quote)], quote
    return symbol, "UNKNOWN"


def verify_checksum(payload: bytes, checksum_text: str) -> bool:
    """Verify a Binance sha256sum-style companion file."""
    expected = checksum_text.strip().split()[0].lower() if checksum_text.strip() else ""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ArchiveError("checksum companion does not start with a SHA-256 digest")
    return hashlib.sha256(payload).hexdigest() == expected


def official_digest(checksum_text: str) -> str:
    token = checksum_text.strip().split()[0].lower() if checksum_text.strip() else ""
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ArchiveError("checksum companion does not start with a SHA-256 digest")
    return token


def _safe_csv_member(archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    members = archive.infolist()
    if len(members) != 1:
        raise ArchiveError(f"expected exactly one ZIP member, got {len(members)}")
    member = members[0]
    path = PurePosixPath(member.filename)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".csv":
        raise ArchiveError(f"unsafe or non-CSV ZIP member: {member.filename}")
    if "\\" in member.filename:
        raise ArchiveError(f"unsafe or non-CSV ZIP member: {member.filename}")
    if member.file_size > MAX_UNCOMPRESSED_BYTES:
        raise ArchiveError(f"ZIP member too large: {member.file_size}")
    return member


def read_zip_csv(payload: bytes) -> tuple[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        member = _safe_csv_member(archive)
        return member.filename, archive.read(member)


def terminal_shape_ok(open_ms: int, close_ms: int, step: int) -> bool:
    """Grid conditions of terminal_candle_policy_v1 (condition 3)."""
    duration = close_ms - open_ms + 1
    return open_ms % step == 0 and (close_ms + 1) % HOUR_MS == 0 and HOUR_MS <= duration < step


# partial_session_policy_v1: a shortened candle is reconciled against the next finer interval
# (1d against 1h, 1h against 1m). A 1d candle shorter than one hour is reconciled against 1m.
FINER_MS = {"1d": INTERVAL_MS["1h"], "1h": INTERVAL_MS["1m"]}
FINER_NAME = {"1d": "1h", "1h": "1m"}
MINUTE_MS = INTERVAL_MS["1m"]


def session_finer(interval: str, duration_ms: int) -> tuple[str, int] | None:
    """(finer interval name, its ms) a shortened candle must reconcile against, or None."""
    if interval == "1d" and duration_ms < HOUR_MS:
        return "1m", MINUTE_MS
    if interval in FINER_MS:
        return FINER_NAME[interval], FINER_MS[interval]
    return None


def session_shape_ok(open_ms: int, close_ms: int, step: int, interval: str = "") -> bool:
    """Own-interval open on the grid, close + 1 on the finer grid, finer <= duration < step."""
    duration = close_ms - open_ms + 1
    finer = session_finer(interval, duration)
    if finer is None:
        return False
    return open_ms % step == 0 and (close_ms + 1) % finer[1] == 0 and finer[1] <= duration < step


def parse_kline_rows(
    payload: bytes, *, interval: str, allow_terminal_partial: bool = False,
    allow_partial_session: bool = False,
) -> list[RawKline]:
    """Strictly validate headerless Spot kline CSV; rows are returned in file order.

    ``allow_terminal_partial`` admits a shortened *last* row on the interval grid
    (terminal_candle_policy_v1). ``allow_partial_session`` admits a shortened row anywhere in the
    file (partial_session_policy_v1) if it is on the grid; both still need reconciliation by the
    caller, and every other row is validated exactly as in P2.
    """
    if interval not in INTERVAL_MS:
        raise ArchiveError(f"unsupported interval: {interval}")
    expected_step = INTERVAL_MS[interval]
    table = list(csv.reader(io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8", newline="")))
    if not table:
        raise ArchiveError("empty kline CSV")
    parsed: list[RawKline] = []
    for number, row in enumerate(table, start=1):
        if len(row) != KLINE_COLUMNS:
            raise ArchiveError(f"row {number}: expected {KLINE_COLUMNS} columns, got {len(row)}")
        try:
            raw_open, raw_close = int(row[0]), int(row[6])
            open_, high, low, close, volume, quote_volume = map(
                float, (row[1], row[2], row[3], row[4], row[5], row[7])
            )
            trades = int(row[8])
            taker_base, taker_quote = float(row[9]), float(row[10])
        except ValueError as exc:
            raise ArchiveError(f"row {number}: non-numeric kline field") from exc
        open_ms, unit = normalize_timestamp(raw_open, interval=interval)
        close_ms, close_unit = normalize_close_timestamp(raw_close, interval=interval)
        partial = False
        if close_ms - open_ms + 1 != expected_step:
            session_ok = (allow_partial_session
                          and session_shape_ok(open_ms, close_ms, expected_step, interval))
            terminal_ok = (allow_terminal_partial and number == len(table)
                           and terminal_shape_ok(open_ms, close_ms, expected_step))
            if not (session_ok or terminal_ok):
                raise ArchiveError(f"row {number}: candle duration does not match {interval}")
            partial = True
        if high < max(open_, close, low) or low > min(open_, close, high):
            raise ArchiveError(f"row {number}: OHLC invariant failed")
        if min(volume, quote_volume, taker_base, taker_quote) < 0 or trades < 0:
            raise ArchiveError(f"row {number}: negative volume or trade count")
        parsed.append(RawKline(
            open_ms, close_ms, open_, high, low, close, volume, quote_volume, trades,
            taker_base, taker_quote, unit if unit == close_unit else "mixed", partial,
        ))
    return parsed


def parse_kline_csv(payload: bytes, *, interval: str) -> dict[str, Any]:
    """P2-compatible observation summary of a kline CSV."""
    expected_step = INTERVAL_MS[interval]
    rows = parse_kline_rows(payload, interval=interval)
    open_times = [row.open_ms for row in rows]
    units: set[str] = set()
    for row in rows:
        units.update(("microseconds", "milliseconds") if row.unit == "mixed" else (row.unit,))
    anomalies: list[str] = []
    duplicates = len(open_times) - len(set(open_times))
    if duplicates:
        anomalies.append(f"duplicate_open_times={duplicates}")
    if open_times != sorted(open_times):
        anomalies.append("open_times_not_monotonic")
    missing = sum(
        max(0, (b - a) // expected_step - 1)
        for a, b in zip(open_times, open_times[1:], strict=False)
    )
    return {
        "row_count": len(rows),
        "first_open_time_utc": datetime.fromtimestamp(open_times[0] / 1000, tz=UTC).isoformat(),
        "last_open_time_utc": datetime.fromtimestamp(open_times[-1] / 1000, tz=UTC).isoformat(),
        "timestamp_units": sorted(units),
        "duplicate_open_times": duplicates,
        "missing_expected_bars": missing,
        "anomalies": anomalies,
    }


def validate_zip(payload: bytes, *, interval: str) -> dict[str, Any]:
    name, csv_bytes = read_zip_csv(payload)
    return {"zip_member": name, **parse_kline_csv(csv_bytes, interval=interval)}


def dedupe_rows(
    rows: list[RawKline], *, symbol: str, interval: str, source_file: str
) -> tuple[list[RawKline], list[GapEntry]]:
    """Sort, drop exact duplicates (ledgered), reject conflicting duplicates, ledger gaps."""
    ledger: list[GapEntry] = []
    if [r.open_ms for r in rows] != sorted(r.open_ms for r in rows):
        ledger.append(GapEntry(
            "NON_MONOTONIC_SOURCE", symbol, interval, rows[0].open_ms, 0,
            "source rows were not in ascending open-time order", source_file,
        ))
    seen: dict[int, RawKline] = {}
    for row in rows:
        previous = seen.get(row.open_ms)
        if previous is None:
            seen[row.open_ms] = row
        elif previous == row:
            ledger.append(GapEntry(
                "DUPLICATE_EXACT_DROPPED", symbol, interval, row.open_ms, 1,
                "identical duplicate row dropped once", source_file,
            ))
        else:
            raise ArchiveError(f"conflicting duplicate open time {row.open_ms} in {source_file}")
    unique = [seen[key] for key in sorted(seen)]
    step = INTERVAL_MS[interval]
    for earlier, later in zip(unique, unique[1:], strict=False):
        missing = (later.open_ms - earlier.open_ms) // step - 1
        if missing > 0:
            ledger.append(GapEntry(
                "MISSING_BARS", symbol, interval, earlier.open_ms + step, missing,
                "bars absent from the official file; not filled", source_file,
            ))
    return unique, ledger


def canonical_rows(
    rows: list[RawKline], *, symbol: str, source_file: str, source_sha256: str
) -> list[dict[str, Any]]:
    base, quote = split_symbol(symbol)
    return [
        {
            "exchange_symbol": symbol, "base_asset": base, "quote_asset": quote,
            "open_time_utc": r.open_ms, "close_time_utc": r.close_ms,
            "duration_ms": r.close_ms - r.open_ms + 1,
            "open": r.open, "high": r.high, "low": r.low, "close": r.close,
            "volume": r.volume, "quote_volume": r.quote_volume, "trade_count": r.trades,
            "taker_buy_base": r.taker_base, "taker_buy_quote": r.taker_quote,
            "source_file": source_file, "source_sha256": source_sha256,
            "source_ts_unit": r.unit, "parser_version": PARSER_VERSION,
            "quality_flags": "PARTIAL_TERMINAL_CANDLE" if r.partial else "",
            "terminal_event_status": "", "reconciled_against": "",
        }
        for r in rows
    ]


class EventSink(Protocol):
    def log(self, event: str, **fields: Any) -> None: ...


@dataclass(frozen=True)
class TransportResponse:
    status: int
    body: bytes
    content_length: int
    etag: str = ""


class Transport(Protocol):
    def request(self, method: str, url: str, max_bytes: int) -> TransportResponse: ...


class HttpxTransport:
    """Anonymous httpx transport that aborts a body as soon as it exceeds ``max_bytes``."""

    def __init__(self, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )

    def request(self, method: str, url: str, max_bytes: int) -> TransportResponse:
        with self._client.stream(method, url) as response:
            declared = int(response.headers.get("content-length", "0") or 0)
            if method == "GET" and declared > max_bytes:
                raise BudgetExceeded(f"declared size {declared} exceeds remaining budget: {url}")
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise BudgetExceeded(f"body exceeds remaining budget while downloading {url}")
                chunks.append(chunk)
            return TransportResponse(response.status_code, b"".join(chunks), declared or total,
                                     response.headers.get("etag", "").strip('"'))

    def close(self) -> None:
        self._client.close()


_RETRYABLE: tuple[type[BaseException], ...] = (httpx.TransportError, ConnectionError, TimeoutError)


class BudgetedClient:
    """Charges every request (headers overhead + body) against a shared byte budget.

    Thread-safe: request slots are scheduled so that no more than ``1 / min_interval`` requests
    start per second across all threads, and the bytes each in-flight request may still use are
    reserved up front, so concurrent requests can never jointly exceed the cap.
    """

    def __init__(
        self,
        transport: Transport,
        limit: int,
        *,
        spent_before: int = 0,
        sink: EventSink | None = None,
        retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        min_interval: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        reserve_cap: int | None = None,
    ) -> None:
        self.transport = transport
        self.limit = limit
        self.spent_before = spent_before
        self.spent = spent_before
        self.sink = sink
        self.retries = retries
        self.sleep = sleep
        self.requests = 0
        self.min_interval = min_interval
        self.clock = clock
        self.reserve_cap = reserve_cap
        self._last_start = -1e18
        self._reserved = 0
        self._lock = threading.Lock()

    @property
    def session_spent(self) -> int:
        return self.spent - self.spent_before

    def _emit(self, event: str, **fields: Any) -> None:
        if self.sink is not None:
            self.sink.log(event, **fields)

    def request(self, method: str, url: str, *, cap: int | None = None) -> TransportResponse:
        attempt = 0
        while True:
            with self._lock:
                remaining = self.limit - self.spent - self._reserved - REQUEST_OVERHEAD_BYTES
                if remaining < 0:
                    spent = self.spent
                    exhausted = True
                else:
                    exhausted = False
                    allowed = remaining if cap is None else min(remaining, cap)
                    capped = cap is not None and cap < remaining
                    if self.reserve_cap is not None and self.reserve_cap < allowed:
                        allowed, capped, cap_value = self.reserve_cap, True, self.reserve_cap
                    else:
                        cap_value = cap if cap is not None else 0
                    reserve = allowed + REQUEST_OVERHEAD_BYTES
                    self._reserved += reserve
                    wait = 0.0
                    if self.min_interval > 0:
                        now = self.clock()
                        slot = max(now, self._last_start + self.min_interval)
                        self._last_start = slot
                        wait = slot - now
                    self.requests += 1
            if exhausted:
                self._emit("budget_exceeded", url=url, limit=self.limit, spent=spent)
                raise BudgetExceeded(f"budget of {self.limit} bytes exhausted before {url}")
            if wait > 0:
                self.sleep(wait)
            try:
                response = self.transport.request(method, url, allowed)
            except BudgetExceeded as exc:
                with self._lock:
                    self._reserved -= reserve
                    if capped:
                        charged = REQUEST_OVERHEAD_BYTES + cap_value
                        self.spent += charged
                    else:
                        charged = self.limit - self.spent
                        self.spent = self.limit
                if capped:
                    self._emit("request_error", url=url, method=method,
                               error="body_cap_exceeded", charged=charged, attempt=attempt)
                    raise BodyCapExceeded(f"response exceeds {cap_value} byte cap: {url}") from exc
                self._emit("request_error", url=url, method=method, error="budget_exceeded",
                           charged=charged, attempt=attempt)
                raise
            except _RETRYABLE as exc:
                with self._lock:
                    self._reserved -= reserve
                    self.spent += REQUEST_OVERHEAD_BYTES
                self._emit("request_error", url=url, method=method, error=repr(exc),
                           charged=REQUEST_OVERHEAD_BYTES, attempt=attempt)
                if attempt >= self.retries:
                    raise TransferError(
                        f"transfer failed after {attempt + 1} attempts: {url}"
                    ) from exc
                attempt += 1
                self.sleep(min(MAX_BACKOFF_SECONDS, float(2 ** (attempt - 1))))
                continue
            charged = REQUEST_OVERHEAD_BYTES + len(response.body)
            with self._lock:
                self._reserved -= reserve
                self.spent += charged
            self._emit("request", url=url, method=method, status=response.status,
                       charged=charged, attempt=attempt)
            if response.status in RETRY_STATUSES and attempt < self.retries:
                attempt += 1
                self.sleep(min(MAX_BACKOFF_SECONDS, float(2 ** (attempt - 1))))
                continue
            return response
