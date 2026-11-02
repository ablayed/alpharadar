"""Synthetic fixtures for the P3a tests. No network is ever used."""
from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from datetime import UTC, datetime
from typing import Any

from src.research.history.archive import (
    ArchiveFile,
    BudgetedClient,
    BudgetExceeded,
    TransportResponse,
    canonical_rows,
    parse_kline_rows,
)
from src.research.history.pipeline import PlanItem
from src.research.history.store import Layout

HOUR = 3_600_000
DAY = 86_400_000


def ms(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1000)


def kline_row(open_ms: int, step_ms: int, *, n: int = 0, micro: bool | None = None) -> list[str]:
    micro = open_ms >= ms("2025-01-01T00:00:00") if micro is None else micro
    open_, volume = 100.0 + n % 7, float(1 + n % 5)
    close_ms = open_ms + step_ms - 1
    o = open_ms * 1000 if micro else open_ms
    c = close_ms * 1000 + 999 if micro else close_ms
    return [str(o), str(open_), str(open_ + 3), str(open_ - 1), str(open_ + 1), str(volume),
            str(c), str(volume * (open_ + 1)), str(10 + n % 3), str(volume / 2), str(volume), "0"]


def csv_bytes(rows: list[list[str]]) -> bytes:
    out = io.StringIO(newline="")
    csv.writer(out).writerows(rows)
    return out.getvalue().encode()


def make_zip(payload: bytes, member: str = "data.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, payload)
    return buffer.getvalue()


def checksum_for(payload: bytes, name: str = "x.zip") -> str:
    return hashlib.sha256(payload).hexdigest() + f"  {name}\n"


def month_rows(period: str, interval: str) -> list[list[str]]:
    year, month = (int(p) for p in period.split("-"))
    start = ms(f"{year}-{month:02d}-01T00:00:00")
    end = ms(f"{year + (month == 12)}-{month % 12 + 1:02d}-01T00:00:00")
    step = HOUR if interval == "1h" else DAY
    return [kline_row(t, step, n=i) for i, t in enumerate(range(start, end, step))]


def archive_payload(file: ArchiveFile) -> tuple[bytes, str]:
    zip_bytes = make_zip(csv_bytes(month_rows(file.period, file.interval)),
                         f"{file.filename[:-4]}.csv")
    return zip_bytes, checksum_for(zip_bytes, file.filename)


def served(items: list[PlanItem]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for item in items:
        if item.mode == "GET":
            zip_bytes, checksum = archive_payload(item.file)
            files[item.file.url] = zip_bytes
            files[item.file.checksum_url] = checksum.encode()
    return files


class FakeTransport:
    def __init__(self, files: dict[str, bytes], *, fail_after_gets: int | None = None,
                 etags: dict[str, str] | None = None, statuses: dict[str, int] | None = None) -> None:
        self.files = files
        self.etags = etags or {}
        self.statuses = statuses or {}
        self.fail_after_gets = fail_after_gets
        self.calls: list[tuple[str, str]] = []
        self.gets = 0

    def request(self, method: str, url: str, max_bytes: int) -> TransportResponse:
        self.calls.append((method, url))
        if method == "GET":
            if self.fail_after_gets is not None and self.gets >= self.fail_after_gets:
                raise ConnectionError("simulated interruption")
            self.gets += 1
        if url in self.statuses:
            return TransportResponse(self.statuses[url], b"", 0)
        body = self.files.get(url)
        if body is None:
            return TransportResponse(404, b"", 0)
        if method == "HEAD":
            return TransportResponse(200, b"", len(body))
        if len(body) > max_bytes:
            raise BudgetExceeded("fake: body exceeds remaining budget")
        return TransportResponse(200, body, len(body), self.etags.get(url, ""))


def client_for(transport: FakeTransport, limit: int = 50_000_000, spent: int = 0) -> BudgetedClient:
    return BudgetedClient(transport, limit, spent_before=spent, sleep=lambda _s: None)


def plan(*specs: tuple[str, str, str]) -> list[PlanItem]:
    return [PlanItem(ArchiveFile(s, i, p), "GET", "test") for s, i, p in specs]


def layout_at(tmp_path: Any, name: str = "root") -> Layout:
    return Layout(tmp_path / name)


def canon(symbol: str, open_ms: int, step: int = HOUR, **over: Any) -> dict[str, Any]:
    """One canonical row built through the real parser, so the schema cannot drift."""
    raw = parse_kline_rows(csv_bytes([kline_row(open_ms, step, n=open_ms // step)]),
                           interval="1h" if step == HOUR else "1d")
    row = canonical_rows(raw, symbol=symbol, source_file="syn.zip", source_sha256="0" * 64)[0]
    row.update(over)
    return row
