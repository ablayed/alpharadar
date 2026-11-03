"""Corporate-action events inside the simulation window (``portfolio_sim_v1.1``).

* The lifecycle table v2 (``artifacts/p4b/corporate_actions_v2.csv``) contains the three frozen v1
  events plus three TOKEN_SWAP events; v1 (``artifacts/p3b2/corporate_actions.csv``) stays frozen.
* Dates, interruption and overlap are derived from the archive's own first and last hourly candles.
* A successor is credited ONLY when the evidence status is ``FETCHED`` or
  ``OFFICIAL_URL_USER_VERIFIED``. The user records the second status in
  ``artifacts/p4b/user_verified_events.json``; this code writes ``verified: false`` placeholders and
  never sets ``true``.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..history.archive import BodyCapExceeded, BudgetedClient, HttpxTransport
from ..history.store import Layout, write_atomic
from ..targets.panel import HOUR_MS
from .config import DAY_START

ART = Path("artifacts/p4b")
EVENTS_CSV = ART / "corporate_actions_v2.csv"
EVIDENCE_JSON = ART / "corporate_actions_evidence_v2.json"
USER_FILE = ART / "user_verified_events.json"
V1_TABLE = Path("artifacts/p3b2/corporate_actions.csv")
FETCH_BUDGET_BYTES = 2_000_000
PER_PAGE_CAP = 600_000
DOWNLOAD_CAP_BYTES = 20_000_000
TABLE_VERSION = "corporate_actions_v2"

FETCHED = "FETCHED"
USER_OK = "OFFICIAL_URL_USER_VERIFIED"
PENDING = "PENDING_USER_VERIFICATION"
CREDITING = (FETCHED, USER_OK)
V1_UNVERIFIED = "URL_SUPPLIED_BY_REVIEWER"

_BN = "https://www.binance.com"


@dataclass(frozen=True)
class NewEvent:
    event_id: str
    old_symbol: str
    successor: str
    ratio_text: str
    old_units: float
    new_units: float
    urls: tuple[tuple[str, str], ...]   # (role, url)
    needles: tuple[str, ...]


NEW_EVENTS = (
    NewEvent("EOS_TO_A_2025", "EOSUSDT", "AUSDT", "1 EOS : 1 A (Vaulta)", 1.0, 1.0,
             (("completion", f"{_BN}/en/support/announcement/f5a19fab8c5d4078a1235a17f542dfc5"),
              ("support", f"{_BN}/en/support/announcement/1e89a9ca957c4b0ca7502e60b993e201")),
             ("EOS", "Vaulta")),
    NewEvent("MATIC_TO_POL_2024", "MATICUSDT", "POLUSDT", "1 MATIC : 1 POL", 1.0, 1.0,
             (("support", f"{_BN}/en/support/articles/6a6de383727f4659a3050f7982e1620f"),
              ("completion", f"{_BN}/en-AE/support/announcement/detail/619c4929fc3f4a0d9df7f9ae1d4519a5")),
             ("MATIC", "POL")),
    NewEvent("FTM_TO_S_2025", "FTMUSDT", "SUSDT", "1 FTM : 1 S (Sonic)", 1.0, 1.0,
             (("support", f"{_BN}/en/support/announcement/aec6fcbc84b749eeab6690e6bcac2f3d"),),
             ("FTM", "Sonic")),
)

COLUMNS = ("event_id", "event_type", "old_symbol", "successor_symbols", "ratio_text", "old_units",
           "new_units", "old_last_candle_open", "old_last_candle_close", "successor_first_candles",
           "interruption_hours", "overlap_hours", "granularity", "source_urls", "evidence_status",
           "series_stitched", "usage_rule", "table_version")
USAGE_RULE = ("a holding passing through the event receives the stated ratio of the successor; "
              "no trading is assumed during the interruption; series are never stitched; credited only "
              "if evidence_status is FETCHED or OFFICIAL_URL_USER_VERIFIED")


# ------------------------------------------------------------------------------------ archive bounds
def hourly_bounds(layout: Layout, symbol: str, cap_slot: int,
                  dataset: str = "candles_1h_v4") -> dict[str, Any] | None:
    """First and last hourly candle of a stored series, reading only partitions up to the month of
    ``cap_slot`` (the window end). ``continues`` is True when later monthly partitions exist."""
    root = layout.dataset_dir(dataset) / f"symbol={symbol}"
    paths = sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet")))
    if not paths:
        return None
    cap_ym = _ym_of_slot(cap_slot)
    keyed = []
    for p in paths:
        m = re.search(r"year=(\d+).month=(\d+)", p.replace("\\", "/"))
        if m:
            keyed.append(((int(m.group(1)), int(m.group(2))), p))
    inside = [(k, p) for k, p in keyed if k <= cap_ym]
    if not inside:
        return None
    continues = any(k > cap_ym for k, _ in keyed)
    first = int(np.min(pq.read_table(inside[0][1], columns=["open_time_utc"])
                       .column("open_time_utc").to_numpy()))
    last_col = pq.read_table(inside[-1][1], columns=["open_time_utc"]).column("open_time_utc").to_numpy()
    last = int(np.max(last_col[last_col // HOUR_MS <= cap_slot]))
    return {"first_open_ms": first, "last_open_ms": last, "first_slot": first // HOUR_MS,
            "last_slot": last // HOUR_MS, "continues": continues,
            "months": [f"{y:04d}-{m:02d}" for (y, m), _ in inside]}


def _ym_of_slot(slot: int) -> tuple[int, int]:
    from datetime import date, timedelta

    dd = date(1970, 1, 1) + timedelta(days=slot // 24)
    return dd.year, dd.month


def iso_ms(ms: int) -> str:
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def months_between(first_slot: int, last_slot: int) -> list[str]:
    out = []
    y, m = _ym_of_slot(first_slot)
    ye, me = _ym_of_slot(last_slot)
    while (y, m) <= (ye, me):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)
    return out


def successor_coverage(layout: Layout, successor: str, first_needed_slot: int, last_needed_slot: int,
                       ) -> dict[str, Any]:
    """Which hourly months needed to value a credited holding are stored locally. A missing month
    makes the valuation UNRESOLVED (never zero, never assumed continuous)."""
    root = layout.dataset_dir("candles_1h_v4") / f"symbol={successor}"
    have = set()
    for p in glob.glob(str(root / "year=*" / "month=*" / "part.parquet")):
        m = re.search(r"year=(\d+).month=(\d+)", p.replace("\\", "/"))
        if m:
            have.add(f"{int(m.group(1)):04d}-{int(m.group(2)):02d}")
    need = months_between(first_needed_slot, last_needed_slot)
    missing = [x for x in need if x not in have]
    return {"successor": successor, "months_needed": need, "months_missing": missing,
            "status": "COMPLETE" if not missing else "UNRESOLVED", "bytes_downloaded": 0,
            "download_cap_bytes": DOWNLOAD_CAP_BYTES}


# ------------------------------------------------------------------------------------ evidence
def fetch_all(budget: int = FETCH_BUDGET_BYTES) -> dict[str, Any]:
    """GET every official URL under a shared byte budget; a WAF challenge (status 202/403) stays
    unverified. Returns the records and the exact bytes fetched."""
    client = BudgetedClient(HttpxTransport(), budget, retries=1)
    records: list[dict[str, Any]] = []
    for ev in NEW_EVENTS:
        for role, url in ev.urls:
            rec: dict[str, Any] = {"event_id": ev.event_id, "role": role, "url": url}
            try:
                resp = client.request("GET", url, cap=min(PER_PAGE_CAP, max(1, budget - client.session_spent)))
            except BodyCapExceeded:
                rec.update(status="BODY_CAP_EXCEEDED", bytes=0, needles_found=[])
            except Exception as exc:  # network refusal, DNS, budget: recorded, never raised
                rec.update(status=f"ERROR:{type(exc).__name__}", bytes=0, needles_found=[])
            else:
                text = resp.body.decode("utf-8", errors="replace").lower()
                rec.update(status=resp.status, bytes=len(resp.body),
                           sha256=hashlib.sha256(resp.body).hexdigest(),
                           needles_found=[n for n in ev.needles if n.lower() in text])
            records.append(rec)
    return {"budget_bytes": budget, "bytes_fetched_body": sum(int(r.get("bytes", 0)) for r in records),
            "bytes_charged_incl_headers": client.session_spent, "records": records}


def fetched_ok(records: list[dict[str, Any]], event_id: str) -> bool:
    return any(r["event_id"] == event_id and r.get("status") == 200 and r.get("needles_found")
               for r in records)


# ------------------------------------------------------------------------------------ user file
def user_placeholder() -> dict[str, Any]:
    return {
        "schema": "user_verified_events_v1",
        "instructions": ("Open each official URL yourself. If it confirms the swap and the 1:1 ratio, "
                         "set verified to true and fill check_date (YYYY-MM-DD), verified_ratio ('1:1') "
                         "and verified_urls (the URLs you read). The code never sets verified to true "
                         "and never overwrites this file. Re-run `python -m "
                         "src.research.economics.v11 all` afterwards."),
        "events": [{"event_id": e.event_id, "old_symbol": e.old_symbol, "successor": e.successor,
                    "expected_ratio": "1:1", "official_urls": [u for _, u in e.urls],
                    "verified": False, "check_date": None, "verified_ratio": None, "verified_urls": []}
                   for e in NEW_EVENTS]}


def ensure_user_file(path: Path = USER_FILE) -> dict[str, Any]:
    """Write the placeholder only when the file is absent; an existing file is the user's and is
    never modified."""
    if not path.exists():
        write_atomic(path, (json.dumps(user_placeholder(), indent=2) + "\n").encode("utf-8"))
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return data


def user_verified(entry: dict[str, Any] | None, urls: tuple[str, ...]) -> bool:
    if not entry or entry.get("verified") is not True:
        return False
    ratio_ok = str(entry.get("verified_ratio", "")).replace(" ", "") == "1:1"
    seen = set(entry.get("verified_urls") or [])
    return bool(entry.get("check_date")) and ratio_ok and any(u in seen for u in urls)


def evidence_status(event_id: str, urls: tuple[str, ...], records: list[dict[str, Any]],
                    user: dict[str, Any]) -> str:
    if fetched_ok(records, event_id):
        return FETCHED
    entry = next((x for x in user.get("events", []) if x.get("event_id") == event_id), None)
    return USER_OK if user_verified(entry, urls) else PENDING


# ------------------------------------------------------------------------------------ table
def build_table(layout: Layout, cap_slot: int, evidence: dict[str, Any], user: dict[str, Any],
                ) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with V1_TABLE.open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            rows.append({**{k: r[k] for k in ("event_id", "event_type", "old_symbol", "successor_symbols",
                                              "ratio_text", "old_units", "new_units",
                                              "old_last_candle_open", "old_last_candle_close",
                                              "successor_first_candles", "interruption_hours",
                                              "overlap_hours", "granularity")},
                         "source_urls": r["source_url"], "evidence_status": r["evidence_status"],
                         "series_stitched": "false", "usage_rule": USAGE_RULE,
                         "table_version": TABLE_VERSION})
    for ev in NEW_EVENTS:
        old, new = hourly_bounds(layout, ev.old_symbol, cap_slot), hourly_bounds(layout, ev.successor, cap_slot)
        gap_h = None
        if old and new:
            gap_h = (new["first_open_ms"] - (old["last_open_ms"] + HOUR_MS)) / HOUR_MS
        urls = tuple(u for _, u in ev.urls)
        rows.append({
            "event_id": ev.event_id, "event_type": "TOKEN_SWAP", "old_symbol": ev.old_symbol,
            "successor_symbols": ev.successor, "ratio_text": ev.ratio_text, "old_units": ev.old_units,
            "new_units": f"{ev.new_units:g}",
            "old_last_candle_open": iso_ms(old["last_open_ms"]) if old else "",
            "old_last_candle_close": iso_ms(old["last_open_ms"] + HOUR_MS - 1) if old else "",
            "successor_first_candles": f"{ev.successor}={iso_ms(new['first_open_ms'])}" if new
            else f"{ev.successor}=UNKNOWN",
            "interruption_hours": "" if gap_h is None else f"{max(0.0, gap_h):.2f}",
            "overlap_hours": "" if gap_h is None else f"{max(0.0, -gap_h):.2f}",
            "granularity": "1h candles of candles_1h_v4 (first/last stored candle)",
            "source_urls": " | ".join(f"{role}={u}" for role, u in ev.urls),
            "evidence_status": evidence_status(ev.event_id, urls, evidence["records"], user),
            "series_stitched": "false", "usage_rule": USAGE_RULE, "table_version": TABLE_VERSION})
    return rows


def table_csv(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def sim_events(rows: list[dict[str, Any]], layout: Layout, cap_slot: int, mode: str,
               ) -> list[dict[str, Any]]:
    """Events as consumed by the simulator. ``mode``: ``uncredited`` (nothing credited),
    ``credited_if_verified`` (every event with a parseable ratio and a complete successor series
    credited, as if verified) or ``as_recorded`` (credited only where the evidence status allows)."""
    out = []
    for r in rows:
        succ = r["successor_symbols"].split("+")
        try:
            ou, nu = float(r["old_units"]), float(r["new_units"])
            parse_ok = True
        except ValueError:
            ou, nu, parse_ok = 1.0, 0.0, False
        old_b = hourly_bounds(layout, r["old_symbol"], cap_slot)
        new_b = hourly_bounds(layout, succ[0], cap_slot)
        in_window = bool(old_b and DAY_START * 24 <= old_b["last_slot"] <= cap_slot)
        cov = (successor_coverage(layout, succ[0], new_b["first_slot"], cap_slot)
               if new_b else {"status": "UNRESOLVED", "months_missing": ["ALL"]})
        status = r["evidence_status"]
        allowed = status in CREDITING
        if mode == "credited_if_verified":
            allowed = status in CREDITING or status == PENDING
        elif mode == "uncredited":
            allowed = False
        credit = bool(allowed and parse_ok and len(succ) == 1 and cov["status"] == "COMPLETE"
                      and in_window and old_b is not None and new_b is not None)
        out.append({"event_id": r["event_id"], "old_symbol": r["old_symbol"], "successor": succ[0],
                    "old_units": ou, "new_units": nu, "ratio_text": r["ratio_text"],
                    "old_last_slot": old_b["last_slot"] if old_b else -1,
                    "successor_first_slot": new_b["first_slot"] if new_b else -1,
                    "verified": credit, "evidence_status": status,
                    "successor_valuation": cov["status"], "mode": mode, "in_window": in_window})
    return out


__all__ = ["build_table", "sim_events", "fetch_all", "ensure_user_file", "hourly_bounds", "table_csv",
           "successor_coverage", "NEW_EVENTS", "FETCHED", "USER_OK", "PENDING", "CREDITING"]
