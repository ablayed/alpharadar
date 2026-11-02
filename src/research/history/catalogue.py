"""Archive catalogue discovery (S3 bucket listing) and the explicit exclusion registry.

Discovery never touches ``exchangeInfo`` or any current-universe endpoint. The detector only
*flags* candidates for human review; exclusions come exclusively from ``exclusions_v1.json``.
"""
from __future__ import annotations

import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .archive import KLINES_PREFIX, LISTING_ENDPOINT, BudgetedClient, split_symbol
from .timestamps import ArchiveError

REGISTRY_V1_PATH = Path(__file__).with_name("exclusions_v1.json")
REGISTRY_PATH = Path(__file__).with_name("exclusions_v2.json")
DETECTOR_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
MAX_LISTING_PAGES = 400
PAGE_SIZE = 1000
_FILE_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)-(?P<interval>[0-9a-z]+)-(?P<period>\d{4}-\d{2})\.zip$")


class ListingBlocked(ArchiveError):
    def __init__(self, message: str, status: int, snippet: str) -> None:
        super().__init__(message)
        self.status = status
        self.snippet = snippet


class ListingPageCap(ArchiveError):
    """Pagination hit the configured page cap."""


@dataclass
class Listing:
    prefixes: list[str] = field(default_factory=list)
    objects: list[tuple[str, int]] = field(default_factory=list)
    # key -> (etag, last_modified) from ListObjectsV2
    meta: dict[str, tuple[str, str]] = field(default_factory=dict)


class Lister:
    """Paginated S3 ListObjectsV2 reader. Every page is charged to the byte budget."""

    def __init__(self, client: BudgetedClient, *, max_pages: int = MAX_LISTING_PAGES) -> None:
        self.client = client
        self.max_pages = max_pages
        self.pages = 0

    def list(self, prefix: str) -> Listing:
        result = Listing()
        token: str | None = None
        while True:
            if self.pages >= self.max_pages:
                raise ListingPageCap(f"listing page cap {self.max_pages} reached at {prefix}")
            url = (f"{LISTING_ENDPOINT}?list-type=2&delimiter=%2F&max-keys={PAGE_SIZE}"
                   f"&prefix={quote(prefix, safe='')}")
            if token:
                url += f"&continuation-token={quote(token, safe='')}"
            response = self.client.request("GET", url)
            self.pages += 1
            snippet = response.body[:300].decode("utf-8", errors="replace")
            if response.status != 200:
                raise ListingBlocked(f"listing returned HTTP {response.status}", response.status,
                                     snippet)
            try:
                root = ET.fromstring(response.body)  # noqa: S314 - S3 XML, size-capped by budget
            except ET.ParseError as exc:
                raise ListingBlocked("listing is not valid XML", response.status, snippet) from exc
            truncated, token = False, None
            for element in root.iter():
                tag = element.tag.rsplit("}", 1)[-1]
                if tag == "IsTruncated":
                    truncated = (element.text or "").strip().lower() == "true"
                elif tag == "NextContinuationToken":
                    token = (element.text or "").strip() or None
                elif tag == "CommonPrefixes":
                    for child in element:
                        if child.tag.rsplit("}", 1)[-1] == "Prefix" and child.text:
                            result.prefixes.append(child.text)
                elif tag == "Contents":
                    key, size, etag, modified = "", 0, "", ""
                    for child in element:
                        name = child.tag.rsplit("}", 1)[-1]
                        if name == "Key":
                            key = child.text or ""
                        elif name == "Size":
                            size = int(child.text or 0)
                        elif name == "ETag":
                            etag = (child.text or "").strip('"')
                        elif name == "LastModified":
                            modified = child.text or ""
                    result.objects.append((key, size))
                    result.meta[key] = (etag, modified)
            if not truncated:
                return result
            if token is None:
                raise ListingBlocked("truncated listing without continuation token",
                                     response.status, snippet)


def parse_archive_objects(objects: list[tuple[str, int]]) -> dict[str, dict[str, int]]:
    """Map interval -> {period: zip size} from listing keys; CHECKSUM companions are ignored."""
    months: dict[str, dict[str, int]] = {}
    for key, size in objects:
        match = _FILE_RE.match(key.rsplit("/", 1)[-1])
        if match:
            months.setdefault(match["interval"], {})[match["period"]] = size
    return {interval: dict(sorted(items.items())) for interval, items in sorted(months.items())}


@dataclass
class Catalogue:
    status: str
    listing_url: str
    pages: int = 0
    symbols: list[str] = field(default_factory=list)
    usdt_symbols: list[str] = field(default_factory=list)
    pilot_listings: dict[str, dict[str, Any]] = field(default_factory=dict)
    delisted_proof: dict[str, dict[str, Any]] = field(default_factory=dict)
    sample_listings: dict[str, dict[str, Any]] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    # Runtime only (not serialised): symbol -> interval -> last archive month, from the inventory.
    inventory_last: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "status": self.status, "listing_url": self.listing_url, "pages": self.pages,
            "symbol_count": len(self.symbols), "usdt_symbol_count": len(self.usdt_symbols),
            "symbols": self.symbols, "pilot_listings": self.pilot_listings,
            "delisted_proof": self.delisted_proof, "sample_listings": self.sample_listings,
            "evidence": self.evidence,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Catalogue:
        symbols = list(data.get("symbols", []))
        return cls(
            status=data["status"], listing_url=data["listing_url"], pages=data.get("pages", 0),
            symbols=symbols, usdt_symbols=[s for s in symbols if s.endswith("USDT")],
            pilot_listings=data.get("pilot_listings", {}),
            delisted_proof=data.get("delisted_proof", {}),
            sample_listings=data.get("sample_listings", {}), evidence=data.get("evidence", {}),
        )

    def earliest_month(self, symbol: str) -> str | None:
        """Earliest archive month: the 1d listing, else any listed interval."""
        listing = self.pilot_listings.get(symbol) or self.sample_listings.get(symbol)
        if self.status != "VERIFIED" or not listing or "intervals" not in listing:
            return None
        intervals: dict[str, dict[str, int]] = listing["intervals"]
        pool = intervals.get("1d") or {m: 0 for iv in intervals.values() for m in iv}
        return min(pool) if pool else None


def _list_symbol(lister: Lister, symbol: str, intervals: list[str] | None) -> dict[str, Any]:
    base = f"{KLINES_PREFIX}{symbol}/"
    prefixes = lister.list(base)
    available = sorted(p[len(base):].rstrip("/") for p in prefixes.prefixes)
    wanted = available if intervals is None else [i for i in intervals if i in available]
    listed: dict[str, dict[str, int]] = {}
    for interval in wanted:
        listed.update(parse_archive_objects(lister.list(f"{base}{interval}/").objects))
    return {"available_intervals": available, "intervals": listed}


def build_catalogue(
    client: BudgetedClient,
    *,
    pilot_symbols: list[str],
    delisted_symbols: list[str],
    sample_size: int = 20,
    max_pages: int = MAX_LISTING_PAGES,
) -> Catalogue:
    lister = Lister(client, max_pages=max_pages)
    url = f"{LISTING_ENDPOINT}?prefix={KLINES_PREFIX}"
    try:
        root = lister.list(KLINES_PREFIX)
    except ListingBlocked as exc:
        return Catalogue("BLOCKED", url, lister.pages,
                         evidence={"http_status": exc.status, "message": str(exc),
                                   "response_snippet": exc.snippet})
    symbols = sorted(p[len(KLINES_PREFIX):].rstrip("/") for p in root.prefixes)
    catalogue = Catalogue("VERIFIED", url, symbols=symbols,
                          usdt_symbols=[s for s in symbols if s.endswith("USDT")])
    for symbol in pilot_symbols:
        if symbol not in symbols:
            catalogue.pilot_listings[symbol] = {"present_in_listing": False}
            continue
        full = None if symbol in delisted_symbols else ["1h", "1d"]
        listing = _list_symbol(lister, symbol, full)
        catalogue.pilot_listings[symbol] = {"present_in_listing": True, **listing}
        if symbol in delisted_symbols:
            catalogue.delisted_proof[symbol] = {"present_in_listing": True,
                                                "interval_prefixes": listing["available_intervals"],
                                                "month_files": listing["intervals"]}
    for symbol in delisted_symbols:
        catalogue.delisted_proof.setdefault(symbol, {"present_in_listing": False})
    usdt = [s for s in catalogue.usdt_symbols if s not in pilot_symbols]
    stride = max(1, len(usdt) // sample_size) if usdt else 1
    for symbol in usdt[::stride][:sample_size]:
        catalogue.sample_listings[symbol] = _list_symbol(lister, symbol, ["1d"])
    catalogue.pages = lister.pages
    return catalogue


# ---------------------------------------------------------------------------------------------
# Exclusion registry
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Exclusion:
    category: str
    reason: str
    source: str


class ExclusionRegistry:
    def __init__(self, data: dict[str, Any]) -> None:
        self.version: str = data["version"]
        self.allowed_quote: str = data["non_usdt_quote"]["allowed_quote"]
        self.leveraged = {e["symbol"]: e for e in data["leveraged_tokens"]}
        self.stablecoins = {e["base"]: e for e in data["stablecoin_bases"]}
        self.fiat = {e["base"]: e for e in data["fiat_bases"]}
        self.reward_bearing = {
            e["base"]: e for e in data.get("reward_bearing_or_nontransferable", [])}
        self.duplicate_exposure = {e["base"]: e for e in data.get("duplicate_exposure", [])}
        self.cleared = {e["symbol"]: e for e in data.get("cleared_after_review", [])}

    @classmethod
    def load(cls, path: Path = REGISTRY_PATH) -> ExclusionRegistry:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def classify(self, symbol: str) -> Exclusion | None:
        """Exclusion by registry only. A suffix match alone never excludes."""
        base, quote_asset = split_symbol(symbol)
        if not symbol.endswith(self.allowed_quote):
            return Exclusion("NON_USDT_QUOTE", f"quote asset {quote_asset} is not "
                             f"{self.allowed_quote}", "rule:non_usdt_quote")
        base = symbol[: -len(self.allowed_quote)]
        if base in self.stablecoins:
            return Exclusion("STABLECOIN_BASE", f"{base} is a registered stablecoin base",
                             self.stablecoins[base]["source"])
        if base in self.fiat:
            return Exclusion("FIAT_BASE", f"{base} is a registered fiat base",
                             self.fiat[base]["source"])
        if base in self.reward_bearing:
            return Exclusion("REWARD_BEARING_OR_NONTRANSFERABLE",
                             f"{base} is reward-bearing or non-transferable",
                             self.reward_bearing[base]["source"])
        if base in self.duplicate_exposure:
            return Exclusion("DUPLICATE_EXPOSURE",
                             f"{base} duplicates exposure of another listed asset",
                             self.duplicate_exposure[base]["source"])
        if symbol in self.leveraged:
            return Exclusion("LEVERAGED_TOKEN", "exact symbol in leveraged-token registry",
                             self.leveraged[symbol]["source"])
        return None

    def classify_for_universe(self, symbol: str, flagged: set[str]) -> Exclusion | None:
        """Registry exclusion, else fail closed: a detector-flagged symbol that has been
        neither excluded nor cleared by a human is ineligible. The detector alone never
        excludes (it only routes to review) and never lets anything in."""
        found = self.classify(symbol)
        if found is not None:
            return found
        if symbol in flagged and symbol not in self.cleared:
            return Exclusion("UNRESOLVED_CLASSIFICATION",
                             "flagged for review and not yet promoted or cleared",
                             "exclusion_review.csv")
        return None


def detect_candidates(symbols: list[str], registry: ExclusionRegistry) -> list[dict[str, Any]]:
    """Flag leveraged-token look-alikes for human review. Never excludes anything."""
    listed = set(symbols)
    flagged: list[dict[str, Any]] = []
    for symbol in sorted(symbols):
        if not symbol.endswith("USDT"):
            continue
        base = symbol[:-4]
        for suffix in DETECTOR_SUFFIXES:
            if base.endswith(suffix) and len(base) > len(suffix):
                underlying = base[: -len(suffix)]
                excluded = registry.classify(symbol)
                flagged.append({
                    "symbol": symbol, "base": base, "matched_suffix": suffix,
                    "underlying": underlying,
                    "underlying_listed_as_usdt": f"{underlying}USDT" in listed,
                    "status": ("EXCLUDED_BY_REGISTRY" if excluded and
                               excluded.category == "LEVERAGED_TOKEN" else "FLAGGED_UNREVIEWED"),
                })
                break
    return flagged


EXCLUSION_REVIEW_COLUMNS = ("symbol", "base", "matched_suffix", "underlying",
                            "underlying_listed_as_usdt", "status")


def exclusion_review_csv(flagged: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXCLUSION_REVIEW_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(flagged)
    return buffer.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------------------------
# Detector v2 (sweep) and v1 -> v2 diff
# ---------------------------------------------------------------------------------------------

PEG_TOKENS = ("USD", "EUR", "GBP", "AUD", "TRY", "BRL", "JPY", "CNY", "GOLD", "XAU")
WRAPPED_NAMES = (
    "WBTC", "WBETH", "BETH", "STETH", "WSTETH", "CBETH", "RETH", "BNSOL", "CBBTC", "LBTC",
    "SOLVBTC", "WBNB", "RENBTC", "HBTC", "STBTC", "WEETH", "EZETH", "RSETH", "JITOSOL", "MSOL",
    "TBTC", "FBTC",
)
REVIEW_V2_COLUMNS = (
    "symbol", "base", "flag_kind", "matched", "underlying", "underlying_listed_as_usdt",
    "first_archive_month", "last_archive_month", "status", "reason",
)


def detect_candidates_v2(
    symbols: list[str], registry: ExclusionRegistry,
    months: dict[str, tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Sweep the whole catalogue for leveraged-like, peg-like and wrapped/staked bases."""
    listed = {s[:-4] for s in symbols if s.endswith("USDT")}
    rows: list[dict[str, Any]] = []
    for symbol in sorted(s for s in symbols if s.endswith("USDT")):
        base = symbol[:-4]
        kinds: list[tuple[str, str, str]] = []
        for suffix in DETECTOR_SUFFIXES:
            if base == suffix or (base.endswith(suffix) and len(base) > len(suffix)):
                kinds.append(("LEVERAGE_LIKE", suffix, base[: -len(suffix)]))
                break
        for token in PEG_TOKENS:
            if token in base:
                kinds.append(("PEG_LIKE", token, ""))
                break
        if base in WRAPPED_NAMES or (base.startswith("W") and base[1:] in listed):
            kinds.append(("WRAPPED_OR_STAKED", "name", base[1:] if base.startswith("W") else ""))
        if not kinds:
            continue
        found = registry.classify(symbol)
        for kind, matched, underlying in kinds:
            if found is not None:
                status, reason = "EXCLUDED_BY_REGISTRY", f"{found.category}: {found.reason}"
            elif symbol in registry.cleared:
                status, reason = "CLEARED_AFTER_REVIEW", registry.cleared[symbol]["reason"]
            else:
                status, reason = ("UNRESOLVED_CLASSIFICATION",
                                  "no official source or unambiguous listing evidence; fail closed")
            first, last = (months or {}).get(symbol, ("", ""))
            rows.append({
                "symbol": symbol, "base": base, "flag_kind": kind, "matched": matched,
                "underlying": underlying,
                "underlying_listed_as_usdt": bool(underlying) and underlying in listed,
                "first_archive_month": first, "last_archive_month": last,
                "status": status, "reason": reason,
            })
    return rows


def review_csv_v2(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=REVIEW_V2_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


DIFF_COLUMNS = ("change", "category", "symbol_or_base", "status", "reason", "source")


def registry_diff_csv(v1: dict[str, Any], v2: dict[str, Any], review: list[dict[str, Any]]) -> bytes:
    """Every v2 addition and every review item, with category, reason and source."""
    out: list[dict[str, str]] = []
    groups = (
        ("leveraged_tokens", "LEVERAGED_TOKEN", "symbol"),
        ("stablecoin_bases", "STABLECOIN_BASE", "base"),
        ("fiat_bases", "FIAT_BASE", "base"),
        ("reward_bearing_or_nontransferable", "REWARD_BEARING_OR_NONTRANSFERABLE", "base"),
        ("duplicate_exposure", "DUPLICATE_EXPOSURE", "base"),
    )
    for key, category, ident in groups:
        before = {e[ident] for e in v1.get(key, [])}
        for entry in v2.get(key, []):
            if entry[ident] not in before:
                out.append({"change": "ADDED", "category": category,
                            "symbol_or_base": entry[ident], "status": "REGISTERED",
                            "reason": entry.get("reason", category), "source": entry["source"]})
    before_cleared = {e["symbol"] for e in v1.get("cleared_after_review", [])}
    for entry in v2.get("cleared_after_review", []):
        if entry["symbol"] not in before_cleared:
            out.append({"change": "CLEARED", "category": "REVIEW",
                        "symbol_or_base": entry["symbol"], "status": "CLEARED_AFTER_REVIEW",
                        "reason": entry["reason"], "source": entry["source"]})
    for item in review:
        if item["status"] == "UNRESOLVED_CLASSIFICATION":
            out.append({"change": "REVIEW", "category": item["flag_kind"],
                        "symbol_or_base": item["symbol"], "status": item["status"],
                        "reason": item["reason"], "source": "exclusion_review.csv"})
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=DIFF_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    return buffer.getvalue().encode("utf-8")
