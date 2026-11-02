"""T06 (exclusion registry), T09 (listing budget), T11 (blocked catalogue) and pagination."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from _p3a_helpers import FakeTransport, client_for, layout_at, plan, served

from src.research.history import catalogue as cat
from src.research.history.archive import KLINES_PREFIX, BudgetedClient, BudgetExceeded, TransportResponse
from src.research.history.pipeline import run_build, run_download, run_universe, run_validate
from src.research.history.store import RunLog, read_dataset
from src.research.history.verify import compute_p3b_plan

NS = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'


def _page(prefixes: list[str], keys: list[tuple[str, int]] | None = None,
          token: str | None = None) -> bytes:
    parts = [f"<ListBucketResult {NS}>", f"<IsTruncated>{'true' if token else 'false'}</IsTruncated>"]
    if token:
        parts.append(f"<NextContinuationToken>{token}</NextContinuationToken>")
    parts += [f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes]
    parts += [f"<Contents><Key>{k}</Key><Size>{s}</Size></Contents>" for k, s in keys or []]
    parts.append("</ListBucketResult>")
    return "".join(parts).encode()


class FakeS3:
    """Serves listing pages keyed by (prefix, continuation token)."""

    def __init__(self, pages: dict[tuple[str, str], tuple[int, bytes]]) -> None:
        self.pages = pages
        self.calls = 0

    def request(self, method: str, url: str, max_bytes: int) -> TransportResponse:
        self.calls += 1
        query = parse_qs(urlparse(url).query)
        key = (query["prefix"][0], query.get("continuation-token", [""])[0])
        status, body = self.pages.get(key, (404, b"NoSuchKey"))
        if len(body) > max_bytes:
            raise BudgetExceeded("fake listing exceeds budget")
        return TransportResponse(status, body, len(body))


def _root(symbols_a: list[str], symbols_b: list[str]) -> dict[tuple[str, str], tuple[int, bytes]]:
    return {
        (KLINES_PREFIX, ""): (200, _page([f"{KLINES_PREFIX}{s}/" for s in symbols_a], token="t1")),
        (KLINES_PREFIX, "t1"): (200, _page([f"{KLINES_PREFIX}{s}/" for s in symbols_b])),
    }


def _symbol_pages(symbol: str, intervals: dict[str, list[str]]) -> dict[tuple[str, str], tuple[int, bytes]]:
    base = f"{KLINES_PREFIX}{symbol}/"
    pages = {(base, ""): (200, _page([f"{base}{i}/" for i in intervals]))}
    for interval, months in intervals.items():
        keys = []
        for m in months:
            name = f"{symbol}-{interval}-{m}.zip"
            keys += [(f"{base}{interval}/{name}", 1234), (f"{base}{interval}/{name}.CHECKSUM", 105)]
        pages[(f"{base}{interval}/", "")] = (200, _page([], keys))
    return pages


# --- pagination, listing budget (T09) ---------------------------------------------------------

def test_listing_follows_continuation_tokens_and_counts_pages() -> None:
    pages = _root(["AAAUSDT", "BBBUSDT"], ["CCCUSDT", "ETHBTC"])
    for sym in ("AAAUSDT", "BBBUSDT", "CCCUSDT"):
        pages.update(_symbol_pages(sym, {"1d": ["2023-01", "2023-02"]}))
    pages.update(_symbol_pages("AMBUSDT", {"1d": ["2023-03"], "1h": ["2023-03"]}))
    s3 = FakeS3(pages)
    client = BudgetedClient(s3, 10_000_000)
    result = cat.build_catalogue(client, pilot_symbols=["AAAUSDT"], delisted_symbols=["AMBUSDT"],
                                 sample_size=2)
    assert result.status == "VERIFIED"
    assert result.symbols == ["AAAUSDT", "BBBUSDT", "CCCUSDT", "ETHBTC"]
    assert result.usdt_symbols == ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    assert result.pages == s3.calls  # every page counted, including the continuation page
    assert result.delisted_proof["AMBUSDT"] == {"present_in_listing": False}
    assert result.earliest_month("AAAUSDT") == "2023-01"
    assert set(result.sample_listings) <= {"BBBUSDT", "CCCUSDT"}
    assert client.session_spent > 0 and client.session_spent == client.spent


def test_listing_page_cap_fails_cleanly() -> None:
    pages = _root(["AAAUSDT"], ["BBBUSDT"])
    with pytest.raises(cat.ListingPageCap):
        cat.build_catalogue(BudgetedClient(FakeS3(pages), 10_000_000), pilot_symbols=[],
                            delisted_symbols=[], max_pages=1)


def test_t09_listing_pages_count_against_the_budget() -> None:
    pages = _root(["AAAUSDT"], ["BBBUSDT"])
    first_page = len(pages[(KLINES_PREFIX, "")][1])
    client = BudgetedClient(FakeS3(pages), first_page + 512 + 100)  # second page cannot fit
    with pytest.raises(BudgetExceeded):
        cat.build_catalogue(client, pilot_symbols=[], delisted_symbols=[])
    assert client.spent <= client.limit


# --- T11 --------------------------------------------------------------------------------------

def test_t11_blocked_catalogue_keeps_pilot_running_with_unknown_age(tmp_path: Path) -> None:
    s3 = FakeS3({(KLINES_PREFIX, ""): (403, b"<Error><Code>AccessDenied</Code></Error>")})
    blocked = cat.build_catalogue(BudgetedClient(s3, 1_000_000), pilot_symbols=["BTCUSDT"],
                                  delisted_symbols=[])
    assert blocked.status == "BLOCKED"
    assert blocked.evidence["http_status"] == 403
    assert "AccessDenied" in blocked.evidence["response_snippet"]
    assert blocked.earliest_month("BTCUSDT") is None

    items = plan(("BTCUSDT", "1h", "2024-12"), ("BTCUSDT", "1d", "2024-12"))
    layout = layout_at(tmp_path)
    report = run_download(layout, client_for(FakeTransport(served(items))), items, RunLog(layout, "t"))
    assert not report.quarantined and run_validate(layout, items).ok
    built = run_build(layout, items, blocked)
    assert not built.missing and len(read_dataset(layout, "candles_1h")) == 744

    text = run_universe(layout, blocked, cat.ExclusionRegistry.load(), first="2025-01",
                        last="2025-01", symbols=["BTCUSDT"]).decode()
    [row] = list(csv.DictReader(io.StringIO(text)))
    assert row["reason"] == "LISTING_AGE_UNKNOWN" and row["eligible"] == "false"
    assert row["age_basis"] == "UNKNOWN"
    assert compute_p3b_plan(blocked, cat.ExclusionRegistry.load())["status"] == "NOT_COMPUTABLE"


# --- T06 --------------------------------------------------------------------------------------

REGISTRY = cat.ExclusionRegistry.load()


@pytest.mark.parametrize("symbol", ["JUPUSDT", "SUPERUSDT", "SUNUSDT", "UNIUSDT", "SYRUPUSDT",
                                    "BTCUSDT", "ETHUSDT"])
def test_t06_no_false_positives(symbol: str) -> None:
    assert REGISTRY.classify(symbol) is None


def test_t06_detector_flags_lookalikes_but_never_excludes() -> None:
    flagged = {f["symbol"]: f for f in cat.detect_candidates(
        ["JUPUSDT", "SUPERUSDT", "SUNUSDT", "UNIUSDT", "FOOUPUSDT", "FOOUSDT", "BTCUPUSDT"], REGISTRY)}
    assert flagged["JUPUSDT"]["status"] == "FLAGGED_UNREVIEWED"
    assert flagged["JUPUSDT"]["underlying_listed_as_usdt"] is False
    assert flagged["FOOUPUSDT"]["status"] == "FLAGGED_UNREVIEWED"
    assert flagged["FOOUPUSDT"]["underlying_listed_as_usdt"] is True
    assert flagged["BTCUPUSDT"]["status"] == "EXCLUDED_BY_REGISTRY"
    assert not {"SUPERUSDT", "SUNUSDT", "UNIUSDT", "FOOUSDT"} & flagged.keys()
    assert REGISTRY.classify("JUPUSDT") is None and REGISTRY.classify("FOOUPUSDT") is None
    review = list(csv.DictReader(io.StringIO(cat.exclusion_review_csv(list(flagged.values())).decode())))
    assert {r["symbol"] for r in review} == {"JUPUSDT", "FOOUPUSDT", "BTCUPUSDT"}


def test_t06_registry_entries_are_excluded_with_reasons_and_sources() -> None:
    hit = REGISTRY.classify("BTCUPUSDT")
    assert hit and hit.category == "LEVERAGED_TOKEN" and "listing" in hit.source
    for symbol, category in [("USDCUSDT", "STABLECOIN_BASE"), ("BUSDUSDT", "STABLECOIN_BASE"),
                             ("TUSDUSDT", "STABLECOIN_BASE"), ("FDUSDUSDT", "STABLECOIN_BASE"),
                             ("USDPUSDT", "STABLECOIN_BASE"), ("DAIUSDT", "STABLECOIN_BASE"),
                             ("PAXUSDT", "STABLECOIN_BASE"), ("EURUSDT", "FIAT_BASE"),
                             ("GBPUSDT", "FIAT_BASE"), ("AUDUSDT", "FIAT_BASE"),
                             ("TRYUSDT", "FIAT_BASE"), ("BRLUSDT", "FIAT_BASE"),
                             ("ETHBTC", "NON_USDT_QUOTE"), ("BTCUSDC", "NON_USDT_QUOTE")]:
        found = REGISTRY.classify(symbol)
        assert found and found.category == category and found.reason and found.source, symbol
    assert json.loads(cat.REGISTRY_V1_PATH.read_text(encoding="utf-8"))["version"] == "exclusions_v1"
    data = json.loads(cat.REGISTRY_PATH.read_text(encoding="utf-8"))
    assert data["version"] == "exclusions_v2"
    for group in ("leveraged_tokens", "stablecoin_bases", "fiat_bases"):
        assert data[group] and all(e["source"] for e in data[group])


def test_t06_real_listing_leveraged_tokens_are_all_registered_if_catalogue_present() -> None:
    path = Path("data/research/catalogue/catalogue.json")
    if not path.exists():
        pytest.skip("local catalogue not present")
    catalogue = cat.Catalogue.from_json(json.loads(path.read_text(encoding="utf-8")))
    if catalogue.status != "VERIFIED":
        pytest.skip("catalogue blocked")
    flagged = cat.detect_candidates(catalogue.symbols, REGISTRY)
    assert flagged, "expected real leveraged tokens in the listing"
    for item in flagged:
        if item["underlying_listed_as_usdt"]:
            assert item["status"] == "EXCLUDED_BY_REGISTRY", item["symbol"]
        else:
            assert item["status"] == "FLAGGED_UNREVIEWED"  # e.g. JUP, SYRUP: reviewed, not excluded
