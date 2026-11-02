"""Official evidence pages for the exclusion registry (fetched under the P3a.1 5 MB cap)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from .archive import BodyCapExceeded, BudgetedClient

_BN = "https://www.binance.com/en/support/announcement/"
PER_PAGE_CAP_BYTES = 200_000


@dataclass(frozen=True)
class EvidenceSource:
    subject: str
    kind: str  # OFFICIAL_BINANCE | ISSUER | PRESS
    url: str
    needles: tuple[str, ...]


EVIDENCE_SOURCES = (
    EvidenceSource("BFUSD", "OFFICIAL_BINANCE", _BN + "binance-introduces-bfusd-enjoy-zero-fee-at-"
                   "purchase-and-share-100-000-usdt-in-bonus-apy-and-token-vouchers-"
                   "ae1cf52d7acb44fd8d01ba73bc6a01fc", ("BFUSD",)),
    EvidenceSource("BFUSD", "OFFICIAL_BINANCE", "https://www.binance.com/en/blog/futures/introducing-"
                   "bfusd-binances-exclusive-rewardbearing-margin-asset-for-futures-traders-"
                   "2700326932768419245", ("BFUSD", "reward")),
    EvidenceSource("XUSD", "ISSUER", "https://www.straitsx.com/blog-post/xusd-is-now-listed-on-binance",
                   ("XUSD", "1:1")),
    EvidenceSource("WBETH", "OFFICIAL_BINANCE", _BN + "binance-introduces-wrapped-beacon-eth-wbeth-"
                   "on-eth-staking-a1197f34d832445db41654ad01f56b4d", ("WBETH", "BETH")),
    EvidenceSource("BETH", "OFFICIAL_BINANCE", _BN + "important-updates-on-beth-and-wbeth-"
                   "84e6d7df84b04d6180a267385d0a0862", ("BETH",)),
    EvidenceSource("BNSOL", "OFFICIAL_BINANCE", _BN + "binance-introduces-bnsol-earn-sol-staking-"
                   "rewards-and-unlock-liquidity-on-solana-de5969a9c20f42088fcf039101370e15",
                   ("BNSOL",)),
    EvidenceSource("WBTC", "ISSUER", "https://blog.bitgo.com/wrapped-btc-launches-with-bitgo-custody-"
                   "and-full-proof-of-assets-c7fbf21e4a66", ("Wrapped", "WBTC")),
    EvidenceSource("BULL/BEAR", "PRESS", "https://www.theblock.co/news/markets/2020-03-30-binance-to-"
                   "delist-ftx-leveraged-tokens-60224", ("leveraged", "BULL")),
)


def fetch_evidence(client: BudgetedClient, sources: tuple[EvidenceSource, ...]) -> list[dict[str, Any]]:
    """GET each page under a per-page cap; record status, size, SHA-256 and needle hits."""
    results: list[dict[str, Any]] = []
    for source in sources:
        record: dict[str, Any] = {"subject": source.subject, "kind": source.kind, "url": source.url}
        try:
            response = client.request("GET", source.url, cap=PER_PAGE_CAP_BYTES)
        except BodyCapExceeded:
            record.update(status="BODY_CAP_EXCEEDED", bytes=PER_PAGE_CAP_BYTES, needles_found=[])
        else:
            text = response.body.decode("utf-8", errors="replace").lower()
            record.update(
                status=response.status, bytes=len(response.body),
                sha256=hashlib.sha256(response.body).hexdigest(),
                needles_found=[n for n in source.needles if n.lower() in text],
            )
        results.append(record)
    return results
