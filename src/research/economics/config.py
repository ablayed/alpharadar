"""Simulation configuration (``portfolio_sim_v1``): every cost component is configurable here.

Fee schedules are scenarios supplied by the task specification. They were NOT independently
verified in this block (no network access). They are account-specific; verify before live use.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

SIM_VERSION = "portfolio_sim_v1"
TAG = "SIMULATION_ONLY_UNSCREENED"
UNSCREENED = "UNSCREENED"
FEE_LABEL = "account-specific; verify before live use"
FEE_ASSET = "USDT"  # fees are charged in the quote asset in every scenario (a modelling choice)
SOURCE_NOTE = ("supplied by the P4b task specification; not independently verified in this block "
               "(no network access)")
ACCESS_DATE = "2026-11-03"

DAY_START = (date(2022, 7, 1) - date(1970, 1, 1)).days
DAY_END = (date(2025, 12, 31) - date(1970, 1, 1)).days  # last decision day
HOLDOUT_FIRST_DAY = (date(2026, 3, 1) - date(1970, 1, 1)).days


@dataclass(frozen=True)
class FeeSchedule:
    name: str
    tiers: tuple[tuple[int, str, str], ...]  # (30-day volume threshold USDT, maker, taker) as decimals
    dynamic: bool
    source: str = SOURCE_NOTE
    accessed: str = ACCESS_DATE
    label: str = FEE_LABEL

    def rates(self, volume_30d: Decimal, side: str) -> Decimal:
        chosen = self.tiers[0]
        if self.dynamic:
            for tier in self.tiers:
                if volume_30d >= tier[0]:
                    chosen = tier
        return Decimal(chosen[1] if side == "maker" else chosen[2])

    def max_taker(self) -> Decimal:
        return max(Decimal(t[2]) for t in self.tiers)

    def max_maker(self) -> Decimal:
        return max(Decimal(t[1]) for t in self.tiers)


FEES: dict[str, FeeSchedule] = {
    "kraken_entry": FeeSchedule("kraken_entry", ((0, "0.0040", "0.0080"),), False),
    "kraken_10k": FeeSchedule("kraken_10k", ((0, "0.0022", "0.0038"),), False),
    # tier thresholds are an assumption of this simulation (the two quoted tiers, switched at a
    # simulated trailing-30-day volume of 10,000 USDT); not Kraken's published ladder.
    "kraken_dynamic": FeeSchedule("kraken_dynamic",
                                  ((0, "0.0040", "0.0080"), (10_000, "0.0022", "0.0038")), True),
    "coinbase_advanced_uk_eu": FeeSchedule("coinbase_advanced_uk_eu", ((0, "0.0025", "0.0050"),), False,
                                           source=SOURCE_NOTE + "; announced September 2026"),
}


def execution_eligibility(asset: str, day: int) -> str:
    """Shariah hook, fail-closed: every asset is UNSCREENED on every date. Current screening
    decisions are never projected backwards."""
    del asset, day
    return UNSCREENED


@dataclass(frozen=True)
class Config:
    fee: str = "kraken_entry"
    fee_side: str = "taker"            # "maker" only for the UNVALIDATED_OPTIMISTIC_MAKER bound
    slippage_bps: int = 15
    delay_days: int = 0
    capital: int = 2000
    min_notional: int = 10
    liq_order_cap: str = "0.01"        # share of the 7-day median hourly quote volume (causal)
    liq_fill_cap: str = "0.01"         # share of the realised execution-hour quote volume
    liq_lookback_days: int = 7
    liq_min_bars: int = 48
    deferred_exit_slip_mult: int = 2
    entry_expiry_hours: int = 24
    k: int = 5
    max_weight: str = "0.20"
    hold_days: int = 14
    haircut: str = "0.5"
    band: str = "0.05"                 # rebalance band for EXPO-MATCH-CAUSAL (share of equity)
    basket_n: int = 20
    stale_gap_hours: int = 24
    first_day: int = DAY_START
    last_day: int = DAY_END
    extra: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.fee not in FEES:
            raise ValueError(f"unknown fee schedule {self.fee}")
        if self.fee_side not in ("taker", "maker"):
            raise ValueError("fee_side must be taker or maker")
        if self.last_day >= HOLDOUT_FIRST_DAY or self.first_day >= HOLDOUT_FIRST_DAY:
            raise ValueError("the simulation window may not reach the locked holdout")
        if self.first_day > self.last_day:
            raise ValueError("empty simulation window")

    @property
    def schedule(self) -> FeeSchedule:
        return FEES[self.fee]

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["extra"] = [list(x) for x in self.extra]
        return out


def config_hash(cfg: Config, policy: str, extra: dict[str, Any] | None = None) -> str:
    body = json.dumps({"sim": SIM_VERSION, "policy": policy, "config": cfg.as_dict(),
                       "extra": extra or {}}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:20]
