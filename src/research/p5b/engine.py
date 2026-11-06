"""BTC/ETH/USDT-cash target-weight engine on top of the frozen ``portfolio_sim_v1.2`` simulator.

The simulator (fills, fees, slippage, volume caps, partial execution, entry expiry, ledger) is used
unchanged. This module only adds a decision policy: Monday target weights, a 25-percentage-point
rebalance band judged on one pre-trade snapshot of executed weights, and a cap of 12 completed
round trips per asset per UTC calendar year taken from the actual fills.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]

from ..economics import market as MK
from ..economics.config import Config
from ..economics.ledger import Fill, Ledger, floor_qty
from ..economics.sim import Context, Intent, SimResult, Simulator
from ..history.store import Layout
from ..targets import panel

BTC = "BTCUSDT"
ETH = "ETHUSDT"
ASSETS = (BTC, ETH)
BAND = 0.25
ROUND_TRIP_CAP = 12
VOL_TARGET = 0.6
ANNUALISE = 365.0
REL_THRESHOLD = 0.038
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Decision:
    """Target risky weights (cash is the residual) plus diagnostics for the decision log."""

    weights: dict[str, float]
    info: dict[str, Any] = field(default_factory=dict)


Signal = Callable[[Context], Decision]


def year_of_day(day: int) -> int:
    return (date(1970, 1, 1) + timedelta(days=int(day))).year


def vol_target_weight(above_ma200: bool | None, sigma_daily: float) -> tuple[float, str]:
    """B8: min(1, 0.6 / annualised 60-day volatility) while BTC is above its 200-day mean.

    Missing trend or volatility history, or non-finite volatility -> cash. Zero volatility is the
    limit of min(1, 0.6 / sigma) = 1 and never produces an infinite weight."""
    if above_ma200 is not True:
        return 0.0, "TREND_OFF_OR_UNAVAILABLE"
    if not math.isfinite(sigma_daily) or sigma_daily < 0:
        return 0.0, "VOLATILITY_UNAVAILABLE_CASH"
    sigma = sigma_daily * math.sqrt(ANNUALISE)
    if sigma == 0.0:
        return 1.0, "ZERO_VOLATILITY_CAPPED_AT_ONE"
    return float(min(1.0, VOL_TARGET / sigma)), "VOL_TARGET"


def rel_asset(rel_pred: float) -> str:
    """B7: ETH when the predicted ETH-minus-BTC 28-day log return exceeds 0.038, else BTC.
    A missing REL input has no signal and defaults to BTC."""
    return ETH if math.isfinite(rel_pred) and rel_pred > REL_THRESHOLD else BTC


def down_rule_allows_risk(p_down: float, tau: float) -> bool:
    """B5: risky only when P(DOWN) < tau. Equality, NaN and a missing score belong to cash."""
    return bool(math.isfinite(p_down) and math.isfinite(tau) and p_down < tau)


class TargetWeightPolicy:
    """Weekly target-weight policy with the band and the per-asset round-trip cap."""

    def __init__(self, name: str, signal: Signal, band: float = BAND, cap: int = ROUND_TRIP_CAP) -> None:
        self.name, self.signal, self.band, self.cap = name, signal, band, cap
        self.ledger: Ledger | None = None
        self.decisions: list[dict[str, Any]] = []
        self.round_trips: dict[str, Counter[int]] = {sym: Counter() for sym in ASSETS}
        self.entries: dict[str, Counter[int]] = {sym: Counter() for sym in ASSETS}
        self.blocked: list[dict[str, Any]] = []
        self._seen = 0

    def bind(self, ledger: Ledger) -> None:
        self.ledger = ledger

    # ---- completed round trips come from the ledger fills (actual executions only)
    def _sync_fills(self) -> None:
        if self.ledger is None:
            return
        fills = self.ledger.fills
        for fill in fills[self._seen:]:
            year = year_of_day(fill.actual_slot // 24)
            if fill.symbol not in ASSETS:
                continue
            if fill.side == "BUY" and fill.holdings_before == 0:
                self.entries[fill.symbol][year] += 1
            elif fill.side == "SELL" and fill.holdings_after == 0:
                self.round_trips[fill.symbol][year] += 1
        self._seen = len(fills)

    def completed_round_trips(self, symbol: str, year: int) -> int:
        return int(self.round_trips[symbol][year])

    def decide(self, ctx: Context) -> list[Intent]:
        self._sync_fills()
        if not ctx.monday:
            return []
        decision = self.signal(ctx)
        equity = ctx.equity
        if not (math.isfinite(equity) and equity > 0):
            return []
        year = year_of_day(ctx.day)
        # One pre-trade snapshot of executed weights decides every asset's eligibility.
        current = {sym: (ctx.positions[sym].qty * ctx.positions[sym].mark / equity
                         if sym in ctx.positions else 0.0) for sym in ASSETS}
        sells: list[Intent] = []
        buys: list[Intent] = []
        actions: dict[str, str] = {}
        blocked: dict[str, bool] = {}
        for sym in ASSETS:
            target = float(decision.weights.get(sym, 0.0))
            diff = target - current[sym]
            actions[sym], blocked[sym] = "HOLD", False
            if abs(diff) + 1e-12 < self.band:
                continue
            if diff < 0:
                pos = ctx.positions.get(sym)
                if pos is None or pos.pending_exit:
                    actions[sym] = "EXIT_ALREADY_PENDING"
                elif target <= 0.0:
                    sells.append(Intent(sym, "SELL", "EXIT", note="TARGET_ZERO"))
                    actions[sym] = "EXIT"
                else:
                    qty = floor_qty(Decimal(repr(-diff * equity / pos.mark)))
                    sells.append(Intent(sym, "SELL", "TRIM", qty=qty, note="TARGET_LOWER"))
                    actions[sym] = "TRIM"
            else:
                if sym in ctx.pending_entries:
                    actions[sym] = "ENTRY_ALREADY_PENDING"
                elif self.completed_round_trips(sym, year) >= self.cap:
                    actions[sym], blocked[sym] = "BLOCKED_ROUND_TRIP_CAP", True
                    self.blocked.append({"day": ctx.day, "symbol": sym, "year": year,
                                         "target_weight": target, "executed_weight": current[sym],
                                         "shortfall": diff,
                                         "completed_round_trips": self.completed_round_trips(sym, year)})
                else:
                    notional = None if target >= 1.0 - 1e-12 else diff * equity
                    buys.append(Intent(sym, "BUY", "ENTRY", notional=notional, note="TARGET_HIGHER"))
                    actions[sym] = "BUY"
        row: dict[str, Any] = {"day": ctx.day, "equity_asof": equity, "monday": True}
        for sym, tag in ((BTC, "btc"), (ETH, "eth")):
            row[f"target_{tag}"] = float(decision.weights.get(sym, 0.0))
            row[f"executed_before_{tag}"] = current[sym]
            row[f"action_{tag}"] = actions[sym]
            row[f"blocked_{tag}"] = blocked[sym]
            row[f"round_trips_{tag}_year"] = self.completed_round_trips(sym, year)
        row["target_cash"] = max(0.0, 1.0 - sum(float(v) for v in decision.weights.values()))
        row["n_intents"] = len(sells) + len(buys)
        row.update(decision.info)
        self.decisions.append(row)
        return [*sells, *buys]


# --------------------------------------------------------------------------- candidate signals
@dataclass(frozen=True)
class SignalTables:
    """Day-indexed arrays used by the candidate signals (all strictly as-of the decision day)."""

    first_day: int
    p_down_tb2: F64
    p_down_tb3: F64
    tau_tb2: F64
    tau_tb3: F64
    rel_pred: F64
    btc_sigma_daily: F64     # index: day - sigma_d0
    sigma_d0: int

    @staticmethod
    def from_forecasts(forecasts: pd.DataFrame, btc_sigma_daily: F64, sigma_d0: int) -> SignalTables:
        frame = forecasts.sort_values("day")
        days = frame["day"].to_numpy(np.int64)
        if not np.array_equal(days, np.arange(days[0], days[0] + len(days))):
            raise RuntimeError("forecast calendar must be contiguous")
        arr = {c: frame[c].to_numpy(np.float64) for c in
               ("p_down_tb2", "p_down_tb3", "tau_tb2", "tau_tb3", "rel_pred")}
        return SignalTables(int(days[0]), arr["p_down_tb2"], arr["p_down_tb3"], arr["tau_tb2"],
                            arr["tau_tb3"], arr["rel_pred"], btc_sigma_daily, sigma_d0)

    def at(self, name: str, day: int) -> float:
        idx = day - self.first_day
        arr: F64 = getattr(self, name)
        return float(arr[idx]) if 0 <= idx < len(arr) else float("nan")

    def sigma(self, day: int) -> float:
        idx = day - self.sigma_d0
        return float(self.btc_sigma_daily[idx]) if 0 <= idx < len(self.btc_sigma_daily) else float("nan")


def candidate_signal(candidate: str, tables: SignalTables) -> Signal:
    """The registered TB1-TB6 decision rules."""
    if candidate not in ("TB1", "TB2", "TB3", "TB4", "TB5", "TB6"):
        raise ValueError(f"unknown Track B candidate {candidate}")

    def signal(ctx: Context) -> Decision:
        day = ctx.day
        info: dict[str, Any] = {"candidate": candidate}
        if candidate in ("TB1", "TB6"):
            weight, why = vol_target_weight(ctx.btc_above_ma200, tables.sigma(day))
            sigma = tables.sigma(day)
            info.update(above_ma200=ctx.btc_above_ma200, sigma_ann=sigma * math.sqrt(ANNUALISE)
                        if math.isfinite(sigma) else float("nan"), vol_status=why,
                        risk_on=weight > 0.0, vol_weight=weight)
        else:
            which = "tb2" if candidate in ("TB2", "TB4") else "tb3"
            p, tau = tables.at(f"p_down_{which}", day), tables.at(f"tau_{which}", day)
            on = down_rule_allows_risk(p, tau)
            weight = 1.0 if on else 0.0
            info.update(p_down=p, tau=tau, risk_on=on,
                        score_status="OK" if math.isfinite(p) else "NO_SCORE_CASH")
        asset = BTC
        if candidate in ("TB4", "TB5", "TB6"):
            rel = tables.at("rel_pred", day)
            asset = rel_asset(rel)
            info.update(rel_pred=rel, rel_missing=not math.isfinite(rel))
        info["risky_asset"] = asset if weight > 0 else "CASH"
        return Decision({asset: weight} if weight > 0 else {}, info)

    return signal


def reference_trend_signal(ctx: Context) -> Decision:
    """BTC-TREND expressed as a target-weight signal (T141 benchmark identity)."""
    on = ctx.btc_above_ma200 is True
    return Decision({BTC: 1.0} if on else {}, {"risk_on": on})


@dataclass(frozen=True)
class TimingPool:
    rate: float
    pool: tuple[tuple[str, float], ...]


def timing_pool_from_decisions(decisions: pd.DataFrame) -> TimingPool:
    """Rate = share of Mondays with a risky target; pool = the empirical (asset, weight) targets."""
    risky = decisions[(decisions["target_btc"] > 0) | (decisions["target_eth"] > 0)]
    pool: list[tuple[str, float]] = []
    for _, r in risky.iterrows():
        if r["target_eth"] > 0:
            pool.append((ETH, float(r["target_eth"])))
        else:
            pool.append((BTC, float(r["target_btc"])))
    return TimingPool(len(risky) / max(len(decisions), 1), tuple(pool))


def random_timing_signal(timing: TimingPool, rng: np.random.Generator) -> Signal:
    """P4b RANDOM-TIMING convention: draw u then a pool member every Monday; act when u < rate."""

    def signal(ctx: Context) -> Decision:
        u = float(rng.random())
        pick = int(rng.choice(len(timing.pool))) if timing.pool else -1
        if u >= timing.rate or pick < 0:
            return Decision({}, {"risk_on": False})
        asset, weight = timing.pool[pick]
        return Decision({asset: weight}, {"risk_on": True, "risky_asset": asset})

    return signal


# --------------------------------------------------------------------------- world and runs
@dataclass(frozen=True)
class World:
    cfg: Config
    market: MK.Market
    btc: dict[str, Any]
    btc_sigma_daily: F64
    data_ids: dict[str, str]


def build_world(cfg: Config | None = None, layout: Layout | None = None,
                series: dict[str, MK.MarketSeries] | None = None) -> World:
    cfg = cfg or Config()
    layout = layout or Layout(Path("data/research"))
    cap_slot = (cfg.last_day + 1) * 24
    if series is None:
        series = {}
        for sym, pre in ((BTC, 260), (ETH, 10)):
            loaded = MK.load_market_series(layout, sym, cap_slot, (cfg.first_day - pre) * 24)
            if loaded is None:
                raise RuntimeError(f"{sym} hourly candles are unavailable")
            series[sym] = loaded
    market = MK.Market(series, cfg.first_day, cfg.last_day + 1, cfg.stale_gap_hours,
                       cfg.liq_lookback_days, cfg.liq_min_bars)
    btc = MK.btc_moving_averages(market, cfg.first_day, cfg.last_day + 1)
    sigma = panel.rolling_sigma(btc["price"], panel.SIGMA_DAYS)
    return World(cfg, market, btc, np.asarray(sigma, dtype=np.float64), {})


def run_policy(world: World, policy: Any, planned_exposure_source: dict[int, float] | None = None
               ) -> SimResult:
    sim = Simulator(world.market, world.cfg, policy, {}, world.btc, [],
                    planned_exposure_source=planned_exposure_source)
    if hasattr(policy, "bind"):
        policy.bind(sim.ledger)
    return sim.run()


# --------------------------------------------------------------------------- accounting
class IntegrityError(RuntimeError):
    """A simulator or accounting invariant failed; the run is invalid."""


def round_trips_from_fills(fills: list[Fill]) -> dict[str, Any]:
    """Entries, full exits and completed round trips derived from executed fills only."""
    entries: Counter[tuple[str, int]] = Counter()
    trips: Counter[tuple[str, int]] = Counter()
    for f in fills:
        year = year_of_day(f.actual_slot // 24)
        if f.side == "BUY" and f.holdings_before == 0:
            entries[(f.symbol, year)] += 1
        elif f.side == "SELL" and f.holdings_after == 0:
            trips[(f.symbol, year)] += 1
    return {"entries": entries, "round_trips": trips}


def replay_accounting(world: World, result: SimResult, mondays_only: bool = False) -> dict[str, Any]:
    """V3: replay the executed fills day by day and rebuild cash, holdings and equity.

    ``mondays_only`` additionally requires every order to originate on a Monday decision day
    (true for the target-weight policy; BH-BTC legitimately buys on the first calendar day)."""
    ledger, market, cfg = result.ledger, world.market, world.cfg
    days = result.days
    fills = ledger.fills
    n = len(days)
    cash = np.zeros(n)
    value = {sym: np.zeros(n) for sym in ASSETS}
    held: dict[str, Decimal] = {}
    cash_dec = ledger.initial
    k = 0
    max_rel = 0.0
    for i, day_np in enumerate(days):
        day = int(day_np)
        while k < len(fills) and fills[k].actual_slot <= day * 24:
            cash_dec, held[fills[k].symbol] = fills[k].cash_after, fills[k].holdings_after
            k += 1
        if cash_dec < 0 or any(q < 0 for q in held.values()):
            raise IntegrityError(f"negative cash or holdings on day {day}")
        total = float(cash_dec)
        cash[i] = float(cash_dec)
        for sym in sorted(held):
            if held[sym] == 0:
                continue
            if sym not in ASSETS:
                raise IntegrityError(f"unexpected holding {sym}")
            mark = market.asof(sym, day)
            if mark is None:
                raise IntegrityError(f"{sym} held without a mark on day {day}")
            v = float(held[sym]) * mark[0]
            value[sym][i] = v
            total += v
        reported = float(result.equity["a"][i])
        max_rel = max(max_rel, abs(total - reported) / max(1.0, abs(reported)))
        if max_rel > 1e-9:
            raise IntegrityError(f"replayed equity differs from the reported equity on day {day}")
    if not (np.array_equal(result.equity["a"], result.equity["b"])
            and np.array_equal(result.equity["a"], result.equity["c"])):
        raise IntegrityError("BTC/ETH equity must be identical in all terminal scenarios")
    if result.stranded:
        raise IntegrityError("BTC/ETH positions must never be stranded")
    rec = ledger.reconcile()
    if not rec["reconciled"]:
        raise IntegrityError("ledger did not reconcile from the fill list")
    slip = Decimal(cfg.slippage_bps) / Decimal(10_000)
    rate = cfg.schedule.rates(Decimal(0), cfg.fee_side)
    fee_total = Decimal(0)
    for f in fills:
        if f.symbol not in ASSETS:
            raise IntegrityError(f"fill for unexpected symbol {f.symbol}")
        if f.actual_slot < f.intended_slot or (f.intended_slot - 1) % 24 != 0:
            raise IntegrityError("fill executed before its causal slot")
        decision_day = (f.intended_slot - 1) // 24
        if mondays_only and (decision_day + 3) % 7 != 0:
            raise IntegrityError(f"order created on a non-Monday decision day {decision_day}")
        s = market.series[f.symbol]
        idx = int(np.searchsorted(s.hours, f.actual_slot))
        if idx >= len(s.hours) or int(s.hours[idx]) != f.actual_slot:
            raise IntegrityError("fill without a bar at its execution slot")
        mid = Decimal(repr(float(s.open[idx])))
        if f.mid_price != mid:
            raise IntegrityError("fill mid price is not the execution-bar open")
        mult = 1 if f.side == "BUY" else (2 if "GAP_DEFERRED" in f.notes else 1)
        expected = mid * (1 + slip) if f.side == "BUY" else mid * (1 - slip * mult)
        if abs(f.price - expected) > Decimal("1e-12") * expected:
            raise IntegrityError("slippage differs from the configured basis points")
        gross = f.qty * f.price
        if abs(f.fee - gross * rate) > Decimal("1e-12") * max(Decimal(1), gross):
            raise IntegrityError("fee differs from the configured taker rate")
        fee_total += f.fee
    if fee_total != ledger.fees_paid:
        raise IntegrityError("fees were not deducted exactly once")
    equity = np.asarray(result.equity["a"], dtype=np.float64)
    safe = np.where(equity > 0, equity, np.nan)
    return {"cash": cash, "btc_value": value[BTC], "eth_value": value[ETH], "equity": equity,
            "btc_share": value[BTC] / safe, "eth_share": value[ETH] / safe, "cash_share": cash / safe,
            "max_relative_equity_error": max_rel, "fills": len(fills),
            "total_exposure_matches_simulator": bool(np.allclose(
                (value[BTC] + value[ETH]) / safe, result.exposure, rtol=0, atol=1e-9))}


def fills_frame(name: str, result: SimResult) -> pd.DataFrame:
    rows = [{"run": name, "fill_id": f.fill_id, "order_id": f.order_id, "symbol": f.symbol,
             "side": f.side, "intended_slot": f.intended_slot, "actual_slot": f.actual_slot,
             "day": f.actual_slot // 24, "qty": str(f.qty), "price": str(f.price),
             "mid_price": str(f.mid_price), "fee": str(f.fee), "gross": float(f.gross),
             "cash_after": str(f.cash_after), "holdings_after": str(f.holdings_after),
             "notes": f.notes} for f in result.ledger.fills]
    columns = ["run", "fill_id", "order_id", "symbol", "side", "intended_slot", "actual_slot", "day",
               "qty", "price", "mid_price", "fee", "gross", "cash_after", "holdings_after", "notes"]
    return pd.DataFrame(rows, columns=columns)
