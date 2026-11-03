"""Policies of P4b. Each ``decide`` is a function of the decision-time ``Context`` only (as-of
marks, as-of signals, the policy's own state); nothing here can see a future price."""
from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import Any

import numpy as np

from .config import Config
from .ledger import floor_qty
from .sim import Context, Intent, SignalDay

Picker = Callable[[Context, SignalDay], list[str]]
RETRO_LABEL = "RETROSPECTIVE_DIAGNOSTIC_NOT_IMPLEMENTABLE"
TRADE_BAND = 0.005  # basket: ignore deltas below 0.5% of equity


def b3_picker(calibrated: bool) -> Picker:
    def pick(ctx: Context, sig: SignalDay) -> list[str]:
        score = sig.score_cal if calibrated else sig.score_raw
        sel = sig.sel_cal if calibrated else sig.sel_raw
        order = np.argsort(-score, kind="stable")
        return [sig.symbols[i] for i in order if sel[i]]
    return pick


def mom_picker(k: int) -> Picker:
    def pick(ctx: Context, sig: SignalDay) -> list[str]:
        ok = np.nonzero(~np.isnan(sig.r28))[0]
        order = ok[np.argsort(-sig.r28[ok], kind="stable")][:k]
        return [sig.symbols[i] for i in order]
    return pick


class WeeklyHold:
    """Every Monday buy the picker's names into free slots (equal weight, at most K positions, at
    most ``max_weight`` of equity each); exit each position at the first execution after
    ``hold_days``. No stops, no pyramiding, only owned coins are sold, a held coin is not re-bought."""

    def __init__(self, name: str, picker: Picker, cfg: Config) -> None:
        self.name, self.pick, self.cfg = name, picker, cfg
        self.weight = min(1.0 / cfg.k, float(cfg.max_weight))

    def exits(self, ctx: Context) -> list[Intent]:
        return [Intent(sym, "SELL", "EXIT", note="HOLD_PERIOD_ELAPSED")
                for sym, p in ctx.positions.items()
                if not p.pending_exit and ctx.day - p.entry_day >= self.cfg.hold_days]

    def free_slots(self, ctx: Context, exiting: set[str]) -> int:
        staying = sum(1 for s, p in ctx.positions.items() if s not in exiting and not p.pending_exit)
        return self.cfg.k - staying - len(ctx.pending_entries)

    def decide(self, ctx: Context) -> list[Intent]:
        out = self.exits(ctx)
        if not (ctx.monday and ctx.signal is not None):
            return out
        exiting = {i.symbol for i in out}
        slots = self.free_slots(ctx, exiting)
        if slots <= 0:
            return out
        blocked = set(ctx.positions) | set(ctx.pending_entries)
        picks = [s for s in self.pick(ctx, ctx.signal) if s not in blocked][:slots]
        out += [Intent(s, "BUY", "ENTRY", notional=ctx.equity * self.weight, note="SELECTED")
                for s in picks]
        return out


class RandomSameDate(WeeklyHold):
    """P-B3's decision dates and per-date pick counts; coins drawn at random from the eligible set."""

    def __init__(self, name: str, counts: dict[int, int], cfg: Config, rng: np.random.Generator) -> None:
        super().__init__(name, lambda c, s: [], cfg)
        self.counts, self.rng = counts, rng

    def decide(self, ctx: Context) -> list[Intent]:
        out = self.exits(ctx)
        n = self.counts.get(ctx.day, 0)
        if not (ctx.monday and ctx.signal is not None and n > 0):
            return out
        slots = self.free_slots(ctx, {i.symbol for i in out})
        blocked = set(ctx.positions) | set(ctx.pending_entries)
        pool = [s for s in ctx.signal.symbols if s not in blocked]
        take = min(n, slots, len(pool))
        if take <= 0:
            return out
        chosen = self.rng.choice(len(pool), size=take, replace=False)
        out += [Intent(pool[int(j)], "BUY", "ENTRY", notional=ctx.equity * self.weight, note="RANDOM")
                for j in chosen]
        return out


class RandomTiming(RandomSameDate):
    """Random Mondays at P-B3's share of Mondays with a call; counts from P-B3's empirical
    distribution; random coins. Tests timing plus selection."""

    def __init__(self, name: str, rate: float, count_pool: list[int], cfg: Config,
                 rng: np.random.Generator) -> None:
        super().__init__(name, {}, cfg, rng)
        self.rate, self.pool = rate, count_pool

    def decide(self, ctx: Context) -> list[Intent]:
        out = self.exits(ctx)
        if not (ctx.monday and ctx.signal is not None):
            return out
        u = self.rng.random()
        n = int(self.rng.choice(self.pool)) if self.pool else 0
        if u >= self.rate or n <= 0:
            return out
        slots = self.free_slots(ctx, {i.symbol for i in out})
        blocked = set(ctx.positions) | set(ctx.pending_entries)
        pool = [s for s in ctx.signal.symbols if s not in blocked]
        take = min(n, slots, len(pool))
        if take <= 0:
            return out
        chosen = self.rng.choice(len(pool), size=take, replace=False)
        out += [Intent(pool[int(j)], "BUY", "ENTRY", notional=ctx.equity * self.weight, note="RANDOM")
                for j in chosen]
        return out


class BuyHoldBTC:
    name = "BH-BTC"

    def __init__(self, cfg: Config, weight: float = 1.0, name: str = "BH-BTC") -> None:
        self.cfg, self.weight, self.name = cfg, weight, name
        self.done = False

    def decide(self, ctx: Context) -> list[Intent]:
        if self.done:
            return []
        self.done = True
        notional = None if self.weight >= 1.0 else ctx.equity * self.weight
        return [Intent("BTCUSDT", "BUY", "ENTRY", notional=notional, note="BUY_AND_HOLD")]


class BtcSwitch:
    """Hold BTC when the as-of regime flag is True at the Monday decision, otherwise cash."""

    def __init__(self, name: str, flag: Callable[[Context], bool | None]) -> None:
        self.name, self.flag = name, flag

    def decide(self, ctx: Context) -> list[Intent]:
        if not ctx.monday:
            return []
        on = bool(self.flag(ctx))
        held = "BTCUSDT" in ctx.positions or "BTCUSDT" in ctx.pending_entries
        if on and not held:
            return [Intent("BTCUSDT", "BUY", "ENTRY", notional=None, note="REGIME_ON")]
        pos = ctx.positions.get("BTCUSDT")
        if not on and pos is not None and not pos.pending_exit:
            return [Intent("BTCUSDT", "SELL", "EXIT", note="REGIME_OFF")]
        return []


def btc_trend(cfg: Config) -> BtcSwitch:
    return BtcSwitch("BTC-TREND", lambda c: c.btc_above_ma200)


def btc_50_200(cfg: Config) -> BtcSwitch:
    return BtcSwitch("BTC-50/200", lambda c: c.btc_ma50_above_ma200)


class ExpoMatchCausal:
    """BTC at P-B3's target exposure known at each decision (its intended invested share after that
    Monday's orders). Uses ``planned_exposure_source[day]`` only."""

    name = "EXPO-MATCH-CAUSAL"

    def __init__(self, cfg: Config) -> None:
        self.band = float(cfg.band)

    def decide(self, ctx: Context) -> list[Intent]:
        src = ctx.planned_exposure_source
        if not ctx.monday or src is None or ctx.day not in src:
            return []
        target = min(1.0, max(0.0, src[ctx.day])) * ctx.equity
        pos = ctx.positions.get("BTCUSDT")
        current = (pos.qty * pos.mark) if pos else 0.0
        delta = target - current
        if abs(delta) < self.band * ctx.equity:
            return []
        if delta > 0:
            if "BTCUSDT" in ctx.pending_entries:
                return []
            return [Intent("BTCUSDT", "BUY", "ENTRY", notional=delta, note="EXPOSURE_UP")]
        if pos is None or pos.pending_exit:
            return []
        qty = floor_qty(Decimal(repr(-delta / pos.mark)))
        return [Intent("BTCUSDT", "SELL", "TRIM", qty=qty, note="EXPOSURE_DOWN")]


class BasketMonthly:
    """Equal-weight basket of the top-N eligible coins by as-of 30-day quote volume, rebalanced on
    the first decision of each month; turnover is charged because every trade is a priced fill."""

    name = "BH-BASKET"

    def __init__(self, cfg: Config) -> None:
        self.n, self.started = cfg.basket_n, False

    def decide(self, ctx: Context) -> list[Intent]:
        first = not self.started
        if not (first or ctx.month_first) or ctx.signal is None:
            return []
        self.started = True
        sig = ctx.signal
        ok = np.nonzero(~np.isnan(sig.qv30))[0]
        top = [sig.symbols[i] for i in ok[np.argsort(-sig.qv30[ok], kind="stable")][: self.n]]
        if not top:
            return []
        target_value = ctx.equity / len(top)
        out: list[Intent] = []
        expected_sells = 0.0
        for sym, p in ctx.positions.items():
            if p.pending_exit:
                continue
            value = p.qty * p.mark
            if sym not in top:
                out.append(Intent(sym, "SELL", "EXIT", note="LEFT_BASKET"))
                expected_sells += value
            elif value - target_value >= TRADE_BAND * ctx.equity:
                qty = floor_qty(Decimal(repr((value - target_value) / p.mark)))
                out.append(Intent(sym, "SELL", "TRIM", qty=qty, note="OVERWEIGHT"))
                expected_sells += value - target_value
        deficits: list[tuple[str, float]] = []
        for sym in top:
            held = ctx.positions.get(sym)
            value = held.qty * held.mark if held else 0.0
            if sym in ctx.pending_entries:
                continue
            if target_value - value >= TRADE_BAND * ctx.equity:
                deficits.append((sym, target_value - value))
        total = sum(v for _, v in deficits)
        avail = ctx.available + 0.98 * expected_sells
        scale = min(1.0, avail / total) if total > 0 else 1.0
        out += [Intent(s, "BUY", "ENTRY", notional=v * scale, note="BASKET_TARGET") for s, v in deficits]
        return out


def build_policy(name: str, cfg: Config, **kw: Any) -> Any:
    if name == "P-B3":
        return WeeklyHold("P-B3", b3_picker(True), cfg)
    if name == "P-B3-raw":
        return WeeklyHold("P-B3-raw", b3_picker(False), cfg)
    if name == "MOM":
        return WeeklyHold("MOM", mom_picker(cfg.k), cfg)
    if name == "BH-BTC":
        return BuyHoldBTC(cfg)
    if name == "BH-BASKET":
        return BasketMonthly(cfg)
    if name == "BTC-TREND":
        return btc_trend(cfg)
    if name == "BTC-50/200":
        return btc_50_200(cfg)
    if name == "EXPO-MATCH-CAUSAL":
        return ExpoMatchCausal(cfg)
    if name == "EXPO-MATCH-RETRO":
        return BuyHoldBTC(cfg, weight=kw["weight"], name="EXPO-MATCH-RETRO")
    raise ValueError(f"unknown policy {name}")
