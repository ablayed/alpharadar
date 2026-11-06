"""T131, T132, T139, T141 and the target-weight engine units."""
from __future__ import annotations

import math
from decimal import Decimal

from collections import Counter

import numpy as np
import pytest

from src.research.economics import policies as PO
from src.research.economics.config import Config
from src.research.p5b import engine as E

from _p5b_helpers import (context, day_of, flat, ledger_with_round_trips, wave,
                           world as synthetic_world)

MONDAY_2023 = day_of(2023, 1, 2)
assert (MONDAY_2023 + 3) % 7 == 0


def fixed(weights: dict[str, float]) -> E.Signal:
    return lambda ctx: E.Decision(dict(weights), {})


# ----------------------------------------------------------------------------- T131
def test_t131_band_20pp_no_trade_30pp_trade() -> None:
    policy = E.TargetWeightPolicy("T", fixed({E.BTC: 1.0}))
    assert policy.decide(context(MONDAY_2023, {E.BTC: 0.80})) == []       # 20 pp: no trade
    assert policy.decide(context(MONDAY_2023, {E.BTC: 0.90})) == []       # price drift
    intents = policy.decide(context(MONDAY_2023, {E.BTC: 0.70}))          # 30 pp: buy
    assert [(i.symbol, i.side) for i in intents] == [(E.BTC, "BUY")]


def test_t131_exact_25pp_trades_and_reductions_use_trim_or_exit() -> None:
    policy = E.TargetWeightPolicy("T", fixed({E.BTC: 1.0}))
    assert len(policy.decide(context(MONDAY_2023, {E.BTC: 0.75}))) == 1   # at least 25 pp
    trim = E.TargetWeightPolicy("T", fixed({E.BTC: 0.5})).decide(context(MONDAY_2023, {E.BTC: 1.0}))
    assert [(i.side, i.kind) for i in trim] == [("SELL", "TRIM")]
    exit_ = E.TargetWeightPolicy("T", fixed({})).decide(context(MONDAY_2023, {E.BTC: 0.95}))
    assert [(i.side, i.kind) for i in exit_] == [("SELL", "EXIT")]
    assert E.TargetWeightPolicy("T", fixed({E.BTC: 0.5})).decide(context(MONDAY_2023, {E.BTC: 0.7})) == []


def test_t131_single_snapshot_for_rotation_and_non_monday() -> None:
    policy = E.TargetWeightPolicy("T", fixed({E.ETH: 1.0}))
    intents = policy.decide(context(MONDAY_2023, {E.BTC: 1.0}))
    assert [(i.symbol, i.side) for i in intents] == [(E.BTC, "SELL"), (E.ETH, "BUY")]
    assert policy.decide(context(MONDAY_2023 + 1, {E.BTC: 1.0}, monday=False)) == []


def test_t131_underfunded_buy_is_skipped_by_the_simulator() -> None:
    w = synthetic_world(MONDAY_2023, MONDAY_2023 + 28, flat(100.0), flat(50.0), capital=5)
    result = E.run_policy(w, E.TargetWeightPolicy("T", fixed({E.BTC: 1.0})))
    assert len(result.ledger.fills) == 0                  # 5 USDT is below the 10 USDT minimum
    assert any(e["type"] == "SKIPPED" for e in result.events)
    funded = synthetic_world(MONDAY_2023, MONDAY_2023 + 28, flat(100.0), flat(50.0))
    assert len(E.run_policy(funded, E.TargetWeightPolicy("T", fixed({E.BTC: 1.0}))).ledger.fills) == 1


# ----------------------------------------------------------------------------- T132
def test_t132_cap_blocks_13th_entry_but_not_exits_and_partial_exits_do_not_count() -> None:
    ledger = ledger_with_round_trips(E.BTC, 12, 2023)
    policy = E.TargetWeightPolicy("T", fixed({E.BTC: 1.0}))
    policy.bind(ledger)
    ctx = context(day_of(2023, 12, 4), {})
    assert policy.decide(ctx) == []                     # 13th exposure-increasing entry blocked
    assert policy.completed_round_trips(E.BTC, 2023) == 12
    assert policy.blocked and policy.blocked[0]["shortfall"] == pytest.approx(1.0)
    assert policy.decisions[-1]["action_btc"] == "BLOCKED_ROUND_TRIP_CAP"
    flat_policy = E.TargetWeightPolicy("T2", fixed({}))
    flat_policy.bind(ledger)
    exits = flat_policy.decide(context(day_of(2023, 12, 4), {E.BTC: 1.0}))
    assert [(i.side, i.kind) for i in exits] == [("SELL", "EXIT")]   # exits stay permitted
    assert policy.decide(context(day_of(2024, 1, 1) + 0, {})) != []  # year rollover resets the count
    other = E.TargetWeightPolicy("T3", fixed({E.ETH: 1.0}))
    other.bind(ledger)
    assert len(other.decide(context(day_of(2023, 12, 4), {}))) == 1   # the cap is per asset


def test_t132_partial_exit_is_not_a_completed_round_trip() -> None:
    ledger = ledger_with_round_trips(E.BTC, 11, 2023, partial_exit=True)
    policy = E.TargetWeightPolicy("T", fixed({E.BTC: 1.0}))
    policy.bind(ledger)
    policy.decide(context(day_of(2023, 12, 4), {E.BTC: 1.0}))
    assert policy.completed_round_trips(E.BTC, 2023) == 11
    assert policy.entries[E.BTC][2023] == 12


def test_t132_simulated_weekly_flipping_hits_the_cap_and_resets_next_year() -> None:
    last = day_of(2024, 2, 26)
    w = synthetic_world(MONDAY_2023, last, flat(100.0), flat(50.0))

    def flip(ctx):  # type: ignore[no-untyped-def]
        on = ((ctx.day - MONDAY_2023) // 7) % 2 == 0
        return E.Decision({E.BTC: 1.0} if on else {}, {})

    policy = E.TargetWeightPolicy("FLIP", flip)
    result = E.run_policy(w, policy)
    counts = E.round_trips_from_fills(result.ledger.fills)["round_trips"]
    assert counts[(E.BTC, 2023)] == 12
    assert counts[(E.BTC, 2024)] >= 1
    assert policy.blocked and all(b["year"] == 2023 for b in policy.blocked)
    assert +counts == +Counter({(s, y): n for s in E.ASSETS for y, n in policy.round_trips[s].items()})
    assert E.replay_accounting(w, result, mondays_only=True)["max_relative_equity_error"] < 1e-9


# ----------------------------------------------------------------------------- T139
def test_t139_rotation_with_fees_and_partial_sell_never_overspends_cash() -> None:
    rotate = MONDAY_2023 + 14
    w = synthetic_world(MONDAY_2023, MONDAY_2023 + 40, flat(100.0), flat(50.0),
                        btc_kwargs={"low_qv_slots": (rotate * 24, (rotate + 2) * 24), "low_qv": 2000.0})

    def sig(ctx):  # type: ignore[no-untyped-def]
        return E.Decision({E.BTC: 1.0} if ctx.day < rotate else {E.ETH: 1.0}, {})

    policy = E.TargetWeightPolicy("ROT", sig)
    result = E.run_policy(w, policy)
    replay = E.replay_accounting(w, result, mondays_only=True)
    fills = result.ledger.fills
    sells = [f for f in fills if f.side == "SELL" and f.symbol == E.BTC]
    eth_buys = [f for f in fills if f.side == "BUY" and f.symbol == E.ETH]
    assert sells and eth_buys
    assert all(f.fee > 0 and f.cash_after >= 0 for f in fills)
    types = {e["type"] for e in result.events}
    assert "PARTIAL_FILL" in types                       # the capped sell is partial
    spent = sum((f.qty * f.price + f.fee for f in eth_buys), Decimal(0))
    funded = sum((f.qty * f.price - f.fee for f in sells), Decimal(0))
    cash_before = sells[0].cash_before
    assert spent <= cash_before + funded               # buys never exceed actual available cash
    day_after = int(rotate - w.cfg.first_day) + 1
    assert replay["btc_value"][day_after] > 0           # target (all ETH) is not assumed filled
    assert min(replay["cash"]) >= 0
    assert result.ledger.reconcile()["reconciled"]


# ----------------------------------------------------------------------------- T141
def test_t141_trend_target_weights_reproduce_the_reference_policy() -> None:
    first, last = day_of(2023, 1, 2), day_of(2023, 12, 25)
    w = synthetic_world(first, last, wave(100.0, 30.0, 150.0), wave(50.0, 10.0, 90.0))
    ref = E.run_policy(w, PO.build_policy("BTC-TREND", Config(first_day=first, last_day=last)))
    mine_policy = E.TargetWeightPolicy("TREND-REF", E.reference_trend_signal)
    mine = E.run_policy(w, mine_policy)
    assert len(ref.ledger.fills) >= 2
    assert np.array_equal(ref.equity["b"], mine.equity["b"])
    key = lambda r: [(f.symbol, f.side, f.actual_slot, f.qty, f.price, f.fee) for f in r.ledger.fills]  # noqa: E731
    assert key(ref) == key(mine)


# ----------------------------------------------------------------------------- units
def test_vol_target_weight_cases() -> None:
    assert E.vol_target_weight(True, 0.6 / math.sqrt(365) / 2)[0] == 1.0       # capped at one
    weight, why = E.vol_target_weight(True, 1.2 / math.sqrt(365))
    assert weight == pytest.approx(0.5) and why == "VOL_TARGET"
    assert E.vol_target_weight(False, 0.02)[0] == 0.0 and E.vol_target_weight(None, 0.02)[0] == 0.0
    assert E.vol_target_weight(True, float("nan")) == (0.0, "VOLATILITY_UNAVAILABLE_CASH")
    assert E.vol_target_weight(True, float("inf"))[0] == 0.0
    weight0, why0 = E.vol_target_weight(True, 0.0)
    assert weight0 == 1.0 and math.isfinite(weight0) and "ZERO" in why0


def test_rel_switch_and_down_rule_edges() -> None:
    assert E.rel_asset(0.0380001) == E.ETH
    assert E.rel_asset(0.038) == E.BTC                  # strictly greater
    assert E.rel_asset(float("nan")) == E.BTC           # missing input -> BTC
    assert E.down_rule_allows_risk(0.2, 0.3)
    assert not E.down_rule_allows_risk(0.3, 0.3)        # equality belongs to cash
    assert not E.down_rule_allows_risk(float("nan"), 0.3)


def test_replay_accounting_detects_a_tampered_ledger() -> None:
    w = synthetic_world(MONDAY_2023, MONDAY_2023 + 21, flat(100.0), flat(50.0))
    result = E.run_policy(w, E.TargetWeightPolicy("T", fixed({E.BTC: 1.0})))
    assert E.replay_accounting(w, result, mondays_only=True)["fills"] >= 1
    result.equity["a"][5] += 5.0
    with pytest.raises(E.IntegrityError):
        E.replay_accounting(w, result)
