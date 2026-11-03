"""P4b tests T81-T101. Synthetic fixtures only (no network); the data checks skip without data."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.research.economics import config as C
from src.research.economics import gate as G
from src.research.economics import market as MK
from src.research.economics import policies as PO
from src.research.economics import signals as SG
from src.research.economics import stats as ST
from src.research.economics.ledger import InvariantViolation, Ledger, floor_qty
from src.research.economics.sim import Context, Intent, SignalDay, SimResult, Simulator
from src.research.history import usage, valuation
from src.research.validation import folds as F
from src.research.validation import holdout as H

ROOT = Path(__file__).resolve().parents[2]
D0 = 19000


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------

def series(sym: str, price: Callable[[int], float] | float = 100.0, qv: float | Callable[[int], float] = 1e6,
           missing: Callable[[int], bool] | None = None, days: tuple[int, int] = (D0 - 10, D0 + 40),
           end_slot: int | None = None, open_shift: float = 1.0) -> MK.MarketSeries:
    """Hourly bars; open = close = the day's level (open_shift scales the open)."""
    slots = np.arange(days[0] * 24, days[1] * 24, dtype=np.int64)
    keep = np.ones(len(slots), dtype=bool)
    if missing is not None:
        keep &= np.array([not missing(int(s)) for s in slots])
    if end_slot is not None:
        keep &= slots <= end_slot
    hours = slots[keep]
    level = np.array([price(int(s) // 24) if callable(price) else price for s in hours], dtype=float)
    vol = np.array([qv(int(s)) if callable(qv) else qv for s in hours], dtype=float)
    return MK.MarketSeries(sym, hours, level * open_shift, level, vol)


def cfg_test(**kw: Any) -> C.Config:
    base: dict[str, Any] = {"first_day": D0, "last_day": D0 + 20, "capital": 1000}
    base.update(kw)
    return C.Config(**base)


class Script:
    def __init__(self, plan: dict[int, list[Intent]], name: str = "SCRIPT") -> None:
        self.plan, self.name = plan, name

    def decide(self, ctx: Context) -> list[Intent]:
        return list(self.plan.get(ctx.day, []))


def run(series_list: list[MK.MarketSeries], policy: Any, cfg: C.Config,
        signals: dict[int, SignalDay] | None = None, events: list[dict[str, Any]] | None = None,
        btc: dict[str, Any] | None = None, pe: dict[int, float] | None = None) -> SimResult:
    market = MK.Market({s.symbol: s for s in series_list}, cfg.first_day, cfg.last_day + 1,
                       cfg.stale_gap_hours, cfg.liq_lookback_days, cfg.liq_min_bars)
    return Simulator(market, cfg, policy, signals or {}, btc, events, pe).run()


def buy(sym: str, notional: float | None = None, kind: str = "ENTRY") -> Intent:
    return Intent(sym, "BUY", kind, notional=notional)


def sell(sym: str, qty: Decimal | None = None, kind: str = "EXIT") -> Intent:
    return Intent(sym, "SELL", kind, qty=qty)


def hand_buy(notional: str, open_: str, slip_bps: int, rate: str) -> tuple[Decimal, Decimal, Decimal]:
    price = Decimal(open_) * (1 + Decimal(slip_bps) / 10000)
    qty = floor_qty(Decimal(notional) / price)
    gross = qty * price
    return qty, price, gross * Decimal(rate)


# ---------------------------------------------------------------------------------------------
# T81 ledger
# ---------------------------------------------------------------------------------------------

def test_t81_hand_worked_ledger_buy_fee_mark_sell_fee_reconciles_exactly() -> None:
    led = Ledger(Decimal(1000), C.TAG)
    led.post(order_id=1, symbol="X", side="BUY", qty=Decimal(2), price=Decimal(100), mid_price=Decimal(100),
             fee=Decimal("1.6"), intended_slot=1, actual_slot=1)
    assert led.cash == Decimal("798.4") and led.holdings == {"X": Decimal(2)}
    assert led.equity({"X": Decimal(110)}) == Decimal("1018.4")
    led.post(order_id=2, symbol="X", side="SELL", qty=Decimal(2), price=Decimal(110), mid_price=Decimal(110),
             fee=Decimal("1.76"), intended_slot=2, actual_slot=2)
    assert led.cash == Decimal("1016.64") and led.holdings == {}
    assert led.fees_paid == Decimal("3.36") and led.equity({}) == Decimal("1016.64")
    rec = led.reconcile()
    assert rec["reconciled"] is True and rec["journal_debit"] == rec["journal_credit"]
    assert led.external_contributions == 0


def test_t81_invariants_cash_holdings_and_sale_limit() -> None:
    led = Ledger(Decimal(100), C.TAG)
    with pytest.raises(InvariantViolation):
        led.post(order_id=1, symbol="X", side="BUY", qty=Decimal(2), price=Decimal(100),
                 mid_price=Decimal(100), fee=Decimal(1), intended_slot=1, actual_slot=1)
    led.post(order_id=1, symbol="X", side="BUY", qty=Decimal(1), price=Decimal(90), mid_price=Decimal(90),
             fee=Decimal(1), intended_slot=1, actual_slot=1)
    with pytest.raises(InvariantViolation):
        led.post(order_id=2, symbol="X", side="SELL", qty=Decimal(2), price=Decimal(90),
                 mid_price=Decimal(90), fee=Decimal(1), intended_slot=2, actual_slot=2)
    with pytest.raises(InvariantViolation):
        led.post(order_id=3, symbol="X", side="SELL", qty=Decimal(1), price=Decimal(90),
                 mid_price=Decimal(90), fee=Decimal(1), intended_slot=2, actual_slot=2, unreserved=Decimal("0.5"))


def test_t81_simulated_buy_and_sell_match_plain_arithmetic() -> None:
    cfg = cfg_test()
    r = run([series("X")], Script({D0 + 1: [buy("X", 500)], D0 + 3: [sell("X")]}), cfg)
    qty, price, fee = hand_buy("500", "100", 15, "0.0080")
    b, s = r.ledger.fills
    assert (b.qty, b.price, b.fee) == (qty, price, fee) and b.actual_slot == (D0 + 1) * 24 + 1
    sp = Decimal(100) * (1 - Decimal("0.0015"))
    assert s.price == sp and s.qty == qty and s.fee == qty * sp * Decimal("0.0080")
    expected_cash = Decimal(1000) - qty * price - fee + qty * sp - s.fee
    assert r.ledger.cash == expected_cash and r.ledger.holdings == {}
    assert r.ledger.reconcile()["reconciled"] and r.final_decimal_equity == expected_cash
    assert b.fee_asset == "USDT" and b.tag == C.TAG


# ---------------------------------------------------------------------------------------------
# T82 gap / T97 expiry
# ---------------------------------------------------------------------------------------------

def test_t82_exit_due_inside_a_gap_fills_after_reopening_with_double_slippage() -> None:
    d2 = D0 + 4
    gap = lambda s: d2 * 24 + 1 <= s <= d2 * 24 + 9  # noqa: E731
    r = run([series("X", missing=gap)], Script({D0 + 1: [buy("X", 500)], d2: [sell("X")]}), cfg_test())
    s = r.ledger.fills[-1]
    assert s.side == "SELL" and s.actual_slot == d2 * 24 + 10 and s.intended_slot == d2 * 24 + 1
    assert s.price == Decimal(100) * (1 - Decimal("0.0030"))  # 2 x 15 bps
    ev = [e for e in r.events if e["type"] == "DEFERRED_BY_GAP"]
    assert ev and ev[0]["missing_slots"] == 9
    hours = set(series("X", missing=gap).hours.tolist())
    assert all(f.actual_slot in hours for f in r.ledger.fills)  # never a fill inside a gap


def test_t82_entry_due_inside_a_gap_waits_for_the_first_bar_with_normal_slippage() -> None:
    d1 = D0 + 1
    gap = lambda s: d1 * 24 + 1 <= s <= d1 * 24 + 5  # noqa: E731
    r = run([series("X", missing=gap)], Script({d1: [buy("X", 500)]}), cfg_test())
    f = r.ledger.fills[0]
    assert f.actual_slot == d1 * 24 + 6 and f.price == Decimal(100) * Decimal("1.0015")


def test_t97_entry_pending_through_a_long_gap_expires_and_exit_stays_pending() -> None:
    d_e, d_x = D0 + 6, D0 + 3
    gap = lambda s: d_e * 24 + 1 <= s <= d_e * 24 + 40  # noqa: E731
    gap_x = lambda s: d_x * 24 + 1 <= s <= d_x * 24 + 40  # noqa: E731
    plan = {D0 + 1: [buy("Y", 300)], d_x: [sell("Y")], d_e: [buy("X", 400)]}
    r = run([series("X", missing=gap), series("Y", missing=gap_x)], Script(plan), cfg_test())
    assert not any(f.symbol == "X" for f in r.ledger.fills)               # entry never filled
    assert any(e["type"] == "ENTRY_EXPIRED" and e["symbol"] == "X" for e in r.events)
    yfills = [f for f in r.ledger.fills if f.symbol == "Y"]
    assert yfills[-1].side == "SELL" and yfills[-1].actual_slot == d_x * 24 + 41   # exit never expires
    assert r.ledger.holdings == {} and r.ledger.cash > 0


# ---------------------------------------------------------------------------------------------
# T83 / T84 / T85 / T100
# ---------------------------------------------------------------------------------------------

def test_t83_a_position_with_a_censored_label_stays_and_its_outcome_is_booked() -> None:
    d1 = D0 + 1
    exit_day = d1 + 3
    gap = lambda s: exit_day * 24 - 30 <= s <= exit_day * 24 + 40  # noqa: E731
    x = series("X", missing=gap)
    lab = valuation.label_endpoint_v2(x.hours, x.close, d1, 3, int(x.hours[-1]))
    assert lab["censor"] == "CENSORED_BY_GAP" and lab["price"] is None
    r = run([x], Script({d1: [buy("X", 500)], exit_day: [sell("X")]}), cfg_test())
    assert r.ledger.holdings == {} and len(r.trades) == 1                 # outcome booked
    assert r.trades[0]["exit_day"] == (exit_day * 24 + 41) // 24 and r.stale_marks  # held through gap
    assert any(sym == "X" and age > 0 for _, sym, age in r.stale_marks)


def test_t84_t100_series_end_keeps_a_stranded_holding_under_three_scenarios() -> None:
    last = (D0 + 5) * 24
    x = series("X", end_slot=last)
    r = run([x], Script({D0 + 2: [buy("X", 500)], D0 + 8: [sell("X")]}), cfg_test())
    q = r.ledger.holdings["X"]
    cash = r.ledger.cash
    assert q > 0 and "X" in r.stranded and r.pending_at_end and r.pending_at_end[0]["side"] == "SELL"
    sc = usage.terminal_scenarios(float(q), 100.0, 0.5)
    assert r.equity["a"][-1] == pytest.approx(float(cash) + sc["a_last_observed_price"])
    assert r.equity["b"][-1] == pytest.approx(float(cash) + sc["b_last_price_less_haircut"])
    assert r.equity["c"][-1] == pytest.approx(float(cash) + sc["c_zero_unresolved_bound"])
    assert r.ledger.cash == cash and float(cash) < 1000                   # never converted into cash
    assert r.ledger.reconcile()["reconciled"]


def test_t85_asof_mark_in_a_gap_is_stale_at_the_pre_gap_price_never_the_reopening_price() -> None:
    d_gap = D0 + 5
    gap = lambda s: d_gap * 24 <= s < (d_gap + 3) * 24 + 5  # noqa: E731
    px = lambda day: 100.0 if day < d_gap + 3 else 200.0  # noqa: E731
    x = series("X", price=px, missing=gap)
    r = run([x], Script({D0 + 1: [buy("X", 500)]}), cfg_test())
    market = MK.Market({"X": x}, D0, D0 + 21)
    price, age, stranded = market.asof("X", d_gap + 2) or (0, 0, False)
    assert price == 100.0 and age == 48 and not stranded
    q = float(r.ledger.holdings["X"])
    i = d_gap + 2 - D0
    assert r.equity["a"][i] == pytest.approx(float(r.ledger.cash) + q * 100.0)  # not 200
    assert any(day == d_gap + 2 and sym == "X" and a == 48 for day, sym, a in r.stale_marks)


def test_t100_unverified_corporate_action_creates_no_tradeable_asset() -> None:
    ev = {"event_id": "E1", "old_symbol": "X", "successor": "Y", "old_units": 1, "new_units": 100,
          "old_last_slot": (D0 + 5) * 24, "successor_first_slot": (D0 + 7) * 24, "verified": False,
          "evidence_status": "URL_SUPPLIED_BY_REVIEWER"}
    x = series("X", end_slot=(D0 + 5) * 24)
    r = run([x, series("Y")], Script({D0 + 2: [buy("X", 500)]}), cfg_test(), events=[ev])
    assert "Y" not in r.ledger.holdings and "X" in r.ledger.holdings and "X" in r.stranded
    assert any(e["type"] == "CORPORATE_ACTION_UNVERIFIED" for e in r.events)
    assert r.ledger.conversions == [] and r.equity["c"][-1] == pytest.approx(float(r.ledger.cash))


# ---------------------------------------------------------------------------------------------
# T86 liquidity / minimum
# ---------------------------------------------------------------------------------------------

def test_t86_buy_partial_fill_leaves_the_unfilled_remainder_as_cash() -> None:
    d1 = D0 + 1
    thin = lambda s: 200.0 if d1 * 24 + 1 <= s <= d1 * 24 + 24 else 1e6  # noqa: E731
    r = run([series("X", qv=thin)], Script({d1: [buy("X", 100)]}), cfg_test())
    filled = sum((f.qty * f.price for f in r.ledger.fills), Decimal(0))
    assert len(r.ledger.fills) == 24 and filled < Decimal(100)           # 1% of 200 = 2 per bar
    assert float(filled) == pytest.approx(48, rel=0.01)
    assert any(e["type"] == "PARTIAL_FILL" for e in r.events)
    exp = [e for e in r.events if e["type"] == "ENTRY_EXPIRED"]
    assert exp and float(Decimal(exp[0]["unfilled_notional"])) == pytest.approx(52, rel=0.02)
    assert float(r.ledger.cash) + float(filled) == pytest.approx(1000 - float(r.ledger.fees_paid))


def test_t86_sell_partial_fill_is_retried_on_the_next_bar() -> None:
    d1, d2 = D0 + 1, D0 + 4
    thin = lambda s: 400.0 if d2 * 24 + 1 <= s <= d2 * 24 + 3 else 1e6  # noqa: E731
    r = run([series("X", qv=thin)], Script({d1: [buy("X", 500)], d2: [sell("X")]}), cfg_test())
    sells = [f for f in r.ledger.fills if f.side == "SELL"]
    assert len(sells) >= 4 and r.ledger.holdings == {}
    assert [f.actual_slot for f in sells[:3]] == [d2 * 24 + 1, d2 * 24 + 2, d2 * 24 + 3]
    assert any(e["type"] == "PARTIAL_FILL" and e["side"] == "SELL" for e in r.events)


def test_t86_order_below_the_minimum_is_skipped_with_a_reason() -> None:
    r = run([series("X")], Script({D0 + 1: [buy("X", 5)]}), cfg_test())
    assert not r.ledger.fills
    sk = [e for e in r.events if e["type"] == "SKIPPED"]
    assert sk and sk[0]["reason"] == "BELOW_MINIMUM_NOTIONAL"


# ---------------------------------------------------------------------------------------------
# T87 fees
# ---------------------------------------------------------------------------------------------

def test_t87_fee_schedule_maths_for_each_scenario() -> None:
    z = Decimal(0)
    assert C.FEES["kraken_entry"].rates(z, "taker") == Decimal("0.0080")
    assert C.FEES["kraken_entry"].rates(z, "maker") == Decimal("0.0040")
    assert C.FEES["kraken_10k"].rates(z, "taker") == Decimal("0.0038")
    assert C.FEES["kraken_10k"].rates(z, "maker") == Decimal("0.0022")
    assert C.FEES["coinbase_advanced_uk_eu"].rates(z, "taker") == Decimal("0.0050")
    assert C.FEES["coinbase_advanced_uk_eu"].rates(z, "maker") == Decimal("0.0025")
    dyn = C.FEES["kraken_dynamic"]
    assert dyn.rates(Decimal(9_999), "taker") == Decimal("0.0080")
    assert dyn.rates(Decimal(10_000), "taker") == Decimal("0.0038")
    assert all(f.label == C.FEE_LABEL for f in C.FEES.values())


def test_t87_dynamic_tier_switches_on_simulated_30_day_volume() -> None:
    cfg = cfg_test(fee="kraken_dynamic", capital=30_000, last_day=D0 + 38)
    plan = {D0 + 1: [buy("X", 9000)], D0 + 3: [buy("Y", 4000)], D0 + 6: [buy("Z", 3000)]}
    r = run([series("X"), series("Y"), series("Z")], Script(plan), cfg)
    rates = [f.fee / (f.qty * f.price) for f in r.ledger.fills]
    # prior 30-day volume: 0, 9,000 (< 10,000), 13,000 (>= 10,000)
    assert rates == [Decimal("0.0080"), Decimal("0.0080"), Decimal("0.0038")]
    # volume that has left the 30-day window no longer counts: the entry tier applies again
    long: dict[str, Any] = {"days": (D0 - 10, D0 + 60)}
    plan3 = {D0 + 1: [buy("X", 9500)], D0 + 2: [buy("Y", 2000)], D0 + 40: [buy("Z", 1000)]}
    r3 = run([series("X", **long), series("Y", **long), series("Z", **long)], Script(plan3),
             cfg_test(fee="kraken_dynamic", capital=30_000, last_day=D0 + 45))
    rates3 = [f.fee / (f.qty * f.price) for f in r3.ledger.fills]
    assert rates3 == [Decimal("0.0080"), Decimal("0.0080"), Decimal("0.0080")]
    # inside the window the tier does switch for the same sequence
    plan4 = {D0 + 1: [buy("X", 9500)], D0 + 2: [buy("Y", 2000)], D0 + 20: [buy("Z", 1000)]}
    r4 = run([series("X", **long), series("Y", **long), series("Z", **long)], Script(plan4),
             cfg_test(fee="kraken_dynamic", capital=30_000, last_day=D0 + 45))
    assert [f.fee / (f.qty * f.price) for f in r4.ledger.fills][-1] == Decimal("0.0038")


# ---------------------------------------------------------------------------------------------
# T88 / T89 forecasts and holdout
# ---------------------------------------------------------------------------------------------

def _fold() -> list[F.Fold]:
    return [F.Fold(0, (F.Partition("train", 100, 200), F.Partition("selection", 200, 250),
                       F.Partition("calibration", 250, 270), F.Partition("test", 270, 300)))]


def test_t88_in_sample_prediction_raises_and_test_window_days_pass() -> None:
    folds = _fold()
    SG.assert_out_of_sample(np.array([270, 299]), 0, folds)
    for bad in (np.array([150]), np.array([260]), np.array([269]), np.array([300]), np.array([270, 301])):
        with pytest.raises(SG.OutOfSampleViolation):
            SG.assert_out_of_sample(bad, 0, folds)
    with pytest.raises(SG.OutOfSampleViolation):
        SG.assert_out_of_sample(np.array([270]), 7, folds)


DEV = ROOT / "data" / "research" / "labels" / "labels_v1.parquet"


@pytest.fixture(scope="module")
def real_signals() -> dict[str, Any]:
    from src.research.evaluation import run as RUN

    d = RUN.development_labels()
    return {"res": SG.build_signals(d, RUN.load_folds(), C.DAY_START, C.DAY_END),
            "folds": RUN.load_folds()}


@pytest.mark.skipif(not DEV.exists(), reason="no development labels")
def test_t88_real_forecasts_are_out_of_sample_cover_every_date_and_match_p4a(
        real_signals: dict[str, Any]) -> None:
    res, folds = real_signals["res"], real_signals["folds"]
    assert res["consistency"]["max_abs_difference"] == 0.0 and res["consistency"]["compared"] > 50_000
    assert res["no_forecast"] == {}                                   # every date 2022-07-01..2025-12-31
    assert len(res["signals"]) == C.DAY_END - C.DAY_START + 1         # includes each quarter's last 29 days
    for day, sig in res["signals"].items():
        fold = next(f for f in folds if f.part("test").start <= day < f.part("test").end)
        assert fold is not None and len(sig.symbols) > 0 and not np.all(np.isnan(sig.score_cal))
    last_quarter_tail = C.DAY_END - 10
    assert last_quarter_tail in res["signals"]                         # tail days are scored


def test_t89_no_holdout_date_is_read_or_simulated() -> None:
    with pytest.raises(ValueError):
        C.Config(last_day=C.HOLDOUT_FIRST_DAY)
    with pytest.raises(ValueError):
        C.Config(first_day=C.HOLDOUT_FIRST_DAY, last_day=C.HOLDOUT_FIRST_DAY + 3)
    days = np.array([C.HOLDOUT_FIRST_DAY])
    with pytest.raises(H.HoldoutLocked):
        H.assert_development_only(days)
    # only partition files up to the month of the last slot are opened
    paths = [f"x/symbol=B/year={y}/month={m}/part.parquet" for y, m in
             ((2025, 12), (2026, 1), (2026, 2), (2026, 3), (2026, 9))]
    kept = MK.month_paths(paths, (C.DAY_END + 1) * 24, (C.DAY_START - 10) * 24)
    assert [p for p in kept if "2026" in p] == ["x/symbol=B/year=2026/month=1/part.parquet"]
    assert H.access_count(ROOT / "artifacts" / "p4a" / "holdout_access_log.jsonl") == 0


# ---------------------------------------------------------------------------------------------
# T90 exposure matching, T94 tags, T92 determinism
# ---------------------------------------------------------------------------------------------

def _mondays(lo: int, hi: int) -> list[int]:
    return [d for d in range(lo, hi) if (d + 3) % 7 == 0]


def test_t90_expo_match_causal_uses_only_decision_time_exposure() -> None:
    mondays = _mondays(D0 + 2, D0 + 30)
    pe = {m: v for m, v in zip(mondays, (0.6, 0.2, 0.0, 0.4), strict=False)}
    cfg = cfg_test(last_day=D0 + 30, capital=10_000)
    full = run([series("BTCUSDT", qv=1e9)], PO.ExpoMatchCausal(cfg), cfg, pe=pe)
    k = 1  # information after the second Monday is removed: earlier behaviour must not change
    cut = {m: v for m, v in pe.items() if m <= mondays[k]}
    part = run([series("BTCUSDT", qv=1e9)], PO.ExpoMatchCausal(cfg), cfg, pe=cut)
    cutoff = (mondays[k] + 1) * 24 + 24
    a = [(f.actual_slot, f.side, f.qty) for f in full.ledger.fills if f.actual_slot < cutoff]
    b = [(f.actual_slot, f.side, f.qty) for f in part.ledger.fills if f.actual_slot < cutoff]
    assert a == b and a
    first = full.ledger.fills[0]
    assert first.side == "BUY" and first.actual_slot == mondays[0] * 24 + 1
    gross = first.qty * first.price
    assert float(gross) == pytest.approx(0.6 * 10_000, rel=0.002)       # target = 60% of equity at the decision
    ex = PO.build_policy("EXPO-MATCH-RETRO", cfg, weight=0.4)
    assert ex.name == "EXPO-MATCH-RETRO" and PO.RETRO_LABEL == "RETROSPECTIVE_DIAGNOSTIC_NOT_IMPLEMENTABLE"


def test_t94_every_trade_is_tagged_and_the_hook_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert C.execution_eligibility("ANYUSDT", D0) == "UNSCREENED"
    assert C.execution_eligibility("BTCUSDT", 12345) == "UNSCREENED"
    r = run([series("X")], Script({D0 + 1: [buy("X", 500)], D0 + 3: [sell("X")]}), cfg_test())
    assert r.ledger.fills and all(f.tag == "SIMULATION_ONLY_UNSCREENED" for f in r.ledger.fills)
    import src.research.economics.sim as SIM

    monkeypatch.setattr(SIM, "execution_eligibility", lambda a, d: "ELIGIBLE")
    with pytest.raises(InvariantViolation):
        run([series("X")], Script({D0 + 1: [buy("X", 500)]}), cfg_test())


def test_t92_same_inputs_seeds_and_config_give_identical_ledgers_and_metrics() -> None:
    def once() -> tuple[Any, ...]:
        rng = np.random.default_rng(5)
        sig = {m: SignalDay(("A", "B", "C"), np.array([0.5, 0.4, 0.3]), np.array([0.5, 0.4, 0.3]),
                            np.array([True, True, False]), np.array([True, True, False]),
                            np.array([0.1, 0.2, 0.3]), np.array([1.0, 1.0, 1.0]))
               for m in _mondays(D0, D0 + 21)}
        prices = {s: (lambda day, s=s: 100.0 * (1 + 0.01 * ((day * (ord(s) - 60)) % 7))) for s in "ABC"}
        cfg = cfg_test()
        counts = {m: 2 for m in sig}
        pol = PO.RandomSameDate("R", counts, cfg, rng)
        r = run([series(s, price=prices[s]) for s in "ABC"], pol, cfg, signals=sig)
        r2 = run([series(s, price=prices[s]) for s in "ABC"], PO.WeeklyHold("P", PO.b3_picker(True), cfg),
                 cfg, signals=sig)
        m = ST.summarise(r.equity["b"], r.days, r.exposure, r.trades, r.totals, 1000.0, None)
        return ([(f.fill_id, f.symbol, f.side, f.qty, f.price, f.fee, f.cash_after) for f in r.ledger.fills],
                [(f.symbol, f.qty, f.price) for f in r2.ledger.fills], r.equity["b"].tolist(), m)

    assert once() == once()


# ---------------------------------------------------------------------------------------------
# T91 / T99 random baselines
# ---------------------------------------------------------------------------------------------

def _random_world(seed: int, mode: str, weeks: int = 5, n: int = 10
                  ) -> tuple[list[MK.MarketSeries], dict[int, SignalDay], C.Config, list[int]]:
    rng = np.random.default_rng(seed)
    last = D0 + 7 * weeks + 2
    mondays = _mondays(D0 + 1, last - 8)
    days = np.arange(D0 - 11, last + 12)
    market = np.zeros(len(days))
    idio = rng.normal(0, 0.04, (n, len(days)))
    good = {m: (i % 2 == 0) for i, m in enumerate(mondays)}
    if mode == "timing":
        for m, g in good.items():
            market[(days > m) & (days <= m + 7)] = 0.03 if g else -0.03
        idio *= 0.0
        idio += rng.normal(0, 0.003, idio.shape)
    levels = 100.0 * np.exp(np.cumsum(market[None, :] + idio, axis=1))
    ser = [series(f"S{i}", price=lambda d, i=i: float(levels[i, d - (D0 - 11)]), days=(D0 - 11, last + 12))
           for i in range(n)]
    syms = tuple(f"S{i}" for i in range(n))
    sig: dict[int, SignalDay] = {}
    for m in mondays:
        fwd = np.array([levels[i, m + 7 - (D0 - 11)] / levels[i, m - (D0 - 11)] for i in range(n)])
        score = fwd if mode == "selection" else rng.random(n)
        top = np.argsort(-score)[:3]
        sel = np.zeros(n, dtype=bool)
        if mode == "timing":
            sel[top] = good[m]
        else:
            sel[top] = True
        sig[m] = SignalDay(syms, score, score, sel, sel, np.zeros(n), np.ones(n))
    cfg = cfg_test(first_day=D0, last_day=last, hold_days=7, k=3, capital=3000, slippage_bps=0, fee="zero_test")
    return ser, sig, cfg, mondays


@pytest.fixture(autouse=True)
def _zero_fee(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(C.FEES, "zero_test", C.FeeSchedule("zero_test", ((0, "0", "0"),), False))


def _random_distribution(ser: list[MK.MarketSeries], sig: dict[int, SignalDay], cfg: C.Config,
                         seeds: int, label: str) -> tuple[float, np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    base = run(ser, PO.WeeklyHold("P-B3", PO.b3_picker(True), cfg), cfg, signals=sig)
    counts = {d: sum(1 for x in v if x["side"] == "BUY") for d, v in base.decisions.items()}
    mondays = [d for d in base.decisions if (d + 3) % 7 == 0]
    called = [d for d in mondays if counts.get(d, 0) > 0]
    pool = [counts[d] for d in called]
    ret = base.equity["b"][-1] / base.equity["b"][0] - 1
    same, timing = [], []
    for s in range(seeds):
        r1 = run(ser, PO.RandomSameDate("RS", counts, cfg, np.random.default_rng([1, s])), cfg, signals=sig)
        r2 = run(ser, PO.RandomTiming("RT", len(called) / len(mondays), pool, cfg,
                                      np.random.default_rng([2, s])), cfg, signals=sig)
        same.append(r1.equity["b"][-1] / r1.equity["b"][0] - 1)
        timing.append(r2.equity["b"][-1] / r2.equity["b"][0] - 1)
    del label
    return ret, np.array(same), np.array(timing)


def test_t91_same_date_picks_the_same_per_date_counts_and_percentile_is_uniform_without_signal() -> None:
    ser, sig, cfg, _ = _random_world(1, "none")
    base = run(ser, PO.WeeklyHold("P-B3", PO.b3_picker(True), cfg), cfg, signals=sig)
    counts = {d: sum(1 for x in v if x["side"] == "BUY") for d, v in base.decisions.items()}
    rnd = run(ser, PO.RandomSameDate("RS", counts, cfg, np.random.default_rng(3)), cfg, signals=sig)
    got = {d: sum(1 for x in v if x["side"] == "BUY") for d, v in rnd.decisions.items()}
    assert {d: c for d, c in counts.items() if c} == {d: c for d, c in got.items() if c}
    pcts = []
    for seed in range(40):
        s, g, cf, _ = _random_world(100 + seed, "none")
        ret, same, _t = _random_distribution(s, g, cf, 40, "x")
        pcts.append(ST.percentile_within(ret, same))
    p = np.sort(np.array(pcts))
    ks = float(np.max(np.maximum(np.abs(p - (np.arange(1, 41) / 40)), np.abs(p - (np.arange(40) / 40)))))
    assert ks < 0.30 and 0.35 < float(np.mean(p)) < 0.65, (ks, np.mean(p))


def test_t99_timing_and_selection_comparisons_detect_different_things() -> None:
    # timing skill, no selection skill
    pc, diffs = [], []
    for seed in range(6):
        s, g, cf, _ = _random_world(200 + seed, "timing", weeks=6)
        ret, same, timing = _random_distribution(s, g, cf, 50, "t")
        pc.append(ST.percentile_within(ret, same))
        se = np.sqrt(same.var(ddof=1) / len(same) + timing.var(ddof=1) / len(timing))
        diffs.append((same.mean() - timing.mean()) / se)
    assert float(np.mean(diffs)) > 4.0                                   # timing detected
    assert 0.25 < float(np.mean(pc)) < 0.75                              # selection NOT detected
    # selection skill, no timing skill
    pc2, diffs2 = [], []
    for seed in range(6):
        s, g, cf, _ = _random_world(300 + seed, "selection", weeks=6)
        ret, same, timing = _random_distribution(s, g, cf, 50, "s")
        pc2.append(ST.percentile_within(ret, same))
        se = np.sqrt(same.var(ddof=1) / len(same) + timing.var(ddof=1) / len(timing))
        diffs2.append((same.mean() - timing.mean()) / se)
    assert min(pc2) > 0.95                                               # selection detected
    assert abs(float(np.mean(diffs2))) < 3.0                             # timing NOT detected


# ---------------------------------------------------------------------------------------------
# T93 corporate action
# ---------------------------------------------------------------------------------------------

def test_t93_verified_corporate_action_credits_the_ratio_and_assumes_no_trading() -> None:
    old_last, new_first = (D0 + 5) * 24, (D0 + 7) * 24
    ev = {"event_id": "E2", "old_symbol": "X", "successor": "Y", "old_units": 1, "new_units": 100,
          "old_last_slot": old_last, "successor_first_slot": new_first, "verified": True,
          "evidence_status": "FETCHED", "ratio_text": "1 X : 100 Y"}
    x = series("X", end_slot=old_last)
    y = series("Y", price=1.0, days=(D0 + 7, D0 + 40))
    plan = {D0 + 2: [buy("X", 500)], D0 + 6: [sell("X")], D0 + 12: [sell("Y")]}
    r = run([x, y], Script(plan), cfg_test(), events=[ev])
    qx = r.ledger.fills[0].qty
    conv = r.ledger.conversions[0]
    assert conv["qty_old"] == qx and conv["qty_new"] == qx * 100          # stated ratio
    # nothing traded while the old series was dark and the successor had not started
    assert not any(old_last < f.actual_slot < new_first for f in r.ledger.fills)
    assert not any(f.symbol == "X" and f.side == "SELL" for f in r.ledger.fills)   # pending exit never fills
    assert any(e["type"] == "ORDER_CANCELLED_CORPORATE_ACTION" for e in r.events)
    assert r.ledger.fills[-1].symbol == "Y" and r.ledger.fills[-1].qty == qx * 100
    assert r.ledger.reconcile()["reconciled"]
    assert any(e["type"] == "CORPORATE_ACTION_APPLIED" and e["trading_during_interruption"] is False
               for e in r.events)


# ---------------------------------------------------------------------------------------------
# T95 gate
# ---------------------------------------------------------------------------------------------

def test_t95_holm_values_and_the_family_budget() -> None:
    adj = G.holm_adjust(np.array([0.01, 0.04, 0.03]))
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert G.holm_adjust(np.array([0.5])) == pytest.approx([0.5])
    with pytest.raises(ValueError):
        G.claims(np.full(21, 0.001), np.full(21, 0.001))


def test_t95_joint_holm_controls_the_family_wise_error_rate_and_needs_both_comparisons() -> None:
    rng = np.random.default_rng(11)
    m, reps, alpha = 10, 4000, 0.05
    false = 0
    for _ in range(reps):
        shared = rng.standard_normal((m, 1))                              # dependence between the two tests
        from statistics import NormalDist

        nd = NormalDist()
        z1 = 0.7 * shared[:, 0] + np.sqrt(1 - 0.49) * rng.standard_normal(m)
        z2 = 0.7 * shared[:, 0] + np.sqrt(1 - 0.49) * rng.standard_normal(m)
        pc = np.array([1 - nd.cdf(v) for v in z1])
        pn = np.array([1 - nd.cdf(v) for v in z2])
        false += bool(G.claims(pc, pn)["claimed"].any())
    assert false / reps <= alpha + 0.012, false / reps                    # all nulls true: FWER <= alpha
    out = G.claims(np.array([0.0001, 0.0001, 0.2]), np.array([0.0002, 0.30, 0.0001]))
    assert out["claimed"].tolist() == [True, False, False]                # only a candidate passing both
    assert out["p_joint"].tolist() == [0.0002, 0.30, 0.2]


def test_t95_gate_file_keeps_v1_unchanged_and_hashes_match_the_registry() -> None:
    v11, v1 = ROOT / "artifacts" / "p4b" / "p5_gate_v1.1.json", ROOT / "artifacts" / "p4a" / "p5_gate_v1.json"
    if not v11.exists():
        pytest.skip("gate not written")
    body = json.loads(v11.read_text("utf-8"))
    assert body["p5_gate_v1_sha256"] == hashlib.sha256(v1.read_bytes()).hexdigest()
    assert body["hypothesis_family"]["budget_max_candidates"] == 20
    assert body["freeze"]["p5_artifacts_present_when_written"] == []
    reg = [json.loads(x) for x in (ROOT / "artifacts" / "p4b" / "experiment_registry_v2.jsonl")
           .read_text("utf-8").splitlines()]
    amend = [e for e in reg if e["status"] == "PROTOCOL_AMENDMENT"][0]
    assert amend["config"]["gate_file_sha256"] == hashlib.sha256(v11.read_bytes()).hexdigest()
    first_sim = [i for i, e in enumerate(reg) if str(e["config"].get("type", "")).startswith("P4B_")]
    assert not first_sim or reg.index(amend) < first_sim[0]


# ---------------------------------------------------------------------------------------------
# T96 liquidity causality
# ---------------------------------------------------------------------------------------------

def test_t96_future_or_execution_hour_volume_never_changes_the_intended_size() -> None:
    d1 = D0 + 3
    base_qv = lambda s: 20_000.0  # noqa: E731  (7-day median 20k -> order cap 200 USDT)
    exec_thin = lambda s: 100.0 if s >= d1 * 24 + 1 else 20_000.0  # noqa: E731
    exec_rich = lambda s: 5e8 if s >= d1 * 24 else 20_000.0  # noqa: E731
    out = []
    for qv in (base_qv, exec_thin, exec_rich):
        r = run([series("X", qv=qv)], Script({d1: [buy("X", 900)]}), cfg_test())
        out.append(r)
    sizes = [[e for e in r.events if e["type"] == "SIZE_CAPPED"] for r in out]
    assert all(len(s) == 1 for s in sizes)
    assert sizes[0][0] == sizes[1][0] == sizes[2][0]                      # intended size identical
    assert Decimal(sizes[0][0]["notional"]) == Decimal("200.00")
    f0 = sum((f.qty * f.price for f in out[0].ledger.fills), Decimal(0))
    f1 = sum((f.qty * f.price for f in out[1].ledger.fills), Decimal(0))
    assert f0 > f1 > 0                                                    # only the hypothetical fill moved


def test_t96_median_liquidity_uses_only_bars_known_at_the_decision() -> None:
    day = D0 + 3
    last_known = day * 24 - 1                       # bar opening at D-1 23:00 is the last one known at D 00:15
    # window = the 168 bars ending at last_known: 84 low then 84 high; every bar outside the window is
    # high, so one extra bar on either side of the window would move the median
    qv = lambda s: 10.0 if last_known - 167 <= s <= last_known - 84 else 1000.0  # noqa: E731
    market = MK.Market({"X": series("X", qv=qv)}, D0, D0 + 21)
    assert market.median_qv("X", day) == 505.0       # exactly the 168 completed, known bars
    thin = MK.Market({"X": series("X", qv=1.0, days=(D0 - 10, D0 - 9))}, D0, D0 + 21)
    assert thin.median_qv("X", D0) is None           # fewer than 48 bars -> no order size


# ---------------------------------------------------------------------------------------------
# T98 continuity, T101 operating costs
# ---------------------------------------------------------------------------------------------

def test_t98_cash_and_positions_carry_across_fold_boundaries_and_missing_forecasts() -> None:
    mondays = _mondays(D0, D0 + 21)
    syms = ("A", "B", "C")

    def sig(score: list[float]) -> SignalDay:
        s = np.array(score)
        sel = s > 0.5
        return SignalDay(syms, s, s, sel, sel, np.zeros(3), np.ones(3))

    signals = {mondays[0]: sig([0.9, 0.8, 0.1]), mondays[2]: sig([0.1, 0.1, 0.9])}  # mondays[1]: no forecast
    cfg = cfg_test(hold_days=14)
    r = run([series(s) for s in syms], PO.WeeklyHold("P-B3", PO.b3_picker(True), cfg), cfg, signals=signals)
    assert not r.decisions[mondays[1]]                                    # no forecast: no orders at all
    held_mid = {f.symbol for f in r.ledger.fills if f.actual_slot < (mondays[2]) * 24}
    assert {"A", "B"} <= held_mid
    # holdings were not removed at the boundary: A and B leave only through their 14-day exit
    exits = [f for f in r.ledger.fills if f.side == "SELL" and f.symbol in ("A", "B")]
    assert all(f.actual_slot >= (mondays[0] + 14) * 24 for f in exits)
    chain = r.ledger.fills
    assert all(a.cash_after == b.cash_before for a, b in zip(chain, chain[1:], strict=False))
    assert all(f.cash_after >= 0 for f in chain)


def test_t101_operating_costs_never_touch_account_cash() -> None:
    from src.research.economics import run as RN

    cfg = cfg_test(capital=500)
    r = run([series("X")], Script({D0 + 1: [buy("X", 100)], D0 + 3: [sell("X")]}), cfg)
    assert not hasattr(cfg, "opex") and r.ledger.external_contributions == 0
    assert all(f.cash_after >= 0 for f in r.ledger.fills) and r.ledger.initial == 500
    packed = {"equity": r.equity}
    a, b = RN.net_economic(packed, "b", 0), RN.net_economic(packed, "b", 30)
    assert a["trading_pnl"] == b["trading_pnl"]                            # the ledger result is untouched
    assert b["net_economic_pnl"] == pytest.approx(a["net_economic_pnl"] - 30 * RN.MONTHS)
    # a loss cannot be funded by external money: cash never goes negative even when fees dominate
    tiny = cfg_test(capital=15)
    r2 = run([series("X")], Script({D0 + 1: [buy("X", None)], D0 + 3: [sell("X")]}), tiny)
    assert r2.ledger.cash >= 0 and r2.ledger.reconcile()["reconciled"]


# ---------------------------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------------------------

def test_stats_drawdown_percentile_and_paired_difference() -> None:
    eq = np.array([100.0, 120.0, 90.0, 95.0, 130.0])
    mdd, dur = ST.max_drawdown(eq)
    assert mdd == pytest.approx(-0.25) and dur == 2
    assert ST.percentile_within(5.0, np.array([1.0, 5.0, 9.0, 5.0])) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    a = rng.normal(0.002, 0.01, 400)
    out = ST.paired_difference(a, a - 0.002, 28, 300, rng)
    assert out["classification"] == "A_BETTER" and out["mean_daily_difference"] == pytest.approx(0.002)
    same = ST.paired_difference(a, a, 28, 100, rng)
    assert same["mean_daily_difference"] == 0.0 and same["classification"] == "INSUFFICIENT_EVIDENCE"
