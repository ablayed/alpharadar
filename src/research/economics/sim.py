"""Event-driven simulator (``portfolio_sim_v1``): one continuous long-only, fully funded portfolio.

Clock: decisions at D 00:15 UTC. An order is submitted at the decision and is first executable at
the open of the next hourly bar (slot 24D+1), a marketable order at that open adjusted by the
configured slippage. This open is a proxy for an executable price: the archives contain no
historical spread or depth.

* No fill inside a gap: an order waits for the first existing bar. An unfilled ENTRY expires 24 h
  after its decision (cash stays cash); an EXIT never expires.
* Order size (causal, decision time): capped at 1% of the median hourly quote volume of the previous
  7 days of completed bars. Fill (retrospective, ``HYPOTHETICAL_FILL_APPROXIMATION``): additionally
  capped at 1% of the realised execution-hour quote volume.
* Entries may be funded by exits submitted at the same decision; they fill only after the proceeds
  exist (cash never negative; sells are processed before buys within a bar).
* Decisions use as-of marks only (scenario a). The three terminal scenarios are valuation views of
  the same ledger and never change a decision.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from typing import Any, Protocol

import numpy as np

from ..history.usage import terminal_scenarios
from .config import FEE_ASSET, TAG, Config, execution_eligibility
from .ledger import CTX, ZERO, InvariantViolation, Ledger, d, floor_qty
from .market import Market

BPS = Decimal(10_000)
EXIT_KINDS = ("EXIT", "TRIM")
SCENARIOS = ("a", "b", "c")


def scale_position_cost_for_ratio(position: dict[str, Decimal], ratio: Decimal) -> dict[str, Decimal]:
    """Scale units for a redenomination while preserving aggregate basis and fees exactly."""
    if ratio <= 0:
        raise ValueError("lifecycle ratio must be positive")
    scaled = dict(position)
    for key in ("qty", "bought_qty", "sold_qty"):
        if key in scaled:
            scaled[key] *= ratio
    return scaled


@dataclass
class Order:
    order_id: int
    symbol: str
    side: str
    kind: str                 # ENTRY | EXIT | TRIM
    submit_day: int
    due_slot: int
    expiry_slot: int | None
    remaining: Decimal        # BUY: remaining gross notional; SELL: remaining quantity
    next_slot: int
    intended: Decimal
    gap_deferred: bool = False
    fills: int = 0
    note: str = ""


@dataclass(frozen=True)
class SignalDay:
    symbols: tuple[str, ...]
    score_cal: np.ndarray[Any, Any]
    score_raw: np.ndarray[Any, Any]
    sel_cal: np.ndarray[Any, Any]
    sel_raw: np.ndarray[Any, Any]
    r28: np.ndarray[Any, Any]
    qv30: np.ndarray[Any, Any]


@dataclass(frozen=True)
class PositionView:
    qty: float
    mark: float
    entry_day: int
    pending_exit: bool
    stale_age: int


@dataclass(frozen=True)
class Context:
    day: int
    monday: bool
    month_first: bool
    equity: float
    cash: float
    available: float            # free cash plus expected proceeds of exits submitted now
    positions: dict[str, PositionView]
    pending_entries: frozenset[str]
    signal: SignalDay | None
    btc_price: float | None
    btc_above_ma200: bool | None
    btc_ma50_above_ma200: bool | None
    planned_exposure_source: dict[int, float] | None = None


@dataclass(frozen=True)
class Intent:
    symbol: str
    side: str                       # BUY | SELL
    kind: str                       # ENTRY | EXIT | TRIM
    notional: float | None = None   # BUY: gross notional (None = all available); SELL: unused
    qty: Decimal | None = None      # SELL: None = whole unreserved holding
    note: str = ""


class Policy(Protocol):
    name: str

    def decide(self, ctx: Context) -> list[Intent]: ...


@dataclass
class SimResult:
    policy: str
    config: Config
    days: np.ndarray[Any, Any]
    equity: dict[str, np.ndarray[Any, Any]]      # per terminal scenario
    exposure: np.ndarray[Any, Any]               # invested share of scenario-a equity
    planned_exposure: dict[int, float]
    ledger: Ledger
    events: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    stale_marks: list[tuple[int, str, int]]
    stranded: dict[str, dict[str, Any]]
    pending_at_end: list[dict[str, Any]]
    totals: dict[str, float]
    final_decimal_equity: Decimal
    held_symbols: set[str] = field(default_factory=set)
    decisions: dict[int, list[dict[str, Any]]] = field(default_factory=dict)


class Simulator:
    def __init__(self, market: Market, cfg: Config, policy: Policy, signals: dict[int, SignalDay],
                 btc: dict[str, Any] | None = None, events: list[dict[str, Any]] | None = None,
                 planned_exposure_source: dict[int, float] | None = None) -> None:
        self.m, self.cfg, self.policy, self.signals = market, cfg, policy, signals
        self.btc = btc
        self.corp = events or []
        self.pe_source = planned_exposure_source
        self.ledger = Ledger(Decimal(cfg.capital), TAG)
        self.orders: list[Order] = []
        self.next_order_id = 1
        self.sched = cfg.schedule
        self.slip = Decimal(cfg.slippage_bps) / BPS
        self.min_notional = Decimal(cfg.min_notional)
        self.fill_cap = Decimal(cfg.liq_fill_cap)
        self.order_cap = Decimal(cfg.liq_order_cap)
        self.fee_reserve = (self.sched.max_maker() if cfg.fee_side == "maker" else self.sched.max_taker())
        self.vol_window: deque[tuple[int, Decimal]] = deque()
        self.events: list[dict[str, Any]] = []
        self.entry_day: dict[str, int] = {}
        self.position_cost: dict[str, dict[str, Decimal]] = {}
        self.trades: list[dict[str, Any]] = []
        self.slippage_cost = ZERO
        self.stale_marks: list[tuple[int, str, int]] = []
        self.held_symbols: set[str] = set()
        self.converted: set[str] = set()
        self.warned_unverified: set[str] = set()
        # old symbols whose registered event is credited and not yet converted (interruption)
        self.credited_pending = {e["old_symbol"] for e in self.corp if e.get("verified")}

    # ------------------------------------------------------------------ small helpers
    def _log(self, kind: str, day: int, **kw: Any) -> None:
        self.events.append({"type": kind, "day": day, **kw})

    def _fee_rate(self, slot: int) -> Decimal:
        while self.vol_window and self.vol_window[0][0] < slot - 30 * 24:
            self.vol_window.popleft()
        vol = sum((v for _, v in self.vol_window), ZERO)
        return self.sched.rates(vol, self.cfg.fee_side)

    def _pending_buy_reserve(self) -> Decimal:
        total = ZERO
        for o in self.orders:
            if o.side == "BUY":
                total += o.remaining * (1 + self.fee_reserve)
        return total

    def _pending_sell_qty(self, symbol: str) -> Decimal:
        return sum((o.remaining for o in self.orders if o.side == "SELL" and o.symbol == symbol), ZERO)

    def _unreserved(self, symbol: str) -> Decimal:
        return self.ledger.held(symbol) - self._pending_sell_qty(symbol)

    # ------------------------------------------------------------------ execution
    def _expire(self, o: Order, day: int, reason: str) -> None:
        self.orders.remove(o)
        self._log("ENTRY_EXPIRED", day, order_id=o.order_id, symbol=o.symbol, reason=reason,
                  unfilled_notional=str(o.remaining), fills=o.fills)

    def _process(self, upto_slot: int) -> None:
        while True:
            best: tuple[tuple[int, int, int], Order, int] | None = None
            for o in list(self.orders):
                i = self.m.first_bar(o.symbol, o.next_slot) if self.m.has(o.symbol) else None
                slot = int(self.m.series[o.symbol].hours[i]) if i is not None else None
                if o.expiry_slot is not None and (slot is None or slot > o.expiry_slot):
                    if o.expiry_slot <= upto_slot:
                        self._expire(o, o.expiry_slot // 24, self._expiry_reason(o))
                    continue
                if i is None or slot is None or slot > upto_slot:
                    continue
                key = (slot, 0 if o.side == "SELL" else 1, o.order_id)
                if best is None or key < best[0]:
                    best = (key, o, i)
            if best is None:
                return
            self._attempt(best[1], best[2])

    def _expiry_reason(self, o: Order) -> str:
        if o.fills > 0:
            return "PARTIALLY_FILLED_THEN_EXPIRED"
        s = self.m.series[o.symbol] if self.m.has(o.symbol) else None
        if s is None:
            return "NO_MARKET_DATA"
        lo = int(np.searchsorted(s.hours, o.due_slot, side="left"))
        hi = int(np.searchsorted(s.hours, o.expiry_slot or o.due_slot, side="right"))
        return "NO_BAR_IN_24H_WINDOW" if hi <= lo else "BARS_EXISTED_BUT_NO_FILL_CASH_OR_VOLUME"

    def _attempt(self, o: Order, i: int) -> None:
        s = self.m.series[o.symbol]
        slot = int(s.hours[i])
        day = slot // 24
        if slot > o.next_slot and not o.gap_deferred:
            o.gap_deferred = True
            self._log("DEFERRED_BY_GAP", day, order_id=o.order_id, symbol=o.symbol, side=o.side,
                      due_slot=o.next_slot, filled_slot=slot, missing_slots=slot - o.next_slot)
        mult = self.cfg.deferred_exit_slip_mult if (o.side == "SELL" and o.gap_deferred) else 1
        mid = d(float(s.open[i]))
        slip = self.slip * mult
        price = mid * (1 + slip) if o.side == "BUY" else mid * (1 - slip)
        with localcontext(CTX):
            cap_notional = d(float(s.qv[i])) * self.fill_cap
            rate = self._fee_rate(slot)
            o.next_slot = slot + 1
            if o.side == "BUY":
                cash_room = self.ledger.cash / (1 + rate)
                want = min(o.remaining, cap_notional, cash_room)
                qty = floor_qty(want / price)
                if qty <= 0:
                    return
                gross = qty * price
                fee = gross * rate
                if gross + fee > self.ledger.cash:
                    return
            else:
                cap_qty = floor_qty(cap_notional / price)
                qty = min(o.remaining, cap_qty, self._unreserved_for(o))
                if qty <= 0:
                    return
                gross = qty * price
                fee = gross * rate
            fill = self.ledger.post(order_id=o.order_id, symbol=o.symbol, side=o.side, qty=qty,
                                    price=price, mid_price=mid, fee=fee, intended_slot=o.due_slot,
                                    actual_slot=slot, unreserved=self._unreserved_for(o)
                                    if o.side == "SELL" else None,
                                    notes=f"{o.kind}{';GAP_DEFERRED' if o.gap_deferred else ''}")
            self.slippage_cost += qty * abs(price - mid)
            self.vol_window.append((slot, gross))
        o.fills += 1
        self.held_symbols.add(o.symbol)
        if o.side == "BUY":
            o.remaining -= gross
            self._book_buy(o.symbol, qty, gross, fee, qty * mid, day)
            if o.remaining <= Decimal("1e-6") or o.remaining < self.min_notional / 1000:
                self.orders.remove(o)
            else:
                self._log("PARTIAL_FILL", day, order_id=o.order_id, symbol=o.symbol, side="BUY",
                          filled_notional=str(gross), remaining_notional=str(o.remaining),
                          reason="LIQUIDITY_OR_CASH_CAP")
        else:
            o.remaining -= qty
            self._book_sell(o.symbol, qty, gross, fee, qty * mid, day)
            if o.remaining <= 0:
                self.orders.remove(o)
            else:
                self._log("PARTIAL_FILL", day, order_id=o.order_id, symbol=o.symbol, side="SELL",
                          filled_qty=str(qty), remaining_qty=str(o.remaining),
                          reason="LIQUIDITY_CAP_RETRY_NEXT_BAR")
        del fill

    def _unreserved_for(self, o: Order) -> Decimal:
        others = sum((x.remaining for x in self.orders
                      if x.side == "SELL" and x.symbol == o.symbol and x is not o), ZERO)
        return self.ledger.held(o.symbol) - others

    def _book_buy(self, sym: str, qty: Decimal, gross: Decimal, fee: Decimal, mid_gross: Decimal,
                  day: int) -> None:
        pos = self.position_cost.setdefault(sym, {"qty": ZERO, "cost": ZERO, "fees": ZERO,
                                                  "mid_buy": ZERO, "mid_sell": ZERO, "proceeds": ZERO,
                                                  "entry_day": Decimal(day), "sold_qty": ZERO,
                                                  "bought_qty": ZERO})
        pos["qty"] += qty
        pos["bought_qty"] += qty
        pos["cost"] += gross + fee
        pos["fees"] += fee
        pos["mid_buy"] += mid_gross

    def _book_sell(self, sym: str, qty: Decimal, gross: Decimal, fee: Decimal, mid_gross: Decimal,
                   day: int) -> None:
        pos = self.position_cost.get(sym)
        if pos is None:
            return
        pos["qty"] -= qty
        pos["sold_qty"] += qty
        pos["proceeds"] += gross - fee
        pos["fees"] += fee
        pos["mid_sell"] += mid_gross
        if self.ledger.held(sym) == 0:
            # trade closed: net result and gross (mid, pre-cost) result on the quantity actually sold
            bought, sold = pos["bought_qty"], pos["sold_qty"]
            avg_cost = pos["cost"] / bought if bought else ZERO
            net = pos["proceeds"] - avg_cost * sold
            mid_cost = pos["mid_buy"] / bought * sold if bought else ZERO
            self.trades.append({
                "symbol": sym, "entry_day": int(pos["entry_day"]), "exit_day": day,
                "net_pnl": float(net), "net_return": float(net / (avg_cost * sold)) if sold else 0.0,
                "gross_return_mid": float(pos["mid_sell"] / mid_cost - 1) if mid_cost else 0.0,
                "fees": float(pos["fees"]), "cost": float(avg_cost * sold)})
            del self.position_cost[sym]

    # ------------------------------------------------------------------ submission
    def _expected_exit_proceeds(self, day: int) -> Decimal:
        total = ZERO
        for o in self.orders:
            if o.side == "SELL":
                a = self.m.asof(o.symbol, day) if self.m.has(o.symbol) else None
                if a is not None and not a[2]:
                    total += o.remaining * d(a[0]) * (1 - self.slip - self.fee_reserve)
        return total

    def available(self, day: int) -> Decimal:
        return self.ledger.cash - self._pending_buy_reserve() + self._expected_exit_proceeds(day)

    def _submit(self, day: int, intents: list[Intent]) -> None:
        sub_slot = (day + self.cfg.delay_days) * 24
        for it in intents:
            if execution_eligibility(it.symbol, day) != "UNSCREENED":
                raise InvariantViolation("execution eligibility hook must stay UNSCREENED")
            if not self.m.has(it.symbol):
                self._log("SKIPPED", day, symbol=it.symbol, side=it.side, reason="NO_MARKET_DATA")
                continue
            if it.side == "BUY":
                self._submit_buy(day, sub_slot, it)
            else:
                self._submit_sell(day, sub_slot, it)

    def _submit_buy(self, day: int, sub_slot: int, it: Intent) -> None:
        liq = self.m.median_qv(it.symbol, day)
        if liq is None:
            self._log("SKIPPED", day, symbol=it.symbol, side="BUY", reason="NO_LIQUIDITY_HISTORY")
            return
        cap = d(liq) * self.order_cap
        room = self.available(day) / (1 + self.fee_reserve)
        target = room if it.notional is None else d(float(it.notional))
        notional = min(target, cap, room)
        if notional < self.min_notional:
            binding = ("LIQUIDITY_CAP" if cap < self.min_notional else
                       "INSUFFICIENT_CASH" if room < self.min_notional else "TARGET_TOO_SMALL")
            self._log("SKIPPED", day, symbol=it.symbol, side="BUY",
                      reason="BELOW_MINIMUM_NOTIONAL", binding=binding, notional=str(notional),
                      minimum=str(self.min_notional))
            return
        if notional < target:
            self._log("SIZE_CAPPED", day, symbol=it.symbol, target=str(target), notional=str(notional),
                      liquidity_cap=str(cap))
        oid = self.next_order_id
        self.next_order_id += 1
        expiry = sub_slot + self.cfg.entry_expiry_hours
        self.orders.append(Order(oid, it.symbol, "BUY", it.kind, day, sub_slot + 1, expiry, notional,
                                 sub_slot + 1, notional, note=it.note))
        if self.ledger.held(it.symbol) == 0:
            self.entry_day[it.symbol] = day

    def _submit_sell(self, day: int, sub_slot: int, it: Intent) -> None:
        free = self._unreserved(it.symbol)
        qty = free if it.qty is None else min(it.qty, free)
        if qty <= 0:
            self._log("SKIPPED", day, symbol=it.symbol, side="SELL", reason="NO_UNRESERVED_HOLDINGS")
            return
        if it.kind == "TRIM":
            a = self.m.asof(it.symbol, day)
            if a is None or qty * d(a[0]) < self.min_notional:
                self._log("SKIPPED", day, symbol=it.symbol, side="SELL", reason="BELOW_MINIMUM_NOTIONAL")
                return
        oid = self.next_order_id
        self.next_order_id += 1
        self.orders.append(Order(oid, it.symbol, "SELL", it.kind, day, sub_slot + 1, None, qty,
                                 sub_slot + 1, qty, note=it.note))

    # ------------------------------------------------------------------ valuation
    def _mark(self, day: int) -> tuple[dict[str, float], float, dict[str, dict[str, Any]], float]:
        """(equity per scenario, invested value a, stranded details, equity a as Decimal-free float)."""
        cash = float(self.ledger.cash)
        eq = {k: cash for k in SCENARIOS}
        invested = 0.0
        strand: dict[str, dict[str, Any]] = {}
        h = float(self.cfg.haircut)
        for sym, q in self.ledger.holdings.items():
            a = self.m.asof(sym, day)
            if a is None:
                raise InvariantViolation(f"{sym} held without any observed price")
            price, age, stranded = a
            fq = float(q)
            if age > 0:
                self.stale_marks.append((day, sym, age))
            if stranded and sym in self.credited_pending:
                stranded = False  # credited swap in its interruption: last price, no haircut
            if stranded:
                sc = terminal_scenarios(fq, price, h)
                eq["a"] += sc["a_last_observed_price"]
                eq["b"] += sc["b_last_price_less_haircut"]
                eq["c"] += sc["c_zero_unresolved_bound"]
                strand[sym] = {"qty": fq, "last_price": price, "age_slots": age, "day": day}
            else:
                v = fq * price
                for k in SCENARIOS:
                    eq[k] += v
            invested += fq * price
        return eq, invested, strand, eq["a"]

    # ------------------------------------------------------------------ corporate actions
    def _corporate(self, day: int) -> None:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for ev in self.corp:
            if ev.get("type") == "FORK_DISTRIBUTION":
                groups.setdefault((str(ev["event_id"]), str(ev["old_symbol"])), []).append(ev)
        handled_forks: set[tuple[str, str]] = set()
        for ev in self.corp:
            old = ev["old_symbol"]
            event_id = str(ev["event_id"])
            operation = str(ev.get("type", "TOKEN_SWAP"))
            mapping_id = str(ev.get("mapping_id", event_id))
            if operation == "FORK_DISTRIBUTION":
                fork_key = (event_id, old)
                if fork_key in handled_forks:
                    continue
                handled_forks.add(fork_key)
                mappings = groups[fork_key]
                if any(not row.get("verified") for row in mappings):
                    continue
                due_slot = max(int(row["old_last_slot"]) for row in mappings)
                if day * 24 <= due_slot or self.ledger.held(old) <= 0:
                    continue
                if any(not self.m.has(str(row["successor"])) or self.m.asof(str(row["successor"]), day) is None
                       or day * 24 < int(row.get("successor_first_slot", -1)) for row in mappings):
                    continue
                credits = [(str(row["successor"]), d(row.get("ratio", row["new_units"])))
                           for row in mappings]
                q = self.ledger.held(old)
                outputs = self.ledger.distribute(old, credits, event_id)
                for row in mappings:
                    mid = str(row.get("mapping_id", row["event_id"]))
                    self.converted.add(mid)
                    new = str(row["successor"])
                    self.entry_day[new] = min(self.entry_day.get(new, day), self.entry_day.get(old, day))
                for o in [x for x in self.orders if x.symbol == old]:
                    self.orders.remove(o)
                self.position_cost.pop(old, None)
                self.credited_pending.discard(old)
                self._log("CORPORATE_ACTION_APPLIED", day, event_id=event_id, old=old,
                          successors={k: str(v) for k, v in outputs.items()}, qty_old=str(q),
                          trading_during_interruption=False)
                continue

            q = self.ledger.held(old)
            if q <= 0 or mapping_id in self.converted or day * 24 <= int(ev["old_last_slot"]):
                continue
            if not ev["verified"]:
                if mapping_id not in self.warned_unverified:
                    self.warned_unverified.add(mapping_id)
                    self._log("CORPORATE_ACTION_UNVERIFIED", day, event_id=event_id, symbol=old,
                              status=ev["evidence_status"], result="no successor asset created; position remains stranded")
                continue
            new = str(ev["successor"])
            if (not self.m.has(new) or self.m.asof(new, day) is None
                    or day * 24 < int(ev.get("successor_first_slot", -1))):
                continue
            ratio = d(ev.get("ratio", d(ev["new_units"]) / d(ev["old_units"])))
            qty_new = self.ledger.convert_ratio(old, new, ratio, f"{event_id} {ev.get('ratio_text', ratio)}")
            self.converted.add(mapping_id)
            for o in [x for x in self.orders if x.symbol == old]:
                self.orders.remove(o)
                self._log("ORDER_CANCELLED_CORPORATE_ACTION", day, order_id=o.order_id, symbol=old)
            pos = self.position_cost.pop(old, None)
            if pos is not None:
                pos = scale_position_cost_for_ratio(pos, ratio)
                current = self.position_cost.get(new)
                if current is None:
                    self.position_cost[new] = pos
                else:
                    for field in ("qty", "cost", "fees", "mid_buy", "mid_sell", "proceeds", "sold_qty", "bought_qty"):
                        current[field] += pos[field]
                    current["entry_day"] = min(current["entry_day"], pos["entry_day"])
            self.credited_pending.discard(old)
            self.entry_day[new] = min(self.entry_day.get(new, day), self.entry_day.get(old, day))
            self._log("CORPORATE_ACTION_APPLIED", day, event_id=event_id, mapping_id=mapping_id,
                      old=old, new=new, qty_old=str(q), qty_new=str(qty_new),
                      trading_during_interruption=False,
                      interruption_slots=max(0, int(self.m.series[new].hours[0]) - int(ev["old_last_slot"]) - 1))

    # ------------------------------------------------------------------ main loop
    def run(self) -> SimResult:
        cfg = self.cfg
        days = np.arange(cfg.first_day, cfg.last_day + 2, dtype=np.int64)  # last measurement D+1
        eq_curves = {k: np.zeros(len(days)) for k in SCENARIOS}
        exposure = np.zeros(len(days))
        planned: dict[int, float] = {}
        stranded_all: dict[str, dict[str, Any]] = {}
        decisions: dict[int, list[dict[str, Any]]] = {}
        for n, day_np in enumerate(days):
            day = int(day_np)
            self._process(day * 24)
            self._corporate(day)
            eqs, invested, strand, eq_a = self._mark(day)
            for k in SCENARIOS:
                eq_curves[k][n] = eqs[k]
            exposure[n] = invested / eq_a if eq_a > 0 else 0.0
            for sym, info in strand.items():
                stranded_all.setdefault(sym, {**info, "first_day": day})
                stranded_all[sym]["last_seen_day"] = day
            if day > cfg.last_day:
                continue
            ctx = self._context(day, eq_a)
            intents = sorted(self.policy.decide(ctx), key=lambda i: 0 if i.side == "SELL" else 1)
            self._submit(day, intents)
            decisions[day] = [{"symbol": i.symbol, "side": i.side, "kind": i.kind} for i in intents]
            planned[day] = self._planned_exposure(day, eq_a)
        pending = [{"order_id": o.order_id, "symbol": o.symbol, "side": o.side, "kind": o.kind,
                    "remaining": str(o.remaining), "due_slot": o.due_slot} for o in self.orders]
        final_marks = {}
        for sym in self.ledger.holdings:
            a = self.m.asof(sym, int(days[-1]))
            assert a is not None
            final_marks[sym] = d(a[0])
        final_dec = self.ledger.equity(final_marks)
        if abs(float(final_dec) - eq_curves["a"][-1]) > 1e-6 * max(1.0, abs(eq_curves["a"][-1])):
            raise InvariantViolation("Decimal equity differs from the float equity curve")
        gross_traded = sum(float(f.gross) for f in self.ledger.fills)
        totals = {"fees": float(self.ledger.fees_paid), "slippage_cost": float(self.slippage_cost),
                  "gross_traded": gross_traded, "fills": float(len(self.ledger.fills))}
        return SimResult(self.policy.name, cfg, days, eq_curves, exposure, planned, self.ledger,
                         self.events, self.trades, self.stale_marks, stranded_all, pending, totals,
                         final_dec, self.held_symbols, decisions)

    def _planned_exposure(self, day: int, eq_a: float) -> float:
        """Intended invested share after this decision's orders (decision-time information)."""
        if eq_a <= 0:
            return 0.0
        total = 0.0
        for sym, q in self.ledger.holdings.items():
            a = self.m.asof(sym, day)
            if a is None:
                continue
            total += float(q - self._pending_sell_qty(sym)) * a[0]
        total += float(sum((o.remaining for o in self.orders if o.side == "BUY"), ZERO))
        return max(0.0, total / eq_a)

    def _context(self, day: int, eq_a: float) -> Context:
        pos: dict[str, PositionView] = {}
        for sym, q in self.ledger.holdings.items():
            a = self.m.asof(sym, day)
            mark, age = (a[0], a[1]) if a else (0.0, 0)
            pos[sym] = PositionView(float(q), mark, self.entry_day.get(sym, day),
                                    self._pending_sell_qty(sym) > 0, age)
        pend = frozenset(o.symbol for o in self.orders if o.side == "BUY")
        b_price = b_above = b_cross = None
        if self.btc is not None:
            j = day - self.btc["d0"]
            p, m200, m50 = self.btc["price"][j], self.btc["ma200"][j], self.btc["ma50"][j]
            b_price = None if np.isnan(p) else float(p)
            b_above = None if np.isnan(m200) or np.isnan(p) else bool(p > m200)
            b_cross = None if np.isnan(m200) or np.isnan(m50) else bool(m50 > m200)
        sig = self.signals.get(day)
        return Context(day, (day + 3) % 7 == 0, _month_first(day), eq_a, float(self.ledger.cash),
                       float(self.available(day)), pos, pend, sig, b_price, b_above, b_cross,
                       self.pe_source)


_FIRST_OF_MONTH: dict[int, bool] = {}


def _month_first(day: int) -> bool:
    if day not in _FIRST_OF_MONTH:
        from datetime import date, timedelta

        _FIRST_OF_MONTH[day] = (date(1970, 1, 1) + timedelta(days=day)).day == 1
    return _FIRST_OF_MONTH[day]


Factory = Callable[[], Policy]
__all__ = ["Simulator", "Intent", "Context", "SignalDay", "PositionView", "SimResult", "Policy",
           "FEE_ASSET"]
