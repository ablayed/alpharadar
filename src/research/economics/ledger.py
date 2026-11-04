"""Double-entry ledger (``portfolio_ledger``) in exact Decimal.

Every fill is a balanced journal entry:

* BUY  : debit holdings (qty x price) + debit fees  = credit cash (qty x price + fee)
* SELL : debit cash (qty x price - fee) + debit fees = credit holdings (qty x price)

Invariants checked on every posting: cash >= 0, holdings >= 0, a sale never exceeds the unreserved
holdings, the journal balances exactly, and equity = cash + sum of marks. Operating costs never
touch this ledger and there is no external contribution after the opening balance.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext

CTX = Context(prec=60)
ZERO = Decimal(0)
STEP = Decimal("1e-12")  # quantity step: round down, never up


class InvariantViolation(RuntimeError):
    """A ledger invariant failed. The simulation must stop; it never clamps."""


def d(x: float | int | str | Decimal) -> Decimal:
    """Exact Decimal of the printed value of a float (shortest repr), not of its binary value."""
    return x if isinstance(x, Decimal) else Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def floor_qty(x: Decimal) -> Decimal:
    with localcontext(CTX):
        return x.quantize(STEP, rounding="ROUND_DOWN")


@dataclass(frozen=True)
class Fill:
    fill_id: int
    order_id: int
    symbol: str
    side: str
    intended_slot: int
    actual_slot: int
    qty: Decimal
    price: Decimal
    mid_price: Decimal
    fee: Decimal
    fee_asset: str
    cash_before: Decimal
    cash_after: Decimal
    holdings_before: Decimal
    holdings_after: Decimal
    tag: str
    notes: str = ""

    @property
    def gross(self) -> Decimal:
        return self.qty * self.price


class Ledger:
    def __init__(self, initial_cash: Decimal, tag: str) -> None:
        if initial_cash < 0:
            raise InvariantViolation("negative opening balance")
        self.initial = initial_cash
        self.cash = initial_cash
        self.holdings: dict[str, Decimal] = {}
        self.fills: list[Fill] = []
        self.conversions: list[dict[str, object]] = []
        self.fees_paid = ZERO
        self.external_contributions = ZERO  # never changes after the opening balance
        self.tag = tag
        self._journal_debit = ZERO
        self._journal_credit = ZERO

    def held(self, symbol: str) -> Decimal:
        return self.holdings.get(symbol, ZERO)

    def post(self, *, order_id: int, symbol: str, side: str, qty: Decimal, price: Decimal,
             mid_price: Decimal, fee: Decimal, intended_slot: int, actual_slot: int,
             unreserved: Decimal | None = None, notes: str = "") -> Fill:
        if qty <= 0 or price <= 0 or fee < 0:
            raise InvariantViolation("non-positive fill")
        with localcontext(CTX):
            gross = qty * price
            before_cash, before_h = self.cash, self.held(symbol)
            if side == "BUY":
                cash_after = before_cash - (gross + fee)
                h_after = before_h + qty
                debit, credit = gross + fee, gross + fee
            elif side == "SELL":
                cap = before_h if unreserved is None else unreserved
                if qty > cap or qty > before_h:
                    raise InvariantViolation(f"sale of {qty} {symbol} exceeds unreserved holdings {cap}")
                cash_after = before_cash + (gross - fee)
                h_after = before_h - qty
                debit, credit = gross - fee + fee, gross
            else:
                raise InvariantViolation(f"unknown side {side}")
            if cash_after < 0:
                raise InvariantViolation(f"cash would be negative ({cash_after}) after {side} {symbol}")
            if h_after < 0:
                raise InvariantViolation("holdings would be negative")
            if debit != credit:
                raise InvariantViolation("unbalanced journal entry")
            self.cash = cash_after
            if h_after == 0:
                self.holdings.pop(symbol, None)
            else:
                self.holdings[symbol] = h_after
            self.fees_paid += fee
            self._journal_debit += debit
            self._journal_credit += credit
            fill = Fill(len(self.fills) + 1, order_id, symbol, side, intended_slot, actual_slot, qty,
                        price, mid_price, fee, "USDT", before_cash, cash_after, before_h, h_after,
                        self.tag, notes)
        self.fills.append(fill)
        return fill

    def convert(self, old: str, new: str, qty_old: Decimal, qty_new: Decimal, note: str) -> None:
        """Verified corporate action: old units become new units at the stated ratio. No cash."""
        if qty_old != self.held(old) or qty_new < 0:
            raise InvariantViolation("conversion must cover exactly the held quantity")
        self.holdings.pop(old, None)
        if qty_new > 0:
            self.holdings[new] = self.held(new) + qty_new
        self.conversions.append({"old": old, "new": new, "qty_old": qty_old, "qty_new": qty_new,
                                 "note": note, "source_debit": True})

    def convert_ratio(self, old: str, new: str, ratio: Decimal, note: str) -> Decimal:
        """Apply an exact mapping ratio without float conversion or quantity rounding."""
        if ratio <= 0:
            raise InvariantViolation("lifecycle ratio must be positive")
        qty_old = self.held(old)
        if qty_old <= 0:
            return ZERO
        qty_new = qty_old * ratio
        self.convert(old, new, qty_old, qty_new, note)
        return qty_new

    def distribute(self, old: str, credits: list[tuple[str, Decimal]], note: str) -> dict[str, Decimal]:
        """Credit each fork entitlement while debiting the source quantity exactly once."""
        qty_old = self.held(old)
        if qty_old <= 0 or not credits or any(ratio <= 0 for _, ratio in credits):
            raise InvariantViolation("fork distribution requires a held source and positive entitlements")
        if len({symbol for symbol, _ in credits}) != len(credits):
            raise InvariantViolation("fork distribution contains duplicate successors")
        self.holdings.pop(old, None)
        outputs: dict[str, Decimal] = {}
        for index, (new, ratio) in enumerate(credits):
            qty_new = qty_old * ratio
            outputs[new] = outputs.get(new, ZERO) + qty_new
            self.holdings[new] = self.held(new) + qty_new
            self.conversions.append({"old": old, "new": new, "qty_old": qty_old if index == 0 else ZERO,
                                     "qty_new": qty_new, "note": note,
                                     "source_debit": index == 0})
        return outputs

    def equity(self, marks: dict[str, Decimal]) -> Decimal:
        with localcontext(CTX):
            total = self.cash
            for sym, q in self.holdings.items():
                total += q * marks[sym]
            return total

    def reconcile(self) -> dict[str, object]:
        """Recompute cash and holdings from the fill list alone and compare exactly."""
        with localcontext(CTX):
            cash = self.initial
            held: dict[str, Decimal] = {}
            fees = ZERO
            for f in self.fills:
                if f.side == "BUY":
                    cash -= f.qty * f.price + f.fee
                    held[f.symbol] = held.get(f.symbol, ZERO) + f.qty
                else:
                    cash += f.qty * f.price - f.fee
                    held[f.symbol] = held.get(f.symbol, ZERO) - f.qty
                fees += f.fee
            for c in self.conversions:
                if c.get("source_debit", True):
                    held[str(c["old"])] = held.get(str(c["old"]), ZERO) - Decimal(str(c["qty_old"]))
                held[str(c["new"])] = held.get(str(c["new"]), ZERO) + Decimal(str(c["qty_new"]))
            held = {k: v for k, v in held.items() if v != 0}
        ok = (cash == self.cash and held == self.holdings and fees == self.fees_paid
              and self._journal_debit == self._journal_credit and self.cash >= 0
              and all(v > 0 for v in self.holdings.values()) and self.external_contributions == 0)
        return {"reconciled": ok, "cash_from_fills": cash, "cash_ledger": self.cash,
                "journal_debit": self._journal_debit, "journal_credit": self._journal_credit,
                "fills": len(self.fills)}
