"""Ledger-checked paper attribution; no market reads or counterfactual outcomes."""

from decimal import Context, Decimal, localcontext

from .operations import _adverse, _costs, _journal_fills
from .paper import EXECUTION, OPENING, SLIPPAGE


def economic_report(path, account, terminal_book):
    with localcontext(Context(prec=64)):
        fills = _journal_fills(path, account)
        costs = _costs(fills)
        units = basis = realised = spread = impact = Decimal(0)
        for side, quantity, price, fee, bid, ask in fills:
            spread += quantity * (ask - bid) / 2
            quote = ask if side == "buy" else bid
            impact += quantity * abs(price - quote)
            if side == "buy":
                if units:
                    raise ValueError("unexpected multiple open paper clips")
                units, basis = quantity, quantity * price + fee
            elif side == "sell" and units == quantity:
                realised += quantity * price - fee - basis
                units = basis = Decimal(0)
            else:
                raise ValueError("paper attribution position mismatch")
        balance = account["balance"]
        if balance.units != units or balance.cash != OPENING.cash + realised - basis:
            raise ValueError("paper attribution failed cash and position reconciliation")
        unrealised = equity = exposure = downside = None
        if terminal_book is not None:
            gross_exit = units * _adverse(terminal_book.bid, "sell", SLIPPAGE)
            exposure = gross_exit * (1 - EXECUTION.fee_rate)
            equity = balance.cash + exposure
            unrealised = exposure - basis
            downside = min(Decimal(0), realised + unrealised)
            if equity - OPENING.cash != realised + unrealised:
                raise ValueError("marked P&L attribution failed")
        return {
            "realised_pnl_net": realised,
            "unrealised_pnl_after_modeled_exit": unrealised,
            "cost_basis_including_entry_fee": basis,
            "net_liquidation_equity": equity,
            "net_liquidation_exposure": exposure,
            "cash": balance.cash,
            "units": units,
            "negative_pnl_at_terminal_mark": downside,
            "observed_half_spread_cost": spread,
            "modeled_slippage_and_rounding": impact,
            **costs,
            "abstention_opportunity_cost": None,
            "abstention_opportunity_cost_reason": "no-frozen-shadow-comparator",
        }
