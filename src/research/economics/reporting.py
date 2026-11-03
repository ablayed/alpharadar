"""Reporting helpers shared by the P4b.1 outputs: positions open at a series end, liquidation-adjusted
final equity, and the trading-return / economic-result columns."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from .ledger import Fill
from .market import Market


def open_at_end(fills: list[Fill], ends: dict[str, int]) -> dict[str, float]:
    """Quantity held in each symbol of ``ends`` immediately after the symbol's last candle slot
    (positive only). Reconstructed from the fills alone, so conversions after the end never count."""
    out: dict[str, float] = {}
    last: dict[str, Fill] = {}
    for f in fills:
        end = ends.get(f.symbol)
        if end is not None and f.actual_slot <= end:
            last[f.symbol] = f
    for sym, f in last.items():
        if f.holdings_after > 0:
            out[sym] = float(f.holdings_after)
    return out


def liquidation_adjusted(r: Any, market: Market) -> dict[str, Any]:
    """Final equity after charging each open, still-trading position its exit slippage and exit fee
    at the final as-of mark. Stranded holdings keep their scenario value and are not charged an exit.
    The charge is a notional one: liquidity caps and gaps on the exit day are not modelled."""
    cfg = r.config
    day = int(r.days[-1])
    horizon = day * 24
    vol = sum((f.gross for f in r.ledger.fills if horizon - 30 * 24 <= f.actual_slot < horizon),
              Decimal(0))
    rate = float(cfg.schedule.rates(vol, cfg.fee_side))
    slip = cfg.slippage_bps / 10_000
    charge, detail = 0.0, {}
    for sym, q in r.ledger.holdings.items():
        a = market.asof(sym, day)
        if a is None or a[2]:
            detail[sym] = {"qty": float(q), "charge": 0.0, "reason": "STRANDED_NO_EXIT_CHARGE"}
            continue
        value = float(q) * a[0]
        slip_cost = value * slip
        fee = (value - slip_cost) * rate
        charge += slip_cost + fee
        detail[sym] = {"qty": float(q), "mark_value": value, "slippage": slip_cost, "fee": fee,
                       "charge": slip_cost + fee}
    return {"exit_charge": charge, "fee_rate": rate, "slippage": slip,
            "final_equity_asof": {k: float(v[-1]) for k, v in r.equity.items()},
            "final_equity_liquidation_adjusted": {k: float(v[-1]) - charge for k, v in r.equity.items()},
            "positions": detail}


def economic_columns(packed: dict[str, Any], terminal: str, opex_month: float, months: int = 42,
                     ) -> dict[str, float]:
    """Trading return (inside the account), operating costs paid OUTSIDE the account, and the total
    economic result as a share of the starting capital."""
    eq = packed["equity"][terminal]
    cap = float(packed["config"]["capital"])
    trading_pnl = float(eq[-1] - eq[0])
    opex = opex_month * months
    liq = packed["liquidation"]
    return {"trading_return": trading_pnl / float(eq[0]), "trading_pnl_usdt": trading_pnl,
            "operating_costs_external_usdt": opex,
            "economic_result_pct_of_start": (trading_pnl - opex) / cap,
            "final_equity_asof": float(eq[-1]),
            "final_equity_liquidation_adjusted": float(liq["final_equity_liquidation_adjusted"][terminal])}
