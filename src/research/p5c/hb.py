"""H_B: Track B TB1 versus BTC-TREND on the unchanged ``portfolio_sim_v1.2`` simulator.

Shared by REHEARSAL and HOLDOUT. The frozen ``Config`` refuses any window that reaches the locked
holdout; HOLDOUT mode therefore uses ``WindowConfig`` (a subclass that drops only that window
check) and only after a durable opening claim. Market bars are loaded here with an explicit
bar-open cap (``(last_day+1)*24-1``), because the frozen default would also read the 00:00 bar of
the day after the last decision day.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ..economics import policies as PO
from ..economics.config import FEES, Config
from ..p5b import engine as E
from ..p5b import stats as S
from . import constants as K
from .access import AccessDenied, DataAccess, Mode

WORDING_NON_REJECTION = ("Insufficient evidence that TB1 has a higher mean daily net log return than "
                         "BTC-TREND, or the observed drawdown condition failed. Failing to reject is not "
                         "evidence of no harm. The drawdown condition is an observed gate, not a "
                         "non-inferiority test.")
WORDING_SUCCESS = ("Evidence of a higher net return than BTC-TREND on this holdout, without a worse "
                   "observed drawdown. This does not claim statistically that drawdown risk is no worse.")
DD_TOL = 1e-12


@dataclass(frozen=True)
class WindowConfig(Config):
    """Config that omits only the 'window may not reach the holdout' check (HOLDOUT mode only)."""

    def __post_init__(self) -> None:
        if self.fee not in FEES:
            raise ValueError(f"unknown fee schedule {self.fee}")
        if self.fee_side not in ("taker", "maker"):
            raise ValueError("fee_side must be taker or maker")
        if self.first_day > self.last_day:
            raise ValueError("empty simulation window")


def make_config(mode: Mode, first_day: int, last_day: int, claim: Any = None) -> Config:
    if mode is Mode.REHEARSAL:
        return Config(first_day=first_day, last_day=last_day)   # frozen guard stays in force
    if claim is None:
        raise AccessDenied("a window reaching the holdout needs a durable opening claim")
    return WindowConfig(first_day=first_day, last_day=last_day)


def verify_tb1_policy(policy: dict[str, Any]) -> None:
    from ..targets import panel
    expected = {"candidate": "TB1", "vol_target": E.VOL_TARGET, "vol_window_days": panel.SIGMA_DAYS,
                "rebalance_band_percentage_points": E.BAND * 100.0,
                "round_trip_cap_per_asset_per_utc_year": E.ROUND_TRIP_CAP,
                "annualisation_days": E.ANNUALISE, "simulator": "portfolio_sim_v1.2"}
    for key, value in expected.items():
        if policy.get(key) != value:
            raise RuntimeError(f"TB1 policy file differs from the engine constant {key}: "
                               f"{policy.get(key)!r} != {value!r}")


def decide(p: float, dd_tb1: float, dd_ref: float) -> tuple[bool, bool, bool]:
    """(p < alpha, observed drawdown not worse, both). Failure of either is an overall non-rejection."""
    cond_p = bool(p < K.HB["alpha"])
    cond_dd = bool(dd_tb1 <= dd_ref + DD_TOL)
    return cond_p, cond_dd, bool(cond_p and cond_dd)


def tail_gate(world: E.World) -> dict[str, Any]:
    """Final-mark tail check with the frozen definitions: a symbol with no usable as-of mark, or a
    stranded one (no later bar and older than G hours), at last_day+1 is a deficiency."""
    day = world.cfg.last_day + 1
    out: dict[str, Any] = {"final_mark_day": day, "symbols": {}, "ok": True}
    for sym in E.ASSETS:
        a = world.market.asof(sym, day)
        ok = a is not None and not a[2]
        out["symbols"][sym] = {"mark_available": a is not None, "age_hours": None if a is None else a[1],
                               "stranded": None if a is None else a[2], "ok": bool(ok)}
        out["ok"] = bool(out["ok"] and ok)
    return out


def mondays(first_day: int, last_day: int) -> list[int]:
    return [d for d in range(first_day, last_day + 1) if (d + 3) % 7 == 0]


def load_world(access: DataAccess, cfg: Config) -> E.World:
    last_slot = (cfg.last_day + 1) * 24 - 1          # last bar OPEN permitted: 23:00 of the last day
    series = {}
    for sym, pre in ((E.BTC, 260), (E.ETH, 10)):
        loaded = access.load_market_series(sym, "HB_MARKET", (cfg.first_day - pre) * 24, last_slot)
        if loaded is None:
            raise RuntimeError(f"{sym} hourly candles are unavailable")
        if len(loaded.hours) and int(loaded.hours.max()) > last_slot:
            raise AccessDenied("a bar beyond the H_B cap was loaded")
        series[sym] = loaded
    return E.build_world(cfg, access.layout, series)


def run_pair(world: E.World, root: Path = Path(".")) -> dict[str, Any]:
    policy_doc = json.loads((root / K.TB1_POLICY).read_text("utf-8"))
    verify_tb1_policy(policy_doc)
    cfg = world.cfg
    empty = np.full(1, np.nan)
    tables = E.SignalTables(0, empty, empty, empty, empty, empty, world.btc_sigma_daily, int(world.btc["d0"]))
    tb1 = E.TargetWeightPolicy("TB1", E.candidate_signal("TB1", tables))
    ref = PO.build_policy("BTC-TREND", cfg)
    res_tb1 = E.run_policy(world, tb1)
    res_ref = E.run_policy(world, ref)
    return {"TB1": res_tb1, "BTC-TREND": res_ref, "tb1_policy": tb1, "policy_doc": policy_doc}


def evaluate_pair(world: E.World, runs: dict[str, Any]) -> dict[str, Any]:
    cfg = world.cfg
    res_tb1, res_ref, tb1 = runs["TB1"], runs["BTC-TREND"], runs["tb1_policy"]
    rep_tb1 = E.replay_accounting(world, res_tb1, mondays_only=True)
    rep_ref = E.replay_accounting(world, res_ref, mondays_only=True)
    days = np.asarray(res_tb1.days, dtype=np.int64)
    if not np.array_equal(days, np.asarray(res_ref.days, dtype=np.int64)):
        raise E.IntegrityError("TB1 and BTC-TREND daily axes differ")
    eq_t = np.asarray(res_tb1.equity["b"], dtype=np.float64)
    eq_r = np.asarray(res_ref.equity["b"], dtype=np.float64)
    stat = S.paired_b13(eq_t, eq_r, days)
    dd_t, dd_r = S.max_drawdown_fraction(eq_t), S.max_drawdown_fraction(eq_r)
    p = float(stat["p_one_sided_reference"])
    cond_p, cond_dd, success = decide(p, dd_t, dd_r)
    decision_days = [int(r["day"]) for r in tb1.decisions]
    expected = mondays(cfg.first_day, cfg.last_day)
    if decision_days != expected:
        raise E.IntegrityError("TB1 decision days differ from the Monday calendar")

    def side(name: str, res: Any, rep: dict[str, Any], eq: Any, dd: float) -> dict[str, Any]:
        return {"policy": name, "initial_equity": float(eq[0]), "final_equity": float(eq[-1]),
                "total_net_return": float(eq[-1] / eq[0] - 1.0), "max_drawdown": dd,
                "fills": len(res.ledger.fills), "min_cash": float(np.min(rep["cash"])),
                "max_total_exposure": float(np.nanmax(rep["btc_share"] + rep["eth_share"])),
                "max_relative_equity_error": float(rep["max_relative_equity_error"]),
                "fees_paid": float(res.totals["fees"]), "slippage_cost": float(res.totals["slippage_cost"]),
                "ledger_reconciled": bool(res.ledger.reconcile()["reconciled"])}

    return {
        "hypothesis": "H_B", "candidate": "TB1", "comparator": "BTC-TREND (P4b BtcSwitch)",
        "alpha_one_sided": K.HB["alpha"], "statistic": "B13 = mean(daily paired net log-return difference) * 365",
        "b13": stat, "p_one_sided": p,
        "condition_p_below_alpha": cond_p, "condition_observed_drawdown_not_worse": cond_dd,
        "drawdown": {"tb1": dd_t, "btc_trend": dd_r, "difference": dd_t - dd_r, "tolerance": DD_TOL,
                     "note": "observed gate, not a statistical non-inferiority test"},
        "decision": "SUCCESS_BOTH_CONDITIONS" if success else "NON_REJECTION_OR_GATE_FAILED",
        "wording": WORDING_SUCCESS if success else WORDING_NON_REJECTION,
        "calendar": {"first_day": cfg.first_day, "last_day": cfg.last_day,
                     "first_day_date": S.day_to_date(cfg.first_day).isoformat(),
                     "last_decision_day_date": S.day_to_date(cfg.last_day).isoformat(),
                     "first_monday": S.day_to_date(decision_days[0]).isoformat() if decision_days else None,
                     "last_monday": S.day_to_date(decision_days[-1]).isoformat() if decision_days else None,
                     "monday_decisions": len(decision_days),
                     "final_mark_day_index": int(days[-1]),
                     "final_mark_asof_utc": S.day_to_date(int(days[-1])).isoformat() + "T00:15:00Z",
                     "equity_days": int(len(days)), "return_days": int(stat["n_days"]),
                     "execution": "next hourly bar open after the D 00:15 decision (slot 24D+1)",
                     "marking": "as-of D 00:15 close of the bar opened D-1 23:00; last mark at last_day+1",
                     "last_bar_open_cap": "23:00 of last_day (explicit load cap)"},
        "config": cfg.as_dict(),
        "tb1": side("TB1", res_tb1, rep_tb1, eq_t, dd_t),
        "btc_trend": side("BTC-TREND", res_ref, rep_ref, eq_r, dd_r),
        "round_trip_cap_blocked_orders": len(tb1.blocked),
    }


def run_hb(access: DataAccess, first_day: int, last_day: int, claim: Any = None
           ) -> tuple[dict[str, Any], dict[str, Any], E.World]:
    cfg = make_config(access.mode, first_day, last_day, claim)
    world = load_world(access, cfg)
    gate = tail_gate(world)
    if not gate["ok"]:
        raise E.IntegrityError(f"H_B market tail deficiency at the final mark: {gate}")
    runs = run_pair(world)
    return evaluate_pair(world, runs), runs, world


def window_days(start: date, end: date) -> tuple[int, int]:
    return K.day_idx(start), K.day_idx(end)
