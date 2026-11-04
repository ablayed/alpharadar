"""P4b orchestration: ``python -m src.research.economics.run <command>`` (offline, local only).

Commands: gate | all. ``all`` runs the mandatory primary run first (every policy, then the RANDOM
seeds), then the one-factor-at-a-time sensitivity matrix, then the audit and the verdict.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pickle
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation import registry as R
from ..evaluation import run as RUN
from ..history.store import Layout, canonical_json, write_atomic
from ..history.lifecycle import load_lifecycle
from . import market as MK
from . import policies as PO
from . import reporting as RP
from . import signals as SG
from . import stats as ST
from .config import FEES, SIM_VERSION, Config, config_hash
from .sim import SignalDay, SimResult, Simulator

Array = np.ndarray[Any, Any]
ART = Path("artifacts/p4b")
CACHE = Path("data/research/p4b_cache")
DATA = Path("data/research")
SEEDS = {"bootstrap": 20260401, "random": 20260402, "audit": 20260403}
RANDOM_RUNS = 1000
BOOT_REPS = 2000
BLOCK = 28
CAPITALS = (500, 2000, 10_000, 50_000)
OPEX = (0, 10, 30)
SENS_POLICIES = ("P-B3", "MOM", "BTC-TREND", "BH-BTC")
PRIMARY_POLICIES = ("P-B3", "P-B3-raw", "BH-BTC", "BH-BASKET", "MOM", "BTC-TREND", "BTC-50/200",
                    "EXPO-MATCH-CAUSAL", "EXPO-MATCH-RETRO")
FEE_NAMES = ("kraken_entry", "kraken_10k", "kraken_dynamic", "coinbase_advanced_uk_eu")
SLIPPAGES = (5, 15, 30)
DELAYS = (0, 1, 2)
HURDLE_FEE = 0.0080
HURDLE_SLIP = 0.0015
MONTHS = 42  # 2022-07 .. 2025-12


@dataclasses.dataclass
class World:
    cfg: Config
    market: MK.Market
    signals: dict[int, SignalDay]
    btc: dict[str, Any]
    no_forecast: dict[int, str]
    btc_flag: Array
    fold_info: list[dict[str, Any]]
    consistency: dict[str, Any]
    data_ids: dict[str, str]
    corporate: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    universe: list[str] = dataclasses.field(default_factory=list)
    ends: dict[str, int] = dataclasses.field(default_factory=dict)  # symbol -> last candle slot
    counters: Counter[str] = dataclasses.field(default_factory=Counter)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_world(cfg: Config) -> World:
    d = RUN.development_labels()
    folds = RUN.load_folds()
    res = SG.build_signals(d, folds, cfg.first_day, cfg.last_day)
    sigs: dict[int, SignalDay] = res["signals"]
    syms = sorted({s for sd in sigs.values() for s in sd.symbols} | {"BTCUSDT"})
    layout = Layout(DATA)
    last_slot = (cfg.last_day + 1) * 24
    series: dict[str, MK.MarketSeries] = {}
    for s in syms:
        first = (cfg.first_day - 260) * 24 if s == "BTCUSDT" else (cfg.first_day - 10) * 24
        ms = MK.load_market_series(layout, s, last_slot, first)
        if ms is not None:
            series[s] = ms
    market = MK.Market(series, cfg.first_day, cfg.last_day + 1, cfg.stale_gap_hours,
                       cfg.liq_lookback_days, cfg.liq_min_bars)
    btc = MK.btc_moving_averages(market, cfg.first_day, cfg.last_day + 1)
    n = cfg.last_day + 2 - cfg.first_day
    flag = np.full(n, -1, dtype=np.int8)
    for j in range(n):
        k = cfg.first_day + j - btc["d0"]
        p, m200 = btc["price"][k], btc["ma200"][k]
        if not (np.isnan(p) or np.isnan(m200)):
            flag[j] = 1 if p > m200 else 0
    ids = {"candles_1h_v4": json.loads(Path("artifacts/p3b4/dataset_hashes.json").read_text("utf-8"))
           ["candles_1h_v4"],
           "labels_v1": json.loads(Path("artifacts/p4a/labels_summary.json").read_text("utf-8"))
           ["labels_v1_sha256"],
           "folds_v1": json.loads(Path("artifacts/p4a/folds_v1.json").read_text("utf-8"))["folds_sha256"],
           "p5_gate_v1_1": sha_file(ART / "p5_gate_v1.1.json"), "sim": SIM_VERSION}
    return World(cfg, market, sigs, btc, res["no_forecast"], flag, res["fold_info"],
                 res["consistency"], ids, load_corporate_events())


def load_corporate_events() -> list[dict[str, Any]]:
    """Compatibility view over the one canonical lifecycle source."""
    from datetime import datetime
    from .lifecycle import user_verified_mappings

    out = []
    verified_ids = user_verified_mappings()
    for r in load_lifecycle("v3"):
        if not r["successor_symbol"] or not r["ratio"]:
            continue
        def slot(value: str) -> int:
            if not value or value == "UNKNOWN":
                return -1
            return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()) // 3600
        try:
            ratio = Decimal(r["ratio"])
        except Exception:
            continue
        out.append({"event_id": r["event_id"], "mapping_id": r["mapping_id"],
                    "old_symbol": r["source_symbol"],
                    "successor": r["successor_symbol"], "old_units": Decimal(1),
                    "new_units": ratio, "old_last_slot": slot(r["source_last_candle"]),
                    "successor_first_slot": slot(r["successor_first_candle"]),
                    "verified": r["evidence_status"] in ("VERIFIED_BY_ANNOUNCEMENT", "FETCHED")
                    or r["mapping_id"] in verified_ids,
                    "evidence_status": r["evidence_status"], "ratio_text": r["ratio"],
                    "type": r["type"]})
    return out


def simulate(w: World, policy: str, cfg: Config, **kw: Any) -> SimResult:
    w.counters["simulations_executed"] += 1
    pol = kw.pop("policy_obj", None) or PO.build_policy(policy, cfg, **kw)
    return Simulator(w.market, cfg, pol, w.signals, w.btc, w.corporate,
                     planned_exposure_source=kw.get("pe_source")).run()


def cache_key(w: World, policy: str, cfg: Config, extra: dict[str, Any] | None = None) -> str:
    return config_hash(cfg, policy, {"data": w.data_ids, **(extra or {})})


def cached_summary(w: World, policy: str, cfg: Config, extra: dict[str, Any] | None = None,
                   **kw: Any) -> dict[str, Any]:
    """Run (or load) one simulation and return its deterministic summary + equity curves."""
    key = cache_key(w, policy, cfg, extra)
    path = CACHE / f"{key}.pkl"
    if path.exists():
        w.counters["cache_hits"] += 1
        out: dict[str, Any] = pickle.loads(path.read_bytes())
        return out
    r = simulate(w, policy, cfg, **kw)
    out = pack(w, r)
    if not out["ledger_reconciled"]:
        raise RuntimeError(f"ledger not reconciled: {policy} {cfg}")
    out["cache_key"] = key
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def pack(w: World, r: SimResult) -> dict[str, Any]:
    rec = r.ledger.reconcile()
    return {"policy": r.policy, "config": r.config.as_dict(), "days": r.days, "equity": r.equity,
            "exposure": r.exposure, "planned_exposure": r.planned_exposure, "totals": r.totals,
            "trades": r.trades, "ledger_reconciled": bool(rec["reconciled"]),
            "fills": len(r.ledger.fills), "event_counts": dict(Counter(e["type"] for e in r.events)),
            "event_reasons": dict(Counter(f"{e['type']}:{e.get('reason', e.get('binding', ''))}"
                                          for e in r.events if e.get("reason") or e.get("binding"))),
            "stranded": r.stranded, "held_symbols": sorted(r.held_symbols),
            "final_decimal_equity": str(r.final_decimal_equity), "pending_at_end": r.pending_at_end,
            "decision_buys": {d: sum(1 for x in v if x["side"] == "BUY") for d, v in r.decisions.items()},
            "open_at_end": RP.open_at_end(r.ledger.fills, w.ends),
            "liquidation": RP.liquidation_adjusted(r, w.market)}


def view_metrics(w: World, packed: dict[str, Any], terminal: str = "b") -> dict[str, Any]:
    return ST.summarise(packed["equity"][terminal], packed["days"], packed["exposure"], packed["trades"],
                        packed["totals"], float(packed["config"]["capital"]), w.btc_flag)


def net_economic(packed: dict[str, Any], terminal: str, opex_month: float) -> dict[str, float]:
    eq = packed["equity"][terminal]
    trading = float(eq[-1] - eq[0])
    opex = opex_month * MONTHS
    return {"trading_pnl": trading, "operating_costs": opex, "net_economic_pnl": trading - opex}


# ---------------------------------------------------------------------------------------------
# primary run
# ---------------------------------------------------------------------------------------------

def primary(w: World) -> dict[str, Any]:
    cfg = w.cfg
    out: dict[str, Any] = {}
    live: dict[str, SimResult] = {}
    for name in ("P-B3", "P-B3-raw", "BH-BTC", "BH-BASKET", "MOM", "BTC-TREND", "BTC-50/200"):
        live[name] = simulate(w, name, cfg)
    pe = live["P-B3"].planned_exposure
    live["EXPO-MATCH-CAUSAL"] = simulate(w, "EXPO-MATCH-CAUSAL", cfg, pe_source=pe)
    mean_expo = float(np.mean(live["P-B3"].exposure))
    live["EXPO-MATCH-RETRO"] = simulate(w, "EXPO-MATCH-RETRO", cfg, weight=mean_expo)
    for name, r in live.items():
        out[name] = pack(w, r)
        out[name]["cache_key"] = cache_key(w, name, cfg)
    out["_expo_retro_weight"] = mean_expo
    out["_live"] = live
    return out


def random_runs(w: World, base: SimResult) -> dict[str, Any]:
    """RANDOM-SAMEDATE and RANDOM-TIMING, 1000 seeds each, primary configuration only."""
    cfg = w.cfg
    counts = {d: sum(1 for x in v if x["side"] == "BUY") for d, v in base.decisions.items()}
    mondays = [d for d in base.decisions if (d + 3) % 7 == 0]
    with_call = [d for d in mondays if counts.get(d, 0) > 0]
    rate = len(with_call) / len(mondays)
    pool = [counts[d] for d in with_call]
    res: dict[str, Any] = {"p_b3_mondays": len(mondays), "p_b3_mondays_with_call": len(with_call),
                           "timing_rate": rate, "count_pool_mean": float(np.mean(pool))}
    for tag, label in ((1, "RANDOM-SAMEDATE"), (2, "RANDOM-TIMING")):
        rets, dds, finals = [], [], []
        held: Counter[str] = Counter()
        for seed in range(RANDOM_RUNS):
            rng = np.random.default_rng([SEEDS["random"], tag, seed])
            pol = (PO.RandomSameDate(label, counts, cfg, rng) if tag == 1
                   else PO.RandomTiming(label, rate, pool, cfg, rng))
            r = Simulator(w.market, cfg, pol, w.signals, w.btc, w.corporate).run()
            w.counters["random_simulations"] += 1
            eq = r.equity["b"]
            rets.append(eq[-1] / eq[0] - 1.0)
            dds.append(ST.max_drawdown(eq)[0])
            finals.append(float(eq[-1]))
            if not r.ledger.reconcile()["reconciled"]:
                raise RuntimeError(f"{label} seed {seed}: ledger not reconciled")
            for sym in r.held_symbols:
                held[sym] += 1
        res[label] = {"net_return": np.array(rets), "max_drawdown": np.array(dds),
                      "final_equity": np.array(finals), "runs_holding_symbol": dict(held)}
    return res


# ---------------------------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------------------------

def scenario_grid(base: Config) -> list[dict[str, Any]]:
    """One factor at a time around the primary configuration; terminal and operating-cost
    scenarios are valuation views of the same ledger."""
    rows: list[dict[str, Any]] = []
    rows += [{"factor": "fee", "level": f, "cfg": dataclasses.replace(base, fee=f), "terminal": "b",
              "opex": 10} for f in FEE_NAMES]
    rows += [{"factor": "slippage_bps", "level": s, "cfg": dataclasses.replace(base, slippage_bps=s),
              "terminal": "b", "opex": 10} for s in SLIPPAGES]
    rows += [{"factor": "delay_days", "level": x, "cfg": dataclasses.replace(base, delay_days=x),
              "terminal": "b", "opex": 10} for x in DELAYS]
    rows += [{"factor": "terminal", "level": t, "cfg": base, "terminal": t, "opex": 10} for t in "abc"]
    rows += [{"factor": "capital", "level": c, "cfg": dataclasses.replace(base, capital=c),
              "terminal": "b", "opex": 10} for c in CAPITALS]
    rows += [{"factor": "operating_cost", "level": o, "cfg": base, "terminal": "b", "opex": o}
             for o in OPEX]
    return rows


def sensitivity(w: World) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for policy in SENS_POLICIES:
        for sc in scenario_grid(w.cfg):
            packed = cached_summary(w, policy, sc["cfg"])
            m = view_metrics(w, packed, sc["terminal"])
            ne = net_economic(packed, sc["terminal"], sc["opex"])
            spread = {t: float(packed["equity"][t][-1]) for t in "abc"}
            out.append({"policy": policy, "factor": sc["factor"], "level": sc["level"],
                        "terminal": sc["terminal"], "operating_cost_per_month": sc["opex"],
                        "capital": sc["cfg"].capital, "net_return": m["net_return"],
                        "annualised_return": m["annualised_return"], "max_drawdown": m["max_drawdown"],
                        "total_fees": m["total_fees"], "trades_closed": m["trades_closed"],
                        "final_equity": m["final_equity"], "terminal_final_a": spread["a"],
                        "terminal_final_b": spread["b"], "terminal_final_c": spread["c"],
                        **ne, "cache_key": packed["cache_key"]})
    return out


def maker_bound(w: World, base: SimResult) -> dict[str, Any]:
    """UNVALIDATED_OPTIMISTIC_MAKER: maker fees applied to the SAME fills as a bound only."""
    sched = w.cfg.schedule
    ratio = float(sched.rates(Decimal(0), "maker") / sched.rates(Decimal(0), "taker"))
    days = base.days
    saving = np.zeros(len(days))
    for f in base.ledger.fills:
        k = int(f.actual_slot // 24 - days[0]) + 1
        if 0 <= k < len(days):
            saving[k:] += float(f.fee) * (1.0 - ratio)
    eq = base.equity["b"] + saving
    return {"label": "UNVALIDATED_OPTIMISTIC_MAKER", "status": "BOUND_ONLY_NOT_A_RESULT",
            "maker_to_taker_ratio": ratio, "final_equity_b": float(eq[-1]),
            "net_return": float(eq[-1] / eq[0] - 1.0),
            "note": "maker fees on the same fills: no passive fill, queue position or adverse "
                    "selection is modelled, so this is an upper bound on what lower fees could do"}


def hurdle() -> dict[str, float]:
    return {"round_trip_cost_hurdle": 2 * (HURDLE_FEE + HURDLE_SLIP), "taker_fee_per_side": HURDLE_FEE,
            "slippage_per_side": HURDLE_SLIP}


def json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def dump(path: Path, obj: Any) -> str:
    body = (json.dumps(obj, indent=2, sort_keys=True, default=json_default) + "\n").encode()
    write_atomic(path, body)
    return hashlib.sha256(body).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.research.economics.run")
    ap.add_argument("command", choices=["gate", "all", "verify"])
    args = ap.parse_args(argv)
    if args.command == "gate":
        from .gate import main as gate_main

        return gate_main()
    from .report import cmd_verify, run_all

    return cmd_verify() if args.command == "verify" else run_all()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["World", "build_world", "primary", "random_runs", "sensitivity", "maker_bound", "FEES",
           "R", "canonical_json", "time"]
