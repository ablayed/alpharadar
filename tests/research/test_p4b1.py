"""P4b.1 tests T102-T107: corporate actions in the window, liquidation-adjusted equity, LF writers."""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from src.research.economics import audit as AU
from src.research.economics import events as E
from src.research.economics import market as MK
from src.research.economics import report as RPT
from src.research.economics import reporting as RP
from src.research.economics import run as RN
from src.research.economics import v11 as V
from src.research.evaluation import registry as REG
from src.research.evaluation.p501a import write_p501a_verdict
from src.research.history.store import Layout, RunLog, write_atomic

from test_p4b import D0, Script, buy, cfg_test, run, sell, series

ROOT = Path(__file__).resolve().parents[2]
HOUR_MS = 3_600_000


def event(verified: bool = True, units: tuple[float, float] = (1.0, 1.0), old_last: int | None = None,
          new_first: int | None = None) -> dict[str, Any]:
    return {"event_id": "SWAP", "old_symbol": "X", "successor": "Y", "old_units": units[0],
            "new_units": units[1], "old_last_slot": (D0 + 5) * 24 if old_last is None else old_last,
            "successor_first_slot": (D0 + 7) * 24 if new_first is None else new_first,
            "verified": verified, "evidence_status": "FETCHED" if verified else "PENDING_USER_VERIFICATION",
            "ratio_text": "1 X : 1 Y"}


# ---------------------------------------------------------------------------------------------
# T102 a 1:1 swap with a successor price series
# ---------------------------------------------------------------------------------------------

def test_t102_one_to_one_swap_credits_the_ratio_keeps_series_separate_and_marks_the_successor() -> None:
    old_last, new_first = (D0 + 5) * 24, (D0 + 7) * 24
    x = series("X", price=100.0, end_slot=old_last)
    y = series("Y", price=lambda day: 100.0 if day < D0 + 12 else 130.0, days=(D0 + 7, D0 + 40))
    plan = {D0 + 2: [buy("X", 500)], D0 + 6: [sell("X")], D0 + 12: [sell("Y")]}
    r = run([x, y], Script(plan), cfg_test(), events=[event()])
    conv = r.ledger.conversions[0]
    qx = r.ledger.fills[0].qty
    assert conv["qty_old"] == qx and conv["qty_new"] == qx                     # ratio 1:1
    assert int(x.hours.max()) == old_last and int(y.hours.min()) == new_first   # series stay separate
    assert not any(old_last < f.actual_slot < new_first for f in r.ledger.fills)  # no trade in the interruption
    assert not any(f.symbol == "X" and f.side == "SELL" for f in r.ledger.fills)
    # during the interruption the credited holding is valued at the last price, not haircut
    i = D0 + 7 - D0                      # old series dark for 47 h, successor not yet trading
    assert any(day == D0 + 7 and sym == "X" and age > 24 for day, sym, age in r.stale_marks)
    cash0 = float(r.ledger.fills[0].cash_after)
    assert r.equity["a"][i] == pytest.approx(cash0 + float(qx) * 100.0)
    assert r.equity["b"][i] == pytest.approx(cash0 + float(qx) * 100.0)       # no haircut
    assert r.equity["c"][i] == pytest.approx(cash0 + float(qx) * 100.0)
    # after the swap the successor is marked at its own price and exited by the normal rules
    j = D0 + 10 - D0
    assert r.equity["a"][j] == pytest.approx(float(r.ledger.fills[0].cash_after) + float(qx) * 100.0)
    exit_fill = r.ledger.fills[-1]
    assert exit_fill.symbol == "Y" and exit_fill.side == "SELL" and exit_fill.qty == qx
    assert exit_fill.price == Decimal("130.0") * (1 - Decimal(15) / 10000)       # normal (not doubled) slippage
    assert len(r.trades) == 1 and r.trades[0]["symbol"] == "Y"                  # one trade across the swap
    buy_fill = r.ledger.fills[0]
    cost = float(buy_fill.qty * buy_fill.price + buy_fill.fee)
    proceeds = float(exit_fill.qty * exit_fill.price - exit_fill.fee)
    assert r.trades[0]["net_return"] == pytest.approx((proceeds - cost) / cost)
    assert r.ledger.holdings == {} and r.ledger.reconcile()["reconciled"]


# ---------------------------------------------------------------------------------------------
# synthetic stored data
# ---------------------------------------------------------------------------------------------

def store(layout: Layout, symbol: str, first_slot: int, last_slot: int, skip_months: tuple[str, ...] = ()) -> None:
    slots = np.arange(first_slot, last_slot + 1, dtype=np.int64)
    ym = np.array([_ym(int(s)) for s in slots])
    for key in sorted(set(ym)):
        if key in skip_months:
            continue
        keep = slots[ym == key]
        n = len(keep)
        table = pa.table({"open_time_utc": (keep * HOUR_MS).astype(np.int64), "open": np.ones(n),
                          "close": np.ones(n), "quote_volume": np.full(n, 1e6)})
        y, m = key.split("-")
        part = (layout.dataset_dir("candles_1h_v4") / f"symbol={symbol}" / f"year={y}" / f"month={m}"
                / "part.parquet")
        part.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, part)


def _ym(slot: int) -> str:
    y, m = E._ym_of_slot(slot)
    return f"{y:04d}-{m:02d}"


def slot_of(date: str) -> int:
    from datetime import date as dt

    return (dt.fromisoformat(date) - dt(1970, 1, 1)).days * 24


def table_row(status: str) -> dict[str, Any]:
    return {"event_id": "SWAP", "event_type": "TOKEN_SWAP", "old_symbol": "OLDUSDT",
            "successor_symbols": "NEWUSDT", "ratio_text": "1 OLD : 1 NEW", "old_units": "1.0",
            "new_units": "1", "evidence_status": status}


@pytest.fixture()
def world(tmp_path: Path) -> tuple[Layout, int]:
    layout = Layout(tmp_path)
    cap = slot_of("2025-12-31") + 23
    store(layout, "OLDUSDT", slot_of("2024-01-01"), slot_of("2025-03-10"))
    store(layout, "NEWUSDT", slot_of("2025-03-12"), cap)
    return layout, cap


# ---------------------------------------------------------------------------------------------
# T103 pending verification: nothing credited; the two modes are reported separately
# ---------------------------------------------------------------------------------------------

def test_t103_unverified_event_credits_nothing_and_the_modes_are_separate(world: tuple[Layout, int]) -> None:
    layout, cap = world
    rows = [table_row(E.PENDING)]
    unc = E.sim_events(rows, layout, cap, "uncredited")[0]
    cond = E.sim_events(rows, layout, cap, "credited_if_verified")[0]
    rec = E.sim_events(rows, layout, cap, "as_recorded")[0]
    assert unc["verified"] is False and rec["verified"] is False and cond["verified"] is True
    assert cond["mode"] == "credited_if_verified" and unc["mode"] == "uncredited"
    # derived from the archive's own candles, not hard-coded
    assert cond["old_last_slot"] == slot_of("2025-03-10") and cond["successor_first_slot"] == slot_of("2025-03-12")
    # the simulator credits nothing for the unverified event and the position stays stranded
    old_last = cond["old_last_slot"] - (cond["old_last_slot"] // 24 - (D0 + 5)) * 24
    ev = event(verified=False)
    ev["old_last_slot"] = old_last
    r = run([series("X", end_slot=old_last), series("Y", days=(D0 + 7, D0 + 40))],
            Script({D0 + 2: [buy("X", 500)]}), cfg_test(), events=[ev])
    assert r.ledger.conversions == [] and "X" in r.stranded and "Y" not in r.ledger.holdings


def test_t103_the_user_file_is_a_false_placeholder_that_code_never_flips(tmp_path: Path) -> None:
    path = tmp_path / "user_verified_events.json"
    data = E.ensure_user_file(path)
    assert data["events"] and all(e["verified"] is False for e in data["events"])
    assert {e["event_id"] for e in data["events"]} == {e.event_id for e in E.NEW_EVENTS}
    # an existing (user-edited) file is never overwritten
    data["events"][0].update(verified=True, check_date="2026-11-03", verified_ratio="1:1",
                             verified_urls=data["events"][0]["official_urls"][:1])
    path.write_text(json.dumps(data), encoding="utf-8")
    again = E.ensure_user_file(path)
    assert again["events"][0]["verified"] is True and again["events"][1]["verified"] is False
    # status rules: user verification needs the flag, a date, the 1:1 ratio and a recorded official URL
    ev0, urls = E.NEW_EVENTS[0], tuple(u for _, u in E.NEW_EVENTS[0].urls)
    assert E.evidence_status(ev0.event_id, urls, [], again) == E.USER_OK
    assert E.evidence_status(ev0.event_id, urls, [], E.user_placeholder()) == E.PENDING
    broken = json.loads(path.read_text("utf-8"))
    broken["events"][0]["verified_ratio"] = "1:2"
    assert E.evidence_status(ev0.event_id, urls, [], broken) == E.PENDING
    waf = [{"event_id": ev0.event_id, "status": 202, "needles_found": []}]
    assert E.evidence_status(ev0.event_id, urls, waf, E.user_placeholder()) == E.PENDING
    ok = [{"event_id": ev0.event_id, "status": 200, "needles_found": ["EOS"]}]
    assert E.evidence_status(ev0.event_id, urls, ok, E.user_placeholder()) == E.FETCHED
    # only these two statuses ever credit
    assert set(E.CREDITING) == {"FETCHED", "OFFICIAL_URL_USER_VERIFIED"}
    source = (ROOT / "src/research/economics/events.py").read_text("utf-8")
    assert '"verified": True' not in source and "verified=True" not in source


def test_t103_recorded_verification_credits_in_the_as_recorded_mode(world: tuple[Layout, int]) -> None:
    layout, cap = world
    for status, expected in ((E.FETCHED, True), (E.USER_OK, True), (E.PENDING, False),
                             ("URL_SUPPLIED_BY_REVIEWER", False)):
        ev = E.sim_events([table_row(status)], layout, cap, "as_recorded")[0]
        assert ev["verified"] is expected, status


# ---------------------------------------------------------------------------------------------
# T104 unresolved candidates are bounds only; missing successor data is UNRESOLVED, not zero
# ---------------------------------------------------------------------------------------------

def test_t104_missing_successor_month_is_unresolved_never_zero_or_continuous(tmp_path: Path) -> None:
    layout = Layout(tmp_path)
    cap = slot_of("2025-12-31") + 23
    store(layout, "OLDUSDT", slot_of("2024-01-01"), slot_of("2025-03-10"))
    store(layout, "NEWUSDT", slot_of("2025-03-12"), cap, skip_months=("2025-07",))
    cov = E.successor_coverage(layout, "NEWUSDT", slot_of("2025-03-12"), cap)
    assert cov["status"] == "UNRESOLVED" and cov["months_missing"] == ["2025-07"]
    ev = E.sim_events([table_row(E.PENDING)], layout, cap, "credited_if_verified")[0]
    assert ev["verified"] is False and ev["successor_valuation"] == "UNRESOLVED"
    # even with the evidence recorded, an incomplete successor is not credited
    ev2 = E.sim_events([table_row(E.FETCHED)], layout, cap, "as_recorded")[0]
    assert ev2["verified"] is False and ev2["successor_valuation"] == "UNRESOLVED"


def test_t104_unresolved_candidate_holding_gets_bounds_but_no_credit() -> None:
    old_last = (D0 + 5) * 24
    x = series("X", end_slot=old_last)
    y = series("Y", days=(D0 + 7, D0 + 40), price=150.0)
    plan = {D0 + 2: [buy("X", 500)]}
    ends = {"X": {"last_slot": old_last}}
    # the run the simulator performs for an unresolved candidate: no event => stranded scenarios
    base = run([x, y], Script(plan), cfg_test())
    assert "X" in base.stranded and base.ledger.conversions == []
    a, b, c = (float(base.equity[k][-1]) for k in "abc")
    assert a > b > c                                                     # the three stranded views
    # the labelled hypothetical event converts only in its own run
    hyp = V.hypothetical_event(ends, "X", "Y", _FakeLayout(), 10**9)     # type: ignore[arg-type]
    assert hyp is None or hyp["evidence_status"] == "HYPOTHETICAL_NOT_CREDITED"
    ev = event(verified=True)
    ev.update(event_id="HYPOTHETICAL_X_TO_Y", evidence_status="HYPOTHETICAL_NOT_CREDITED",
              ratio_text="IF_1TO1_SWAP_HYPOTHETICAL")
    swap = run([x, y], Script(plan), cfg_test(), events=[ev])
    assert swap.ledger.conversions and swap.equity["b"][-1] > b          # bound differs from the stranded view
    assert "HYPOTHETICAL_NOT_CREDITED" not in E.CREDITING
    rows = V.bound_rows(["X"], {"X": __import__("collections").Counter(a=1)}, _fake_pass(base), {})
    assert rows[0]["status"] == "BOUND_ONLY_NEVER_CREDITED"


class _FakeLayout:
    def dataset_dir(self, dataset: str) -> Path:
        return Path("/nonexistent") / dataset


def _fake_pass(res: Any) -> dict[str, Any]:
    p = {"open_at_end": {"X": 1.0}, "equity": res.equity, "event_counts": {}}
    return {"primary": {"P": p}, "sens": {}, "random": {}}


# ---------------------------------------------------------------------------------------------
# T105 liquidation-adjusted equity
# ---------------------------------------------------------------------------------------------

def test_t105_liquidation_adjusted_equals_asof_minus_exit_fee_and_slippage_excluding_stranded() -> None:
    last = (D0 + 5) * 24
    live = series("L", price=100.0)
    dead = series("D", price=50.0, end_slot=last)
    cfg = cfg_test()
    mkt = MK.Market({"L": live, "D": dead}, cfg.first_day, cfg.last_day + 1, cfg.stale_gap_hours,
                    cfg.liq_lookback_days, cfg.liq_min_bars)
    from src.research.economics.sim import Simulator

    r = Simulator(mkt, cfg, Script({D0 + 1: [buy("L", 300)], D0 + 2: [buy("D", 300)]}), {}, None, None).run()
    assert "L" in r.ledger.holdings and "D" in r.ledger.holdings and "D" in r.stranded
    liq = RP.liquidation_adjusted(r, mkt)
    q = float(r.ledger.holdings["L"])
    value = q * 100.0
    slip = value * 0.0015
    fee = (value - slip) * 0.0080
    assert liq["exit_charge"] == pytest.approx(slip + fee)
    for k in "abc":
        assert liq["final_equity_liquidation_adjusted"][k] == pytest.approx(float(r.equity[k][-1]) - (slip + fee))
    assert liq["positions"]["D"]["reason"] == "STRANDED_NO_EXIT_CHARGE" and liq["positions"]["D"]["charge"] == 0.0
    # the stranded scenarios remain visible in the adjusted figure
    assert (liq["final_equity_liquidation_adjusted"]["a"] > liq["final_equity_liquidation_adjusted"]["b"]
            > liq["final_equity_liquidation_adjusted"]["c"])


def test_t105_cash_only_run_has_no_charge_and_economic_columns_separate_external_costs() -> None:
    r = run([series("X")], Script({}), cfg_test())
    mkt = MK.Market({"X": series("X")}, D0, D0 + 21)
    liq = RP.liquidation_adjusted(r, mkt)
    assert liq["exit_charge"] == 0.0
    packed = {"equity": {k: v for k, v in r.equity.items()}, "config": {"capital": 2000}, "liquidation": liq}
    packed["equity"] = {k: np.array([2000.0, 500.0]) for k in "abc"}
    packed["liquidation"] = {"final_equity_liquidation_adjusted": {k: 500.0 for k in "abc"}}
    e = RP.economic_columns(packed, "b", 10.0)
    assert e["trading_return"] == pytest.approx(-0.75) and e["operating_costs_external_usdt"] == 420.0
    assert e["economic_result_pct_of_start"] == pytest.approx(-0.96)         # -75% trading, -21% outside


# ---------------------------------------------------------------------------------------------
# T106 LF line endings
# ---------------------------------------------------------------------------------------------

def no_crlf(path: Path) -> None:
    raw = path.read_bytes()
    assert raw and b"\r" not in raw, path


def test_t106_every_artifact_writer_produces_lf(tmp_path: Path) -> None:
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    V.write_csv_lf(tmp_path / "v11.csv", rows)
    no_crlf(tmp_path / "v11.csv")
    RPT.write_csv(tmp_path / "rep.csv", rows)
    no_crlf(tmp_path / "rep.csv")
    AU.write_audit_csv(tmp_path / "audit.csv", rows)
    no_crlf(tmp_path / "audit.csv")
    V.dump_lf(tmp_path / "v11.json", {"k": [1, 2], "s": "a\nb"})
    no_crlf(tmp_path / "v11.json")
    RN.dump(tmp_path / "run.json", {"k": [1, 2]})
    no_crlf(tmp_path / "run.json")
    write_atomic(tmp_path / "atomic.json", b'{"a": 1}\n')
    no_crlf(tmp_path / "atomic.json")
    E.ensure_user_file(tmp_path / "user.json")
    no_crlf(tmp_path / "user.json")
    (tmp_path / "events.csv").write_bytes(E.table_csv([{c: "x" for c in E.COLUMNS}]))
    no_crlf(tmp_path / "events.csv")
    REG.append(tmp_path / "registry.jsonl", [REG.entry({"t": 1}, metrics_sha256="0" * 64, versions={}, seeds={})])
    no_crlf(tmp_path / "registry.jsonl")
    log = RunLog(Layout(tmp_path), "t106")
    log.log("e1", a=1)
    log.log("e2", a=2)
    no_crlf(log.path)
    source_verdict = json.loads((ROOT / "artifacts/p5/P5_0_1_VERDICT.json").read_text("utf-8"))
    p501a_verdict = tmp_path / "P5_0_1_VERDICT.json"
    write_p501a_verdict(p501a_verdict, source_verdict)
    no_crlf(p501a_verdict)
    assert json.loads(p501a_verdict.read_text("utf-8")) == source_verdict


def test_t106_no_text_mode_writer_in_the_research_code_lacks_an_explicit_lf() -> None:
    bad = []
    pattern = re.compile(r"""(\.open\(\s*["'][wa]t?["']|\bopen\([^)]*["'][wa]t?["']|\.write_text\()""")
    scanned_paths = sorted((ROOT / "src/research").rglob("*.py"))
    p5_writers = {
        ROOT / "src/research/evaluation/p501a.py",
        ROOT / "src/research/economics/v12_r1.py",
        ROOT / "src/research/history/successors.py",
        ROOT / "src/research/history/lifecycle.py",
    }
    assert p5_writers <= set(scanned_paths)
    for path in scanned_paths:
        for n, line in enumerate(path.read_text("utf-8").splitlines(), 1):
            if pattern.search(line) and 'newline="\\n"' not in line and "newline='\\n'" not in line:
                nxt = path.read_text("utf-8").splitlines()[n:n + 2]
                if not any('newline="\\n"' in x for x in nxt):
                    bad.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not bad, bad


# ---------------------------------------------------------------------------------------------
# T107 v1 frozen, v1.1 deterministic, unaffected positions identical
# ---------------------------------------------------------------------------------------------

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_t107_v1_artifacts_are_unchanged() -> None:
    frozen = ROOT / "artifacts/p4b/v1_frozen_hashes.json"
    if not frozen.exists():
        pytest.skip("v1 hashes not recorded")
    rec = json.loads(frozen.read_text("utf-8"))
    for name, digest in rec["files"].items():
        assert sha(ROOT / "artifacts/p4b" / name) == digest, name
    verdict = json.loads((ROOT / "artifacts/p4b/P4B_VERDICT.json").read_text("utf-8"))
    verdict.pop("p4b1", None)
    assert hashlib.sha256(json.dumps(verdict, sort_keys=True).encode()).hexdigest() == rec["verdict_v1_keys_sha256"]
    doc = (ROOT / "docs/research/P4B_PORTFOLIO.md").read_text("utf-8").split("\n## P4b.1")[0]
    assert hashlib.sha256(doc.encode()).hexdigest() == rec["doc_v1_sections_sha256"]


def test_t107_v11_is_deterministic_and_unaffected_positions_are_identical() -> None:
    old_last = (D0 + 5) * 24
    x = series("X", end_slot=old_last)
    y = series("Y", days=(D0 + 7, D0 + 40))
    z = series("Z", price=lambda day: 100.0 + (day % 5))
    plan = {D0 + 2: [buy("X", 300), buy("Z", 300)], D0 + 9: [sell("Z")], D0 + 12: [sell("Y")]}
    credited = [event(verified=True, old_last=old_last)]
    uncredited = [event(verified=False, old_last=old_last)]
    r1 = run([x, y, z], Script(plan), cfg_test(), events=credited)
    r2 = run([x, y, z], Script(plan), cfg_test(), events=credited)
    assert [(f.symbol, f.side, f.qty, f.price, f.actual_slot) for f in r1.ledger.fills] == \
        [(f.symbol, f.side, f.qty, f.price, f.actual_slot) for f in r2.ledger.fills]
    assert np.array_equal(r1.equity["b"], r2.equity["b"])
    r0 = run([x, y, z], Script(plan), cfg_test(), events=uncredited)
    zf = lambda r: [(f.side, f.qty, f.price, f.actual_slot) for f in r.ledger.fills if f.symbol == "Z"]  # noqa: E731
    assert zf(r0) == zf(r1)                                               # the unaffected asset is identical
    before = D0 + 5 - D0
    assert np.array_equal(r0.equity["a"][:before], r1.equity["a"][:before])   # identical until the event


def test_t107_uncredited_v11_results_equal_the_frozen_v1_results() -> None:
    path = ROOT / "artifacts/p4b/portfolio_results_v1_1.json"
    if not path.exists():
        pytest.skip("v1.1 results not produced")
    res = json.loads(path.read_text("utf-8"))
    v1 = json.loads((ROOT / "artifacts/p4b/portfolio_results.json").read_text("utf-8"))
    assert res["v1_reproduction_checks"]["all_ok"] is True
    unc, cred = res["modes"]["uncredited"], res["modes"]["credited_if_verified"]
    for name, p in v1["policies"].items():
        assert unc["metrics"][name]["net_return"] == pytest.approx(p["primary_terminal_b"]["net_return"], abs=1e-12)
        if name != "BH-BASKET":                                              # only BH-BASKET held an event symbol
            assert cred["metrics"][name]["net_return"] == unc["metrics"][name]["net_return"]
